"""Fuse SAM3 observations on the original mapping vertices.

Frame projections link local mask IDs to point indices for name backfill and
completion. The exported map uses confirmed labels only. Candidate IDs stay in
a separate archive for optional refinement.
"""

import os

# Set the worker's thread limits before any numeric libraries can load.
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")

import argparse
import hashlib
import time
import traceback
from pathlib import Path

from .common import CONFIG_ROOT, event, read, sha, write


def _conflicting_abstentions(votes, baseline):
    """Find unlabeled points with votes for more than one category."""
    return (baseline["semantic"] == 0) & ((votes.counts > 0).sum(axis=1) > 1)


def protect_semantic_conflicts(votes, baseline, labels):
    """Object propagation cannot resolve a point-level cross-class abstention.

    A coherent object can fill unobserved/weak points, but its geometry alone
    is not evidence to overturn conflicting observed semantic categories.
    """
    import numpy as np

    conflict = _conflicting_abstentions(votes, baseline)
    result = {key: value.copy() for key, value in labels.items()}
    audit = {
        "conflicting_abstained_points": int(conflict.sum()),
        "prevented_semantic_fills": int(np.sum(conflict & (labels["semantic"] > 0))),
        "prevented_instance_assignments": int(
            np.sum(conflict & (labels["instance"] > 0))
        ),
    }
    result["semantic"][conflict] = 0
    result["confidence"][conflict] = 0
    result["instance"][conflict] = 0
    return result, audit


def apply_semantic_conflict_policy(votes, baseline, labels, policy="consensus"):
    """Keep object consensus by default; strict point abstention is opt-in.

    Confidence ownership is selected separately. The stricter conflict guard
    changes the decision rule and can withdraw correct labels, so its behavior
    is separately selected and reported.
    """
    if policy not in ("consensus", "abstain"):
        raise ValueError("semantic_conflict_policy must be consensus or abstain")
    if policy == "abstain":
        result, audit = protect_semantic_conflicts(votes, baseline, labels)
    else:
        result = labels
        audit = {
            "conflicting_abstained_points": int(
                _conflicting_abstentions(votes, baseline).sum()
            ),
            "prevented_semantic_fills": 0,
            "prevented_instance_assignments": 0,
        }
    return result, {**audit, "policy": policy, "enabled": policy == "abstain"}


def _validated_policies(args):
    """Reject invalid settings before loading worker dependencies or creating files."""
    instance_policy = getattr(args, "instance_policy", "legacy")
    if instance_policy not in ("legacy", "verified"):
        raise ValueError("instance_policy must be legacy or verified")
    confidence_policy = getattr(args, "semantic_confidence_policy", "legacy")
    if confidence_policy not in ("legacy", "track"):
        raise ValueError("semantic_confidence_policy must be legacy or track")
    conflict_policy = getattr(args, "semantic_conflict_policy", "consensus")
    if conflict_policy not in ("consensus", "abstain"):
        raise ValueError("semantic_conflict_policy must be consensus or abstain")
    return instance_policy, confidence_policy, conflict_policy


def _verified_mask_path(arm, source_frame, row):
    """Bind a cached mask to the RGB-D inputs used during inference."""
    if (
        sha(source_frame.color_path) != row["color_sha256"]
        or sha(source_frame.depth_path) != row["depth_sha256"]
    ):
        raise ValueError("RGB-D changed since SAM3 inference")
    mask_path = arm / "semantic/frames" / f"{row['frame_id']:06}.npz"
    if sha(mask_path) != row["mask_sha256"]:
        raise ValueError("SAM3 cache digest mismatch")
    return mask_path


def _point_baseline(votes, peak_confidence):
    """Retain a lone vote only when it has strong mask-interior support."""
    semantic, confidence, _ = votes.finalize()
    single = (semantic == 0) & (votes.counts.sum(1) == 1) & (peak_confidence >= 0.9)
    semantic[single] = votes.scores.argmax(1)[single]
    confidence[single] = peak_confidence[single]
    return {"semantic": semantic, "confidence": confidence}


def _match_tracks(track_records, xyz, association):
    """Pair compatible tracks across the two interleaved streams by geometry."""
    chosen = [association.select_tracks(records) for records in track_records]
    if min(map(len, chosen)) < 2:
        return []
    candidates = [
        (source["track_id"], target["track_id"], 0.0)
        for source in chosen[0]
        for target in chosen[1]
        if association.compatible(source["category"], target["category"])
    ]
    measured = association.measure_candidates(candidates, *chosen, xyz)
    return association.greedy_pairs(measured, "geometry")


def main(args):
    """Project selected frames, associate objects, and export point-aligned labels."""
    instance_policy, confidence_policy, conflict_policy = _validated_policies(args)

    # Keep the worker imports lazy and in startup order.
    # isort: off
    import numpy as np
    from plyfile import PlyData
    from reconstruction.rgbd_refusion import _read_rgbd
    from pose_pipeline.contracts import (
        load_manifest,
        load_trajectory,
        bind_manifest_trajectory,
    )
    from pose_pipeline.sam3_fusion import (
        MapVotes,
        GeometricInstances,
        visible_map_pixels,
    )
    from pose_pipeline.sam3_refine import interior
    from pose_pipeline import instance_association
    from pose_pipeline.sam3_guided import recover_instances
    from pose_pipeline.sam3_export import export
    from .multiview import fuse_instances
    # isort: on

    arm = Path(args.arm_root)
    out = arm / "fused"
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    event(arm, "projection_fusion_start")

    # Every downstream point ID indexes this exact vertex order.
    mapping = read(arm / "mapping/mapping_result.json")
    manifest = load_manifest(Path(mapping["manifest"]))
    poses, _ = load_trajectory(Path(mapping["trajectory"]))
    bound = {
        frame.frame_id: (frame, pose)
        for frame, pose in bind_manifest_trajectory(manifest, poses)
    }
    cloud = Path(mapping["final_cloud"])
    vertices = PlyData.read(cloud)["vertex"].data
    xyz = np.stack([vertices[axis] for axis in ["x", "y", "z"]], axis=1)
    point_count = len(xyz)

    votes = MapVotes(point_count, 35)
    peak_confidence = np.zeros(point_count, np.float32)
    streams = [GeometricInstances(), GeometricInstances()]
    frames = []
    projections = []
    for ordinal, row in enumerate(read(arm / "semantic/FRAMES.json")):
        frame_id = row["frame_id"]
        source_frame, pose = bound[frame_id]
        _, depth, intrinsics = _read_rgbd(source_frame)
        mask_path = _verified_mask_path(arm, source_frame, row)
        point_ids, rows, cols = visible_map_pixels(
            xyz,
            pose.t_world_camera,
            intrinsics,
            depth.astype(float) / manifest.depth_scale,
        )
        with np.load(mask_path) as masks:
            frame = {
                "frame_id": frame_id,
                "point_ids": point_ids,
                "mask_ids": masks["local_instance"][rows, cols],
                "semantic": masks["semantic"][rows, cols],
                "confidence": masks["confidence"][rows, cols],
                "interior": interior(masks["semantic"])[rows, cols],
            }

        # Point votes include boundaries. Tracks use interiors only and alternate
        # by selected-view order, which may differ from frame ID parity.
        safe = frame["interior"]
        votes.add(frame_id, point_ids, frame["semantic"], frame["confidence"])
        peak_confidence[point_ids[safe]] = np.maximum(
            peak_confidence[point_ids[safe]], frame["confidence"][safe]
        )
        streams[ordinal % 2].add(
            frame_id,
            point_ids[safe],
            frame["mask_ids"][safe],
            frame["semantic"][safe],
            frame["confidence"][safe],
        )
        frames.append(frame)
        np.savez_compressed(
            out / f"projection_{frame_id:06}.npz",
            point_ids=point_ids,
            mask_ids=frame["mask_ids"],
            semantic=frame["semantic"],
            row=rows,
            col=cols,
        )
        projections.append(
            {
                "frame_id": frame_id,
                "depth_consistent_points": len(point_ids),
                "projected_at": time.monotonic(),
            }
        )

    baseline = _point_baseline(votes, peak_confidence)
    track_records = [
        stream.records(confidence_policy, point_scores=peak_confidence)
        for stream in streams
    ]
    pairs = _match_tracks(track_records, xyz, instance_association)
    # Pairing uses selected tracks but consensus sees both full streams.
    consensus, _, metrics = instance_association.object_consensus(
        track_records, pairs, baseline, xyz
    )
    consensus, conflicts = apply_semantic_conflict_policy(
        votes, baseline, consensus, conflict_policy
    )
    metrics["semantic_conflict_guard"] = conflicts
    metrics["semantic_confidence_policy"] = confidence_policy
    metrics["track_score_scope"] = (
        "accepted track-local observations only"
        if confidence_policy == "track"
        else "legacy global per-point maxima; may include other categories"
    )

    # Guided recovery respects multiview ownership and excluded masks.
    fusion_config = {
        "min_mask_points": 30,
        "min_output_points": 50,
        "min_point_views": 1,
        "min_group_frames": 2,
        "object_score_mode": "max_point",
    }
    geometry = {}
    candidate_evidence = {} if instance_policy == "verified" else None
    multiview_instances, multiview_audit = fuse_instances(
        point_count,
        frames,
        consensus["semantic"].copy(),
        config=fusion_config,
        geometry_out=geometry,
        candidate_evidence_out=candidate_evidence,
    )
    blocked_masks = [
        (int(mask["frame_id"]), int(mask["mask_id"]))
        for mask in multiview_audit["filtered_masks"]
    ]
    instances, guided_audit, provenance = recover_instances(
        point_count,
        frames,
        consensus["semantic"].copy(),
        consensus["instance"].copy(),
        multiview_instances,
        blocked_masks=blocked_masks,
    )
    assert np.array_equal(
        instances[multiview_instances > 0], multiview_instances[multiview_instances > 0]
    )
    assert np.all(provenance["distinct_support_frames"] >= 2)
    if instance_policy == "verified":
        from .fragment_merge import merge_fragments

        instances, merge_audit = merge_fragments(
            instances, consensus["semantic"], frames
        )
        write(out / "FRAGMENT_MERGE.json", merge_audit)

    # Backfill reads these confirmed labels before optional refinement.
    labels = {**consensus, "instance": instances}
    np.savez_compressed(out / "map_labels.npz", **labels)

    from .object_candidates import build_candidates

    candidates, candidate_audit = build_candidates(labels, geometry)
    classes = {
        "0": "unknown",
        **{
            str(entry["id"]): entry["name"]
            for entry in read(CONFIG_ROOT / "sam3_indoor_v1.json")["classes"]
        },
    }
    if instance_policy == "verified":
        from .object_candidates import extend_candidates_with_pure_masks

        candidates, expansion = extend_candidates_with_pure_masks(
            labels, geometry, candidate_evidence, candidates, classes
        )
        candidate_audit.update(
            candidate_points=expansion["candidate_points"],
            pure_mask_expansion=expansion,
            candidate_object_count=len(np.unique(candidates[candidates > 0])),
        )
    np.savez_compressed(out / "object_geometry.npz", **geometry)
    np.savez_compressed(out / "candidates.npz", candidate_instance=candidates)
    write(
        out / "CANDIDATES.json",
        {
            **candidate_audit,
            "labels_sha256": sha(out / "map_labels.npz"),
            "candidates_sha256": sha(out / "candidates.npz"),
            "instance_policy": instance_policy,
        },
    )

    np.savez_compressed(out / "target.npz", xyz=xyz)
    write(out / "PROJECTIONS.json", projections)
    write(out / "CONSENSUS.json", {"pairs": pairs, "metrics": metrics})
    write(out / "MULTIVIEW.json", multiview_audit)
    write(out / "GUIDED.json", guided_audit)

    # Export verifies the vertex hash and binds the result to its input files.
    result = {
        "status": "completed",
        "map_points": point_count,
        "semantic_coverage": float(np.mean(consensus["semantic"] > 0)),
        "instance_coverage": float(np.mean(instances > 0)),
        "instance_count": len(np.unique(instances[instances > 0])),
        "selected_frames": len(frames),
        "geometry_xyz_sha256": hashlib.sha256(
            np.ascontiguousarray(xyz).tobytes()
        ).hexdigest(),
        "semantic_conflict_policy": conflict_policy,
        "instance_policy": instance_policy,
        "semantic_confidence_policy": confidence_policy,
        "object_score_scope": metrics["track_score_scope"],
        "sga_inference_executed": False,
        "sgf_prior_used": False,
        "complete_full_sequence": True,
        "raw_window_complete": True,
        "GT_used": False,
        "geometry_modified": False,
        "pipeline_scope": (
            "fresh raw map + fixed SAM3 concepts + measured geometry association "
            "+ multiview consensus + guided recovery; no frozen-map birth/completion "
            "or SGF subtype prior"
        ),
        "provenance": {
            "manifest": mapping["manifest"],
            "trajectory": mapping["trajectory"],
            "scene_id": manifest.sequence_id,
            "dataset": manifest.dataset,
        },
        "seconds": time.monotonic() - started,
        "completed_at": time.monotonic(),
    }
    write(out / "classes.json", classes)
    write(out / "result.json", result)
    export(cloud, out / "map_labels.npz", out / "result.json", out / "export")
    write(
        out / "EXPORT_COMPLETE.json",
        {
            "completed_at": time.monotonic(),
            "seconds_including_export": time.monotonic() - started,
        },
    )
    event(arm, "projection_fusion_complete", points=point_count)
    print("FUSED", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-root", required=True)
    parser.add_argument(
        "--instance-policy", choices=("legacy", "verified"), default="legacy"
    )
    parser.add_argument(
        "--semantic-confidence-policy", choices=("legacy", "track"), default="legacy"
    )
    parser.add_argument(
        "--semantic-conflict-policy",
        choices=("consensus", "abstain"),
        default="consensus",
    )
    args = parser.parse_args()
    try:
        main(args)
    except BaseException:
        write(
            Path(args.arm_root) / "FUSION_FAILURE.json",
            {"error": traceback.format_exc()},
        )
        raise

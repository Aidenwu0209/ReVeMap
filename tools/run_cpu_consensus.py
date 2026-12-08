"""Apply the strict, CPU-only cross-view check as an optional derived ReVeMap export."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="JSON with paths to the existing map and signed camera evidence",
    )
    parser.add_argument(
        "--tools",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="tools directory of the matching ReVeMap checkout",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for the derived map"
    )
    parser.add_argument(
        "--views", type=int, default=2, help="simultaneous CPU camera workers"
    )
    parser.add_argument(
        "--review-accuracy",
        action="store_true",
        help="Check both competing terms and decide semantic labels separately from instance changes",
    )
    parser.add_argument(
        "--preserve-instance-ids",
        action="store_true",
        help="During accuracy review, retain all positive IDs from the strict map",
    )
    parser.add_argument(
        "--surface-review",
        choices=("conservative", "expanded"),
        help="Review local surfaces and independent RGB-D views after accuracy review",
    )
    parser.add_argument(
        "--measured-object",
        help="Write a measured observation layer for a free-text object present in cached camera masks",
    )
    parser.add_argument(
        "--anchor-term",
        action="append",
        default=[],
        help="Additional existing surface name that can anchor the measured object",
    )
    parser.add_argument(
        "--part-term",
        action="append",
        default=[],
        help="Existing visible part name to retain in the measured layer",
    )
    args = parser.parse_args()
    if args.surface_review:
        args.review_accuracy = True
    if args.preserve_instance_ids and not args.review_accuracy:
        parser.error("--preserve-instance-ids requires --review-accuracy")
    if args.measured_object is not None and not args.measured_object.strip():
        parser.error("--measured-object requires a nonempty query")
    if (args.anchor_term or args.part_term) and not args.measured_object:
        parser.error("anchor and part names require --measured-object")
    if args.views < 1:
        parser.error("--views must be positive")
    if args.output.exists():
        parser.error("choose a fresh output directory")
    sys.path.insert(0, str(args.tools.resolve()))
    from observed_color_guard import coordinates
    from observed_semantic_surface import mask_rows
    from retain_witnessed_doors import estimated_poses
    from view_consensus import digest, infer

    cv2.setNumThreads(1)
    cfg = read(args.inputs)

    def path(key):
        return (args.inputs.resolve().parent / Path(cfg[key])).resolve()

    def checked(key):
        target = path(key)
        expected = cfg.get("sha256", {}).get(key)
        if expected and digest(target) != expected:
            raise ValueError(f"Input hash mismatch for {key}")
        return target

    source = checked("map")
    doc = PlyData.read(source, mmap=False)
    v = doc["vertex"].data
    required = {
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "semantic_id",
        "instance_id",
        "display_semantic_id",
    }
    if not required.issubset(v.dtype.names):
        raise ValueError(
            "The source must contain the displayed open map and instance fields"
        )
    if not np.array_equal(v["semantic_id"], v["display_semantic_id"]):
        raise ValueError("Source open and displayed labels differ")
    clsfile = checked("classes")
    classes = read(clsfile)
    native = read(checked("native_classes"))
    compiled = {int(k) for k in classes}
    if not set(np.unique(v["semantic_id"])).issubset(compiled):
        raise ValueError("A displayed label is absent from the map vocabulary")
    xyz = np.array(coordinates(v), dtype="f4", copy=True)
    registered = xyz
    cut = int(cfg.get("primary_vertices", len(v)))
    if not 0 < cut <= len(v):
        raise ValueError("Invalid primary vertex count")
    if "registered_primary_map" in cfg:
        original = PlyData.read(checked("registered_primary_map"))["vertex"].data
        if len(original) != cut or any(
            not np.array_equal(original[k], v[k][:cut])
            for k in ("red", "green", "blue")
        ):
            raise ValueError("Native primary geometry or order differs")
        registered = xyz.copy()
        registered[:cut] = coordinates(original)
    branches = [(0, cut, estimated_poses(checked("primary_trajectory"))[0])]
    if cut < len(v):
        if "secondary_trajectory" not in cfg:
            raise ValueError("Missing trajectory for the second geometry source")
        branches.append(
            (cut, len(v), estimated_poses(checked("secondary_trajectory"))[0])
        )
    masks = path("native_masks")
    framefile = checked("native_frames")
    if (
        cfg.get("mask_index_sha256")
        and digest(masks / "FRAMES.json") != cfg["mask_index_sha256"]
    ):
        raise ValueError("Mask inventory differs")
    native_rows = mask_rows(masks, framefile)
    archive = {int(row["frame_id"]): row for row in read(framefile)}
    open_rows = {}
    submitted = (
        {int(r["frame_id"]) for r in read(masks / "FRAMES.json")}
        if args.surface_review
        else set()
    )
    if "detections" in cfg:
        evidence = checked("detections")
        for row in read(evidence)["frames"]:
            if args.surface_review:
                submitted.add(int(row["frame_id"]))
            if not row["count"]:
                continue
            f = int(row["frame_id"])
            if f in archive and archive[f]["color_sha256"] != row["rgb_sha256"]:
                raise ValueError("Paired evidence differs in RGB")
            open_rows.setdefault(f, []).append((evidence.parent / row["file"], row))
    exc = {int(i) for i in cfg.get("excluded_frames", [])}
    held_out = exc.copy()
    sensor = checked("sensor")
    available = sorted(
        ({int(row["frame_id"]) for row in native_rows} | set(open_rows)) - exc
    )
    if len(available) > 110:
        keep = {
            available[i] for i in np.linspace(0, len(available) - 1, 110, dtype=int)
        }
        exc.update(set(available) - keep)
    parent = args.output.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".cpu-vote-") as tmp:
        stage = Path(tmp) / "product"
        stage.mkdir()
        with threadpool_limits(limits=1):
            naive, strict, stats = infer(
                v,
                xyz,
                registered,
                branches,
                classes,
                native,
                sensor,
                masks,
                native_rows,
                open_rows,
                exc,
                workers=args.views,
            )
        j, p = strict
        stride = max(compiled) + 1
        word, owner = p % stride, p // stride
        policy_files = {"vote": digest(Path(__file__).with_name("view_consensus.py"))}
        observed_result = None
        if args.review_accuracy:
            from review_label_accuracy import review_accuracy

            with threadpool_limits(limits=1):
                j, word, owner, details = review_accuracy(
                    v,
                    xyz,
                    registered,
                    branches,
                    classes,
                    native,
                    sensor,
                    masks,
                    native_rows,
                    open_rows,
                    held_out,
                    naive,
                    strict,
                    preserve_instance_ids=args.preserve_instance_ids,
                )
            details["preserve_instance_ids"] = args.preserve_instance_ids
            stats["accuracy_review"] = details
            for name in ("review_label_accuracy", "accuracy_surface_evidence"):
                policy_files[name] = digest(Path(__file__).with_name(name + ".py"))
        if args.surface_review:
            from review_open_surfaces import review_open_surfaces

            reserved = held_out | {
                int(f) for f in cfg.get("surface_excluded_frames", [])
            }
            with threadpool_limits(limits=1):
                j, word, owner, surface_stats = review_open_surfaces(
                    v,
                    registered,
                    branches,
                    classes,
                    native,
                    sensor,
                    masks,
                    native_rows,
                    open_rows,
                    reserved,
                    submitted,
                    (j, word, owner),
                    args.surface_review,
                )
            stats["surface_review"] = surface_stats
            for name in (
                "surface_graph",
                "surface_view_check",
                "camera_label_guard",
                "review_open_surfaces",
            ):
                policy_files[name] = digest(Path(__file__).with_name(name + ".py"))
        if args.measured_object:
            from measured_object_layer import export_measured_object

            query = args.measured_object.strip()
            surface_terms = set(args.part_term)
            anchor_terms = set(args.anchor_term)
            if query.casefold() == "laptop":
                surface_terms.update(
                    (
                        "screen",
                        "display",
                        "monitor",
                        "laptop screen",
                        "keyboard",
                        "laptop keyboard",
                    )
                )
                anchor_terms.update(("notebook computer", "computer"))
            with threadpool_limits(limits=1):
                observed_result = export_measured_object(
                    stage / "observed_object",
                    v,
                    xyz,
                    registered,
                    branches,
                    classes,
                    query,
                    anchor_terms | surface_terms,
                    surface_terms,
                    sensor,
                    open_rows,
                    held_out,
                    confirm_parts=bool(args.surface_review),
                )
            policy_files["measured_object_layer"] = digest(
                Path(__file__).with_name("measured_object_layer.py")
            )
        unique_before = set(np.unique(v["instance_id"]))
        if not set(owner).issubset(unique_before) or not set(word).issubset(compiled):
            raise ValueError("Unexpected owner or word")
        majority_index, majority_tag = naive
        review_index = majority_index
        review_word = majority_tag % stride
        review_owner = majority_tag // stride
        if args.review_accuracy:
            # The independent naming check can repair a vertex outside the original voting proposals.
            review_index = np.union1d(majority_index, j)
            review_word = v["semantic_id"][review_index].copy()
            review_owner = v["instance_id"][review_index].copy()
            simple = np.searchsorted(review_index, majority_index)
            review_word[simple] = majority_tag % stride
            review_owner[simple] = majority_tag // stride
            accepted = np.searchsorted(review_index, j)
            review_word[accepted] = word
            review_owner[accepted] = owner
        np.savez_compressed(
            stage / "review-proposals.npz",
            vertex=review_index,
            old_id=v["instance_id"][review_index],
            old_semantic_id=v["semantic_id"][review_index],
            proposed_id=review_owner,
            proposed_semantic_id=review_word,
            applied=np.isin(review_index, j),
        )
        v["semantic_id"][j] = word
        v["display_semantic_id"][j] = word
        v["instance_id"][j] = owner
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(clsfile, stage / "classes.json")
        info = {
            "policy": "separate label and identity review"
            if args.review_accuracy
            else "strict RGB-D cross-view consensus",
            "source_sha256": digest(source),
            "source_classes_sha256": digest(clsfile),
            "map_sha256": digest(stage / "map_labeled.ply"),
            "input_manifest_sha256": digest(args.inputs),
            "policy_sha256": digest(Path(__file__).with_name("view_consensus.py")),
            "output_classes_sha256": digest(stage / "classes.json"),
            "vertices": len(v),
            "applied": len(j),
            "review_candidates": len(review_index),
            "stats": stats,
        }
        if args.review_accuracy or observed_result is not None:
            info["policy_source_files"] = policy_files
        if observed_result is not None:
            info["observed_object"] = observed_result
        (stage / "receipt.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )
        stage.rename(args.output.resolve())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

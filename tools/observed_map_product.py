"""Materialize the ordinary ReVeMap output from the observed surface labels."""

import json
import os
from pathlib import Path
import shutil

import numpy as np
from plyfile import PlyData, PlyElement

from natural_semantics import normalized
from observed_semantic_surface import digest, read, repair


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def combine_layers(base, first, second):
    """Compose the two measured surface updates in the original PLY row order."""
    indices = np.union1d(first["index"], second["index"]).astype("i4")
    result = dict(index=indices, label_id=base["semantic_id"][indices].copy(),
                  instance_id=base["instance_id"][indices].copy(),
                  object_id=np.zeros(len(indices), "i4"))
    for layer in (first, second):
        places = np.searchsorted(indices, layer["index"])
        for k in ("label_id", "instance_id", "object_id"):
            result[k][places] = layer[k]
    return result


def scene_evidence(explicit, native, refined, subdir, required):
    if explicit is not None:
        if not (explicit / required).is_file():
            raise FileNotFoundError(explicit / required)
        return explicit
    return next((p for p in (native/"evidence"/subdir, refined/"observations"/subdir)
                 if (p/required).is_file()), None)


def archive_scene_objects(source, evidence):
    evidence.mkdir()
    for filename in ("captions.json", "detections.json"):
        shutil.copyfile(source / filename, evidence / filename)
    root = source.resolve()
    for frame in read(evidence / "detections.json")["frames"]:
        file = (root / frame["file"]).resolve()
        if not file.is_relative_to(root) or digest(file) != frame["sha256"]:
            raise ValueError("Scene object mask differs from the RGB observation receipt")
        target = evidence / file.relative_to(root)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(file, target)


def resolve_observations(native, refined, refinement, mask_dir, primary, secondary):
    native_index = native / "evidence/semantic/FRAMES.json"
    if not native_index.is_file():
        native_index = native.parent / "pipeline_01/semantic/FRAMES.json"
    if mask_dir is None:
        possibilities = [
            native / "evidence/semantic",
            native.parent / "pipeline_01/semantic",
            native / "semantic",
        ]
        mask_dir = next((p for p in possibilities if (p / "frames").is_dir()), None)
    if mask_dir and not native_index.is_file():
        raise FileNotFoundError(
            "The original native semantic frame receipt is required"
        )
    poses = []
    for key, supplied in [
        ("primary_trajectory", primary),
        ("secondary_trajectory", secondary),
    ]:
        path = supplied or refined / (key + ".json")
        if supplied is None and not path.is_file():
            poses.append(None)
            continue
        if digest(path) != refinement["inputs"].get(key):
            raise ValueError(f"{key} differs from the refined geometry receipt")
        poses.append(path)
    return mask_dir, native_index, *poses


def write_default(
    dest,
    native,
    original,
    base,
    native_classes,
    classes,
    names,
    sensor,
    mask_dir,
    native_index,
    primary,
    secondary,
    grounded_names=None,
    name_source_masks=None,
    scene_objects=None,
    supporting_scene_objects=None,
    interior_policy="off",
    public_gap_policy="fill-unnamed",
    public_instance_policy="off",
    complete_boundaries=False,
    observed_gap_terms=False,
):
    overlay, display_classes, stats = repair(
        original,
        base,
        native_classes,
        classes,
        sensor=sensor,
        trajectory=native / "trajectory.json",
        mask_dir=mask_dir,
        native_index=native_index,
        primary_trajectory=primary,
        secondary_trajectory=secondary,
    )
    trajectory = native / "trajectory.json"
    if scene_objects is not None:
        from lift_scene_objects import lift_objects
        from guard_scene_objects import check_scene_objects

        labels = base["semantic_id"].copy()
        instances = base["instance_id"].copy()
        labels[overlay["index"]] = overlay["label_id"]
        instances[overlay["index"]] = overlay["instance_id"]
        lifted, display_classes, discovery = lift_objects(
            original, base, labels, instances, display_classes, sensor=sensor,
            native_trajectory=trajectory, discovery_dir=scene_objects,
            primary_trajectory=primary, secondary_trajectory=secondary, source_index=native_index,
        )
        lifted, visibility_check = check_scene_objects(
            original, base, labels, display_classes, lifted, native_classes,
            mask_dir, native_index, sensor, trajectory, primary, secondary,
        )
        discovery["native_visibility_check"] = visibility_check
        discovery["accepted_points"] = len(lifted["index"])
        discovery["accepted_new_instance_ids"] = len(set(lifted["instance_id"]) - set(instances))
        overlay = combine_layers(base, overlay, lifted)
        stats["scene_objects"] = discovery
        labels[lifted["index"]] = lifted["label_id"]
        instances[lifted["index"]] = lifted["instance_id"]
        from recover_observed_objects import recover

        support = supporting_scene_objects or scene_objects
        if read(support / "detections.json")["scene"] != read(scene_objects / "detections.json")["scene"]:
            raise ValueError("Additional detections belong to a different scene")
        extra, extended, display_classes, evidence, extensions = recover(
            original, base, labels, instances, display_classes, native_classes, classes, sensor=sensor,
            native_trajectory=trajectory, discovery_dir=support,
            primary_trajectory=primary, secondary_trajectory=secondary, source_index=native_index,
            mask_dir=mask_dir,
        )
        evidence["mask_policy_sha256"] = digest(Path(__file__).with_name("overlapping_names.py"))
        stats["corroborating_names"] = evidence
        stats["extended_objects"] = extensions
        # Keep queries for the actual detector terms restricted to accepted rows.
        np.savez_compressed(dest / "corroborated_regions.npz", **extra)
        overlay = combine_layers(base, overlay, extra)
        overlay = combine_layers(base, overlay, extended)
        if interior_policy != "off":
            from complete_observed_interiors import complete

            for accepted in (extra, extended):
                labels[accepted["index"]] = accepted["label_id"]
                instances[accepted["index"]] = accepted["instance_id"]
            interior, stats["observed_interiors"] = complete(
                original, base, labels, instances, display_classes, native_classes, sensor=sensor,
                native_trajectory=trajectory, discovery_dir=support, primary_trajectory=primary,
                secondary_trajectory=secondary, source_index=native_index, mask_dir=mask_dir, policy=interior_policy,
            )
            overlay = combine_layers(base, overlay, interior)
        stats["changed"] = int(np.count_nonzero(overlay["label_id"] != base["semantic_id"][overlay["index"]]))
    elif supporting_scene_objects is not None:
        raise ValueError("Additional observations require the original scene object archive")
    observed = dest / "observations"
    observed.mkdir()
    if scene_objects is not None:
        archive_scene_objects(scene_objects, observed / "scene_objects")
        if supporting_scene_objects is not None and supporting_scene_objects.resolve() != scene_objects.resolve():
            archive_scene_objects(supporting_scene_objects, observed / "supporting_scene_objects")
    shutil.copyfile(trajectory, observed / "native_trajectory.json")
    for key, path in [
        ("primary_trajectory", primary),
        ("secondary_trajectory", secondary),
    ]:
        if path is not None:
            shutil.copyfile(path, observed / (key + ".json"))
    if mask_dir is not None:
        cache = observed / "semantic"
        frames = cache / "frames"
        frames.mkdir(parents=True)
        shutil.copyfile(mask_dir / "FRAMES.json", cache / "FRAMES.json")
        for row in read(cache / "FRAMES.json"):
            file = f"{int(row['frame_id']):06d}.npz"
            shutil.copyfile(mask_dir / "frames" / file, frames / file)
            if digest(frames / file) != row["mask_sha256"]:
                raise ValueError("A mask changed during export")
    extra = [
        ("benchmark_semantic_id", "<i4"),
        ("benchmark_instance_id", "<i4"),
        ("native_object_id", "<i4"),
        ("native_source_instance_id", "<i4"),
        ("native_source_semantic_id", "<i4"),
        ("display_semantic_id", "<i4"),
        ("grounded_name_id", "<i4"),
    ]
    output = np.empty(len(base), dtype=base.dtype.descr + extra)
    for k in base.dtype.names:
        output[k] = base[k]
    idx = overlay["index"]
    output["benchmark_semantic_id"] = base["semantic_id"]
    output["benchmark_instance_id"] = base["instance_id"]
    output["semantic_id"][idx] = overlay["label_id"]
    output["instance_id"][idx] = overlay["instance_id"]
    output["display_semantic_id"] = output["semantic_id"]
    output["native_object_id"] = 0
    output["native_source_instance_id"] = 0
    output["native_source_semantic_id"] = -1
    n = len(original)
    output["native_source_instance_id"][:n] = original["instance_id"]
    output["native_source_semantic_id"][:n] = original["semantic_id"]
    by_name = {normalized(v): k for k, v in display_classes.items()}
    translation = np.zeros(max(map(int, native_classes)) + 1, "i4")
    for k, v in native_classes.items():
        translation[int(k)] = by_name[normalized(v)]
    agree = translation[original["semantic_id"]] == output["semantic_id"][:n]
    output["native_object_id"][:n] = np.where(agree, original["instance_id"], 0)
    output["native_object_id"][idx] = overlay["object_id"]
    output["grounded_name_id"] = 0
    grounded = []
    if grounded_names is not None:
        from bind_grounded_names import grounded_regions

        if name_source_masks is None and mask_dir is None:
            raise ValueError("Grounded names need the native SAM3 frame masks")
        scene = read(native / "PREDICTIONS_SEALED.json")["scene"]
        grounded, regions, best = grounded_regions(
            scene,
            grounded_names,
            name_source_masks or mask_dir,
            native_index,
            names,
            original,
            output,
            sensor,
            trajectory,
            primary,
            secondary,
        )
        np.savez_compressed(dest / "grounded_name_regions.npz", **regions)
        output["grounded_name_id"] = best
    (dest / "grounded_names.json").write_text(json.dumps(grounded, indent=2))
    if observed_gap_terms:
        from complete_public_gaps import EMPTY_NAMES

        empty = [int(k) for k, word in display_classes.items() if word.strip().lower() in EMPTY_NAMES]
        original_gaps = np.flatnonzero(np.isin(output["semantic_id"], empty))
    if public_gap_policy == "fill-unnamed":
        from complete_public_gaps import fill_public_gaps

        filled, info = fill_public_gaps(output, display_classes, native_classes)
        indices = filled["index"]
        for column, key in (("semantic_id", "label_id"), ("display_semantic_id", "label_id"),
                            ("instance_id", "instance_id"), ("native_object_id", "object_id")):
            output[column][indices] = filled[key]
        overlay = combine_layers(base, overlay, filled)
        stats["public_gaps"] = dict(**info, accepted_vertices=len(indices))
        stats["changed"] = int(np.count_nonzero(overlay["label_id"] != base["semantic_id"][overlay["index"]]))
    elif public_gap_policy != "off":
        raise ValueError("Unknown public gap policy")
    if public_instance_policy in ("connected-mask-owners", "unassigned-mask-owners"):
        from link_registered_instances import reassign_existing_instance_ids

        linked, info = reassign_existing_instance_ids(
            output, original, display_classes, native_classes, sensor=sensor,
            trajectory=trajectory, primary=primary, secondary=secondary,
            mask_dir=mask_dir, native_index=native_index,
            connected_only=public_instance_policy == "connected-mask-owners",
        )
        output["instance_id"][linked["index"]] = linked["instance_id"]
        overlay = combine_layers(base, overlay, linked)
        stats["public_instance_ownership"] = info
    elif public_instance_policy != "off":
        raise ValueError("Unknown public instance policy")
    # Split only after the last public label update. The following PLY, overlay,
    # panoptic writer and downstream graph then use the same final ownership.
    bank = supporting_scene_objects or scene_objects
    if bank is not None:
        from split_observed_instances import apply_split, split_instances

        if read(bank / "detections.json")["scene"] != read(trajectory)["sequence_id"]:
            raise ValueError("Instance-separation masks belong to a different recording")
        patch, display_classes, children, evidence = split_instances(
            output, display_classes, sensor=sensor, bank=bank, primary=primary or trajectory,
            secondary=secondary, cut=len(original), native_map=None if primary else native / "A.ply",
            complete_boundaries=complete_boundaries,
        )
        rows = patch["index"]
        patch["previous_display_semantic_id"] = output["display_semantic_id"][rows].copy()
        output = apply_split(output, patch)
        if len(rows):
            overlay = combine_layers(base, overlay, {
                "index": rows, "label_id": patch["semantic_id"], "instance_id": patch["instance_id"],
                "object_id": output["native_object_id"][rows],
            })
            stats["changed"] = int(np.count_nonzero(overlay["label_id"] != base["semantic_id"][overlay["index"]]))
        np.savez_compressed(dest / "split.npz", **patch)
        (dest / "object_splits.json").write_text(json.dumps(children, indent=2), encoding="utf8")
        stats["instance_separation"] = {
            "objects": len(children), "vertices": len(rows), "predictions": "object_splits.json",
            "reversible_patch": "split.npz", "evidence": evidence,
            "detections_sha256": digest(bank / "detections.json"),
            "policy_sha256": digest(Path(__file__).with_name("split_observed_instances.py")),
        }
    if observed_gap_terms:
        from observed_fill_terms import complete_observed_gaps

        if bank is not None:
            original_gaps = np.setdiff1d(original_gaps, patch["index"], assume_unique=True)
        observed, display_classes, notes = complete_observed_gaps(
            output, original, display_classes, original_gaps, bank=bank, sensor=sensor,
            trajectory=trajectory, primary=primary, secondary=secondary,
        )
        for column, key in (("semantic_id", "label_id"), ("display_semantic_id", "label_id"),
                            ("instance_id", "instance_id"), ("native_object_id", "object_id")):
            output[column][observed["index"]] = observed[key]
        if len(observed["index"]):
            overlay = combine_layers(base, overlay, observed)
        stats["observed_gap_terms"] = notes
        stats["changed"] = int(np.count_nonzero(overlay["label_id"] != base["semantic_id"][overlay["index"]]))
    outply = dest / "map_labeled.ply"
    PlyData([PlyElement.describe(output, "vertex")]).write(outply)
    link_or_copy(outply, dest / "map_natural_labeled.ply")
    np.savez_compressed(
        dest / "panoptic.npz",
        semantic=output["semantic_id"].astype("i4") - 1,
        instance=output["instance_id"],
    )
    np.savez_compressed(
        dest / "closed_panoptic.npz",
        semantic_id=base["semantic_id"],
        instance_id=base["instance_id"],
    )
    (dest / "classes.json").write_text(json.dumps(display_classes, indent=2))
    link_or_copy(dest / "classes.json", dest / "natural_classes.json")
    (dest / "benchmark_classes.json").write_text(json.dumps(classes, indent=2))
    (dest / "native_classes.json").write_text(json.dumps(native_classes, indent=2))
    np.savez_compressed(dest / "display.npz", **overlay)
    link_or_copy(dest / "display.npz", dest / "natural_overlay.npz")
    shutil.copyfile(native / "names.json", dest / "native_names.json")
    counts = dict(zip(*np.unique(output["native_object_id"], return_counts=True)))
    objs = [
        dict(
            object_id=int(rec["instance_id"]),
            native_class=native_classes[str(rec["semantic_id"])],
            native_name=rec["vlm_name"],
            attributed_vertices=int(counts.get(rec["instance_id"], 0)),
            evidence_source="native_names.json",
        )
        for rec in names
    ]
    (dest / "natural_objects.json").write_text(json.dumps(objs, indent=2))
    return dict(
        grounded_name_regions=sum(q["points"] > 0 for q in grounded),
        **stats,
        policy="observed",
        original_trajectory_sha256=digest(trajectory),
        mask_index_sha256=digest(mask_dir / "FRAMES.json") if mask_dir else None,
        primary_pose_source="corrected"
        if primary
        else "paired native XYZ and native trajectory",
        secondary_pose_source="corrected"
        if secondary
        else "native surface neighbors only",
    )

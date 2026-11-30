"""Apply observed-color and optional door protection to a sealed ReVeMap refinement.

Example:
    python tools/refine_rgb_conflicts.py --native /path/to/main/results \
        --refined /path/to/tight --sensor /path/to/recording.sens --output /new/map
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from observed_color_guard import predict
from plyfile import PlyData

ASSEMBLY_POLICIES = ("assembly_locked", "assembly_guarded", "assembly_connected")
DOOR_POLICIES = ("spatial", "idguard", *ASSEMBLY_POLICIES)


def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def protect_doors(
    orig, base, native_classes, classes, names, sensor, trajectory, previous, policy
):
    from door_spatial import filter_restore
    from retain_witnessed_doors import apply_proposals, propose

    old_idx, old_sem, old_inst = previous
    if "door" not in native_classes.values() or not {
        "wall",
        "door",
        "otherfurniture",
    }.issubset(classes.values()):
        return old_idx, old_sem, old_inst, []
    sem = base["semantic_id"].copy()
    inst = base["instance_id"].copy()
    sem[old_idx] = old_sem
    inst[old_idx] = old_inst
    proposals = propose(
        orig, base, native_classes, classes, names, sensor, trajectory, sem
    )
    ix, _, tags, objects = apply_proposals(
        orig, base, native_classes, classes, sem, inst, proposals, "balanced"
    )
    ix, tags, details = filter_restore(
        orig, base, native_classes, classes, sem, inst, ix, tags, objects
    )
    category = {label: int(code) for code, label in classes.items()}
    if policy in ("idguard", *ASSEMBLY_POLICIES):
        from door_identity import filter_identities

        native_door = next(
            int(k) for k, label in native_classes.items() if label == "door"
        )
        guarded_ix, guarded_tags, decisions = filter_identities(
            orig,
            base,
            native_door,
            category["door"],
            sem,
            inst,
            ix,
            tags,
            details,
            names,
            trajectory,
            sensor,
        )
        if policy == "idguard":
            ix, tags, details = guarded_ix, guarded_tags, decisions
        else:
            from door_assemblies import assemble_leaves

            ix, tags, leaves = assemble_leaves(
                orig,
                base,
                native_classes,
                classes,
                names,
                trajectory,
                sensor,
                sem,
                inst,
                ix,
                tags,
                details,
                guarded_ix,
                guarded_tags,
                locked=policy == "assembly_locked",
                partial_evidence=policy == "assembly_connected",
            )
            details = {"spatial": details, "identity": decisions, "leaves": leaves}
    if np.intersect1d(old_idx, ix).size or not np.all(
        np.isin(sem[ix], [category["wall"], category["otherfurniture"]])
    ):
        raise ValueError("Door recovery conflicts with a protected surface")
    # Preserve the integer width until the caller checks the destination type.
    combined = np.union1d(old_idx, ix)
    new_tags = inst.astype("i8")
    new_tags[ix] = tags
    baseline_sem = sem.copy() if policy in ASSEMBLY_POLICIES else None
    sem[ix] = category["door"]
    if policy in ASSEMBLY_POLICIES:
        from door_fragments import merge_door_fragments

        moved, target, details["fragments"] = merge_door_fragments(
            orig,
            base,
            native_classes,
            classes,
            names,
            trajectory,
            sensor,
            baseline_sem,
            inst,
            sem,
            new_tags,
        )
        if np.any(sem[moved] != category["door"]) or np.any(target <= 0):
            raise ValueError("Fragment reassignment requires a valid door instance")
        new_tags[moved] = target
        if policy == "assembly_connected":
            from anchor_door_surface import anchored_door_points

            added, existing, details["anchors"] = anchored_door_points(
                orig,
                base,
                native_classes,
                classes,
                names,
                trajectory,
                sensor,
                baseline_sem,
                inst,
                sem,
                new_tags,
                connected=True,
            )
            if not np.all(
                np.isin(sem[added], [category["wall"], category["otherfurniture"]])
            ) or not np.all(np.isin(existing, new_tags[sem == category["door"]])):
                raise ValueError("An anchored surface must extend an existing door")
            sem[added] = category["door"]
            new_tags[added] = existing
        combined = np.flatnonzero(
            (sem != base["semantic_id"]) | (new_tags != base["instance_id"])
        )
    return combined, sem[combined], new_tags[combined], details


def run(native, refined, sensor, output, door_protection="assembly_connected", natural_semantics=False,
        display_policy="observed", semantic_masks=None, primary_trajectory=None, secondary_trajectory=None,
        grounded_names=None, name_source_masks=None, scene_objects=None):
    if display_policy not in ("observed", "closed"):
        raise ValueError("Unknown display policy")
    if door_protection is not None and door_protection not in DOOR_POLICIES:
        raise ValueError("Unknown door protection policy")
    if output.exists():
        raise FileExistsError(output)
    read = lambda path: json.loads(path.read_bytes())
    original = read(native / "PREDICTIONS_SEALED.json")["files"]
    refinement = read(refined / "result.json")
    if refinement.get("GT_used") is not False:
        raise ValueError("Expected a sealed refinement from estimated geometry")
    for folder, files, names in [
        (native, original, ("A.ply", "names.json", "trajectory.json", "classes.json")),
        (
            refined,
            refinement["outputs"],
            ("map_labeled.ply", "classes.json", "panoptic.npz"),
        ),
    ]:
        for name in names:
            if digest(folder / name) != files[name]:
                raise ValueError(f"Seal mismatch for {folder / name}")
    if digest(sensor) != refinement["inputs"]["sensor"]:
        raise ValueError("Sensor recording differs from the selected refinement")
    native_classes = read(native / "classes.json")
    classes = read(refined / "classes.json")
    cloud = PlyData.read(refined / "map_labeled.ply", mmap=False)
    base = cloud["vertex"].data
    orig = PlyData.read(native / "A.ply")["vertex"].data
    if refinement["primary_vertices"] != len(orig):
        raise ValueError(
            "Native primary prefix length differs from the refinement receipt"
        )
    with np.load(refined / "panoptic.npz", allow_pickle=False) as archive:
        semantic = archive["semantic"]
        instance = archive["instance"]
    if not (
        np.array_equal(base["semantic_id"], semantic.astype("i4") + 1)
        and np.array_equal(base["instance_id"], instance)
    ):
        raise ValueError("Panoptic arrays do not match the refined PLY")
    names = read(native / "names.json")
    trajectory = native / "trajectory.json"
    idx, sem, ids, audit = predict(
        orig,
        base,
        native_classes,
        classes,
        names,
        sensor,
        trajectory,
    )
    if door_protection:
        idx, sem, ids, door_audit = protect_doors(
            orig,
            base,
            native_classes,
            classes,
            names,
            sensor,
            trajectory,
            (idx, sem, ids),
            door_protection,
        )
    if (
        len(idx) != len(np.unique(idx))
        or np.any(ids <= 0)
        or np.any(ids > np.iinfo(instance.dtype).max)
    ):
        raise ValueError("Invalid sparse instance assignments")
    base["semantic_id"][idx] = sem
    base["instance_id"][idx] = ids
    semantic[idx] = sem - 1
    instance[idx] = ids
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "result"
        dest.mkdir()
        if display_policy == "observed":
            from observed_map_product import resolve_observations, scene_evidence, write_default
            observations = resolve_observations(native, refined, refinement, semantic_masks,
                                                primary_trajectory, secondary_trajectory)
            scene_objects = scene_evidence(scene_objects,native,refined,"scene_objects","detections.json")
            grounded_names = scene_evidence(grounded_names,native,refined,"grounded_names","object_candidates.json")
            display_record = write_default(dest, native, orig, base, native_classes, classes,
                                           names, sensor, *observations, grounded_names, name_source_masks, scene_objects)
        else:
            cloud.write(dest / "map_labeled.ply")
            np.savez_compressed(dest / "panoptic.npz", semantic=semantic, instance=instance)
            (dest / "classes.json").write_bytes((refined / "classes.json").read_bytes())
        if natural_semantics and display_policy == "closed":
            from natural_semantics import predict as predict_names, write_result
            overlay, labels, objects = predict_names(
                orig, base, native_classes, classes, names, sensor, trajectory
            )
            write_result(dest, native, base, classes, overlay, labels, objects)
        record = {
            "status": "completed",
            "GT_used": False,
            "native_seal": digest(native / "PREDICTIONS_SEALED.json"),
            "refined_receipt": digest(refined / "result.json"),
            "policy_sha256": digest(
                Path(__file__).with_name("observed_color_guard.py")
            ),
            "inputs": refinement["inputs"],
            "surface_policy": refinement["surface_policy"],
            "primary_vertices": len(orig),
            "appended_measured_vertices": len(base) - len(orig),
            "changed_primary": int((idx < len(orig)).sum()),
            "changed_added": int((idx >= len(orig)).sum()),
            "objects": audit,
            "outputs": {p.relative_to(dest).as_posix(): digest(p) for p in dest.rglob("*") if p.is_file()},
        }
        if display_policy == "observed":
            record["display"] = display_record
            record["display_policies"] = {name: digest(Path(__file__).with_name(name)) for name in
                ("observed_semantic_surface.py","multiview_surface_labels.py","observed_map_product.py","bind_grounded_names.py")}
            if scene_objects is not None:
                record["display_policies"]["lift_scene_objects.py"] = digest(Path(__file__).with_name("lift_scene_objects.py"))
                record["display_policies"]["guard_scene_objects.py"] = digest(Path(__file__).with_name("guard_scene_objects.py"))
        if door_protection:
            record["door_objects"] = door_audit
            record["door_protection"] = door_protection
            policies = ["retain_witnessed_doors.py", "door_spatial.py"]
            if door_protection in ("idguard", *ASSEMBLY_POLICIES):
                policies.append("door_identity.py")
            if door_protection in ASSEMBLY_POLICIES:
                policies.extend(["door_assemblies.py", "door_fragments.py"])
            if door_protection == "assembly_connected":
                policies.append("anchor_door_surface.py")
            record["door_policies"] = {
                name: digest(Path(__file__).with_name(name)) for name in policies
            }
        if natural_semantics:
            record["natural_policy_sha256"] = digest(Path(__file__).with_name("natural_semantics.py"))
            record["natural_source_trajectory"] = digest(trajectory)
        (dest / "result.json").write_text(json.dumps(record, indent=2))
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        (
            "native",
            "Native main results directory with A.ply, names and estimated trajectory",
        ),
        ("refined", "Output directory from guard_added_instances.py"),
        ("sensor", "Registered v4 RGB-D .sens recording used in refinement"),
        (
            "output",
            "New output directory for the labeled PLY, panoptic arrays and receipt",
        ),
    ):
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    parser.add_argument(
        "--protect-doors",
        choices=(*DOOR_POLICIES, "none"),
        nargs="?",
        const="spatial",
        default="assembly_connected",
        help="Restore witnessed door panels. Assembly modes also reconcile split panel IDs.",
    )
    parser.add_argument("--natural-semantics", action="store_true",
                        help="Export witnessed object names on the refined geometry and archive native crop evidence.")
    parser.add_argument("--display-policy", choices=("observed","closed"), default="observed",
                        help="Write the visible observed labels, or reproduce the older closed class output.")
    parser.add_argument("--semantic-masks",type=Path,help="Native SAM3 semantic directory with FRAMES.json and frames/")
    parser.add_argument("--primary-trajectory",type=Path,help="Estimated trajectory matching the primary refinement receipt")
    parser.add_argument("--secondary-trajectory",type=Path,help="Estimated trajectory matching the secondary refinement receipt")
    parser.add_argument("--grounded-names",type=Path,help="Verified per-scene free-text re-grounding results")
    parser.add_argument("--name-source-masks",type=Path,help="Original masks used for the free-text prompts, if different")
    parser.add_argument("--scene-objects",type=Path,help="Recorded full-frame object nominations and independent SAM3 masks")
    args = parser.parse_args()
    run(args.native, args.refined, args.sensor, args.output,
        None if args.protect_doors=="none" else args.protect_doors, args.natural_semantics,
        args.display_policy, args.semantic_masks, args.primary_trajectory, args.secondary_trajectory,
        args.grounded_names, args.name_source_masks,args.scene_objects)

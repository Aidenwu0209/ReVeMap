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
    if policy == "idguard":
        from door_identity import filter_identities

        native_door = next(
            int(k) for k, label in native_classes.items() if label == "door"
        )
        ix, tags, details = filter_identities(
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
    if np.intersect1d(old_idx, ix).size or not np.all(
        np.isin(sem[ix], [category["wall"], category["otherfurniture"]])
    ):
        raise ValueError("Door recovery conflicts with a protected surface")
    # Preserve the integer width until the caller checks the destination type.
    combined = np.union1d(old_idx, ix)
    new_tags = inst.astype("i8")
    new_tags[ix] = tags
    sem[ix] = category["door"]
    return combined, sem[combined], new_tags[combined], details


def run(native, refined, sensor, output, door_protection=None):
    if door_protection not in (None, "spatial", "idguard"):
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
        cloud.write(dest / "map_labeled.ply")
        np.savez_compressed(dest / "panoptic.npz", semantic=semantic, instance=instance)
        (dest / "classes.json").write_bytes((refined / "classes.json").read_bytes())
        record = {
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
            "outputs": {p.name: digest(p) for p in dest.iterdir()},
        }
        if door_protection:
            record["door_objects"] = door_audit
            record["door_protection"] = door_protection
            policies = ["retain_witnessed_doors.py", "door_spatial.py"]
            if door_protection == "idguard":
                policies.append("door_identity.py")
            record["door_policies"] = {
                name: digest(Path(__file__).with_name(name)) for name in policies
            }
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
        choices=("spatial", "idguard"),
        nargs="?",
        const="spatial",
        help="Restore witnessed door panels (spatial); idguard also filters new instance IDs",
    )
    args = parser.parse_args()
    run(args.native, args.refined, args.sensor, args.output, args.protect_doors)

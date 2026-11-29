"""Apply the optional observed-color guard to a sealed ReVeMap refinement.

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


def run(native, refined, sensor, output):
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
    idx, sem, ids, audit = predict(
        orig,
        base,
        native_classes,
        classes,
        read(native / "names.json"),
        sensor,
        native / "trajectory.json",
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
    args = parser.parse_args()
    run(args.native, args.refined, args.sensor, args.output)

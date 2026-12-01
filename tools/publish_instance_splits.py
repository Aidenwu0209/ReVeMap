"""Publish a complete observed map with reversible multi-view instance separation."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData
from split_observed_instances import apply_split, digest, execute, read


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def bound_file(directory, relative, expected):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Invalid relative product filename")
    path = directory / name
    if not path.is_file() or digest(path) != expected:
        raise ValueError("Published file differs from its receipt: " + str(path))
    return path


def restore_pre_split_surface(scene, upstream, source, classes, directory):
    """Reverse the previous published split before expanding its measured objects."""
    outputs = upstream["outputs"]
    old_patch = bound_file(scene, "split.npz", outputs["split.npz"])
    ply = PlyData.read(source, mmap=False)
    with np.load(old_patch, allow_pickle=False) as previous:
        ply["vertex"].data = apply_split(ply["vertex"].data, previous, reverse=True)
    directory.mkdir()
    restored = directory / "map_labeled.ply"
    ply.write(restored)
    if "instance_split_receipt.json" not in outputs:
        return restored, classes
    old_info = read(bound_file(scene, "instance_split_receipt.json", outputs["instance_split_receipt.json"]))
    before = {k: v for k, v in read(classes).items() if k not in old_info.get("added_classes", {})}
    prior_classes = directory / "classes.json"
    prior_classes.write_bytes(json.dumps(before, indent=2, ensure_ascii=False).encode("utf8"))
    return restored, prior_classes


def publish_observed(
    scene,
    sensor,
    output,
    *,
    refined_scene=None,
    bank=None,
    native_map=None,
    sealed_split=None,
    graph_regions=False,
    complete_boundaries=False,
):
    scene, sensor, output = map(Path, (scene, sensor, output))
    if output.exists():
        raise FileExistsError(output)
    upstream = read(scene / "result.json")
    if (
        upstream.get("status") != "completed"
        or upstream.get("display", {}).get("policy") != "observed"
    ):
        raise ValueError("Expected a completed observed map")
    if upstream.get("instance_separation") and not complete_boundaries and refined_scene is None and bank is None and sealed_split is None:
        raise ValueError("This observed product already includes instance separation. Use the existing product directly.")
    outputs = upstream["outputs"]
    baseline, classes = (
        bound_file(scene, k, outputs[k]) for k in ("map_labeled.ply", "classes.json")
    )
    source = baseline
    if refined_scene:
        rec = read(refined_scene / "receipt.json")
        if rec["original_sha256"] != outputs["map_labeled.ply"]:
            raise ValueError(
                "Refined product is not derived from the specified observed map"
            )
        source = bound_file(refined_scene, "map_labeled.ply", rec["map_sha256"])
        classes = bound_file(refined_scene, "classes.json", rec["classes_sha256"])
    sensor_hash = digest(sensor)
    if sensor_hash != upstream["inputs"]["sensor"]:
        raise ValueError("RGB-D archive differs from the observed product")
    cut = upstream["primary_vertices"]
    primary_name = "observations/primary_trajectory.json"
    if not (scene / primary_name).is_file():
        if native_map is None:
            raise ValueError(
                "A native primary map is required for the original trajectory fallback"
            )
        primary_name = "observations/native_trajectory.json"
    elif native_map is not None:
        raise ValueError(
            "Native map fallback is only valid with the original camera trajectory"
        )
    primary = bound_file(scene, primary_name, outputs[primary_name])
    secondary_name = "observations/secondary_trajectory.json"
    secondary = (
        bound_file(scene, secondary_name, outputs[secondary_name])
        if (scene / secondary_name).is_file()
        else None
    )
    if bank is None:
        bank = scene / "observations/supporting_scene_objects"
        if not bank.is_dir():
            bank = scene / "observations/scene_objects"
    bank = Path(bank)
    try:
        bank_key = (bank / "detections.json").relative_to(scene).as_posix()
    except ValueError:
        bank_key = None
    if bank_key in outputs:
        bound_file(scene, bank_key, outputs[bank_key])
    if read(bank / "detections.json")["scene"] != read(primary)["sequence_id"]:
        raise ValueError("Mask bank belongs to a different recording")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix="." + output.name + "-"
    ) as temporary:
        stage = Path(temporary) / "product"
        stage.mkdir()
        if complete_boundaries and upstream.get("instance_separation") and refined_scene is None:
            source, classes = restore_pre_split_surface(scene, upstream, source, classes, Path(temporary) / "registered")
        if sealed_split is None:
            sealed_split = Path(temporary) / "prediction"
            execute(
                source,
                classes,
                sensor,
                bank,
                primary,
                secondary,
                cut,
                sealed_split,
                native_map=native_map,
                complete_boundaries=complete_boundaries,
            )
        split_info = read(sealed_split / "receipt.json")
        if complete_boundaries and split_info["new_instances"] and not split_info["evidence"].get("boundary_policy_sha256"):
            raise ValueError("Supplied split was computed without boundary completion")
        expected_inputs = {
            "map": source,
            "classes": classes,
            "sensor": sensor,
            "primary": primary,
            "secondary": secondary,
            "native_map": native_map,
            "captions": bank / "captions.json",
            "detections": bank / "detections.json",
        }
        for role, value in expected_inputs.items():
            if value is None:
                continue
            stored = split_info.get("input_roles", {}).get(role)
            if stored is None:
                # Initial frozen receipts keyed content by absolute path. Locate the same
                # filename and digest after transferring an older receipt to a new host.
                candidates = {
                    sha
                    for name, sha in split_info["inputs"].items()
                    if Path(name).name == value.name
                }
                if digest(value) not in candidates:
                    raise ValueError("Split was inferred with a different " + role)
            elif stored != digest(value):
                raise ValueError("Split was inferred with a different " + role)
        for name in ("classes.json", "split.npz", "object_splits.json"):
            link_file(
                bound_file(sealed_split, name, split_info["outputs"][name]),
                stage / name,
            )
        ply = PlyData.read(source, mmap=False)
        with np.load(stage / "split.npz", allow_pickle=False) as patch:
            vertices = apply_split(ply["vertex"].data, patch)
        if "map_labeled.ply" in split_info["outputs"]:
            actual = bound_file(
                sealed_split,
                "map_labeled.ply",
                split_info["outputs"]["map_labeled.ply"],
            )
            observed = PlyData.read(actual)["vertex"].data
            if (
                observed.dtype != vertices.dtype
                or len(vertices) != len(observed)
                or any(
                    not np.array_equal(vertices[key], observed[key], equal_nan=True)
                    for key in vertices.dtype.names
                )
            ):
                raise ValueError("Sealed map differs from its reversible update")
            link_file(actual, stage / "map_labeled.ply")
        else:
            ply["vertex"].data = vertices
            ply.write(stage / "map_labeled.ply")
        link_file(stage / "map_labeled.ply", stage / "map_natural_labeled.ply")
        link_file(stage / "classes.json", stage / "natural_classes.json")
        np.savez_compressed(
            stage / "panoptic.npz",
            semantic=vertices["semantic_id"].astype("i4") - 1,
            instance=vertices["instance_id"],
        )
        old_display = bound_file(scene, "display.npz", outputs["display.npz"])
        with np.load(old_display, allow_pickle=False) as previous:
            index = np.union1d(
                previous["index"],
                np.flatnonzero(
                    (vertices["semantic_id"] != vertices["benchmark_semantic_id"])
                    | (vertices["instance_id"] != vertices["benchmark_instance_id"])
                ),
            ).astype("i4")
        np.savez_compressed(
            stage / "display.npz",
            index=index,
            label_id=vertices["semantic_id"][index],
            instance_id=vertices["instance_id"][index],
            object_id=vertices["native_object_id"][index],
        )
        link_file(stage / "display.npz", stage / "natural_overlay.npz")
        link_file(sealed_split / "receipt.json", stage / "instance_split_receipt.json")
        if refined_scene:
            link_file(
                refined_scene / "receipt.json", stage / "upstream_refinement.json"
            )
        # These fields describe the immutable sensor or the original closed decision.
        for name, expected in outputs.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid relative product filename")
            if (stage / name).exists():
                continue
            if (
                name.startswith("observations/")
                and not name.endswith("graph_regions.npz")
                or name
                in {
                    "grounded_name_regions.npz",
                    "grounded_names.json",
                    "corroborated_regions.npz",
                    "closed_panoptic.npz",
                    "benchmark_classes.json",
                    "native_classes.json",
                    "native_names.json",
                    "natural_objects.json",
                }
            ):
                original = scene / name
                if original.is_file():
                    link_file(bound_file(scene, name, expected), stage / name)
        if graph_regions:
            from graph_observation_regions import publish_regions

            graph_info = publish_regions(stage, cut, sensor)
        done = dict(upstream)
        if graph_regions:
            done["graph_observation_regions"] = graph_info
        done["inputs"] = {
            **upstream["inputs"],
            "observed_result": digest(scene / "result.json"),
            "split_input_map": digest(source),
            "split_input_classes": digest(classes),
            "split_receipt": digest(sealed_split / "receipt.json"),
        }
        done["instance_separation"] = {
            "objects": split_info["new_instances"],
            "vertices": split_info["changed_vertices"],
            "predictions": "object_splits.json",
            "reversible_patch": "split.npz",
        }
        done["outputs"] = {
            p.relative_to(stage).as_posix(): digest(p)
            for p in stage.rglob("*")
            if p.is_file()
        }
        dump(stage / "result.json", done)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return done["instance_separation"]


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="revemap split-observed-instances", description=__doc__
    )
    p.add_argument(
        "--scene",
        required=True,
        type=Path,
        help="Complete source observed product directory",
    )
    p.add_argument(
        "--sensor", required=True, type=Path, help="Original RGB-D sensor stream"
    )
    p.add_argument("--output", required=True, type=Path, help="New product directory")
    p.add_argument(
        "--refined-scene",
        type=Path,
        help="Upstream map, classes and receipt bound to the same observed map",
    )
    p.add_argument(
        "--bank",
        type=Path,
        help="Caption and detection archive, defaults to the archived dense observations",
    )
    p.add_argument(
        "--native-map",
        type=Path,
        help="Original primary PLY in row correspondence when corrected poses are unavailable",
    )
    p.add_argument(
        "--sealed-split",
        type=Path,
        help="Reuse a completed split bound to all supplied inputs",
    )
    p.add_argument(
        "--graph-regions",
        action="store_true",
        help="Reproject real depth-supported regions onto the final map",
    )
    p.add_argument("--complete-boundaries", action="store_true", help="Extend accepted child objects using multi-view RGB-D ownership evidence.")
    a = p.parse_args(argv)
    print(json.dumps(publish_observed(**vars(a)), indent=2))


if __name__ == "__main__":
    main()

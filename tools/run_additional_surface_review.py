"""Corroborate weak map labels with fresh RGB views and original physical instance observations."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from camera_owner_evidence import camera_tracks
from heavy_rgbd_camera import project_ballots, select_views
from heavy_rgbd_policy import preserve_last_occurrence
from observed_color_guard import coordinates
from plyfile import PlyData
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses
from run_heavy_rgbd_review import digest
from run_segment_graph_review import checked
from threadpoolctl import threadpool_limits


def corroborate(vertices, vocabulary, general, history, fresh, observations):
    terms = {
        "cabinet",
        "bed",
        "chair",
        "sofa",
        "table",
        "picture",
        "counter",
        "desk",
        "refrigerator",
        "toilet",
        "sink",
        "bathtub",
    }
    mutable = terms | {"wall", "floor", "otherfurniture", "unknown", "unlabeled"}
    width = max(map(int, vocabulary)) + 1
    names = [vocabulary.get(str(i), "").strip().casefold() for i in range(width)]
    eligible = np.array([s in mutable for s in names])
    objects = np.array([s in terms for s in names])
    old = vertices["semantic_id"]
    ids = vertices["instance_id"]
    iv = general["inverse"]
    hist = np.bincount(
        np.maximum(ids, 0).astype("i8") * width + old,
        minlength=(int(ids.max(initial=0)) + 1) * width,
    ).reshape(-1, width)
    modal = hist.argmax(1)
    ratio = hist.max(1) / np.maximum(1, hist.sum(1))
    named = modal[np.maximum(ids, 0)]

    def projected(key, default):
        values = observations[key]
        cells = np.full(len(fresh["term"]), default, values.dtype)
        cells[observations["cell"]] = values
        return cells[iv]

    def corroborates(signal, term):
        return (
            (signal["term"][iv] == term)
            & (signal["votes"][iv] >= 1)
            & (signal["share"][iv] >= 0.65)
            & (signal["prob"][iv] >= 0.55)
        )

    proposed = fresh["term"][iv]
    confident = (
        (fresh["votes"][iv] >= 2)
        & (fresh["share"][iv] >= 0.70)
        & (fresh["prob"][iv] >= 0.60)
    )
    mask_agrees = (
        (projected("owner", -1) == ids)
        & (projected("word", -1) == proposed)
        & (projected("votes", 0) >= 1)
        & (projected("share", 0) >= 0.73)
    )
    object_agrees = (
        objects[named] & (ratio[np.maximum(ids, 0)] >= 0.70) & (named == proposed)
    )
    choose = (
        eligible[old]
        & (vertices["grounded_name_id"] <= 0)
        & eligible[proposed]
        & confident
        & (ids > 0)
        & (mask_agrees | object_agrees)
        & (corroborates(history, proposed) | corroborates(general, proposed))
    )
    return preserve_last_occurrence(old, np.where(choose, proposed, old), width)


def run(inputs, output, *, save_instance_evidence=False):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(inputs.read_bytes())
    root = inputs.resolve().parent

    def ref(row):
        return checked(root / row["path"], row["sha256"])

    def arrays(key):
        row = cfg[key]
        prefix = row.get("prefix", "")
        with np.load(ref(row), allow_pickle=False) as z:
            return {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}

    def json_file(row):
        return json.loads(ref(row).read_bytes())

    source = ref(cfg["map"])
    classes = json_file(cfg["classes"])
    native = json_file(cfg["native_classes"])
    general = arrays("general")
    history = arrays("indoor")
    doc = PlyData.read(source, mmap="c")
    v = doc["vertex"].data
    if len(general["inverse"]) != len(v) or not np.array_equal(
        v["semantic_id"], v["display_semantic_id"]
    ):
        raise ValueError("The evidence and visible map are incompatible")
    pos = coordinates(v).copy()
    branches = []
    end = 0
    for row in cfg["registered_streams"]:
        lo, hi = row["begin"], row["end"]
        if not end <= lo < hi <= len(v):
            raise ValueError("Invalid registered vertex interval")
        end = hi
        if "registered_geometry" in row:
            source_v = PlyData.read(ref(row["registered_geometry"]))["vertex"].data
            if len(source_v) != hi - lo or any(
                not np.array_equal(source_v[k], v[k][lo:hi])
                for k in ("red", "green", "blue")
            ):
                raise ValueError("Registered vertices do not match the map order")
            pos[lo:hi] = coordinates(source_v)
        branches.append((lo, hi, estimated_poses(ref(row["trajectory"]))[0]))
    if not branches:
        raise ValueError("No registered geometry branches")
    sensor = ref(cfg["sensor"])
    receipt_path = ref(cfg["fresh_frames"])
    receipt = json.loads(receipt_path.read_bytes())
    if (
        receipt.get("scene") != cfg["scene"]
        or receipt.get("device", "").upper() != "CPU"
    ):
        raise ValueError("The fresh camera receipt does not match this scene")
    if (
        receipt.get("inputs", {}).get("sensor", cfg["sensor"]["sha256"])
        != cfg["sensor"]["sha256"]
    ):
        raise ValueError("The camera masks refer to a different recording")
    fresh_rows = {r["frame"]: r for r in receipt["frames"]}
    reserved = {int(f) + j for f in cfg["excluded_frames"] for j in range(-3, 4)}
    if set(fresh_rows) & (reserved | set(receipt.get("previous", []))):
        raise ValueError("The extra observations include a prior or reserved frame")
    model = json_file(cfg["model_labels"])
    model = model.get("id2label", model.get("labels", model))

    def fresh_mask(f):
        r = fresh_rows[f]
        file = receipt_path.parent / r.get("file", f"{f:06}.npz")
        with np.load(checked(file, r["sha"]), allow_pickle=False) as z:
            return z["labels"], z["prob"]

    ledger_path = ref(cfg["native_masks"])
    table = {int(r["frame_id"]): r for r in json.loads(ledger_path.read_bytes())}
    poses = {}
    for _, _, stream in reversed(branches):
        poses.update(stream)
    allowed = set(table) & set(poses) - reserved
    selected = (
        sorted(allowed) if len(allowed) <= 96 else select_views(poses, allowed, 96)
    )
    records = {f: table[f] for f in selected}

    def normalize(name):
        return (
            name.strip()
            .casefold()
            .replace("refridgerator", "refrigerator")
            .replace("shower curtain", "showercurtain")
        )

    vocab = {normalize(name): int(k) for k, name in classes.items()}
    lookup = np.full(max(map(int, native)) + 1, -1, "i4")
    for k, name in native.items():
        lookup[int(k)] = vocab.get(normalize(name), -1)
    width = max(map(int, classes)) + 1
    ids = v["instance_id"]
    mode = (
        np.bincount(
            np.maximum(ids, 0).astype("i8") * width + v["semantic_id"],
            minlength=(int(ids.max(initial=0)) + 1) * width,
        )
        .reshape(-1, width)
        .argmax(1)
    )
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        camera = AlignedSensor(sensor)
        try:
            fresh = project_ballots(
                v, pos, branches, camera, sorted(fresh_rows), fresh_mask, model, classes
            )
        finally:
            camera.close()
        if not np.array_equal(fresh["inverse"], general["inverse"]):
            raise ValueError("The general observations use a different surface grid")
        measured, cameras = camera_tracks(
            v,
            general["xyz"],
            general["rgb"],
            general["inverse"],
            pos,
            branches,
            sensor,
            records,
            ledger_path.parent,
            lookup,
            checked,
            mode,
            collect_relations=save_instance_evidence,
        )
        word = corroborate(v, classes, general, history, fresh, measured)
    changed = int((v["semantic_id"] != word).sum())
    v["semantic_id"] = v["display_semantic_id"] = word
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir()
        if save_instance_evidence:
            evidence = stage / "instance-evidence"
            evidence.mkdir()
            np.savez_compressed(
                evidence / "cells.npz", inverse=general["inverse"], xyz=general["xyz"]
            )
            np.savez_compressed(
                evidence / "fresh.npz",
                **{k: fresh[k] for k in ("term", "votes", "share", "prob")},
            )
            np.savez_compressed(evidence / "owners.npz", **measured)
            ledger = dict(cameras, sha=digest(evidence / "owners.npz"))
            (evidence / "relations.json").write_text(
                json.dumps(ledger, indent=2), encoding="utf8"
            )
        doc.write(stage / "map_labeled.ply")
        shutil.copyfile(ref(cfg["classes"]), stage / "classes.json")
        record = {
            "scene": cfg["scene"],
            "parent_sha256": cfg["map"]["sha256"],
            "map_sha256": digest(stage / "map_labeled.ply"),
            "classes_sha256": cfg["classes"]["sha256"],
            "changed": changed,
            "fresh_frames": sorted(fresh_rows),
            "native_frames": cameras["frames"],
        }
        (stage / "receipt.json").write_text(
            json.dumps(record, indent=2), encoding="utf8"
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--save-instance-evidence",
        action="store_true",
        help="Export the camera evidence for opt-in physical instance refinement.",
    )
    options = parser.parse_args()
    run(
        options.inputs,
        options.output,
        save_instance_evidence=options.save_instance_evidence,
    )

"""Generate or read per-camera semantic observations for the curtain review."""

import json
import os
import subprocess
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from collect_additional_rgb_views import run as collect_additional
from heavy_rgbd_camera import select_views
from PIL import Image
from render_observed_camera import AlignedSensor, digest
from split_observed_instances import matching_masks

CURTAIN = ("curtain", "shower curtain", "showercurtain")
DOOR = ("door", "screen door", "sliding door")


def class_ids(classes, words):
    return [int(k) for k, name in classes.items() if name.strip().casefold() in words]


def load_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def verified(path, signature):
    if signature and digest(path) != signature:
        raise ValueError(f"Input checksum differs for {path}")
    return path


def keyed(records, key):
    ids = {int(r[key]): r for r in records}
    if len(ids) != len(records) or any(i < 0 for i in ids):
        raise ValueError("Frame IDs must be unique non-negative integers")
    return ids


def dense_source(receipt, vocabulary, family, scene=None, sensor_sha=None):
    rec = load_json(receipt)
    if rec.get("device", "cpu").lower() != "cpu":
        raise ValueError("Expected CPU semantic observations")
    if scene and rec.get("scene") and rec["scene"] != scene:
        raise ValueError("Semantic observations belong to another scene")
    recorded = rec.get("inputs", {}).get("sensor")
    if sensor_sha and recorded and sensor_sha != recorded:
        raise ValueError("Semantic observations belong to another sensor")
    classes = load_json(vocabulary)
    classes = classes.get("id2label", classes.get("labels", classes))
    return (
        receipt.parent,
        keyed(rec["frames"], "frame"),
        class_ids(classes, CURTAIN),
        class_ids(classes, DOOR),
        0.40 if family == "general" else 0.43,
    )


def make_semantic_sources(
    scene, work, history, extra_limit, general, indoor, interpreter, threads, bf16
):
    """Run the same public CPU models on registered historical and extra cameras."""
    references = work / "historical-rgb"
    references.mkdir(parents=True)
    forbidden = {f + i for f in scene["excluded"] for i in range(-3, 4)}
    with closing(AlignedSensor(scene["sensor"])) as cam:
        for f in (frame for frame in history if frame not in forbidden):
            Image.fromarray(cam.color(f)).save(
                references / f"{f}.png", compress_level=1
            )
    sources = []
    for family, checkpoint, members in [
        ("general", general, history),
        ("indoor", indoor, history[::2]),
    ]:
        members = [f for f in members if f not in forbidden]
        folder = work / family
        catalog = references / (family + ".json")
        save_json(catalog, [{"frame": f, "image": f"{f}.png"} for f in members])
        cmd = [
            str(interpreter),
            str(Path(__file__).with_name("heavy_rgbd_network.py")),
            str(checkpoint),
            str(catalog),
            str(folder),
            "--threads",
            str(threads),
        ]
        if family == "indoor" and bf16:
            cmd.append("--bf16")
        subprocess.run(
            cmd,
            check=True,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HIP_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            },
        )
        rows = [
            {"frame": f, "file": f"{f}.npz", "sha": digest(folder / f"{f}.npz")}
            for f in members
        ]
        receipt = folder / "receipt.json"
        weights = sorted([*checkpoint.glob("*.safetensors"), *checkpoint.glob("*.bin")])
        save_json(
            receipt,
            {
                "scene": scene["name"],
                "device": "cpu",
                "weights": {p.name: digest(p) for p in weights},
                "inputs": {"sensor": scene["sensor_sha"]},
                "frames": rows,
            },
        )
        sources.append((receipt, folder / "model.json", family))
    extra_cfg = dict(scene["cfg"])
    for k in ("sensor", "primary_trajectory", "secondary_trajectory"):
        if k in extra_cfg:
            extra_cfg[k] = str((scene["root"] / extra_cfg[k]).resolve())
    extra_cfg["previous_frames"] = sorted(scene["previous"] | set(history))
    extra_cfg["excluded_frames"] = sorted(
        scene["excluded"]
        | set(map(int, extra_cfg.get("additional_excluded_frames", [])))
    )
    extra_inputs = work / "additional-inputs.json"
    save_json(extra_inputs, extra_cfg)
    extra = work / "additional"
    collect_additional(
        extra_inputs, extra, indoor, extra_limit, interpreter, threads, bf16
    )
    sources.append(
        (extra / "masks/receipt.json", extra / "masks/model.json", "additional")
    )
    catalog = {"sensor_sha256": scene["sensor_sha"]}
    for receipt, vocabulary, kind in sources:
        catalog[kind] = {
            key: {"path": str(path.relative_to(work)), "sha256": digest(path)}
            for key, path in (("receipt", receipt), ("labels", vocabulary))
        }
    save_json(work / "catalog.json", catalog)
    return sources


def history_frames(scene, explicit, maximum):
    if explicit:
        rows = load_json(explicit)
        rows = rows["frames"] if isinstance(rows, dict) else rows
        frames = [int(r["frame"] if isinstance(r, dict) else r) for r in rows]
        if len(frames) != len(set(frames)) or set(frames) - set(scene["poses"]):
            raise ValueError(
                "Historical camera list contains duplicate or unregistered views"
            )
        return frames
    forbidden = {f + i for f in scene["excluded"] for i in range(-3, 4)}
    return select_views(scene["poses"], set(scene["poses"]) - forbidden, maximum)


def dense_votes(source, frame, shape):
    root, records, curtain, door, threshold = source
    if frame not in records:
        return None
    r = records[frame]
    file = root / r.get("file", f"{frame:06}.npz")
    with np.load(verified(file, r["sha"]), allow_pickle=False) as data:
        label = data["labels"][0]
        prob = data["prob"][0].astype("f4") / 255

    def mask(classes):
        binary = (np.isin(label, classes) & (prob >= threshold)).astype("u1")
        return cv2.resize(
            binary, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    return mask(curtain), mask(door)


def native_votes(native, frame, cam):
    if native is None or frame not in native[1]:
        return None
    folder, records, classes = native
    row = records[frame]
    path = folder / row.get("file", f"frames/{frame:06}.npz")
    with np.load(verified(path, row["mask_sha256"]), allow_pickle=False) as data:
        word, prob = cam.align_mask(data["semantic"], data["confidence"])
    return tuple(
        np.isin(word, class_ids(classes, vocab)) & (prob >= 0.53)
        for vocab in (CURTAIN, DOOR)
    )


def open_votes(opened, frame, cam):
    if frame not in opened:
        return None
    path, row = opened[frame]
    queried = {k.strip().casefold() for k in row["queried_terms"]}
    if not queried.intersection(CURTAIN + DOOR):
        return None
    curtain = np.zeros(cam.shape, bool)
    door = curtain.copy()
    for terms, _, mask in matching_masks(path, row, cam):
        words = {t.strip().casefold() for t in terms}
        if words.intersection(CURTAIN):
            curtain |= mask.astype(bool)
        if words.intersection(DOOR):
            door |= mask.astype(bool)
    return curtain, door

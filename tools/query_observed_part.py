"""Query one sealed, CPU-built observed-part recording and export the real camera overlay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = (
    "r9",
    "r10",
    "past_device",
    "current_part",
    "offline_owner",
    "protected_addition",
    "original_static",
    "experimental_static",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def query(directory, scene, frame, owner=None, mode="past_device"):
    root = Path(directory)
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    matches = [
        name
        for name in catalog["scenes"]
        if name == scene or name.split("_")[1] == scene
    ]
    if len(matches) != 1:
        raise ValueError(
            "Choose a complete recording name or its six-digit capture time."
        )
    scene = matches[0]
    item = catalog["scenes"][scene]
    state = next((x for x in item["frames"] if x["frame"] == frame), None)
    if state is None:
        raise ValueError("The selected frame is missing from the recorded dataset.")
    if mode == "current_part" and owner is not None:
        raise ValueError(
            "The current-image-only mode has no owner. Use past_device for an owner."
        )
    d = root / "scenes" / scene
    path = d / f"{frame}.npz"
    if sha256(path) != state["npz_sha256"]:
        raise ValueError("Sparse readout checksum mismatch.")
    with np.load(path, allow_pickle=False) as z:
        if mode + "_index" not in z:
            raise ValueError("This diagnostic mode was not measured on this frame.")
        ids = z[mode + "_owner"]
        keep = np.ones(len(ids), bool) if owner is None else ids == owner
        xy = z[mode + "_index"][keep].copy()
        shape = tuple(map(int, z["shape"]))
    memory = {
        key: val
        for key, val in state["memory"].items()
        if owner is None or int(key) == owner
    }
    if any(max(v["source"], v["witness"]) >= frame for v in memory.values()):
        raise ValueError("Invalid chronological observation.")
    result = {
        "scene": scene,
        "frame": frame,
        "mode": mode,
        "requested_owner": owner,
        "matched_pixels": len(xy),
        "frame_shape": shape,
        "matched_owner_ids": []
        if mode == "current_part"
        else sorted({int(v) for v in ids[keep]}),
        "state": "visible" if len(xy) else ("remembered" if memory else "unobserved"),
        "earlier_measurements": memory,
        "parent_sha256": item["parent_sha256"],
    }
    return result, xy, d / f"{frame}.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frame", required=True, type=int)
    parser.add_argument("--owner", type=int)
    parser.add_argument("--mode", choices=MODES, default="past_device")
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    result, indices, rgb_path = query(
        args.directory, args.scene, args.frame, args.owner, args.mode
    )
    if args.overlay:
        from PIL import Image

        image = np.array(Image.open(rgb_path).convert("RGB"))
        pixels = image.reshape(-1, 3)
        pixels[indices] = pixels[indices] * 0.24 + np.array([22, 228, 165]) * 0.76
        Image.fromarray(image).save(args.overlay)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

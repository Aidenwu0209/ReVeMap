"""Keep the registered RGB-D observations for multiple map reviews in a bounded directory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from render_observed_camera import digest


def _labels(array):
    # IDs are packed only when the conversion is exact. Preserve signed sentinels.
    if array.dtype.kind not in "iu":
        raise ValueError("Expected integer masks")
    if array.min() >= 0 and array.max() <= 65535:
        return array.astype("<u2", copy=False)
    return array


def _decode(camera, ledger, row):
    frame = int(row["frame_id"])
    path = ledger.parent / "frames" / f"{frame:06d}.npz"
    if digest(path) != row["mask_sha256"]:
        raise ValueError(f"Incorrect source mask for frame {frame}")
    depth = camera.depth(frame)
    color = camera.color(frame)
    with np.load(path, allow_pickle=False) as saved:
        local, semantic, confidence = (
            saved[k] for k in ("local_instance", "semantic", "confidence")
        )
    if not (depth.shape == local.shape == semantic.shape == confidence.shape):
        raise ValueError("Frame and mask sizes differ")
    if color.shape != (*depth.shape, 3):
        raise ValueError("Expected color aligned to the measured depth")
    instance, score = camera.align_mask(local, confidence)
    names, _ = camera.align_mask(semantic, confidence)
    return {
        "depth": depth,
        "color": color,
        "instance": _labels(instance),
        "semantic": _labels(names),
        "confidence": score,
    }


def create(directory, camera, ledger, frames, *, sensor_sha256, max_bytes):
    """Publish a complete immutable set; use a temporary RAM directory for repeated reviews."""
    root, ledger = Path(directory), Path(ledger)
    if root.exists():
        raise FileExistsError(root)
    entries = json.loads(ledger.read_bytes())
    rows = {int(row["frame_id"]): row for row in entries}
    frames = list(frames)
    if (
        len(rows) != len(entries)
        or not frames
        or frames != sorted(set(frames))
        or min(frames) < 0
        or not set(frames) <= rows.keys()
    ):
        raise ValueError("Expected distinct ordered camera IDs in the source ledger")
    if not sensor_sha256 or max_bytes <= 0:
        raise ValueError("Missing input identity or cache capacity")
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "sensor_sha256": sensor_sha256,
        "ledger_sha256": digest(ledger),
        "frames": {},
        "bytes": 0,
    }
    with TemporaryDirectory(dir=root.parent) as work:
        stage = Path(work) / "frames"
        stage.mkdir()
        for frame in frames:
            data = _decode(camera, ledger, rows[frame])
            size = sum(a.nbytes for a in data.values())
            if manifest["bytes"] + size > max_bytes:
                raise ValueError("Frame cache exceeds its byte budget")
            # The uncompressed format allows cheap repeated reads on tmpfs.
            path = stage / f"{frame}.npz"
            np.savez(path, **data)
            manifest["bytes"] += path.stat().st_size
            if manifest["bytes"] > max_bytes:
                raise ValueError("Frame cache exceeds its byte budget")
            manifest["frames"][str(frame)] = digest(path)
        (stage / "index.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf8"
        )
        stage.rename(root)
    return manifest


class FrameCache:
    """Verify each frame against the supplied sensor and mask ledger before use."""

    def __init__(self, root, *, sensor_sha256, ledger_sha256):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_bytes())
        if (self.index["sensor_sha256"], self.index["ledger_sha256"]) != (
            sensor_sha256,
            ledger_sha256,
        ):
            raise ValueError("Cache came from a different recording or mask ledger")

    def preload(self, frames, *, max_bytes):
        """Load a selected recording once per worker. Never retain partial batches."""
        from types import MappingProxyType

        selected = {}
        size = 0
        for frame in frames:
            if frame in selected:
                raise ValueError("Duplicate frame")
            size += (self.root / f"{int(frame)}.npz").stat().st_size
            if size > max_bytes:
                raise ValueError("Insufficient budget for resident frames")
            data = self.read(frame)
            for array in data.values():
                array.setflags(write=False)
            selected[frame] = MappingProxyType(data)
        return ResidentFrames(selected)

    def read(self, frame):
        expected = self.index["frames"][str(frame)]
        path = self.root / f"{int(frame)}.npz"
        if digest(path) != expected:
            raise ValueError(f"Invalid cached frame {frame}")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}


class ResidentFrames:
    def __init__(self, selected):
        self._data = selected

    def read(self, frame):
        return self._data[frame]


class RegisteredFrames:
    """Read registered masks and frames together without aligning twice."""

    def __init__(self, camera, cache):
        self.k = camera.k
        self.color_valid = camera.color_valid
        self.cache = cache
        self.current = None

    def _get(self, f):
        if self.current != f:
            self.data = self.cache.read(f)
            self.current = f
        return self.data

    def color(self, f):
        return self._get(f)["color"]

    def depth(self, f):
        return self._get(f)["depth"]

    def load_masks(self, f):
        data = self._get(f)
        return {
            "local_instance": data["instance"],
            "semantic": data["semantic"],
            "confidence": data["confidence"],
        }

    @staticmethod
    def align_mask(labels, confidence):
        return labels, confidence

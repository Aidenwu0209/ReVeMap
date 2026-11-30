import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import lift_scene_objects as lift


class Camera:
    shape = (72, 88)
    color_shape = shape
    aligned = True
    color_valid = np.ones(shape, bool)
    offsets = range(12)
    k = np.array([[80.0, 0, 43.0], [0, 80.0, 35.0], [0, 0, 1.0]])

    def __init__(self, path):
        pass

    def close(self):
        pass

    def depth(self, f):
        return np.full(self.shape, 1000, "u2")

    def color(self, f):
        return np.full((*self.shape, 3), 120, "u1")


def sample(
    root,
    monkeypatch,
    offsets=(0.0, 0.06, 0.12),
    same_mask=False,
    positive=None,
    existing=False,
    high_rgb=True,
):
    monkeypatch.setattr(lift, "AlignedSensor", Camera)
    root.mkdir(parents=True)
    masks = root / "masks"
    masks.mkdir()
    vals = [
        (x + dx, y, 1.0)
        for dx in (-0.18, 0.18)
        for x in np.arange(-0.07, 0.08, 0.025)
        for y in np.arange(-0.07, 0.08, 0.025)
    ]
    pts = np.array(vals, dtype="f4")
    n = len(pts)
    half = n // 2
    base = np.zeros(
        n,
        dtype=[(k, "f4") for k in ("x", "y", "z")]
        + [(k, "u1") for k in ("red", "green", "blue")],
    )
    for j, c in enumerate(("x", "y", "z")):
        base[c] = pts[:, j]
    for c in ("red", "green", "blue"):
        base[c] = 120 if high_rgb else 220
    cap = {
        "scene": "toy",
        "samples": [dict(frame_id=f, terms=["kettle"]) for f in range(len(offsets))],
    }
    (root / "captions.json").write_text(json.dumps(cap))
    rows = []
    poses = []
    for f, offset in enumerate(offsets):
        mat = np.eye(4)
        mat[0, 3] = offset
        poses.append(dict(frame_id=f, T_world_camera_m=mat.tolist(), valid=True))
        pieces = []
        if positive is None or f in positive:
            for side in np.array_split(pts, 2):
                x = np.rint(43 + 80 * (side[:, 0] - offset)).astype(int)
                y = np.rint(35 + 80 * side[:, 1]).astype(int)
                m = np.zeros(Camera.shape, "u1")
                m[y.min() - 2 : y.max() + 3, x.min() - 2 : x.max() + 3] = 1
                pieces.append(m)
            if same_mask:
                pieces = [np.maximum(*pieces)]
        a = (
            np.stack([np.packbits(m.ravel()) for m in pieces])
            if pieces
            else np.empty((0, 72 * 88 // 8), "u1")
        )
        file = masks / f"{f:06}.npz"
        np.savez_compressed(
            file,
            masks=a,
            terms=np.array(["kettle"] * len(pieces), dtype="U20"),
            scores=np.full(len(pieces), 0.93, "f4"),
            shape=Camera.shape,
        )
        rows.append(
            dict(
                frame_id=f,
                file="masks/" + file.name,
                sha256=lift.digest(file),
                rgb_sha256="rgb" + str(f),
                queried_terms=["kettle"],
                count=len(pieces),
            )
        )
    (root / "detections.json").write_text(
        json.dumps(
            dict(
                scene="toy",
                caption_sha256=lift.digest(root / "captions.json"),
                terms=["kettle"],
                frames=rows,
            )
        )
    )
    (root / "traj.json").write_text(
        json.dumps(dict(matrix_convention="T_world_camera_m", poses=poses))
    )
    (root / "index.json").write_text(
        json.dumps(
            [dict(frame_id=f, color_sha256="rgb" + str(f)) for f in range(len(offsets))]
        )
    )
    sem = np.ones(n, "i4")
    sem[4:7] = 14
    inst = np.zeros(n, "i4")
    classes = {1: "wall", 14: "curtain"}
    if existing:
        classes[21] = "kettle"
        sem[:3] = 21
        inst[:3] = 117
    ret = lift.lift_objects(
        base,
        base,
        sem,
        inst,
        classes,
        sensor=root / "sensor",
        native_trajectory=root / "traj.json",
        discovery_dir=root,
        source_index=root / "index.json",
    )
    return ret, sem, inst, half


def test_two_real_objects_same_name_protected_surface_and_reuse(tmp_path, monkeypatch):
    (p, classes, r), original, original_i, half = sample(
        tmp_path / "pieces", monkeypatch, existing=True
    )
    assert 4 not in p["index"] and 5 not in p["index"] and 6 not in p["index"]
    assert set(p["instance_id"][p["index"] < half]) == {117}
    assert set(p["instance_id"][p["index"] >= half]) == {118}
    assert r["new_instances"] == 1 and classes[21] == "kettle"
    assert np.all(p["object_id"] == 0) and original[4] == 14 and original_i[4] == 0
    assert all(v["min_positive_views"] >= 2 for v in r["objects"])


def test_one_mask_track_does_not_spawn_ids_for_disconnected_islands(
    tmp_path, monkeypatch
):
    (p, _, r), _, _, _ = sample(tmp_path / "islands", monkeypatch, same_mask=True)
    assert r["new_instances"] == 1 and r["unconnected_islands_withheld"] == 1
    assert len(np.unique(p["instance_id"])) == 1


def test_no_same_pose_color_conflict_or_negative_views(tmp_path, monkeypatch):
    for name, kwargs in [
        ("same", dict(offsets=(0.0, 0.0, 0.0))),
        ("colour", dict(high_rgb=False)),
        ("negative", dict(offsets=(0.0, 0.06, 0.12, 0.18), positive=(0, 1))),
    ]:
        (p, _, r), _, _, _ = sample(tmp_path / name, monkeypatch, **kwargs)
        assert not len(p["index"]) and r["new_instances"] == 0

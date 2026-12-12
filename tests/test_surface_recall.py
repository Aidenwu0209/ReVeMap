import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from revemap.temporal_memory import SCHEMA, load_memory, query_at

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from object_surface_memory import _mask, consensus


def test_confirmed_support_is_current_depth_only():
    y, x = np.indices((8, 8)).reshape(2, -1)
    ok = np.ones(64, bool)
    ok[41] = False
    grid = _mask((x, y, ok, np.ones(64, bool)), (8, 8))
    assert grid.sum() == 63 and not grid.ravel()[41]
    ok[:30] = False
    assert _mask((x, y, ok, np.ones(64, bool)), (8, 8)) is None


def test_two_neighbors_two_views_no_rival_or_visible_support():
    grid = np.ones((10, 10), np.uint8)
    empty = np.zeros_like(grid, dtype=bool)
    pairs = [(10, 40, {1}, grid), (15, 22, {2}, grid)]
    assert consensus({5: pairs}, empty)[5][1].sum() == 100
    assert not consensus({5: pairs[:1]}, empty)
    assert not consensus({5: pairs[:1] + [(15, 22, {1}, grid)]}, empty)
    assert not consensus({5: pairs[:1] + [(14, 22, {2}, grid)]}, empty)
    assert not consensus({5: pairs}, ~empty)
    assert not consensus({5: pairs, 7: pairs}, empty)


def test_recall_is_separate_from_observation_and_expires(tmp_path):
    def row(f, tracks):
        return {
            "frame_id": f,
            "timestamp_us": None,
            "sampled": True,
            "updates": [
                {
                    "track_id": i,
                    "visibility": "visible_now",
                    "location": {"xyz_m": None},
                    "reason": "observed",
                    "last_seen": {
                        "frame_id": f,
                        "timestamp_us": None,
                        "bbox_xyxy": [1, 1, 2, 2],
                    },
                }
                for i in tracks
            ],
        }

    frames = [row(0, [1, 2, 3]), row(5, [1, 2, 3]), row(40, [4, 5]), row(45, [])]
    frames[2]["revisits"] = [
        {
            "earlier_track": i,
            "later_track": j,
            "status": "confirmed",
            "witnesses": [
                {"earlier_frame": 0, "later_frame": 35},
                {"earlier_frame": 5, "later_frame": 40},
            ],
        }
        for i, j in [(1, 4), (2, 5)]
    ]
    frames.insert(2, row(35, [4, 5]))
    rec = {
        "track_id": 3,
        "frame_id": 40,
        "source_frames": [0, 5],
        "neighbor_tracks": [4, 5],
        "pose_inliers": [24, 30],
        "agreement": 0.81,
        "shape": [8, 8],
        "stride": 4,
        "cells": list(range(41)),
        "left_of": [],
    }
    frames[3]["surface_recall"] = [rec]
    ctx = {
        k: "a" * 64
        for k in ["observation_sha256", "sensor_sha256", "observed_map_sha256"]
    }

    def check():
        m = {
            "schema": SCHEMA,
            "scene": "room",
            "query": "gray box",
            "frames": frames,
            "context": ctx,
        }
        f = tmp_path / "memory.json"
        f.write_text(json.dumps(m))
        receipt = dict(
            scene=m["scene"],
            query=m["query"],
            **ctx,
            memory_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        (tmp_path / "result.json").write_text(json.dumps(receipt))
        return load_memory(
            f, scene=m["scene"], observed_map_sha256=ctx["observed_map_sha256"]
        )

    m = check()

    def at(f):
        return query_at(m, frame_id=f, track_id=3)["objects"][0]

    assert at(40)["surface_recall"]["cells"] == rec["cells"]
    assert at(40)["visibility"] == "last_seen" and at(40)["last_seen"]["frame_id"] == 5
    assert all("surface_recall" not in at(f) for f in [35, 39, 41, 45])
    rec["source_frames"] = [0, 45]
    with pytest.raises(ValueError, match="surface recall"):
        check()

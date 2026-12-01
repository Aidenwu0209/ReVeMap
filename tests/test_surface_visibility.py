import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pose_pipeline.contracts import PoseRecord, write_trajectory
from reconstruction.surface_visibility import surface_visibility


def test_only_repeated_free_space_removes_geometry():
    frames = [
        (SimpleNamespace(frame_id=i), SimpleNamespace(t_world_camera=np.eye(4)))
        for i in range(13)
    ]
    points = np.array([[0.0, 0, 1.0], [0.001, 0, 1.0], [0, 0, 2.0], [0, 0, 3.0]])

    def depth(_):
        return None, np.full((12, 12), 2000, dtype=np.uint16), (8, 8, 6, 6)

    keep, receipt = surface_visibility(points, frames, depth, 1000, 4.5)
    assert keep.tolist() == [False, False, True, True]
    assert receipt["witness_frame_ids"] == [0, 6, 12]
    fewer, _ = surface_visibility(points, frames[:7], depth, 1000, 4.5)
    assert fewer.all()


def test_loop_export_recomputes_both_trajectory_hashes(tmp_path):
    path = Path(__file__).resolve().parents[1] / "tools/refine_scannet_loop_geometry.py"
    spec = importlib.util.spec_from_file_location("loop_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    changed = np.eye(4)
    changed[0, 3] = 0.35
    for name, matrix in (("base", np.eye(4)), ("corrected", changed)):
        write_trajectory(
            tmp_path / (name + ".json"),
            [PoseRecord(0, 10, matrix, True, "test")],
            sequence_id="example",
            arm="native",
        )
    before, expected = (
        json.loads((tmp_path / (n + ".json")).read_text())
        for n in ("base", "corrected")
    )
    before["poses"] = expected["poses"]
    assert before["stable_pose_sha256_q1e7"] != expected["stable_pose_sha256_q1e7"]
    module.refresh_trajectory_hashes(before)
    assert before == expected

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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


def test_filter_completed_run_validates_source_and_writes_a_sibling(tmp_path):
    pytest.importorskip("open3d")
    from PIL import Image

    from pose_pipeline.contracts import (
        FrameRecord,
        SequenceManifest,
        sha256_file,
        write_manifest,
    )
    from pose_pipeline.rgbd_mapping import _completed_result
    from reconstruction.rgbd_refusion import FullRefusionRequest, run_full_rgbd_refusion
    from reconstruction.surface_run import resolve_run
    from reconstruction.surface_visibility import run_command

    source = tmp_path / "mapping"
    source.mkdir()
    color, depth = source / "c.png", source / "d.png"
    Image.fromarray(np.full((48, 48, 3), 140, dtype=np.uint8)).save(color)
    Image.fromarray(np.full((48, 48), 1000, dtype=np.uint16)).save(depth)
    manifest = source / "m.json"
    frame = FrameRecord(0, 1, color, depth, (50.0, 50.0, 23.5, 23.5))
    write_manifest(
        manifest, SequenceManifest("orbbec", "test", source, 1000, (frame,), "raw")
    )
    trajectory = source / "refill/trajectory.json"
    write_trajectory(
        trajectory, [PoseRecord(0, 1, np.eye(4))], sequence_id="test", arm="native"
    )
    run_full_rgbd_refusion(FullRefusionRequest(manifest, trajectory, source / "fusion"))
    metadata = source / "mapping_result.json"
    metadata.write_text(json.dumps(_completed_result(manifest, source)))
    (source / "INPUTS.json").write_text(
        json.dumps({str(p): sha256_file(p) for p in (manifest, color, depth)})
    )
    options = {
        "run": source,
        "manifest": None,
        "trajectory": None,
        "mesh": None,
        "map": None,
        "frame_ids": None,
    }
    with pytest.raises(ValueError, match="outside"):
        run_command(SimpleNamespace(**options, output=source / "extra"))
    out = tmp_path / "filtered"
    run_command(SimpleNamespace(**options, output=out))
    receipt = json.loads((out / "result.json").read_text())
    assert receipt["source_run"]["kind"] == "run_rgbd"
    assert receipt["source_run"]["sensor_files_checked_against_inventory"] == 2
    assert receipt["available_frames"] == 1 and receipt["output_vertices"] > 0
    assert not (source / "extra").exists()
    Image.fromarray(np.full((48, 48), 1700, dtype=np.uint16)).save(depth)
    with pytest.raises(ValueError, match="sensor frame changed"):
        resolve_run(source)

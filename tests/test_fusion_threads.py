"""CPU scheduling for semantic matching and anchored completion."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pose_pipeline import instance_association
from pose_pipeline.live_gui import Controller
from pose_pipeline.semantic_runtime import completion
from pose_pipeline.semantic_runtime.pipeline import Processes


@pytest.fixture
def query_workers(monkeypatch):
    calls = []

    class RecordingTree(cKDTree):
        def query(self, points, **kwargs):
            calls.append(kwargs.get("workers"))
            return super().query(points, **kwargs)

    for module in (instance_association, completion):
        monkeypatch.setattr(module, "cKDTree", RecordingTree)
    return calls


def test_both_directions_use_all_workers_and_strict_overlap(monkeypatch, query_workers):
    # The overlap gate rejects this pair before the optional ICP step.
    monkeypatch.setitem(sys.modules, "open3d", SimpleNamespace())
    a = np.zeros((4, 3))
    b = np.array([[0.04, 0, 0], [0.05, 0, 0], [0.06, 0, 0], [1, 0, 0]])
    result = instance_association.measured_association(a, b)
    assert result == {"accepted": False, "coverage_5cm": 0.25, "reason": "overlap"}
    assert query_workers == [-1, -1]


def test_completion_uses_all_workers_for_anchors_and_label_transfer(query_workers):
    views = np.zeros((2, 6))
    views[1, 0] = 0.2
    obs = (np.zeros(2, int), np.array([[0.03, 0, 0]] * 2),
           np.zeros(2, int), np.zeros(2, int), np.arange(2))
    added, nearest, _, _ = completion.complete_labels(
        np.zeros((1, 3)), np.array([4]), np.array([37]), obs, views, [None]
    )
    np.testing.assert_allclose(added, [[0.03, 0, 0]])
    np.testing.assert_array_equal(nearest, [0])
    assert query_workers == [-1, -1, -1]


def test_fusion_preserves_native_thread_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    # Importing fusion in a fresh worker must also leave the environment alone.
    code = (
        "import os, json\n"
        "from pose_pipeline.semantic_runtime import fusion\n"
        "print(json.dumps([os.getenv(k) for k in "
        "('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')]))"
    )
    jobs = Processes(tmp_path, timeout=15)
    jobs.wait(jobs.launch("fusion", [sys.executable, "-c", code]))
    assert json.loads((tmp_path / "fusion.log").read_text()) == ["6", "4", None]

    gui = Controller(SimpleNamespace(replay=None))
    gui.options = {"vlm": "none"}
    with (
        patch("subprocess.Popen", return_value=SimpleNamespace(pid=123)) as popen,
        patch.object(gui, "process_identity", return_value=None),
    ):
        gui.launch(sys.executable, "pose_pipeline.live_semantic", [], "mapping", output=tmp_path)
        env = popen.call_args.kwargs["env"]
        assert env["OMP_NUM_THREADS"] == "6" and env["MKL_NUM_THREADS"] == "4"
        assert "OPENBLAS_NUM_THREADS" not in env
        gui.launch(sys.executable, "pose_pipeline.live_capture", [], "capture", output=tmp_path)
        assert popen.call_args.kwargs["env"]["OMP_NUM_THREADS"] == "2"

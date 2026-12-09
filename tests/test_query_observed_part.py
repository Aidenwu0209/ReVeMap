"""Test chronological lookup, sparse ownership and checksums with a minimal portable file."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "query_observed_part.py"
spec = importlib.util.spec_from_file_location("query_observed_part", TOOL_PATH)
part = importlib.util.module_from_spec(spec)
spec.loader.exec_module(part)


def make_record(tmp_path, witness=2):
    scene = "capture_103040_room"
    directory = tmp_path / "scenes" / scene
    directory.mkdir(parents=True)
    path = directory / "9.npz"
    np.savez(path, shape=[2, 3], past_device_index=[1, 5], past_device_owner=[4, 8])
    record = {
        "frame": 9,
        "npz_sha256": part.sha256(path),
        "memory": {"4": {"source": 6, "witness": witness}},
    }
    (tmp_path / "catalog.json").write_text(
        json.dumps(
            {
                "scenes": {scene: {"parent_sha256": "test", "frames": [record]}},
            }
        )
    )
    return path


def test_sparse_owner_and_absence(tmp_path):
    make_record(tmp_path)
    answer, pixels, _ = part.query(tmp_path, "103040", 9, 4)
    assert answer["state"] == "visible"
    assert pixels.tolist() == [1]
    assert part.query(tmp_path, "103040", 9, 7)[0]["state"] == "unobserved"


def test_future_witness_rejected(tmp_path):
    make_record(tmp_path, witness=10)
    with pytest.raises(ValueError, match="chronological"):
        part.query(tmp_path, "103040", 9, 4)


def test_changed_readout_rejected(tmp_path):
    path = make_record(tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        part.query(tmp_path, "103040", 9)

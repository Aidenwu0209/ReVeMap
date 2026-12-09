import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import json

from curtain_support import continuous_backdrop
from render_observed_camera import digest
from review_curtain_support import proposal


def sheet(width, origin):
    x, y = np.meshgrid(np.arange(0, width, 0.06), np.arange(0, 2.2, 0.06))
    return np.column_stack((x.ravel() + origin, y.ravel(), np.zeros(x.size))).astype(
        "f4"
    )


def test_curtain_over_local_door_and_spanning_two_bays():
    small = sheet(1.0, 0)
    backdrop = sheet(3.4, 6)
    queries = np.array([[0.5, 1, 0.02], [7.5, 1, 0.02], [7.6, 1, 0.02]], dtype="f4")
    xyz = np.vstack([small, backdrop, queries])
    # Both sheets have identical colour and both support curtain observations.
    rgb = np.full(xyz.shape, 174, dtype="u1")
    rgb[-1] = [243, 25, 20]
    word = np.full(len(xyz), 9)
    word[-3:] = 8
    candidate = np.arange(len(xyz) - 3, len(xyz), dtype="i4")
    kept, _ = continuous_backdrop(
        xyz, rgb, [(0, len(xyz), {0: np.eye(4)})], word, candidate, 9
    )
    np.testing.assert_array_equal(kept, candidate[1:2])


def test_proposal_requires_the_recorded_physical_owner(tmp_path):
    v = np.array(
        [(8, 42, 0)],
        dtype=[
            ("semantic_id", "i2"),
            ("instance_id", "i2"),
            ("grounded_name_id", "i2"),
        ],
    )
    path = tmp_path / "patch.npz"
    np.savez(
        path,
        vertex=np.array([0], "i4"),
        semantic_id=np.array([9]),
        instance_id=np.array([99]),
    )
    rec = tmp_path / "receipt.json"
    rec.write_text(
        json.dumps(
            {
                "parent_sha256": "m",
                "parent_vocab_sha256": "v",
                "patch_sha256": digest(path),
                "changes": 1,
            }
        )
    )
    with pytest.raises(ValueError, match="physical owner"):
        proposal(path, rec, "m", "v", v, {"8": "door", "9": "curtain"})

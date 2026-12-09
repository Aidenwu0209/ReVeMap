import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from curtain_camera_masks import dense_source, dense_votes, history_frames
from curtain_observations import policy, propose, view_frames
from render_observed_camera import digest


def test_source_votes_have_independent_real_camera_positions():
    def pose(x):
        p = np.eye(4)
        p[0, 3] = x
        return p

    poses = {0: pose(0), 1: pose(0.10), 2: pose(0.22), 3: pose(0.5), 4: pose(0.80)}
    sel = view_frames(poses, {1, 2}, {0}, {4}, {3}, np.array([[0, 0, 2.0]]))
    assert len(sel) >= 2 and 3 not in sel
    assert all(
        np.linalg.norm(poses[f][:3, 3] - poses[g][:3, 3]) >= 0.12
        for i, f in enumerate(sel)
        for g in sel[i + 1 :]
    )
    as_u8 = lambda x: np.array(x, dtype="u1")
    # With identical local support, two corroborating cameras change a point; repeated opposition or one observation does not.
    expected = policy(
        as_u8([1, 2, 3, 4]),
        as_u8([1, 2, 2, 3]),
        as_u8([0, 0, 2, 0]),
        as_u8([1, 3, 3, 3]),
        as_u8([0] * 4),
        as_u8([0] * 4),
        as_u8([4] * 4),
        as_u8([0] * 4),
        as_u8([0] * 4),
        as_u8([0] * 4),
    )
    assert expected.tolist() == [False, True, False, True]


def test_empty_or_grounded_open_names_skip_candidate_review():
    v = np.array([(4, 15)], dtype=[("semantic_id", "i2"), ("grounded_name_id", "i4")])
    src = {
        "v": v,
        "names": {"4": "door", "7": "curtain", "101": "ribbon curtain"},
        "rgb": np.zeros((1, 3)),
        "registered": np.zeros((1, 3)),
    }
    proposed, views, word, _ = propose(src, [], None, {})
    assert not len(proposed) and views == [] and word == 7


def test_model_mask_binds_recording_hash_and_converts_native_label_id(tmp_path):
    f = tmp_path / "000005.npz"
    np.savez(
        f, labels=np.array([[[4, 3], [3, 4]]], "u1"), prob=np.full((1, 2, 2), 255, "u1")
    )
    models = tmp_path / "classes.json"
    models.write_text(json.dumps({"id2label": {"3": "door", "4": "curtain"}}))
    ledger = tmp_path / "receipt.json"
    ledger.write_text(
        json.dumps(
            {
                "device": "CPU",
                "scene": "s",
                "inputs": {"sensor": "abc"},
                "frames": [{"frame": 5, "sha": digest(f)}],
            }
        )
    )
    with pytest.raises(ValueError, match="another sensor"):
        dense_source(ledger, models, "additional", "s", "other")
    rows = dense_source(ledger, models, "additional", "s", "abc")
    c, d = dense_votes(rows, 5, (2, 2))
    assert c.tolist() == [[True, False], [False, True]]
    assert np.array_equal(d, ~c)
    f.write_bytes(b"wrong camera mask")
    with pytest.raises(ValueError, match="checksum"):
        dense_votes(rows, 5, (2, 2))


def test_existing_camera_list_requires_unique_registered_positions(tmp_path):
    poses = {0: np.eye(4)}
    p = tmp_path / "selected.json"
    p.write_text("[0,0]")
    with pytest.raises(ValueError, match="duplicate"):
        history_frames({"poses": poses}, p, 10)

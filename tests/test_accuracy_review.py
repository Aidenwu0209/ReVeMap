import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from accuracy_surface_evidence import pose_cells
from measured_object_layer import align_to_map, label_measured_parts
from review_label_accuracy import decide


def test_different_named_furniture_requires_independent_agreement():
    sem = np.array([2, 2, 2, 3, 3, 3, 1, 1])
    ids = np.array([8, 8, 8, 9, 9, 9, 0, 0])
    vocab = {"1": "wall", "2": "custom cabinet", "3": "worktable"}
    dense = sem.copy()
    dense[[0, 1, 6]] = 3
    owner = ids.copy()
    owner[[0, 1, 6]] = 9
    other = sem.copy()
    other[1] = 3
    target = ids.copy()
    target[1] = 9
    empty = np.array([], int)
    strict = (empty, empty, empty)
    new, updated = decide(sem, ids, vocab, strict, (dense, owner), (other, target))
    assert new.tolist() == [2, 3, 2, 3, 3, 3, 3, 1]
    assert updated.tolist() == [8, 9, 8, 9, 9, 9, 9, 0]

    # A positive ID previously recovered from another view survives a naming dispute.
    strict = (np.array([1, 6]), np.array([2, 3]), np.array([14, 15]))
    _, updated = decide(
        sem,
        ids,
        vocab,
        strict,
        (dense, owner),
        (other, target),
        preserve_instance_ids=True,
    )
    assert updated[1] == 14 and updated[6] == 15


def test_repeated_positions_share_one_vote_per_map_branch():
    p = {k: np.eye(4) for k in (0, 8, 17)}
    p[8][0, 3] = 0.01
    p[17][0, 3] = 0.15
    assert pose_cells([(0, 20, p)], list(p))[0] == {0: 0, 8: 0, 17: 1}


def test_observed_part_keeps_free_name_separate_from_existing_owner():
    xy = np.array(
        [[u * 0.012, v * 0.012, 0.0] for u in range(5) for v in range(5)], dtype="f4"
    )
    fields = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("instance_id", "i4"),
        ("semantic_id", "i4"),
    ]
    source = np.zeros(len(xy), dtype=fields)
    source["instance_id"] = 12
    source["semantic_id"] = 3
    for i, k in enumerate(("x", "y", "z")):
        source[k] = xy[:, i]
    patch = np.zeros(
        12,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("instance_id", "i4"),
            ("branch", "i1"),
        ],
    )
    for i, k in enumerate(("x", "y", "z")):
        patch[k] = xy[:12, i]
    patch["instance_id"] = 12
    v, words, objects = label_measured_parts(
        patch,
        source,
        xy,
        [(0, len(xy), {})],
        {"3": "glass pane"},
        "instrument",
        {"glass pane"},
    )
    assert np.all(v["instance_id"] == 12) and np.all(v["auto_apply"] == 0)
    assert np.all(v["surface_semantic_id"] == 3) and {
        words[str(i)] for i in v["object_name_id"]
    } == {"instrument"}
    assert objects[0]["object_name"] == "instrument"
    source["semantic_id"] = 7
    v, _, _ = label_measured_parts(
        patch,
        source,
        xy,
        [(0, len(xy), {})],
        {"3": "glass pane", "7": "instrument"},
        "instrument",
        {"glass pane"},
    )
    assert np.all(v["auto_apply"] == 1)


def test_camera_measurements_use_the_exported_map_reference_frame():
    camera = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="f4")
    final = camera + np.array([4, 5, 6], "f4")
    v = np.zeros(1, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("branch", "i1")])
    v["x"] = 0.4
    align_to_map(v, final, camera, [(0, 4, {})])
    assert np.allclose([v[k][0] for k in ("x", "y", "z")], [4.4, 5, 6])

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rgbd_mask_refinement as impl


def frame():
    z = np.full((40, 60), 1100, "u2")
    rgb = np.full(z.shape + (3,), 100, "u1")
    w = np.full(z.shape, 8, "u2")
    i = np.full(z.shape, 4, "u2")
    c = np.full(z.shape, 0.90, "f4")
    return z, rgb, w, i, c


def test_repair_background_hole_without_modifying_input():
    d, im, w, i, c = frame()
    w[21, 22] = i[21, 22] = 0
    a, b, cf, comp = impl.refine_masks(d, im, w, i, c)
    assert (a[21, 22], b[21, 22]) == (8, 4)
    assert w[21, 22] == 0 and i[21, 22] == 0
    assert cf[21, 22] > 0.8 and comp[21, 22] > 0


def test_invalid_depth_and_guarded_labels_never_overwritten():
    d, im, w, i, c = frame()
    w[21, 22] = i[21, 22] = 0
    assert impl.refine_masks(d, im, w, i, c, [8])[0][21, 22] == 0
    d[21, 22] = 0
    assert impl.refine_masks(d, im, w, i, c)[0][21, 22] == 0
    with pytest.raises(ValueError, match="Aligned"):
        impl.refine_masks(d, im[:-1], w, i, c)


def test_depth_barrier_separates_a_mixed_instance():
    d, im, w, i, c = frame()
    d[:, 30:] = 1440
    _, b, _, comp = impl.refine_masks(d, im, w, i, c)
    assert 0 not in [comp[10, 12], comp[10, 38]]
    assert comp[10, 12] != comp[10, 38]
    assert np.array_equal(i, b)


def test_sparse_region_and_ambiguous_anchors():
    w = np.ones(21, "i4")
    ids = np.r_[np.full(10, 4), np.full(10, 7), 0]
    reg = np.full(21, 400000, "i4")
    k, owner = impl.votes(reg, w, w, w, ids, ids > 0, ids == 0)
    assert not len(k)
    ids[:16] = 4
    k, owner = impl.votes(reg, w, w, w, ids, ids > 0, ids == 0)
    assert k.tolist() == [20] and owner.tolist() == [4]


def test_consensus_abstains_on_conflicts_and_deduplicates_viewpoints():
    a = (12 << 40) + (8 << 24) + (4 << 16)
    assert not len(impl.consensus([np.array([a, a])])[0])
    assert impl.consensus([np.array([a, a + 1])])[1].tolist() == [2]
    assert not len(impl.consensus([np.array([a, a + 1, a + (1 << 24) + 2])])[0])


def table(length):
    v = np.zeros(
        length,
        [
            (k, "i4")
            for k in [
                "semantic_id",
                "instance_id",
                "grounded_name_id",
                "red",
                "green",
                "blue",
            ]
        ],
    )
    for k in ["red", "green", "blue"]:
        v[k] = 100
    return v


@pytest.mark.parametrize(
    "semantic,owner,mask", [(45, 93, 8), (100000081, 1500000031, 171000005)]
)
def test_map_refinement_keeps_open_vocabulary_owners_and_streams(
    monkeypatch, semantic, owner, mask
):
    import render_observed_camera as cameras

    d, im, w, i, c = frame()
    if mask > 65535:
        w = np.full_like(w, mask, dtype="i4")
        i = np.full_like(i, 900000125, dtype="i4")
    camera = SimpleNamespace(
        k=np.array([[60, 0, 30], [0, 60, 20], [0, 0, 1]]),
        color_valid=np.ones_like(d, bool),
        close=lambda: None,
    )
    monkeypatch.setattr(cameras, "AlignedSensor", lambda _: camera)
    cache = SimpleNamespace(
        read=lambda _: {
            "depth": d,
            "color": im,
            "semantic": w,
            "instance": i,
            "confidence": c,
        }
    )
    v = table(70)
    v["semantic_id"] = semantic
    v["instance_id"][:60] = owner
    v["grounded_name_id"][61] = 3
    v["semantic_id"][62] = 7
    xyz = np.stack(
        [np.arange(69) % 9 * 0.009, np.arange(69) // 9 * 0.009, np.full(69, 1.1)],
        axis=1,
    )
    old = v.copy()
    poses = {f: np.eye(4) for f in range(3)}
    poses[0][0, 3] = -0.16
    poses[2][0, 3] = 0.16
    classes = {str(semantic): "folding canvas divider", "7": "table"}
    native = {str(mask): "folding canvas divider"}
    out, rows = impl.refine_map(
        v,
        classes,
        69,
        xyz,
        [(0, 69, poses)],
        None,
        cache,
        [0, 1, 2],
        native,
        {0: poses[0].copy()},
    )
    assert len(rows) == 3 and np.array_equal(old, v)
    for words, ids in out.values():
        assert np.array_equal(words, v["semantic_id"])
        assert ids[60] == owner and ids[61] == ids[62] == ids[69] == 0
        assert set(ids) == {0, owner}
    assert poses[0][0, 3] == -0.16


def test_background_plane_abstention_keeps_existing_names():
    y, x = np.mgrid[-10:11, -10:11]
    xyz = np.column_stack([x.ravel() * 0.01, y.ravel() * 0.01, np.zeros(x.size)])
    v = table(len(xyz))
    v["semantic_id"] = 1
    k = len(v) // 2
    v["semantic_id"][k + 1 : k + 7] = 3
    v["instance_id"][k + 1 : k + 7] = 41
    i = v["instance_id"].copy()
    w = v["semantic_id"].copy()
    i[k], w[k] = 41, 3
    for wa, ia in impl.surface_filter(
        v, {"1": "wall", "3": "cabinet"}, xyz, [(0, len(v), {})], w, i
    ).values():
        assert wa[k] == 1 and ia[k] == 0


def test_sparse_masks_restore_ids_and_protect_names():
    d, rgb, w, i, c = frame()
    w = np.full_like(w, 95000003, dtype="i4")
    i = np.full_like(i, 95000009, dtype="i4")
    w[12, 7] = i[12, 7] = 0
    a, b, *_ = impl.refine_masks(d, rgb, w, i, c)
    assert a[12, 7] == 95000003 and b[12, 7] == 95000009
    a, b, *_ = impl.refine_masks(d, rgb, w, i, c, [95000003])
    assert a[12, 7] == 0 and b[12, 7] == 0


def test_sparse_vote_conflicts():
    batches = np.array(
        [
            [30000000, 99999991, 4000, 79999],
            [30000000, 99999991, 4000, 79999],
            [30000000, 99999991, 4000, 89999],
        ],
        "i8",
    )
    ver, owner, word, count = impl.wide_consensus([batches])
    assert (ver[0], owner[0], word[0], count[0]) == (30000000, 99999991, 4000, 2)
    dispute = batches[:1].copy()
    dispute[0, 1] += 1
    assert not len(impl.wide_consensus([batches, dispute])[0])

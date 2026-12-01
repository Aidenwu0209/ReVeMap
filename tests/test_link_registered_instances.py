from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import link_registered_instances as owners


def test_only_same_name_changes_and_native_source_id_is_preserved(monkeypatch):
    v = np.array([(3, 0, 55), (3, 7, 81), (3, 8, 91), (4, 0, 0)],
                 dtype=[("semantic_id", "i4"), ("instance_id", "i4"), ("native_object_id", "i4")])
    monkeypatch.setattr(owners, "mask_owners", lambda *a, **kw: (
        np.arange(4), np.array([3, 3, 3, 9]), np.array([8, 8, 8, 91]), {}))
    args = dict(sensor=None, trajectory=None, primary=None, secondary=None, mask_dir=None, native_index=None)
    changes, _ = owners.reassign_existing_instance_ids(v, None, {}, {}, **args)
    assert changes["index"].tolist() == [0]
    assert changes["object_id"].tolist() == [55]
    assert changes["instance_id"].tolist() == [8]


def test_a_separate_3d_component_does_not_inherit_the_observed_owner():
    x = np.array([[.01,0,0], [.02,0,0], [.03,0,0], [.04,0,0], [.5,0,0], [.52,0,0]])
    result = owners.component_updates(x, np.arange(6), np.array([71,71,71,-1,-1,-1]), np.zeros(6, "i4"))
    assert result == {3: 71}


def test_a_target_spanning_two_distinct_objects_is_rejected():
    points = np.zeros(7, dtype=[(k, "f4") for k in "xyz"] + [("semantic_id", "i4"), ("instance_id", "i4")])
    points["x"] = [0, .01, .6, .011, 1.0, 1.01, 1.015]
    points["semantic_id"] = 3
    points["instance_id"] = [7, 7, 7, 0, 8, 8, 0]
    assert owners.connected_targets(points, np.array([3, 6]), np.array([7, 8])).tolist() == [False, True]

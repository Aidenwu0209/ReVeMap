import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from observation_places import PastViews


def test_bounded_place_archive_retrieves_old_view_and_ignores_empty_features():
    archive = PastViews(capacity=4)
    rng = np.random.default_rng(19)
    vectors = [
        archive.descriptor(rng.normal(size=(150, 128)).astype(np.float32))
        for _ in range(7)
    ]
    for idx, vec in enumerate(vectors):
        archive.add({"id": 20 * idx, "regions": {idx: {}}, "place": vec})
    assert len(archive.bank) == 4
    assert archive.select({"place": None}) == []
    retained, vector = archive.bank[0]
    assert archive.select({"place": vector})[0]["id"] == retained["id"]


def test_dense_recovery_requires_a_stable_neighbor_and_yields_to_primary_links(monkeypatch):
    import observation_neighborhoods
    import observation_places
    from observation_revisits import RevisitVerifier

    verifier = RevisitVerifier(dense=True)
    verifier.archive.append({"id": 30, "regions": {1: {}, 2: {}, 3: {}}})
    verifier.frames[1].update([25, 30])
    verifier.first.update({2: 25, 3: 25, 4: 35})
    current = {"id": 35, "regions": {2: {}, 3: {}, 4: {}}}
    witness = {
        "method": "registered_neighborhood", "earlier_frame": 30, "later_frame": 35,
        "forward": 0.94, "reverse": 0.96, "pose_inliers": 30,
        "neighbors": [{"earlier_track": 2, "later_track": 3},
                      {"earlier_track": 3, "later_track": 2}],
    }
    monkeypatch.setattr(observation_places, "dense_registration", lambda *_: (None, 30, None))
    monkeypatch.setattr(observation_neighborhoods, "supported_pairs", lambda *_: [(1, 4, witness)])
    monkeypatch.setattr(observation_places, "low_contrast_features", lambda *_: None)
    assert verifier.recover_fragments(current, {2, 3, 4}) == []
    witness["neighbors"].reverse()
    for neighbor in witness["neighbors"]:
        neighbor["later_track"] = neighbor["earlier_track"]
    assert verifier.recover_fragments(current, {1, 2, 3, 4}) == []
    change, = verifier.recover_fragments(current, {2, 3, 4})
    assert change["status"] == "confirmed"
    assert verifier.extra == {(1, 4)}
    assert not verifier.active
    verifier.active.add((1, 5))
    retired, additions = verifier.dense_changes(current, None, {2, 3, 4})
    assert retired == [{"status": "withdrawn", "earlier_track": 1, "later_track": 4}]
    assert not additions
    assert not verifier.extra


def test_dense_recovery_ignores_featureless_images_and_withdraws_coobserved_tracks():
    import cv2
    from observation_places import low_contrast_features
    from observation_revisits import RevisitVerifier

    gray = np.zeros((120, 160), dtype=np.uint8)
    assert low_contrast_features(gray, cv2.SIFT_create()) is None
    verifier = RevisitVerifier(dense=True)
    verifier.extra.add((1, 2))
    changes = verifier.update(50, gray, None, {1, 2}, {})
    assert changes == [{"status": "withdrawn", "earlier_track": 1, "later_track": 2}]
    assert not verifier.extra

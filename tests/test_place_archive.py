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

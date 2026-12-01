from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from complete_public_gaps import fill_public_gaps


def cloud(size):
    fields = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    fields += [(k, "i4") for k in ("semantic_id", "instance_id", "benchmark_semantic_id",
                                     "benchmark_instance_id", "native_source_semantic_id", "native_source_instance_id")]
    return np.zeros(size, dtype=fields)


def test_an_open_name_fills_an_unnamed_neighbor_without_changing_a_published_name():
    points = cloud(5)
    points["x"] = [0, .01, .02, .013, .24]
    points["semantic_id"] = [32, 32, 32, 0, 3]
    points["instance_id"] = [41, 41, 41, 0, 7]
    definitions = {"0": "unknown", "3": "cabinet", "32": "red toolbox"}
    out, audit = fill_public_gaps(points, definitions, {"0": "unknown"})
    assert out["index"].tolist() == [3]
    assert out["label_id"].tolist() == [32] and out["instance_id"].tolist() == [41]
    assert audit["from_local_neighbors"] == 1


def test_registered_object_has_to_own_two_thirds_including_the_gaps():
    points = cloud(15)
    points["x"] = np.arange(15)
    points["semantic_id"][:10] = 3
    points["instance_id"][:10] = 8
    points["benchmark_semantic_id"] = 3
    points["benchmark_instance_id"] = 8
    defs = {"0": "unlabeled", "3": "cabinet"}
    out, stats = fill_public_gaps(points, defs, {"0":"unknown"})
    assert out["index"].tolist() == list(range(10,15))
    assert stats["from_registered_objects"] == 5
    points["semantic_id"][9] = 0
    assert not len(fill_public_gaps(points, defs, {"0":"unknown"})[0]["index"])


def test_door_cannot_propagate_across_an_unnamed_strip():
    points = cloud(5)
    points["semantic_id"][:4] = 8
    points["instance_id"][:4] = 19
    points["benchmark_semantic_id"] = 8
    points["benchmark_instance_id"] = 19
    out, _ = fill_public_gaps(points, {"0":"unknown","8":"door"}, {"0":"unknown"})
    assert not len(out["index"])

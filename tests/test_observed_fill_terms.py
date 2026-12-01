from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import observed_fill_terms as observed


class FakeSensor:
    def close(self):
        pass


def test_observed_words_protect_named_objects_and_require_an_owner_to_replace_a_plane(monkeypatch):
    fields = [(k, "f4") for k in "xyz"] + [(k, "i4") for k in ("semantic_id", "instance_id")]
    vertices = np.zeros(7, dtype=fields)
    vertices["x"] = [0, .01, .02, .011, .015, .018, 2.]
    vertices["semantic_id"] = [30, 30, 30, 0, 1, 7, 1]
    vertices["instance_id"] = [9, 9, 9, 0, 0, 15, 0]
    keys = {"0": "unknown", "1": "wall", "7": "cabinet", "30": "open book"}
    monkeypatch.setattr(observed, "read", lambda p: {"scene": "room", "sequence_id": "room"})
    monkeypatch.setattr(observed, "estimated_poses", lambda p: ({}, {}))
    monkeypatch.setattr(observed, "AlignedSensor", lambda p: FakeSensor())
    def terms(v, classes, indices, **kw):
        return np.array(["new free word", "open book", "open book", "person"]), indices, {"measured": 4, "repeated": 4}
    monkeypatch.setattr(observed, "observed_fill_terms", terms)
    layer, labels, stats = observed.complete_observed_gaps(
        vertices, vertices, keys, np.array([3, 4, 5, 6]), bank=Path("."), sensor=None,
        trajectory=Path("trajectory"), primary=Path("primary"), secondary=None,
    )
    assert layer["index"].tolist() == [3, 4]
    assert [labels[int(k)] for k in layer["label_id"]] == ["new free word", "open book"]
    assert layer["instance_id"].tolist() == [0, 9]
    assert stats["withheld_existing_names"] == 2
    assert "person" not in labels.values()


def test_absent_object_bank_preserves_every_label():
    keys = {0: "unknown"}
    layer, labels, stats = observed.complete_observed_gaps(
        None, None, keys, np.arange(4), bank=None, sensor=None,
        trajectory=None, primary=None, secondary=None,
    )
    assert not len(layer["index"]) and labels == keys and stats["changed"] == 0

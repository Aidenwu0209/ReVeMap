from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

spec = spec_from_file_location(
    "observed_color_guard",
    Path(__file__).resolve().parents[1] / "tools/observed_color_guard.py",
)
guard = module_from_spec(spec)
spec.loader.exec_module(guard)


def test_color_vote_requires_distinct_frames_and_a_distinctive_color():
    def row(frame, label):
        return {
            "frame_id": frame,
            "label": label,
            "executed": True,
            "valid": True,
            "candidate_instance_id": 18,
            "sam_class_id": 7,
            "visible_points": 400,
            "projected_instance_share": 0.9,
        }

    records = {"instance_id": 18, "evidence": [row(0, "green curtain")] * 3}
    assert guard.color_evidence(records, "curtain", 7) is None
    records["evidence"] = [row(i, "white curtain") for i in [0, 5, 10]]
    assert guard.color_evidence(records, "curtain", 7) is None
    records["evidence"] = [row(i, "green curtain") for i in [0, 5, 10]]
    assert guard.color_evidence(records, "curtain", 7)[:2] == ("green", {0, 5, 10})


def test_continuity_reuses_certified_id_without_overwriting_color_decision(monkeypatch):
    def color(*args):
        audit = [
            {
                "native_instance": 18,
                "tight_instance": 91,
                "category": "curtain",
                "direct_points": 120,
            },
            {
                "native_instance": 19,
                "tight_instance": 92,
                "category": "curtain",
                "direct_points": 0,
            },
        ]
        return np.array([5, 7]), np.array([14, 14]), np.array([91, 92]), audit

    def surface(native, tight, nc, tc, records, sensor, trajectory):
        assert [r["instance_id"] for r in records] == [18]
        return (
            np.array([2, 7]),
            np.array([14, 14]),
            np.array([23, 23]),
            [{"native_instance": 18, "tight_instance": 23, "category": "curtain"}],
        )

    monkeypatch.setattr(guard, "color_confirmed", color)
    monkeypatch.setattr(guard, "surface_continuity", surface)
    idx, sem, ids, _ = guard.predict(
        None, None, {}, {}, [{"instance_id": 18}, {"instance_id": 19}], None, None
    )
    np.testing.assert_array_equal(idx, [2, 5, 7])
    np.testing.assert_array_equal(sem, [14, 14, 14])
    np.testing.assert_array_equal(ids, [91, 91, 92])

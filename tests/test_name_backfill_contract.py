"""File and voting contracts for the CPU name backfill stage."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from pose_pipeline.semantic_runtime import backfill, common
from pose_pipeline.semantic_runtime.common import read, write


@pytest.fixture
def arm(tmp_path):
    fused = tmp_path / "fused"
    fused.mkdir()
    np.savez(
        fused / "map_labels.npz",
        instance=np.repeat([7, 3, 0, -1], [40, 40, 20, 1]),
        semantic=np.repeat([9, 2, 5, 0], [20, 20, 40, 21]),
    )
    return tmp_path


def projection(arm, frame, *masks):
    np.savez(
        arm / "fused" / f"projection_{frame:06}.npz",
        point_ids=np.concatenate(masks),
        mask_ids=np.repeat(np.arange(len(masks)), [len(mask) for mask in masks]),
    )


def response(arm, batch, *crops):
    write(
        arm / "semantic/vlm" / f"response_{batch}.json",
        {
            "completed_at": batch,
            "crops": [
                {"frame_id": f, "mask_id": mask, "label": name, "batch": batch}
                for f, mask, name in crops
            ],
        },
    )


def run(arm):
    backfill.main(SimpleNamespace(arm_root=arm))
    fused = arm / "fused"
    return read(fused / "instance_names.json"), read(fused / "NAME_REJECTIONS.json")


def test_crop_thresholds_and_first_projected_owner_on_tie(arm):
    projection(
        arm,
        8,
        np.r_[0:39, 40, 80:100],  # exactly 65%, including background
        np.r_[0:38, 40:42, 80:100],
        np.arange(29),
        np.r_[0:30, 40:70],  # equal counts, instance 7 comes first
        np.arange(80, 101),  # no eligible instance
    )
    projection(arm, 2, np.arange(30))
    response(arm, 2, (2, 0, "vase"), (2, 0, "unknown"))
    response(arm, 1, *((8, i, "vase") for i in range(6)))
    objects, rejected = run(arm)
    assert [obj["instance_id"] for obj in objects] == [3, 7]
    winner = objects[1]
    assert winner["semantic_id"] == 2  # tied point classes, lowest class wins
    assert winner["point_count"] == 40
    assert winner["vlm_name"] == "vase"
    assert winner["support_frames"] == [2, 8]
    assert winner["evidence"][0] == {
        "frame_id": 8,
        "mask_id": 0,
        "label": "vase",
        "batch": 1,
        "candidate_instance_id": 7,
        "projected_instance_share": 0.65,
        "visible_points": 60,
        "model_completed_at": 1,
    }
    assert [crop["frame_id"] for crop in winner["evidence"]] == [8, 2]
    assert [(r["frame_id"], r["mask_id"]) for r in rejected] == [
        (8, 1),
        (8, 2),
        (8, 3),
        (2, 0),
    ]
    assert rejected[2]["candidate_instance_id"] == 7
    assert rejected[3]["label"] == "unknown"


@pytest.mark.parametrize(
    ("votes", "name", "support"),
    [
        ([(3, "cup"), (3, "cup")], "unknown", []),
        ([(1, "cup"), (2, "cup"), (2, "jug"), (3, "jug")], "unknown", []),
        ([(5, "jug"), (2, "cup"), (2, "cup"), (2, "jug")], "jug", [2, 5]),
    ],
)
def test_multiple_crops_count_once_per_frame_and_label(arm, votes, name, support):
    for frame, _ in votes:
        projection(arm, frame, np.arange(40, 80))
    response(arm, 1, *((f, 0, label) for f, label in votes))
    objects, rejected = run(arm)
    assert not rejected
    assert objects[0]["vlm_name"] == name
    assert objects[0]["support_frames"] == support
    assert [row["label"] for row in objects[0]["evidence"]] == [v[1] for v in votes]


def test_missing_vlm_preserves_instances_and_completion_events(arm, monkeypatch):
    clock = SimpleNamespace(monotonic=iter(range(100, 105)).__next__)
    monkeypatch.setattr(backfill, "time", clock)
    monkeypatch.setattr(common, "time", clock)
    objects, rejected = run(arm)
    assert not rejected
    assert [(r["instance_id"], r["semantic_id"]) for r in objects] == [(3, 5), (7, 2)]
    for row in objects:
        assert row["vlm_name"] == "unknown"
        assert row["evidence"] == row["support_frames"] == []
        assert row["assignment_scope"] == (
            "multiview naming metadata; original semantic_id retained, "
            "no new SAM3 text grounding or geometry change"
        )
    assert read(arm / "fused/NAME_COMPLETE.json") == {
        "seconds": 2,
        "completed_at": 103,
        "named_instances": 0,
        "total_instances": 2,
    }
    pid = os.getpid()
    lines = (arm / f"events_{pid}.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"event": "name_backfill_start", "monotonic": 101, "pid": pid},
        {"event": "name_backfill_complete", "monotonic": 104, "pid": pid, "named": 0},
    ]

"""Regression cases for reusing one RGB-D stream across physical-ID reviews."""

import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dense_mask_ownership import OwnershipReview, collapse_group
from registered_mask_association import capture_counts


@pytest.mark.parametrize("workers", [1, 3])
def test_independent_views_keep_open_names_and_follow_merged_owner(workers):
    class Camera:
        k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]])
        color_valid = np.ones((8, 64), bool)
        reads = 0

        def depth(self, frame):
            self.reads += 1
            return np.full((8, 64), 1000, "u2")

        def color(self, frame):
            return np.zeros((8, 64, 3), "u1")

        def align_mask(self, mask, score):
            return mask, score

    def masks(frame):
        mask = np.ones((8, 64), "i4")
        return dict(local_instance=mask, semantic=mask, confidence=mask.astype("f4"))

    fields = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    fields.extend([(k, "i4") for k in ("semantic_id", "instance_id")])
    points = np.zeros(22, fields)
    points["x"] = np.arange(-10, 12) * 0.01
    points["z"] = 1
    points["semantic_id"] = 37
    points["instance_id"][:20] = 51
    points["semantic_id"][-1] = 406
    xyz = np.column_stack([points[k] for k in "xyz"])
    camera = Camera()
    classes = {"37": "industrial light", "406": "mounting bolt"}
    poses = {f: np.eye(4) for f in range(3)}
    poses[2][0, 3] = 0.13
    for frames in ([0, 1], [0, 1, 2]):
        branches = [(0, len(points), poses)]
        ids = points["instance_id"].copy()
        ids[ids == 51] = 44
        with closing(
            OwnershipReview(points, classes, xyz, branches, camera, workers)
        ) as review:
            capture_counts(
                points,
                points["instance_id"],
                classes,
                {"1": "industrial light"},
                xyz,
                branches,
                camera,
                frames,
                masks,
                review=review,
            )
            review.finish(points, ids, [dict(word=37, source=51, target=44)])
        assert ids[-2] == (44 if len(frames) == 3 else 0)
        assert ids[-1] == 0
    assert camera.reads == 5
    assert points["instance_id"][-2] == 0


def test_conflicting_projections_in_one_camera_group_abstain():
    seen = np.array([4, 7])
    first = np.array([[4, 8, 90], [7, 8, 90]])
    second = np.array([[4, 9, 90], [7, 8, 90]])
    _, result = collapse_group([(seen, [first]), (seen, [second])])
    assert result.tolist() == [[7, 8, 90]]

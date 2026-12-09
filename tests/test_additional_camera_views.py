import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from collect_additional_rgb_views import select


def test_view_selection_excludes_previous_and_review_neighbours():
    poses = {}
    for frame in range(36):
        pose = np.eye(4)
        pose[0, 3] = frame * 0.2
        poses[frame] = pose
    chosen = select(poses, {0, 4, 35}, {18}, 8)
    assert len(chosen) == len(set(chosen)) == 8
    assert not set(chosen) & ({0, 4, 35} | set(range(15, 22)))
    assert chosen == select(dict(reversed(list(poses.items()))), [35, 4, 0], [18], 8)


def test_coincident_positions_are_capped_and_account_for_view_direction():
    poses = {i: np.eye(4) for i in range(70)}
    poses[63] = np.diag([-1.0, 1.0, -1.0, 1.0])
    chosen = select(poses, [0], [], 45)
    assert 63 in chosen and len(chosen) == 18
    assert select({0: np.eye(4)}, [], [0], 1) == []
    with pytest.raises(ValueError):
        select(poses, [], [], 0)

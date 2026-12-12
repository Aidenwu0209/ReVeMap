import json
import hashlib

import pytest

from revemap.temporal_memory import SCHEMA, load_memory, query_at


def test_layout_relations_and_revisits_are_causal(tmp_path):
    def row(frame, tracks):
        return dict(
            frame_id=frame,
            timestamp_us=None,
            sampled=True,
            updates=[
                dict(
                    track_id=i,
                    visibility="visible_now",
                    location=dict(xyz_m=None),
                    reason="observed",
                    last_seen=dict(
                        frame_id=frame, timestamp_us=None, bbox_xyxy=[1, 1, 2, 2]
                    ),
                )
                for i in tracks
            ],
        )

    rows = [row(0, [1, 2]), row(5, []), row(40, [3, 2]), row(42, [1, 3])]
    rows[0]["same_tier_left_of"] = [dict(left=1, right=2, depth_difference_m=0.2)]
    witness = dict(
        earlier_frame=0,
        later_frame=40,
        earlier_anchor=2,
        later_anchor=2,
        forward=0.95,
        reverse=0.91,
        pose_inliers=20,
    )
    rows[2]["revisits"] = [
        dict(
            earlier_track=1,
            later_track=3,
            status="confirmed",
            method="reciprocal_layout",
            witnesses=[witness],
        )
    ]
    rows[3]["revisits"] = [dict(earlier_track=1, later_track=3, status="withdrawn")]
    context = {
        k: "a" * 64
        for k in ("sensor_sha256", "observation_sha256", "observed_map_sha256")
    }
    m = dict(
        schema=SCHEMA,
        query="pale green rectangular container",
        scene="test",
        context=context,
        frames=rows,
    )

    def checked():
        path = tmp_path / "memory.json"
        path.write_text(json.dumps(m))
        seal = dict(
            scene=m["scene"],
            query=m["query"],
            **context,
            memory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        (tmp_path / "result.json").write_text(json.dumps(seal))
        return load_memory(
            path, scene="test", observed_map_sha256=context["observed_map_sha256"]
        )

    memory = checked()

    def at(f, i=1):
        return query_at(memory, frame_id=f, track_id=i)["objects"][0]

    assert at(0)["last_same_tier_relations"]["current"]
    assert at(0, 2)["last_same_tier_relations"]["edges"][0]["relation"] == "right_of"
    assert not at(5)["last_same_tier_relations"]["current"]
    assert "revisit_evidence" not in at(5)
    assert at(40)["revisit_evidence"][0]["linked_track_id"] == 3
    assert "revisit_evidence" not in at(42)
    witness["reverse"] = 0.60
    with pytest.raises(ValueError, match="layout revisit"):
        checked()
    witness["reverse"] = 0.91
    witness["support_frame"] = 42
    with pytest.raises(ValueError, match="layout revisit"):
        checked()
    rows[0]["same_tier_left_of"][0]["right"] = 3
    with pytest.raises(ValueError, match="Same-tier"):
        checked()

import hashlib
import json

import pytest

from revemap.temporal_memory import SCHEMA, evidence_image, load_memory, query_at


def example(tmp_path):
    h = "a" * 64
    context = {
        k: h for k in ("sensor_sha256", "observation_sha256", "observed_map_sha256")
    }
    seen = dict(frame_id=1, timestamp_us=200, bbox_xyxy=[2, 2, 11, 15])
    loc = dict(status="image_only", xyz_m=None, coordinate_frame=None)
    direct = dict(
        track_id=1,
        last_seen=seen,
        visibility="visible_now",
        reason="observed",
        location=loc,
    )
    held = dict(direct, visibility="last_seen", reason="possible_occlusion")
    rows = [
        dict(frame_id=0, timestamp_us=100, sampled=True, updates=[]),
        dict(frame_id=1, timestamp_us=200, sampled=True, updates=[direct]),
        dict(frame_id=2, timestamp_us=300, sampled=False, updates=[held]),
        dict(
            frame_id=3,
            timestamp_us=400,
            sampled=True,
            updates=[
                dict(
                    direct,
                    track_id=2,
                    last_seen=dict(seen, frame_id=3, timestamp_us=400),
                )
            ],
        ),
    ]
    data = dict(
        schema=SCHEMA,
        scene="room",
        query="bicycle saddle",
        context=context,
        frames=rows,
    )
    path = tmp_path / "memory.json"
    path.write_text(json.dumps(data))
    seal = dict(
        scene="room",
        query="bicycle saddle",
        **context,
        memory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (tmp_path / "result.json").write_text(json.dumps(seal))
    return path, seal


def test_as_of_and_missing_time_never_borrow_later_observations(tmp_path):
    path, seal = example(tmp_path)
    m = load_memory(path, scene="room", observed_map_sha256=seal["observed_map_sha256"])
    assert query_at(m, frame_id=0)["objects"] == []
    assert query_at(m, timestamp_us=199)["objects"] == []
    direct = query_at(m, timestamp_us=200)["objects"]
    assert len(direct) == 1 and direct[0]["visibility"] == "visible_now"
    assert query_at(m, timestamp_us=201)["objects"][0]["visibility"] == "last_seen"
    assert query_at(m, frame_id=2)["objects"][0]["reason"] == "possible_occlusion"
    assert query_at(m, frame_id=3)["objects"][1]["track_id"] == 2
    direct[0]["history"].clear()
    assert query_at(m, frame_id=1)["objects"][0]["history"]


def test_wrong_room_hash_tampering_and_unlisted_frame_image(tmp_path):
    path, seal = example(tmp_path)
    h = seal["observed_map_sha256"]
    with pytest.raises(ValueError):
        load_memory(path, scene="other-room", observed_map_sha256=h)
    with pytest.raises(ValueError):
        load_memory(path, scene="room", observed_map_sha256="b" * 64)
    assert evidence_image(path, 0, scene="room", observed_map_sha256=h) is None
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        load_memory(path, scene="room", observed_map_sha256=h)


def test_reader_rejects_current_state_with_future_frame_even_if_resealed(tmp_path):
    path, seal = example(tmp_path)
    data = json.loads(path.read_bytes())
    data["frames"][1]["updates"][0]["last_seen"]["frame_id"] = 3
    path.write_text(json.dumps(data))
    seal["memory_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "result.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError):
        load_memory(path, scene="room", observed_map_sha256=seal["observed_map_sha256"])


def test_depth_changes_describe_the_historical_ray(monkeypatch):
    from pathlib import Path
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from build_object_memory import absent_evidence, temporal_reason

    track = dict(
        epoch=0,
        anchor=np.array([0.0, 0.0, 2.0]),
        span=0.1,
        verified=True,
        conflicts=0,
        disputed=False,
    )
    intrinsics = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]])
    observed_states = []
    for mm in [2000, 1000, 3000, 3000]:
        depth = np.full((64, 64), mm, np.uint16)
        reason, evidence = absent_evidence(track, 0, np.eye(4), intrinsics, depth, True)
        assert evidence["expected_depth_m"] == 2.0
        assert evidence["measured_p80_m"] == mm / 1000
        observed_states.append(temporal_reason(track, reason))
    assert observed_states == [
        "not_reobserved",
        "possible_occlusion",
        "possible_depth_conflict",
        "position_conflict",
    ]
    assert track["disputed"]

def test_recent_and_track_queries_only_use_observations_through_the_frame(tmp_path):
    path, seal = example(tmp_path)
    memory = load_memory(path, scene="room", observed_map_sha256=seal["observed_map_sha256"])
    assert query_at(memory, frame_id=1, track_id=2)["objects"] == []
    assert [r["track_id"] for r in query_at(memory, frame_id=3, recent_first=True)["objects"]] == [2, 1]
    old = query_at(memory, frame_id=3, track_id=1)["objects"]
    assert len(old) == 1 and old[0]["visibility"] == "last_seen"
    assert old[0]["last_seen"]["frame_id"] == 1
    with pytest.raises(ValueError, match="positive"):
        query_at(memory, frame_id=3, track_id=0)

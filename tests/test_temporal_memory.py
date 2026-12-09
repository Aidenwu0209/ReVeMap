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


def test_revisits_are_visible_only_after_confirmation_until_withdrawal(tmp_path):
    path, seal = example(tmp_path)
    m = json.loads(path.read_bytes())
    source = m["frames"][1]["updates"][0]
    m["frames"] = []
    for frame, tracks in [(1, [1]), (6, [1]), (22, [2]), (28, [2]), (31, [1, 2])]:
        updates = [dict(source, track_id=i, last_seen=dict(source["last_seen"],
                        frame_id=frame, timestamp_us=frame * 100)) for i in tracks]
        m["frames"].append(dict(frame_id=frame, timestamp_us=frame*100, sampled=True, updates=updates))
    witnesses = [dict(earlier_frame=1, later_frame=22, forward=0.96, reverse=0.95, pose_inliers=26),
                 dict(earlier_frame=6, later_frame=28, forward=0.92, reverse=0.94, pose_inliers=30)]
    m["frames"][3]["revisits"] = [dict(status="confirmed", earlier_track=1, later_track=2, witnesses=witnesses)]
    m["frames"][4]["revisits"] = [dict(status="withdrawn", earlier_track=1, later_track=2)]
    def reseal():
        path.write_text(json.dumps(m))
        seal["memory_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (tmp_path/"result.json").write_text(json.dumps(seal))
        return load_memory(path, scene="room", observed_map_sha256=seal["observed_map_sha256"])
    memory = reseal()
    def one(**kwargs):
        return query_at(memory, track_id=1, **kwargs)["objects"][0]
    assert "revisit_evidence" not in one(frame_id=22)
    assert one(timestamp_us=2800)["revisit_evidence"][0]["linked_last_seen"]["frame_id"] == 28
    assert "revisit_evidence" not in one(frame_id=31)
    m["frames"][3]["revisits"][0]["witnesses"][0]["earlier_frame"] = 31
    with pytest.raises(ValueError):
        reseal()



def test_registered_neighborhood_requires_two_real_neighbors_at_both_instants(tmp_path):
    path, seal = example(tmp_path)
    m = json.loads(path.read_text())
    first, second = m["frames"][1], m["frames"][3]
    for row, ids in ((first, [3, 4]), (second, [5, 6])):
        sample = row["updates"][0]
        row["updates"].extend(dict(sample, track_id=i) for i in ids)
    witness = dict(method="registered_neighborhood", earlier_frame=1, later_frame=3,
                   pose_inliers=36, forward=.96, reverse=.91,
                   neighbors=[dict(earlier_track=3, later_track=5, forward=.92, reverse=.95),
                              dict(earlier_track=4, later_track=6, forward=.98, reverse=.97)])
    event = dict(status="confirmed", method="registered_neighborhood", earlier_track=1,
                 later_track=2, witnesses=[witness])
    second["revisits"] = [event]

    def read_sealed():
        path.write_text(json.dumps(m))
        seal["memory_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (tmp_path / "result.json").write_text(json.dumps(seal))
        return load_memory(path, scene="room", observed_map_sha256=seal["observed_map_sha256"])

    loaded = read_sealed()
    away = query_at(loaded, frame_id=2, track_id=1)["objects"][0]
    returned = query_at(loaded, frame_id=3, track_id=1)["objects"][0]
    assert away["visibility"] == returned["visibility"] == "last_seen"
    assert "revisit_evidence" not in away
    assert returned["revisit_evidence"][0]["linked_last_seen"]["frame_id"] == 3
    witness["neighbors"][0]["earlier_track"] = 5
    with pytest.raises(ValueError, match="independent observed neighbors"):
        read_sealed()
    witness["neighbors"][0]["earlier_track"] = 4
    with pytest.raises(ValueError, match="independent observed neighbors"):
        read_sealed()
    event["method"] = witness["method"] = "registered_surface_features"
    witness.update(object_matches=7, context_matches=10)
    assert read_sealed()["scene"] == "room"
    witness["context_matches"] = 8
    with pytest.raises(ValueError, match="object or context"):
        read_sealed()

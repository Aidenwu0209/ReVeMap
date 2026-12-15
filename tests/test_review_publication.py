"""End-to-end publication from two small, aligned RGB-D frames."""

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from pose_pipeline.review_gui import Library
from pose_pipeline.scene_graph import build_from_artifacts
from revemap.temporal_memory import query_at

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from query_observed_names import select
from run_track_binding import digest, run


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def recording(root):
    size = 24
    matrix = np.eye(4, dtype="<f4").tobytes()
    color = bytes(size * size * 3)
    depth = zlib.compress(np.full((size, size), 1000, "<u2").tobytes())
    frame = matrix + struct.pack("<QQQQ", 0, 0, len(color), len(depth)) + color + depth
    (root / "room.sens").write_bytes(
        struct.pack("<IQ", 4, 0)
        + matrix * 4
        + struct.pack("<iiIIIIfQ", 0, 1, size, size, size, size, 1000.0, 2)
        + frame * 2
    )
    (root / "frames").mkdir()
    ledger = []
    mask = np.ones((size, size), "u2")
    for f in range(2):
        path = root / "frames" / f"{f:06d}.npz"
        np.savez(path, local_instance=mask, semantic=mask, confidence=mask.astype("f4"))
        ledger.append({"frame_id": f, "mask_sha256": digest(path)})
    write(root / "FRAMES.json", ledger)


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "original" / "room"
    root.mkdir(parents=True)
    recording(root)
    vertices = np.zeros(
        16,
        dtype=[(k, "f4") for k in "xyz"]
        + [(k, "u1") for k in ("red", "green", "blue")]
        + [
            (k, "i4")
            for k in (
                "semantic_id",
                "display_semantic_id",
                "instance_id",
                "grounded_name_id",
            )
        ]
        + [("naming_support", "f4")],
    )
    vertices["x"] = np.linspace(0, 0.04, len(vertices))
    vertices["z"] = vertices["semantic_id"] = vertices["display_semantic_id"] = 1
    vertices["instance_id"], vertices["grounded_name_id"] = 5, 2
    PlyData([PlyElement.describe(vertices, "vertex")], text=True).write(
        str(root / "map_labeled.ply")
    )
    write(root / "classes.json", {"0": "unknown", "1": "vase"})
    poses = [np.eye(4), np.eye(4)]
    np.savez(
        root / "registration.npz",
        registered=np.column_stack([vertices[k] for k in "xyz"]),
        frames=[0, 1],
        poses=poses,
        other_frames=[],
        other_poses=[],
    )
    fields = {
        "map": "map_labeled.ply",
        "classes": "classes.json",
        "native_classes": "classes.json",
        "sensor": "room.sens",
        "ledger": "FRAMES.json",
        "registration": "registration.npz",
    }
    cfg = {
        k: {"path": name, "sha256": digest(root / name)} for k, name in fields.items()
    }
    write(root / "manifest.json", dict(cfg, measured_count=len(vertices)))
    write(
        root / "grounded_names.json",
        [
            {
                "id": 2,
                "term": "blue vessel",
                "witnesses": [{"frame_id": 0}, {"frame_id": 1}],
            }
        ],
    )
    np.savez(
        root / "grounded_name_regions.npz",
        index=np.arange(len(vertices)),
        name_id=vertices["grounded_name_id"],
    )
    observations = root / "observations"
    observations.mkdir()
    for stream in ("primary", "secondary"):
        write(
            observations / f"{stream}_trajectory.json",
            {"poses": [{"T_world_camera_m": p.tolist()} for p in poses]},
        )
    np.savez(observations / "graph_regions.npz", old_instance_ids=[5])
    outputs = {
        p.relative_to(root).as_posix(): digest(p)
        for p in root.rglob("*")
        if p.is_file()
    }
    write(
        root / "result.json",
        {
            "status": "completed",
            "inputs": {"sensor": cfg["sensor"]["sha256"]},
            "outputs": outputs,
        },
    )
    return root, tmp_path / "reviewed" / "room"


@pytest.mark.parametrize("full", [False, True])
def test_review_graph_and_names_share_published_bytes(package, full):
    source, target = package
    stats = run(source / "manifest.json", target, full=full)
    assert (target / "receipt.json").read_text(encoding="utf8") == json.dumps(
        stats, indent=2
    )
    result = json.loads((target / "result.json").read_bytes())
    assert result["inputs"]["source_result"] == digest(source / "result.json")
    assert result["outputs"] == {
        p.relative_to(target).as_posix(): digest(p)
        for p in target.rglob("*")
        if p.is_file() and p.name != "result.json"
    }
    assert ("primary_poses.npz" in result["outputs"]) == full
    assert not (target / "observations/graph_regions.npz").exists()
    assert (target / "grounded_name_regions.npz").is_file()
    assert (target / "observations/secondary_trajectory.json").is_file()
    scene = next(iter(Library(target.parent).scenes.values()))
    assert scene.trajectory() == target / "observations/primary_trajectory.json"
    assert scene.files()[3] == target / "grounded_names.json"
    for graph in (scene.scene_graph(None), build_from_artifacts(target)):
        assert graph["nodes"][0]["name"] == "blue vessel"
        assert graph["provenance"]["map_sha256"] == stats["map_sha256"]
    assert select(target, "blue vessel")[1]["grounded_name_points"] == 16
    write(target / "grounded_names.json", [])
    with pytest.raises(ValueError, match="receipt"):
        scene.files()
    with pytest.raises(ValueError, match="digest"):
        scene.scene_graph(None)


def test_memory_cli_replays_source_query_and_attaches_only_to_reviewed_map(
    package, tmp_path
):
    source, target = package
    stats = run(source / "manifest.json", target, full=True)
    original = digest(source / "map_labeled.ply")
    assert stats["map_sha256"] != original
    query, output = tmp_path / "query", tmp_path / "memory"
    query.mkdir()
    mask = np.ones((24, 24), "u1")
    sample = query / "mask.npz"
    np.savez(sample, shape=mask.shape, masks=[np.packbits(mask)], scores=[0.9])
    term = "blue vessel"
    index = query / "observations.json"
    write(
        index,
        {
            "query": term,
            "frames": [
                {
                    "frame_id": 0,
                    "detections": 1,
                    "file": sample.name,
                    "sha256": digest(sample),
                }
            ],
        },
    )
    write(
        query / "result.json",
        {
            "scene": source.name,
            "query": term,
            "observed_map_sha256": original,
            "observation_sha256": digest(index),
        },
    )
    subprocess.run(
        [
            sys.executable,
            TOOLS / "build_object_memory.py",
            "--query-directory",
            query,
            "--sensor",
            source / "room.sens",
            "--source-map",
            source,
            "--map",
            target,
            "--output",
            output,
        ],
        check=True,
    )
    record = json.loads((output / "result.json").read_bytes())
    assert record["observed_map_sha256"] == stats["map_sha256"]
    binding = record["map_replay_binding"]
    assert binding["equal_xyz_rgb_vertices"] == 16
    assert binding["target_receipt_sha256"] == digest(target / "result.json")
    scene = next(iter(Library(target, memories=[output]).scenes.values()))
    timeline = scene.memories[term][1]
    assert query_at(timeline, frame_id=0)["objects"][0]["visibility"] == "visible_now"
    assert query_at(timeline, frame_id=1)["objects"][0]["visibility"] == "last_seen"
    with pytest.raises(ValueError, match="another scene, map or query"):
        Library(source, memories=[output])


@pytest.mark.parametrize("missing", ["result.json", "grounded_names.json"])
def test_standalone_review_never_invents_names(package, missing):
    source, target = package
    (source / missing).unlink()
    run(source / "manifest.json", target)
    scene = next(iter(Library(target).scenes.values()))
    assert scene.files()[3] is None
    assert not (target / "grounded_name_regions.npz").exists()
    node = scene.scene_graph(None)["nodes"][0]
    assert node["name"] is None and node["label"] == "vase"


@pytest.mark.parametrize(
    "unverified", ["map_labeled.ply", "classes.json", "grounded_names.json"]
)
def test_unbound_names_are_not_republished(package, unverified):
    source, target = package
    record = source / "result.json"
    published = json.loads(record.read_bytes())
    del published["outputs"][unverified]
    write(record, published)
    run(source / "manifest.json", target)
    assert not (target / "grounded_names.json").exists()
    assert not (target / "grounded_name_regions.npz").exists()


def test_evidence_from_different_recording_is_rejected(package):
    source, target = package
    record = source / "result.json"
    published = json.loads(record.read_bytes())
    published["inputs"]["sensor"] = "f" * 64
    write(record, published)
    with pytest.raises(ValueError, match="different sensors"):
        run(source / "manifest.json", target)
    assert not target.exists()


@pytest.mark.parametrize(
    "name",
    [
        "grounded_names.json",
        "grounded_name_regions.npz",
        "observations/primary_trajectory.json",
    ],
)
def test_tampered_evidence_does_not_publish_partial_map(package, name):
    source, target = package
    (source / name).write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        run(source / "manifest.json", target)
    assert not target.exists()

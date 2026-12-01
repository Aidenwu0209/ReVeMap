import hashlib
import io
import json

import numpy as np
from plyfile import PlyData, PlyElement
import pytest

from pose_pipeline.live_objects import object_bundle, export_vertices, preview_budget
from pose_pipeline.review_gui import Library


def small_map(root):
    root.mkdir()
    cloud = np.zeros(257, dtype=[(f, "f4") for f in "xyz"] +
                     [(f, "u1") for f in ("red", "green", "blue")] +
                     [(f, "i4") for f in ("semantic_id", "instance_id")])
    cloud["x"] = np.arange(len(cloud))
    cloud["semantic_id"], cloud["instance_id"], cloud["green"] = 1, 10, 255
    cloud["semantic_id"][100], cloud["instance_id"][100] = 63, 14
    PlyData([PlyElement.describe(cloud, "vertex")]).write(str(root / "map_labeled.ply"))
    (root / "classes.json").write_text(json.dumps({"0": "unknown", "1": "wall", "63": "茶叶罐"}, ensure_ascii=False), encoding="utf-8")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in ("classes.json", "map_labeled.ply")}
    (root / "result.json").write_text(json.dumps({"status": "completed", "outputs": hashes}), encoding="utf-8")
    return root


def test_native_preview_keeps_rare_open_names_and_full_exports(tmp_path):
    source = small_map(tmp_path / "开放地图")
    library = Library(tmp_path)
    scene = next(iter(library.scenes.values()))
    files = scene.files()
    bounded = object_bundle(files, 9)
    assert bounded["data"].shape == (9, 8)
    assert bounded["catalog"]["points"] == 257
    assert bounded["catalog"]["classes"][1]["semantic_name"] == "茶叶罐"
    assert 14 in bounded["data"][:, 7]
    assert np.all(bounded["data"][:, 4] == 1)
    assert object_bundle(files, None)["data"].shape == (257, 8)
    assert len(PlyData.read(io.BytesIO(export_vertices(files[0], "instance", "10")))["vertex"]) == 256
    with pytest.raises(ValueError, match="Invalid point preview"):
        preview_budget({"max_points":["-1"]})
    with pytest.raises(ValueError, match="Unknown map"):
        library.session_view("../" + source.name)


def test_map_change_and_corrupted_class_table_are_rejected(tmp_path):
    root = small_map(tmp_path / "map")
    scene = next(iter(Library(root).scenes.values()))
    original = scene.scene_context()
    (root / "classes.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt"):
        scene.scene_context()
    receipt = json.loads((root / "result.json").read_bytes())
    receipt["outputs"]["classes.json"] = hashlib.sha256(b"{}").hexdigest()
    (root / "result.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert original != scene.scene_context()



def test_repeated_queries_use_the_same_validated_graph_until_source_changes(tmp_path):
    root = small_map(tmp_path / "map")
    scene = next(iter(Library(root).scenes.values()))
    graph = scene.scene_graph(None)
    assert graph["nodes"] and scene.scene_graph(None) is graph
    (root / "classes.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt"):
        scene.scene_graph(None)

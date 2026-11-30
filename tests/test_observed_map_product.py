import json
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import observed_map_product as product
from export_semantic_view import export
from observed_semantic_surface import mask_rows, source_rows
from query_observed_names import select


D = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
D += [(k, "i4") for k in ("semantic_id", "instance_id")]


def cloud():
    mesh = np.zeros(3, D)
    mesh["x"] = [0.0, 0.01, 0.02]
    mesh["red"] = [10, 11, 11]
    mesh["semantic_id"] = [1, 1, 2]
    mesh["instance_id"] = [0, 0, 6]
    return mesh


def test_source_identity_survives_nonrigid_geometry_but_checks_rgb():
    output = cloud()
    native = output[:2].copy()
    native["x"] = [0.25, 2.0]
    native["instance_id"] = 5
    assert source_rows(native, output).tolist() == [0, 1, 1]
    native["red"][1] += 1
    with pytest.raises(ValueError, match="RGB lineage"):
        source_rows(native, output)


def test_source_receipt_rejects_different_masks_even_if_pixels_match(tmp_path):
    source = tmp_path / "source.json"
    row = dict(frame_id=7, mask_sha256="a", color_sha256="b", depth_sha256="c")
    source.write_text(json.dumps([row]))
    (tmp_path / "FRAMES.json").write_text(json.dumps([dict(row, mask_sha256="x")]))
    with pytest.raises(ValueError, match="Mask output"):
        mask_rows(tmp_path, source)


def test_root_ply_archive_and_queries_match_the_selected_physical_layer(
    tmp_path, monkeypatch
):
    native = tmp_path / "native"
    out = tmp_path / "out"
    native.mkdir()
    out.mkdir()
    (native / "trajectory.json").write_text("[]")
    (native / "names.json").write_text("[]")
    base = cloud()
    original = base[:2].copy()
    original["semantic_id"] = 3
    original["instance_id"] = 7
    classes = {1: "wall", 2: "chair", 3: "camera"}
    overlay = dict(
        index=np.array([0, 2]),
        label_id=np.array([3, 2]),
        instance_id=np.array([20, 21]),
        object_id=np.array([7, 0]),
    )
    monkeypatch.setattr(
        product, "repair", lambda *args, **kwargs: (overlay, classes, {"changed": 1})
    )
    product.write_default(
        out,
        native,
        original,
        base,
        {"3": "camera"},
        {"1": "wall", "2": "chair"},
        [],
        tmp_path / "unused_sensor",
        None,
        None,
        None,
        None,
    )
    v = PlyData.read(out / "map_labeled.ply")["vertex"].data
    assert v["semantic_id"].tolist() == [3, 1, 2]
    assert v["instance_id"].tolist() == [20, 0, 21]
    assert v["benchmark_instance_id"].tolist() == [0, 0, 6]
    assert v["native_source_instance_id"].tolist() == [7, 7, 0]
    assert v["native_source_semantic_id"].tolist() == [3, 3, -1]
    assert v["native_object_id"].tolist() == [7, 0, 0]
    assert np.array_equal(v["red"], base["red"])
    assert json.loads((out / "classes.json").read_bytes())["3"] == "camera"
    with np.load(out / "panoptic.npz") as z:
        assert np.array_equal(z["semantic"] + 1, v["semantic_id"])
        assert np.array_equal(z["instance"], v["instance_id"])
    export(out, out / "closed.ply", "benchmark")
    export(out, out / "source.ply", "native")
    source_points = PlyData.read(out / "source.ply")["vertex"]
    assert source_points["semantic_id"].tolist() == [3, 3]
    assert source_points["instance_id"].tolist() == [7, 7]
    assert np.array_equal(
        PlyData.read(out / "closed.ply")["vertex"]["instance_id"], base["instance_id"]
    )
    (out / "grounded_names.json").write_text(json.dumps([{"id": 1, "term": "camera"}]))
    np.savez_compressed(
        out / "grounded_name_regions.npz", index=[0, 1], name_id=[1, 1], support=[2, 4]
    )
    selected, counts = select(out, "Camera")
    assert len(selected) == 2 and counts["total_distinct_points"] == 2
    assert counts["visible_class_points"] == 1 and counts["grounded_name_points"] == 2


def test_later_independent_evidence_can_replace_a_previous_surface_assignment():
    base = cloud()

    def layer(ix, lab, owner):
        return dict(
            index=np.array(ix),
            label_id=np.array(lab),
            instance_id=np.array(owner),
            object_id=np.array(owner),
        )

    combined = product.combine_layers(
        base, layer([0, 2], [3, 3], [6, 7]), layer([0, 1], [4, 5], [0, 10])
    )
    assert combined["index"].tolist() == [0, 1, 2]
    assert combined["label_id"].tolist() == [4, 5, 3]
    assert combined["object_id"].tolist() == [0, 10, 7]

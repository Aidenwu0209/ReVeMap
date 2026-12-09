"""Regressions for the CPU graph review on a literal open vocabulary."""

import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from graph_gate import forest_scores
from run_segment_graph_review import (
    checked,
    consistent_owners,
    forest_bank,
    read_node_evidence,
    restore_open_terms,
)
from segment_fusion import geometric_segments


def test_preserve_literal_open_alias_and_grounded_owner():
    classes = {
        "0": "unknown",
        "1": "refridgerator",
        "2": "refrigerator",
        "3": "chair",
        "4": "wall",
    }
    native = {"1": "refridgerator", "2": "chair", "3": "wall"}
    vertices = np.array(
        [(2, 0, 0), (3, 7, 33), (3, 0, 0), (2, 0, 0)],
        dtype=[
            ("semantic_id", "i4"),
            ("instance_id", "i4"),
            ("grounded_name_id", "i4"),
        ],
    )
    proposed_words = np.array([1, 4, 4, 2])
    proposed_owners = np.array([19, 11, 0, 7])
    restore_open_terms(vertices, classes, native, proposed_words, proposed_owners)
    np.testing.assert_array_equal(proposed_words, [2, 3, 4, 2])
    np.testing.assert_array_equal(proposed_owners, [0, 7, 0, 7])


def test_camera_and_surface_owners_respect_doors_and_disagreements():
    classes = {"0": "unknown", "1": "door", "2": "chair", "3": "table"}
    old_words = np.array([1, 2, 2, 2, 2])
    old_ids = np.array([0, 0, 0, 0, 31])
    geometry_ids = np.array([9, 9, 0, 0, 31])
    observed_ids = np.full(5, 12)
    observed_words = np.array([1, 2, 2, 3, 2])
    ids = consistent_owners(
        old_words,
        old_ids,
        old_words,
        geometry_ids,
        observed_words,
        observed_ids,
        classes,
    )
    np.testing.assert_array_equal(ids, [0, 9, 12, 0, 31])


def test_nearby_color_boundary_splits_geometric_patches():
    xyz = np.array([[0, 0, 0], [0.04, 0, 0], [0.08, 0, 0], [0.12, 0, 0]])
    rgb = np.array(
        [[30, 30, 30], [32, 31, 30], [190, 190, 190], [191, 192, 190]], dtype=float
    )
    node, graph = geometric_segments(xyz, rgb)
    assert node[0] == node[1] and node[2] == node[3] and node[1] != node[2]
    assert graph.nnz == 0


@pytest.mark.parametrize(
    "file_name", ["segment_graph_v1.zip", "segment_graph_no_nodes_v1.zip"]
)
def test_portable_models_select_an_unseen_physical_room(file_name):
    model = Path(__file__).resolve().parents[1] / "src/revemap/resources" / file_name
    with ZipFile(model) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    scene = next(iter(manifest["folds"]))
    room = scene.split("_")[0]
    forests, fold = forest_bank(model, room + "_99")
    assert fold == str(manifest["folds"][scene])
    assert all(s.split("_")[0] != room for s in manifest["models"][fold]["training"])
    assert len(forests) == 2
    for forest in forests:
        scores = forest_scores(forest, np.zeros((1, max(forest["feature"]) + 1)))
        assert scores.shape == (1,) and np.isfinite(scores[0])
    assert forest_bank(model, "orbbec_unseen_office")[1] == "all"


def test_mismatched_evidence_receipt_is_rejected(tmp_path):
    source = tmp_path / "observations.npz"
    source.write_bytes(b"another scene")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        checked(source, "0" * 64)


def test_checkpoint_is_optional_and_stale_sidecars_still_fail(tmp_path):
    metadata, net = read_node_evidence(None, {"map_sha256": "current"})
    assert metadata["output_sha256"] is None and not metadata["classes"]
    assert net["node_ids"].size == 0 and net["node_prob"].shape == (0, 0)
    path = tmp_path / "witness.json"
    path.write_text(json.dumps({"map_sha256": "previous", "classes_sha256": "words"}))
    with pytest.raises(ValueError, match="another map"):
        read_node_evidence(path, {"map_sha256": "current", "classes_sha256": "words"})

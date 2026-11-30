import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from lift_scene_objects import digest, protected
from recover_observed_objects import adjacent_to_instance
from locate_text_in_map import supported_rows
from overlapping_names import alias_groups, paired_masks, preserve_attributed_surfaces


def test_paired_surface_witness_preserves_separate_objects_and_glass(tmp_path):
    shape = (30, 64)
    masks = np.zeros((5, *shape), "u1")
    masks[:2, 3:26, 2:19] = 1
    masks[2, 3:26, 36:54] = 1
    masks[3, 3:26, 46:61] = 1
    masks[4, 3:8, 2:19] = 1
    terms = ["screen", "television", "screen", "television", "window"]
    path = tmp_path / "sample.npz"
    np.savez(
        path,
        masks=np.packbits(masks.reshape(5, -1), axis=1),
        terms=terms,
        scores=np.full(5, 0.95),
        shape=shape,
    )
    row = dict(queried_terms=sorted(set(terms)), count=5, sha256=digest(path))
    owners, classes, glass, witnesses = paired_masks(
        path,
        row,
        SimpleNamespace(shape=shape, color_shape=shape, aligned=True),
        {"display": 0},
        alias_groups(terms),
        digest,
        protected,
    )
    assert len(classes) == 1 and classes[0] == 0
    assert set(witnesses[0]) == {"screen", "television"}
    assert owners[15, 10] == 0 and owners[15, 48] == -1
    assert glass[6, 10] and owners[6, 10] == -1


def test_preserve_prior_open_names_native_agreement_and_equivalents():
    native = np.array([(1,), (4,), (3,), (3,)], dtype=[("semantic_id", "i4")])
    labels = np.array([1, 4, 9, 5, 1])
    overlay = dict(index=np.arange(5), label_id=np.full(5, 10))
    names = {1: "wall", 4: "cabinet", 5: "television", 9: "toolbox", 10: "display"}
    original = {1: "wall", 4: "cabinet", 3: "unknown"}
    accepted = preserve_attributed_surfaces(
        native,
        labels,
        overlay,
        names,
        original,
        {1: "wall", 4: "cabinet", 5: "television"},
    )
    assert accepted["index"].tolist() == [0, 4]


def test_surface_extension_needs_two_local_points_of_same_named_instance():
    cloud = np.zeros(18, dtype=[(k, "f4") for k in "xyz"])
    cloud["x"][:12] = np.arange(12) * 0.01
    cloud["x"][12:] = [0.055, 0.165, 0.6, 0.62, 0.1, 0.1]
    labels = np.array([9] * 12 + [1, 1, 9, 1, 1, 1])
    instances = np.array([17] * 12 + [0, 0, 99, 0, 0, 0])
    overlay = dict(
        index=np.array([12, 13, 15, 16, 17]),
        label_id=np.array([9, 9, 9, 8, 9]),
        instance_id=np.array([17, 17, 99, 17, 0]),
    )
    retained = adjacent_to_instance(cloud, labels, instances, overlay)
    assert retained["index"].tolist() == [12]
    assert retained["instance_id"].tolist() == [17]


def test_text_query_requires_majority_translation_and_a_measured_surface():
    xyz = np.zeros((17, 3), "f4")
    xyz[:, 0] = np.arange(len(xyz)) * 0.015
    visible = np.full(17, 5)
    positive = np.full(17, 3)
    separated = np.ones(17, bool)
    visible[13] = 6
    separated[14] = False
    positive[15] = 2
    xyz[16, 0] = 6
    assert supported_rows(visible, positive, separated, xyz).tolist() == list(range(13))
    assert not len(supported_rows(visible, np.zeros_like(positive), separated, xyz))

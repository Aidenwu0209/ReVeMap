"""Refine physical instance IDs in an open RGB-D map and write a separate PLY."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from heavy_rgbd_camera import voxel_grid
from instance_fragment_review import refine
from plyfile import PlyData


def digest(path):
    with Path(path).open("rb") as stream:
        check = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            check.update(block)
    return check.hexdigest()


def arrays(path, names):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in names}


def validate(
    vertices, classes, geometry, fresh, measured, pairs, *, allow_appended=False
):
    required = {
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "instance_id",
        "semantic_id",
        "display_semantic_id",
        "native_object_id",
        "native_source_instance_id",
        "grounded_name_id",
    }
    if required - set(vertices.dtype.names or ()):
        raise ValueError(
            f"Missing PLY fields: {sorted(required - set(vertices.dtype.names or ()))}"
        )
    if not isinstance(classes, dict) or not all(
        isinstance(w, str) for w in classes.values()
    ):
        raise ValueError("Expected classes.json with integer IDs mapped to names")
    ids = set(map(int, classes))
    words = vertices["semantic_id"]
    if not np.array_equal(words, vertices["display_semantic_id"]) or not set(
        np.unique(words)
    ).issubset(ids):
        raise ValueError(
            "The visible semantic layer does not match the supplied vocabulary"
        )
    if any(
        vertices[name].dtype.kind not in "iu"
        for name in required
        if name.endswith("_id")
    ):
        raise ValueError("The map must use integer ID fields")
    if any(not np.isfinite(vertices[k]).all() for k in "xyz"):
        raise ValueError("Vertex coordinates must be finite")
    cell = geometry["inverse"]
    locations = geometry["xyz"]
    size = len(locations)
    if (
        cell.ndim != 1
        or cell.dtype.kind not in "iu"
        or (len(cell) > len(vertices) if allow_appended else len(cell) != len(vertices))
        or locations.shape != (size, 3)
    ):
        raise ValueError("The evidence does not have one surface cell per vertex")
    if len(cell):
        _, _, inv, xyz, _, _ = voxel_grid(vertices[: len(cell)])
        if not np.array_equal(inv, cell) or not np.allclose(
            xyz, locations, rtol=0, atol=2e-5
        ):
            raise ValueError(
                "The RGB-D grid does not match the map's geometry and vertex order"
            )
    elif size:
        raise ValueError("An empty map needs an empty evidence grid")
    if any(fresh[k].shape != (size,) for k in fresh):
        raise ValueError("Fresh view evidence has the wrong grid shape")
    ix = measured["cell"]
    if any(measured[k].shape != (len(ix),) for k in measured):
        raise ValueError("Measured ownership fields have inconsistent shapes")
    if ix.dtype.kind not in "iu" or (
        ix.size and (ix.min() < 0 or ix.max() >= size or len(np.unique(ix)) != len(ix))
    ):
        raise ValueError("Invalid measured cell IDs")
    for evidence, field in ((fresh, "term"), (measured, "word")):
        if evidence[field].dtype.kind not in "iu" or not set(
            np.unique(evidence[field])
        ).issubset(ids | {-1}):
            raise ValueError("Evidence terms do not use the supplied vocabulary")
        if evidence["votes"].dtype.kind not in "iu" or np.any(evidence["votes"] < 0):
            raise ValueError("Expected nonnegative camera vote counts")
        if any(
            not np.isfinite(evidence[k]).all()
            or np.any((evidence[k] < 0) | (evidence[k] > 1))
            for k in ("share", "prob")
            if k in evidence
        ):
            raise ValueError("Expected finite camera confidences within [0, 1]")
    if measured["owner"].dtype.kind not in "iu":
        raise ValueError("Expected integer physical owner IDs")
    for name in ("same", "separate"):
        if name not in pairs or any(
            len(r) != 3
            or any(type(v) is not int for v in r)
            or min(r[:2]) <= 0
            or r[0] == r[1]
            or r[2] < 0
            for r in pairs[name]
        ):
            raise ValueError(f"Invalid {name} instance relations")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    files = {
        k: getattr(args, k)
        for k in ("map", "classes", "cells", "fresh", "observations", "relations")
    }
    digests = {k: digest(path) for k, path in files.items()}
    doc = PlyData.read(args.map, mmap="c")
    vertices = doc["vertex"].data
    vocab = json.loads(args.classes.read_bytes())
    geometry = arrays(args.cells, ("xyz", "inverse"))
    fresh = arrays(args.fresh, ("term", "votes", "share", "prob"))
    obs = arrays(args.observations, ("cell", "word", "owner", "votes", "share"))
    pairs = json.loads(args.relations.read_bytes())
    if "sha" in pairs and digests["observations"] != pairs["sha"]:
        raise ValueError("Ownership table and its camera relation ledger do not match")
    method = getattr(args, "method", "fragment")
    # Camera voxels cover the original prefix for consensus. All map vertices retain
    # the same vocabulary and coordinate validation, including later additions.
    validate(
        vertices,
        vocab,
        geometry,
        fresh,
        obs,
        pairs,
        allow_appended=method == "consensus",
    )
    before = np.unique(vertices["instance_id"])
    if method == "consensus":
        from consensus_instance_review import refine_consensus

        updated, audit = refine_consensus(
            vertices,
            vocab,
            geometry["inverse"],
            fresh,
            obs,
            pairs,
            protect_devices=not getattr(args, "review_desk_owners", False),
        )
    else:
        updated, audit = refine(vertices, vocab, geometry["inverse"], fresh, obs, pairs)
    vertices["instance_id"] = updated
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        output = Path(stage) / "review"
        output.mkdir()
        map_path = output / "map_labeled.ply"
        doc.write(map_path)
        shutil.copyfile(args.classes, output / "classes.json")
        record = dict(
            method=method,
            inputs_sha256=digests,
            map_sha256=digest(map_path),
            classes_sha256=digests["classes"],
            vertices=len(vertices),
            physical_ids_before=int(np.sum(before > 0)),
            physical_ids_after=int(np.sum(np.unique(updated) > 0)),
            retired_ids=np.setdiff1d(before[before > 0], updated).tolist(),
            **audit,
        )
        (output / "receipt.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf8"
        )
        output.rename(args.output)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field, label in [
        ("map", "Input labeled map PLY"),
        ("classes", "Open word vocabulary JSON"),
        ("cells", "4 cm surface grid NPZ"),
        ("fresh", "Additional RGB-D camera evidence NPZ"),
        ("observations", "Projected native mask ownership NPZ"),
        ("relations", "Camera pair ledger JSON"),
        ("output", "New output directory"),
    ]:
        parser.add_argument("--" + field, required=True, type=Path, help=label)
    parser.add_argument(
        "--method",
        choices=("fragment", "consensus"),
        default="fragment",
        help="Existing fragment review or conservative connected-region consensus",
    )
    parser.add_argument(
        "--review-desk-owners",
        action="store_true",
        help="Allow consensus refinement on existing desk and device owners",
    )
    run(parser.parse_args())

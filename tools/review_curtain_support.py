"""Apply measured curtain proposals while retaining the physical door beneath localized cloth."""

import argparse
import json
from pathlib import Path

import numpy as np
from curtain_support import continuous_backdrop
from observed_color_guard import coordinates
from plyfile import PlyData, PlyElement
from render_observed_camera import digest
from retain_witnessed_doors import estimated_poses


def read(path):
    return json.loads(path.read_bytes())


def checked(path, signature):
    if signature and digest(path) != signature:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def proposal(patch_path, receipt_path, expected_map, expected_vocab, v, names):
    entry = read(receipt_path)
    if (entry["parent_sha256"], entry["parent_vocab_sha256"]) != (
        expected_map,
        expected_vocab,
    ):
        raise ValueError(
            "Proposal was made from a different physical map or vocabulary"
        )
    with np.load(
        checked(patch_path, entry["patch_sha256"]), allow_pickle=False
    ) as patch:
        idx = patch["vertex"]
        words = patch["semantic_id"]
        owners = patch["instance_id"]
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or idx.shape != words.shape
        or idx.shape != owners.shape
    ):
        raise ValueError("Invalid per-vertex proposal arrays")
    if (
        len(idx) != entry["changes"]
        or np.any(idx < 0)
        or np.any(idx >= len(v))
        or np.any(np.diff(idx.astype("i8")) <= 0)
    ):
        raise ValueError("Invalid proposal indices")
    if not np.array_equal(owners, v["instance_id"][idx]):
        raise ValueError("Proposal changes the physical owner")
    if "grounded_name_id" in v.dtype.names and np.any(v["grounded_name_id"][idx] > 0):
        raise ValueError("Proposal would replace an explicitly grounded open name")
    if (
        any(names[str(k)] != "door" for k in np.unique(v["semantic_id"][idx]))
        or any(names[str(k)] != "curtain" for k in np.unique(words))
        or len(np.unique(words)) > 1
    ):
        raise ValueError("Expected an existing door-to-curtain proposal")
    return idx.astype("i4"), words, owners


def registered_scene(inputs, base_map, classes_path=None):
    cfg = read(inputs)
    root = inputs.resolve().parent

    def supplied(key):
        return checked(root / cfg[key], cfg.get("sha256", {}).get(key))

    reference = supplied("map")
    vocab = classes_path or supplied("classes")
    map_hash, vocab_hash = digest(base_map), digest(vocab)
    names = read(vocab)
    v = PlyData.read(base_map)["vertex"].data.copy()
    if reference.resolve() != base_map.resolve():
        original = PlyData.read(reference)["vertex"].data
        if len(original) != len(v) or any(
            not np.array_equal(original[k], v[k])
            for k in ("x", "y", "z", "red", "green", "blue")
        ):
            raise ValueError(
                "Physical map geometry or colour order differs from the camera manifest"
            )
        del original
    registered = coordinates(v)
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")])
    cut = int(cfg.get("primary_vertices", len(v)))
    if not 0 < cut <= len(v):
        raise ValueError("Invalid primary camera registration size")
    if "registered_primary_map" in cfg:
        aligned = PlyData.read(supplied("registered_primary_map"))["vertex"].data
        if len(aligned) != cut or any(
            not np.array_equal(aligned[k], v[k][:cut]) for k in ("red", "green", "blue")
        ):
            raise ValueError("Registered primary map differs in colour or vertex order")
        registered[:cut] = coordinates(aligned)
    branches = [(0, cut, estimated_poses(supplied("primary_trajectory"))[0])]
    if cut < len(v) and cfg.get("secondary_trajectory"):
        branches.append(
            (cut, len(v), estimated_poses(supplied("secondary_trajectory"))[0])
        )
    return {
        "cfg": cfg,
        "root": root,
        "v": v,
        "names": names,
        "map_hash": map_hash,
        "vocab_hash": vocab_hash,
        "registered": registered,
        "rgb": rgb,
        "branches": branches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        required=True,
        type=Path,
        help="map and camera registration manifest",
    )
    parser.add_argument(
        "--base-map",
        required=True,
        type=Path,
        help="exact PLY originally used to propose the correction",
    )
    parser.add_argument(
        "--classes", type=Path, help="vocabulary of the exact physical map"
    )
    parser.add_argument(
        "--proposal",
        required=True,
        type=Path,
        help="sparse independent RGB-D curtain proposal NPZ",
    )
    parser.add_argument("--proposal-receipt", required=True, type=Path)
    parser.add_argument(
        "--folds", type=Path, help="optional subset with repeated measured fold support"
    )
    parser.add_argument("--fold-receipt", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.folds) != bool(args.fold_receipt):
        parser.error("--folds and --fold-receipt must be provided together")
    source = registered_scene(args.inputs, args.base_map, args.classes)
    v, names = source["v"], source["names"]
    map_hash, vocab_hash = source["map_hash"], source["vocab_hash"]
    registered, rgb, branches = source["registered"], source["rgb"], source["branches"]
    index, labels, owners = proposal(
        args.proposal, args.proposal_receipt, map_hash, vocab_hash, v, names
    )
    fold = np.empty(0, "i4")
    if args.folds:
        fold = proposal(args.folds, args.fold_receipt, map_hash, vocab_hash, v, names)[
            0
        ]
        if not np.isin(fold, index).all():
            raise ValueError(
                "Measured folds are not a subset of the independent proposal"
            )
    kept = np.empty(0, "i4")
    details = []
    if len(index):
        kept, details = continuous_backdrop(
            registered, rgb, branches, v["semantic_id"], index, int(labels[0])
        )
    if len(kept):
        door_codes = [int(k) for k, word in names.items() if word == "door"]
        if np.count_nonzero(np.isin(v["semantic_id"], door_codes)) == len(kept):
            kept = kept[1:]
    accepted = np.searchsorted(index, kept)
    surface = np.setdiff1d(fold, kept, assume_unique=True)
    masked = np.searchsorted(index, surface)
    v["semantic_id"][kept] = labels[accepted]
    v["display_semantic_id"][kept] = labels[accepted]
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    patch = out / "patch.npz"
    overlay = out / "observed_surfaces.npz"
    target = out / "map_labeled.ply"
    np.savez_compressed(
        patch, vertex=kept, semantic_id=labels[accepted], instance_id=owners[accepted]
    )
    np.savez_compressed(
        overlay,
        vertex=surface,
        surface_semantic_id=labels[masked],
        physical_instance_id=owners[masked],
    )
    PlyData([PlyElement.describe(v, "vertex")]).write(target)
    result = {
        "parent_sha256": map_hash,
        "classes_sha256": vocab_hash,
        "map_sha256": digest(target),
        "patch_sha256": digest(patch),
        "surface_sha256": digest(overlay),
        "proposed": len(index),
        "promoted": len(kept),
        "observed_surface_only": len(surface),
        "components": details,
    }
    surface_owners, counts = np.unique(owners[masked], return_counts=True)
    result["surface_by_physical_instance"] = [
        {
            "instance_id": int(owner),
            "physical_word": "door",
            "surface_word": "curtain",
            "measured_vertices": int(count),
        }
        for owner, count in zip(surface_owners, counts)
        if owner > 0
    ]
    (out / "review.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

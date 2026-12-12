"""Reconcile an open map from cached registered observations. See docs/joint-map-review.md."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from joint_map_review import review
from plyfile import PlyData
from render_observed_camera import digest
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits


def make_grid(geometry, anchors, indoor, fresh, measured):
    result = {k: geometry[k] for k in ["xyz", "rgb", "inverse"]}
    result.update({k: anchors[k] for k in ("wall_plane", "floor_plane")})
    n = len(result["xyz"])
    if result["xyz"].shape != (n, 3) or result["rgb"].shape != (n, 3) or not n:
        raise ValueError("Expected XYZ and RGB per cell")
    for p, bank in [("old", geometry), ("ind", indoor), ("fresh", fresh)]:
        for k in ("term", "share", "votes", "prob"):
            result[p + "_" + k] = bank[k]
            if result[p + "_" + k].shape != (n,):
                raise ValueError("Mismatched camera bank")
    for k in ("cell", "word", "owner", "votes", "share"):
        result["native_" + k] = measured[k]
    keys = result["native_cell"]
    if (
        keys.ndim != 1
        or np.any((keys < 0) | (keys >= n))
        or len(keys) != len(np.unique(keys))
    ):
        raise ValueError("Expected a single measured observation summary per cell")
    ds, j = cKDTree(result["xyz"]).query(
        result["xyz"], k=11, distance_upper_bound=0.096
    )
    ok = (j > np.arange(n)[:, None]) & (j < n)
    result["edge_i"] = np.nonzero(ok)[0].astype("i4")
    result["edge_j"] = j[ok].astype("i4")
    result["distance"] = ds[ok].astype("f4")
    return result


def run(inputs, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(inputs.read_bytes())

    def ref(key):
        item = config[key]
        p = inputs.resolve().parent / item["path"]
        if digest(p) != item["sha256"]:
            raise ValueError(f"Wrong {key} checksum")
        return p

    def arrays(key):
        with np.load(ref(key), allow_pickle=False) as data:
            return dict(data)

    vocab = ref("classes")
    classes = json.loads(vocab.read_bytes())
    mesh = PlyData.read(ref("map"), mmap="c")
    v = mesh["vertex"].data
    if not np.array_equal(v["semantic_id"], v["display_semantic_id"]):
        raise ValueError("Original and displayed maps differ")
    n = config["measured_count"]
    if type(n) is not int or not 0 < n <= len(v):
        raise ValueError("Invalid measured prefix")
    with threadpool_limits(1):
        grid = make_grid(
            *(arrays(k) for k in ("geometry", "anchors", "indoor", "fresh", "measured"))
        )
        cameras = arrays("observations")
        apart = json.loads(ref("relations").read_bytes())["separate"]
        # Align object evidence from a previous segmentation with current identities.
        for term, src, dst in config.get("previous_merges", []):
            labels = cameras["labels"]
            labels[(labels[:, 0] == term) & (labels[:, 1] == src), 1] = dst
            apart = [
                [dst if a == src else a, dst if b == src else b, g] for a, b, g in apart
            ]
        words, ids, meta = review(v, classes, n, grid, cameras, apart, arrays("masks"))
    changed = np.flatnonzero((v["semantic_id"] != words) | (v["instance_id"] != ids))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        out = Path(temp) / "map"
        out.mkdir()
        np.savez_compressed(
            out / "changes.npz",
            index=changed,
            old=v["instance_id"][changed],
            old_word=v["semantic_id"][changed],
            semantic_id=words[changed],
            instance_id=ids[changed],
        )
        v["semantic_id"] = v["display_semantic_id"] = words
        v["instance_id"] = ids
        mesh.write(out / "map_labeled.ply")
        shutil.copyfile(vocab, out / "classes.json")
        meta.update(
            changed_vertices=len(changed),
            inputs={"map": config["map"]["sha256"], "config": digest(inputs)},
            outputs={
                k: digest(out / k)
                for k in ("map_labeled.ply", "changes.npz", "classes.json")
            },
        )
        (out / "receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        out.rename(output)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    print(json.dumps(run(opt.manifest, opt.output)))

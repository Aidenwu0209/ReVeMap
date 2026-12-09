"""Run the published SceneGraphFusion node and edge networks on an open ReVeMap snapshot.

Each pair is directed from the first map ID to the second. Only positive IDs represent
physical objects. Negative IDs are local unowned structural patches used for context.
The output contains `witness.npz` with node_ids, node_prob, edges, edge_prob, and
metric point descriptors. `witness.json` keeps original open terms and the precise
class/relationship order. For the authors' 2021 trained weights 20 node classes and
9 exclusive edge classes are available. Both probability arrays sum to one per row.

Provide a ReVeMap estimated trajectory in the same coordinate frame as the map, or
supply the registered camera centers in meters and world-space up direction in JSON
with keys centers_m and up. Get the traced 2021 weights from the authors' project at
https://github.com/ShunChengWu/SceneGraphFusion. Install numpy, scipy, plyfile, and
onnxruntime in the CPU environment. For example:
    python tools/sgf_onnx_witness.py --map map_labeled.ply --classes classes.json \
        --model-dir /models/CVPR21/traced --cameras primary_trajectory.json --output sgf-witness
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-10)


def gravity_basis(floor_points, camera_up):
    """Fit the existing floor in meters, accepting only a camera-compatible plane."""
    up = unit(np.asarray(camera_up, dtype=float))
    if not np.isfinite(up).all() or np.linalg.norm(up) < 0.9:
        raise ValueError("Supply a finite, nonzero camera-up direction")
    rng = np.random.default_rng(5857)
    points = floor_points
    count = min(2500, len(points))
    accepted = 0
    if count >= 64:
        points = points[rng.choice(len(points), size=count, replace=False)]
        best = None
        for _ in range(90):
            a, b, c = points[rng.choice(count, 3, replace=False)]
            normal = unit(np.cross(b - a, c - a))
            if abs(normal @ up) < 0.70:
                continue
            fit = np.abs((points - a) @ normal) < 0.047
            score = int(fit.sum())
            if best is None or score > best[0]:
                best = (score, fit)
        if best and best[0] >= max(45, count * 0.15):
            inliers = points[best[1]]
            normal = np.linalg.eigh(np.cov(inliers.T))[1][:, 0]
            up = normal if normal @ up >= 0 else -normal
            accepted = best[0]
    axis = np.eye(3)[0] if abs(up[0]) < 0.8 else np.eye(3)[1]
    x = unit(axis - up * (axis @ up))
    return np.stack((x, np.cross(up, x), up), axis=1), accepted


def normals_for_queries(support, queries, camera_tree, cameras):
    m = min(18, len(support))
    _, nbr = cKDTree(support).query(queries, k=m)
    delta = support[nbr] - support[nbr].mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(delta.swapaxes(1, 2) @ delta)[1][:, :, 0]
    near = cameras[camera_tree.query(queries)[1]]
    sign = ((near - queries) * normals).sum(axis=1)
    normals[sign < 0] *= -1
    return normals


def extract_segments(vertices, classes, camera_positions, camera_up):
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
    owner = vertices["instance_id"]
    sem = vertices["semantic_id"]
    finite = np.isfinite(xyz).all(axis=1)
    camera_positions = np.asarray(camera_positions, dtype=float).reshape(-1, 3)
    if not len(camera_positions) or not np.isfinite(camera_positions).all():
        raise ValueError("Camera positions must contain finite metric coordinates.")
    names = {int(k): str(v) for k, v in classes.items()}
    floor_ids = [k for k, v in names.items() if v.strip().casefold() == "floor"]
    basis, floor_inliers = gravity_basis(
        xyz[finite & np.isin(sem, floor_ids)], camera_up
    )
    xyz = xyz @ basis
    cameras = camera_positions @ basis
    camera_tree = cKDTree(cameras)
    groups = []
    physical = np.flatnonzero(finite & (owner > 0))
    if len(physical):
        ordered = physical[np.argsort(owner[physical], kind="stable")]
        for group in np.split(ordered, np.flatnonzero(np.diff(owner[ordered])) + 1):
            groups.append((int(owner[group[0]]), group))
    negative_id = -1
    for cat in sorted(
        k
        for k, v in names.items()
        if v.strip().casefold() in {"floor", "wall", "ceiling"}
    ):
        ids = np.flatnonzero(finite & (owner <= 0) & (sem == cat))
        if len(ids) < 128:
            continue
        grid = np.floor(xyz[ids] / 1.5).astype(np.int32)
        order = np.lexsort(grid[:, ::-1].T)
        ordered = ids[order]
        cuts = np.flatnonzero(np.any(np.diff(grid[order], axis=0), axis=1)) + 1
        for group in np.split(ordered, cuts):
            if len(group) >= 128:
                groups.append((negative_id, group))
                negative_id -= 1
    records, features, descriptors, bounds, rejected = [], [], [], [], []
    for node_id, ix in groups:
        if len(ix) < 64:
            rejected.append((node_id, "fewer than 64 points"))
            continue
        rng = np.random.default_rng(abs(node_id) + 4258)
        if len(ix) > 28000:
            ix_pool = ix[rng.choice(len(ix), 28000, replace=False)]
        else:
            ix_pool = ix
        cells = np.floor(xyz[ix_pool] / 0.012).astype(np.int32)
        _, sample = np.unique(cells, axis=0, return_index=True)
        if len(sample) < 48:
            rejected.append((node_id, "fewer than 48 occupied 12mm cells"))
            continue
        ix_pool = ix_pool[sample]
        first = rng.permutation(len(ix_pool))[:512]
        if len(first) < 512:
            first = np.r_[
                first, rng.choice(len(ix_pool), 512 - len(first), replace=True)
            ]
        ix_sample = ix_pool[first]
        raw = xyz[ix_sample]
        center = raw.mean(axis=0)
        centered = raw - center
        radius = np.max(np.linalg.norm(centered, axis=1))
        low, high = raw.min(axis=0), raw.max(axis=0)
        span = high - low
        if np.min(span) < 1e-6 or radius < 0.015:
            rejected.append((node_id, "degenerate metric sample"))
            continue
        normal = normals_for_queries(xyz[ix_pool], raw, camera_tree, cameras)
        features.append(
            np.column_stack((centered / radius, rgb[ix_sample] / 127.5 - 1.0, normal)).T
        )
        descriptors.append(
            np.r_[center, raw.std(axis=0, ddof=1), span, span.prod(), span.max()]
        )
        bounds.append((low, high))
        words, counts = np.unique(sem[ix], return_counts=True)
        ranks = np.argsort(-counts, kind="stable")[:4]
        histogram = [[names.get(int(words[i]), ""), int(counts[i])] for i in ranks]
        records.append(
            {
                "id": node_id,
                "open_name": histogram[0][0],
                "open_histogram": histogram,
                "map_points": len(ix),
                "distinct_sample_cells": len(ix_pool),
            }
        )
    f = np.asarray(features, dtype=np.float32).reshape(-1, 9, 512)
    descriptor = np.asarray(descriptors, dtype=np.float32).reshape(-1, 11)
    box = np.asarray(bounds, dtype=np.float32).reshape(-1, 2, 3)
    pair = []
    for i, (low, high) in enumerate(box):
        gaps = np.maximum(0, np.maximum(low - box[:, 1], box[:, 0] - high))
        adjacent = np.flatnonzero(np.linalg.norm(gaps, axis=1) < 0.5)
        pair.extend((i, int(j)) for j in adjacent if i != j)
    return (
        f,
        descriptor,
        np.asarray(pair, dtype=np.int64).reshape(-1, 2),
        records,
        {
            "excluded": rejected,
            "floor_plane_inliers": floor_inliers,
            "gravity_up_in_map": basis[:, 2].tolist(),
            "cameras": len(cameras),
        },
    )


class AuthorNetwork:
    def __init__(self, directory, threads=1):
        import onnxruntime as ort

        root = Path(directory)
        self.labels = (root / "classes.txt").read_text().splitlines()
        self.predicates = (root / "relationships.txt").read_text().splitlines()
        cfg = json.loads((root / "args.json").read_text())
        if (
            cfg["n_layers"],
            cfg["flow"],
            cfg["multi_rel_outputs"],
            cfg["dim_point"],
        ) != (2, "target_to_source", False, 9):
            raise ValueError(
                "Expected the published SceneGraphFusion 20 class, two-layer checkpoint."
            )
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = 1
        ops = ["obj_pnetenc", "rel_pnetenc", "obj_pnetcls", "rel_pnetcls"]
        for layer in range(2):
            ops += [
                f"gcn_{layer}_edgeatten_MultiHeadedEdgeAttention",
                f"gcn_{layer}_edgeatten_prop",
            ]
        self.sessions = {
            op: ort.InferenceSession(
                str(root / op), session_options, providers=["CPUExecutionProvider"]
            )
            for op in ops
        }
        self.hashes = {
            n: file_hash(root / n)
            for n in ops + ["args.json", "classes.txt", "relationships.txt"]
        }

    def compute(self, op, values, outputs):
        sess = self.sessions[op]
        feeds = {
            x.name: np.ascontiguousarray(v, dtype=np.float32)
            for x, v in zip(sess.get_inputs(), values)
        }
        return sess.run(outputs, feeds)

    def predict(self, points, descriptor, edges):
        n = len(points)
        if not n:
            return np.empty((0, len(self.labels)), "f4"), np.empty(
                (0, len(self.predicates)), "f4"
            )
        obj = np.vstack(
            [
                self.compute("obj_pnetenc", [block], ["y"])[0]
                for block in np.array_split(points, max(1, (n + 15) // 16))
            ]
        )
        obj = np.column_stack(
            (obj, descriptor[:, 3:9], np.log(descriptor[:, 9:11]))
        ).astype("f4")
        source, target = edges.T
        d1, d2 = descriptor[source], descriptor[target]
        diff = np.column_stack(
            (d1[:, :6] - d2[:, :6], np.log(d1[:, 6:] / d2[:, 6:]))
        ).astype("f4")
        rel = (
            self.compute("rel_pnetenc", [diff[:, :, None]], ["y"])[0]
            if len(edges)
            else np.empty((0, 256), "f4")
        )
        for level in range(2):
            aggr = np.full((n, 256), -np.inf, dtype="f4")
            next_rel = np.empty_like(rel)
            for start in range(0, len(edges), 384):
                batch = slice(start, start + 384)
                messages, values = self.compute(
                    f"gcn_{level}_edgeatten_MultiHeadedEdgeAttention",
                    [obj[source[batch]], rel[batch], obj[target[batch]]],
                    ["w_query", "prob"],
                )
                np.maximum.at(aggr, source[batch], messages)
                next_rel[batch] = values
            aggr[~np.isfinite(aggr)] = 0.0
            obj = self.compute(
                f"gcn_{level}_edgeatten_prop", [np.column_stack((obj, aggr))], ["x_out"]
            )[0]
            rel = next_rel
            if level == 0:
                obj = np.maximum(obj, 0.0)
                rel = np.maximum(rel, 0.0)
        node_p = np.exp(self.compute("obj_pnetcls", [obj], ["y"])[0])
        edge_p = (
            np.exp(self.compute("rel_pnetcls", [rel], ["y"])[0])
            if len(edges)
            else np.empty((0, len(self.predicates)), "f4")
        )
        for probs in (node_p, edge_p):
            if not np.all(np.isfinite(probs)) or not np.allclose(
                probs.sum(1), 1, atol=2e-4
            ):
                raise ValueError(
                    "Invalid probabilities from the author classification head."
                )
        return node_p, edge_p


def write_witness(prefix, network, features, descriptor, edges, records, info):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    node_p, edge_p = network.predict(features, descriptor, edges)
    ids = np.asarray([r["id"] for r in records], dtype=np.int64)
    np.savez_compressed(
        prefix.with_suffix(".npz"),
        node_ids=ids,
        node_prob=node_p,
        edges=ids[edges],
        edge_prob=edge_p,
        descriptors=descriptor,
    )
    info.update(
        nodes=records,
        classes=network.labels,
        predicates=network.predicates,
        weights_sha256=network.hashes,
        output_sha256=file_hash(prefix.with_suffix(".npz")),
        node_count=len(node_p),
        edge_count=len(edge_p),
        physical_nodes=int((ids > 0).sum()),
        predicted_predicates=dict(
            Counter(network.predicates[x] for x in edge_p.argmax(1))
        ),
    )
    prefix.with_suffix(".json").write_text(
        json.dumps(info, ensure_ascii=False), encoding="utf-8"
    )


def camera_geometry(paths):
    centers = []
    up = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "centers_m" in payload:
            part = np.asarray(payload["centers_m"], dtype=float).reshape(-1, 3)
            direction = np.asarray(payload["up"], dtype=float).reshape(1, 3)
        else:
            poses = payload.get("poses", [])
            sampled = poses[:: max(1, len(poses) // 512)]
            mats = [
                np.asarray(row["T_world_camera_m"], dtype=float).reshape(4, 4)
                for row in sampled
                if row.get("T_world_camera_m") is not None
            ]
            if not mats:
                raise ValueError(f"No registered camera poses in {path}")
            mats = np.asarray(mats)
            mats = mats[np.isfinite(mats).all(axis=(1, 2))]
            part = mats[:, :3, 3]
            direction = -mats[:, :3, 1]
        if (
            not part.size
            or not np.isfinite(part).all()
            or not np.isfinite(direction).all()
        ):
            raise ValueError(f"Invalid metric camera coordinates in {path}")
        centers.append(part)
        up.append(direction)
    return np.vstack(centers), unit(np.median(np.vstack(up), axis=0))


def main():
    from plyfile import PlyData

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--cameras",
        type=Path,
        action="append",
        required=True,
        help="Registered trajectory or metric centers_m and up in the PLY coordinate frame; repeat to combine camera streams",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the graph probabilities and metadata",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU threads per ONNX operation (default: 1)",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    centers, up = camera_geometry(args.cameras)
    vertices = PlyData.read(args.map)["vertex"].data
    names = json.loads(args.classes.read_text(encoding="utf-8"))
    f, d, e, records, info = extract_segments(vertices, names, centers, up)
    info.update(
        onnx_provider="CPUExecutionProvider",
        onnx_intraop_threads=args.threads,
        map_sha256=file_hash(args.map),
        classes_sha256=file_hash(args.classes),
        cameras_sha256=[file_hash(path) for path in args.cameras],
    )
    network = AuthorNetwork(args.model_dir, threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "published"
        write_witness(stage / "witness", network, f, d, e, records, info)
        stage.rename(args.output)


if __name__ == "__main__":
    main()

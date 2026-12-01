"""Separate a compact, repeatedly masked object from its measured parent instance.

Geometry, RGB and benchmark labels stay in source row order.  A sparse patch is
reversible and can be scored or applied without copying a complete map.
"""

import argparse
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from lift_scene_objects import physical_components
from multiview_surface_labels import observed_pixels
from natural_semantics import normalized
from observed_color_guard import coordinates
from plyfile import PlyData
from render_observed_camera import AlignedSensor, digest, read
from retain_witnessed_doors import estimated_poses
from scipy.spatial import cKDTree


def matching_masks(path, record, camera):
    """Two independently queried terms must return the same high-score image object."""
    if digest(path) != record["sha256"]:
        raise ValueError("Detection payload digest mismatch")
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(z["shape"].tolist())
        names = [normalized(str(x)) for x in z["terms"]]
        scores, packed = z["scores"], z["masks"]
    if shape != camera.color_shape or len(names) != record["count"]:
        raise ValueError("Detection payload differs from the observed RGB")
    if not set(names) <= {normalized(x) for x in record["queried_terms"]}:
        raise ValueError("Detected term was not queried")
    pick = np.flatnonzero(scores >= 0.80)
    if len(pick) < 2:
        return
    h, w = shape
    ys, xs = np.mgrid[0 : h : max(1, h // 100), 0 : w : max(1, w // 125)]
    idx = (ys * w + xs).ravel()
    small = ((packed[pick][:, idx // 8] >> (7 - idx % 8).astype("u1")) & 1).astype("f4")
    intersections = small @ small.T
    areas = intersections.diagonal()
    candidate = np.triu(
        intersections / np.maximum(1, areas[:, None] + areas - intersections) > 0.62, 1
    )
    for u, v in zip(*np.nonzero(candidate)):
        i, j = int(pick[u]), int(pick[v])
        if names[i] == names[j] or min(areas[u], areas[v]) < 10:
            continue
        a, b = (np.unpackbits(packed[k], count=h * w).reshape(shape) for k in (i, j))
        overlap = a & b
        shared = overlap.sum() / max(1, int((a | b).sum()))
        if shared < 0.72 or overlap.mean() > 0.40:
            continue
        if not camera.aligned:
            overlap = cv2.remap(overlap, camera.mx, camera.my, cv2.INTER_NEAREST)
        overlap = cv2.erode(overlap, np.ones((3, 3), "u1"))
        yield (names[i], names[j]), (float(scores[i]), float(scores[j])), overlap


def parent_at_pixels(mask, depth, camera, frame, branches, ids):
    pixels = np.flatnonzero(
        mask.ravel() & (depth.ravel() > 200) & (depth.ravel() < 6000)
    )
    if len(pixels) < 32:
        return 0
    pixels = pixels[np.linspace(0, len(pixels) - 1, min(len(pixels), 192), dtype=int)]
    y, x = np.unravel_index(pixels, depth.shape)
    z = depth.ravel()[pixels] * 0.001
    rays = np.column_stack(
        (
            (x - camera.k[0, 2]) * z / camera.k[0, 0],
            (y - camera.k[1, 2]) * z / camera.k[1, 1],
            z,
        )
    )
    best = np.full(len(rays), 0.055)
    owner = np.zeros(len(rays), dtype=ids.dtype)
    for start, tree, poses in branches:
        if frame not in poses:
            continue
        pose = poses[frame]
        distance, index = tree.query(
            rays @ pose[:3, :3].T + pose[:3, 3], distance_upper_bound=0.055
        )
        valid = distance < best
        best[valid] = distance[valid]
        owner[valid] = ids[start + index[valid]]
    distinct, counts = np.unique(owner[owner > 0], return_counts=True)
    if not len(distinct):
        return 0
    winner = counts.argmax()
    return (
        int(distinct[winner])
        if counts[winner] >= max(12, 0.18 * len(rays), 0.72 * counts.sum())
        else 0
    )


def related_term(parent, terms):
    parent = set(parent.split())
    return any(parent <= set(t.split()) or set(t.split()) <= parent for t in terms)


def ordered_instances(ids):
    order = np.argsort(ids, kind="stable")
    keys, first = np.unique(ids[order], return_index=True)
    return {int(k): j for k, j in zip(keys, np.split(order, first[1:])) if k > 0}


def separation_evidence(child, surrounding):
    """Require a physical gap or a surface that projects away from its carrier."""
    surrounding = surrounding[
        cKDTree(child).query(surrounding, distance_upper_bound=0.32)[0] < 0.32
    ]
    if len(surrounding) < 24:
        return (
            {"source": "detached", "nearby_parent_samples": len(surrounding)}
            if not len(surrounding)
            else None
        )
    distances = cKDTree(surrounding).query(child)[0]
    if np.quantile(distances, 0.20) > 0.045:
        return {
            "source": "surface_gap",
            "gap_20th_m": float(np.quantile(distances, 0.20)),
        }
    near = surrounding[:: max(1, len(surrounding) // 1500)].astype(float)
    rng = np.random.default_rng(19)
    best = 0
    plane = None
    for _ in range(80):
        a, b, c = near[rng.choice(len(near), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6:
            continue
        normal /= length
        count = int(np.count_nonzero(np.abs((near - a) @ normal) < 0.023))
        if count > best:
            best, plane = count, (a, normal)
    if plane is None or best < 0.35 * len(near):
        return None
    origin, normal = plane
    protrusion = float(np.quantile(np.abs((child - origin) @ normal), 0.80))
    if protrusion < 0.07:
        return None
    return {
        "source": "local_parent_plane",
        "inlier_share": best / len(near),
        "offset_80th_m": protrusion,
    }


def join_cowitnessed_fragments(
    patch, objects, observation_xyz, branches, camera, bank, ledger
):
    """One physical SAM mask must cover both visible fragments from different positions."""
    pairs = [
        (a, b)
        for a, b in combinations(objects, 2)
        if a["parent_instance_id"] == b["parent_instance_id"]
        and a["term"] == b["term"]
        and a["vertices"] + b["vertices"] <= 0.42 * a["parent_vertices"]
    ]
    if not pairs:
        return objects
    participating = {obj["instance_id"]: obj for pair in pairs for obj in pair}
    indices = {
        oid: patch["index"][patch["instance_id"] == oid] for oid in participating
    }
    witnesses = defaultdict(dict)
    for record in ledger["frames"]:
        frame = int(record["frame_id"])
        if frame not in branches[0][2]:
            continue
        eligible = [
            (a, b) for a, b in pairs if frame in a["frames"] or frame in b["frames"]
        ]
        if not eligible:
            continue
        depth = camera.depth(frame)
        pixels = {}
        for oid in {obj["instance_id"] for pair in eligible for obj in pair}:
            samples = []
            for start, stop, poses in branches:
                if frame not in poses:
                    continue
                rows = indices[oid]
                rows = rows[(rows >= start) & (rows < stop)]
                _, pix = observed_pixels(
                    observation_xyz[rows], poses[frame], camera, depth
                )
                samples.append(pix)
            pixels[oid] = (
                np.unique(np.concatenate(samples)) if samples else np.array([], "i8")
            )
        for words, _, mask in matching_masks(bank / record["file"], record, camera):
            for a, b in eligible:
                if a["term"] not in words:
                    continue
                pair = (a["instance_id"], b["instance_id"])
                if all(
                    len(pixels[k]) >= 6
                    and np.count_nonzero(mask.ravel()[pixels[k]])
                    >= max(6, 0.6 * len(pixels[k]))
                    for k in pair
                ):
                    witnesses[pair][frame] = branches[0][2][frame][:3, 3]
    valid = {}
    for pair, observed in witnesses.items():
        centers = list(observed.values())
        if any(np.linalg.norm(a - b) >= 0.06 for a, b in combinations(centers, 2)):
            valid[frozenset(pair)] = sorted(observed)
    groups = []
    for obj in objects:
        oid = obj["instance_id"]
        group = next(
            (
                g
                for g in groups
                if all(frozenset((oid, other["instance_id"])) in valid for other in g)
                and sum(other["vertices"] for other in g) + obj["vertices"]
                <= 0.42 * obj["parent_vertices"]
            ),
            None,
        )
        if group is None:
            groups.append([obj])
        else:
            group.append(obj)
    result = []
    for group in groups:
        anchor = group[0].copy()
        if len(group) > 1:
            ids = [o["instance_id"] for o in group]
            anchor["fragments"] = [
                {
                    "seed_id": o["instance_id"],
                    "vertices": o["vertices"],
                    "frames": o["frames"],
                    "terms": o["paired_terms"],
                    "separation": o["separation"],
                }
                for o in group
            ]
            anchor["same_mask_frames"] = [
                {"fragments": [a, b], "frames": valid[frozenset((a, b))]}
                for a, b in combinations(ids, 2)
            ]
            anchor["vertices"] = sum(o["vertices"] for o in group)
            anchor["frames"] = sorted({f for o in group for f in o["frames"]})
            anchor["paired_terms"] = sorted(
                {term for o in group for term in o["paired_terms"]}
            )
            patch["instance_id"][np.isin(patch["instance_id"], ids)] = anchor[
                "instance_id"
            ]
        result.append(anchor)
    return result


def split_instances(
    vertices, classes, *, sensor, bank, primary, secondary, cut, native_map=None, complete_boundaries=False
):
    ledger = read(bank / "detections.json")
    captions = read(bank / "captions.json")
    if (
        digest(bank / "captions.json") != ledger["caption_sha256"]
        or captions["scene"] != ledger["scene"]
    ):
        raise ValueError("Discovery evidence and source captions differ")
    nominations = Counter(
        normalized(t) for row in captions["samples"] for t in set(row["terms"])
    )
    ids = vertices["instance_id"]
    semantic = vertices["semantic_id"]
    xyz = coordinates(vertices).astype("f4")
    groups = ordered_instances(ids)
    terms = {int(k): normalized(v) for k, v in classes.items()}
    parent_name = {
        oid: terms[int(np.bincount(semantic[rows].astype(int)).argmax())]
        for oid, rows in groups.items()
    }
    if not 0 < cut <= len(vertices):
        raise ValueError("Invalid primary vertex count")
    observation_xyz = xyz
    if native_map is not None:
        native = PlyData.read(native_map)["vertex"].data
        if len(native) != cut or any(
            not np.array_equal(native[k], vertices[k][:cut])
            for k in ("red", "green", "blue")
        ):
            raise ValueError(
                "Native fallback requires the same primary vertex order and RGB"
            )
        observation_xyz = xyz.copy()
        observation_xyz[:cut] = coordinates(native)
    branches = [(0, cKDTree(observation_xyz[:cut]), estimated_poses(primary)[0])]
    if cut < len(vertices) and secondary is not None:
        branches.append((cut, cKDTree(xyz[cut:]), estimated_poses(secondary)[0]))
    tracks = {}
    evidence = Counter()
    with closing(AlignedSensor(sensor)) as camera:
        for obs in ledger["frames"]:
            frame = int(obs["frame_id"])
            depth = None
            frame_hits = {}
            for words, scores, mask in matching_masks(bank / obs["file"], obs, camera):
                evidence["paired_masks"] += 1
                if min(nominations[t] for t in words) < 2:
                    continue
                if depth is None:
                    depth = camera.depth(frame)
                parent = parent_at_pixels(mask, depth, camera, frame, branches, ids)
                if not parent or related_term(parent_name[parent], words):
                    continue
                rows = groups[parent]
                if len(rows) < 100:
                    continue
                key = parent, tuple(sorted(words))
                if key not in frame_hits:
                    frame_hits[key] = [
                        np.zeros(len(rows), bool),
                        np.zeros(len(rows), bool),
                        Counter(),
                    ]
                visible, hit, rank = frame_hits[key]
                for start, _, poses in branches:
                    if frame not in poses:
                        continue
                    local = np.flatnonzero(
                        (rows >= start) & (rows < (cut if start == 0 else len(ids)))
                    )
                    j, pix = observed_pixels(
                        observation_xyz[rows[local]], poses[frame], camera, depth
                    )
                    visible[local[j]] = True
                    hit[local[j[mask.ravel()[pix] > 0]]] = True
                for word, score in zip(words, scores):
                    rank[word] = max(rank[word], score)
            for key, (visible, hit, rank) in frame_hits.items():
                if hit.sum() < 8 or (visible & ~hit).sum() < 12:
                    continue
                evidence["parent_and_part_observations"] += 1
                if key not in tracks:
                    tracks[key] = [
                        np.zeros(len(hit), "u2"),
                        np.zeros(len(hit), "u2"),
                        {},
                        Counter(),
                    ]
                hits, trials, observations, ranks = tracks[key]
                hits += hit
                trials += visible
                observations[frame] = np.flatnonzero(hit)
                ranks.update(rank)
    candidates = []
    for (parent, words), (hits, trials, observations, ranks) in tracks.items():
        frames = sorted(observations)
        if len(frames) < 3 or max(frames) - min(frames) < 10:
            continue
        centers = np.array(
            [branches[0][2][f][:3, 3] for f in frames if f in branches[0][2]]
        )
        if (
            len(centers) < 3
            or np.max(np.linalg.norm(centers - centers[0], axis=1)) < 0.06
        ):
            continue
        rows = groups[parent]
        confirmed = rows[(hits >= 2) & (hits >= 0.70 * trials)]
        for component in physical_components(xyz[confirmed]):
            child = confirmed[component]
            if len(child) < 32 or len(child) > 0.42 * len(rows):
                continue
            local = np.searchsorted(rows, child)
            witnesses = [
                f
                for f in frames
                if len(np.intersect1d(local, observations[f], assume_unique=True)) >= 6
            ]
            if len(witnesses) < 3 or max(witnesses) - min(witnesses) < 10:
                continue
            fringe = rows[(hits >= 1) & (hits >= 0.60 * trials)]
            if len(fringe):
                close = (
                    cKDTree(xyz[child]).query(xyz[fringe], distance_upper_bound=0.035)[
                        0
                    ]
                    < 0.035
                )
                child = np.union1d(child, fringe[close])
            if len(child) > 0.42 * len(rows):
                continue
            radius = np.linalg.norm(np.ptp(xyz[child], axis=0))
            if radius < 0.10:
                continue
            remaining = np.setdiff1d(rows, child, assume_unique=True)
            separation = separation_evidence(xyz[child], xyz[remaining])
            if separation:
                candidates.append(
                    (
                        len(witnesses),
                        len(child),
                        parent,
                        words,
                        child,
                        witnesses,
                        ranks,
                        separation,
                    )
                )
    classes = dict(classes)
    code = {normalized(v): int(k) for k, v in classes.items()}
    assigned = np.zeros(len(ids), bool)
    changes = []
    objects = []
    next_id = int(ids.max(initial=0)) + 1
    for _, _, parent, words, child, frames, ranks, separation in sorted(
        candidates, key=lambda c: (-c[0], -c[1], c[2], c[3])
    ):
        if assigned[child].any():
            continue
        word = min(words, key=lambda w: (-ranks[w], w))
        if word not in code:
            code[word] = max(code.values()) + 1
            classes[str(code[word])] = word
        assigned[child] = True
        changes.append(
            (
                child,
                np.full(len(child), next_id, "i4"),
                np.full(len(child), code[word], "i4"),
            )
        )
        objects.append(
            {
                "instance_id": next_id,
                "parent_instance_id": parent,
                "parent_label": parent_name[parent],
                "term": word,
                "paired_terms": list(words),
                "frames": frames,
                "vertices": len(child),
                "parent_vertices": len(groups[parent]),
                "separation": separation,
            }
        )
        next_id += 1
    if changes:
        ix, new_ids, new_sem = (np.concatenate(c) for c in zip(*changes))
        order = np.argsort(ix)
        ix, new_ids, new_sem = ix[order], new_ids[order], new_sem[order]
    else:
        ix = np.array([], dtype="i8")
        new_ids = new_sem = np.array([], dtype="i4")
    patch = {
        "index": ix.astype("i8"),
        "instance_id": new_ids,
        "semantic_id": new_sem,
        "parent_instance_id": ids[ix].astype("i4"),
        "previous_semantic_id": semantic[ix].astype("i4"),
    }
    if len(objects) > 1:
        projection_branches = [
            (start, cut if start == 0 else len(ids), poses)
            for start, _, poses in branches
        ]
        with closing(AlignedSensor(sensor)) as camera:
            objects = join_cowitnessed_fragments(
                patch,
                objects,
                observation_xyz,
                projection_branches,
                camera,
                bank,
                ledger,
            )
    if complete_boundaries and objects:
        from complete_child_boundaries import extend_child_boundaries
        camera_branches = [(start, cut if start == 0 else len(ids), poses) for start, _, poses in branches]
        with closing(AlignedSensor(sensor)) as camera:
            patch = extend_child_boundaries(
                vertices, classes, patch, objects, xyz, observation_xyz, camera_branches,
                camera, bank, ledger, matching_masks,
            )
        evidence["boundary_vertices"] = sum(obj.get("boundary_vertices", 0) for obj in objects)
        evidence["boundary_policy_sha256"] = digest(Path(__file__).with_name("complete_child_boundaries.py"))
    return patch, classes, objects, dict(evidence)


def apply_split(vertices, patch, *, reverse=False):
    """Apply or undo this exact sparse patch, checking the ownership of every affected row."""
    rows = patch["index"]
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or (
            len(rows)
            and (
                rows[0] < 0
                or rows[-1] >= len(vertices)
                or np.any(rows[1:] <= rows[:-1])
            )
        )
    ):
        raise ValueError("Expected unique, increasing vertex indices")
    result = vertices.copy()
    fields = {
        "instance_id": ("parent_instance_id", "instance_id"),
        "semantic_id": ("previous_semantic_id", "semantic_id"),
    }
    if "display_semantic_id" in result.dtype.names:
        fields["display_semantic_id"] = (
            "previous_display_semantic_id"
            if "previous_display_semantic_id" in patch
            else "previous_semantic_id",
            "semantic_id",
        )
    for target, (old, new) in fields.items():
        if reverse:
            old, new = new, old
        before, after = patch[old], patch[new]
        if (
            before.shape != rows.shape
            or after.shape != rows.shape
            or not np.array_equal(result[target][rows], before)
        ):
            raise ValueError("Patch does not match source " + target)
        limits = np.iinfo(result[target].dtype)
        if len(after) and (np.min(after) < limits.min or np.max(after) > limits.max):
            raise OverflowError(target + " cannot represent new labels")
        result[target][rows] = after
    return result


def execute(
    map_path,
    class_path,
    sensor,
    bank,
    primary,
    secondary,
    cut,
    output,
    *,
    materialize=False,
    native_map=None,
    complete_boundaries=False,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ply = PlyData.read(map_path, mmap=False)
    vertices = ply["vertex"].data
    classes_before = read(class_path)
    patch, classes, objects, stats = split_instances(
        vertices,
        classes_before,
        sensor=sensor,
        bank=bank,
        primary=primary,
        secondary=secondary,
        cut=cut,
        native_map=native_map,
        complete_boundaries=complete_boundaries,
    )
    if "display_semantic_id" in vertices.dtype.names:
        patch["previous_display_semantic_id"] = vertices["display_semantic_id"][
            patch["index"]
        ].copy()
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix="." + output.name + "-"
    ) as temporary:
        staging = Path(temporary) / "complete"
        staging.mkdir()
        np.savez_compressed(staging / "split.npz", **patch)

        def dump(name, data):
            (staging / name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
            )

        dump("classes.json", classes)
        dump("object_splits.json", objects)
        previous = map_path.parent / "result.json"
        parent = read(previous) if previous.is_file() else {}
        sources = [
            map_path,
            class_path,
            sensor,
            bank / "detections.json",
            bank / "captions.json",
            primary,
            secondary,
            native_map,
        ]
        if materialize:
            ply["vertex"].data = apply_split(vertices, patch)
            ply.write(staging / "map_labeled.ply")
            if native_map is None:
                (staging / "observations").mkdir()
                shutil.copyfile(
                    primary, staging / "observations/primary_trajectory.json"
                )
            name_file = map_path.parent / "grounded_names.json"
            expected = parent.get("outputs", {}).get("grounded_names.json")
            if expected and name_file.is_file():
                if digest(name_file) != expected:
                    raise ValueError(
                        "Grounded names no longer match the source map receipt"
                    )
                shutil.copyfile(name_file, staging / "grounded_names.json")
                sources.append(name_file)
        files = {
            p.relative_to(staging).as_posix(): digest(p)
            for p in staging.rglob("*")
            if p.is_file()
        }
        hashes = {str(p): digest(p) for p in sources if p}
        roles = {
            "map": map_path,
            "classes": class_path,
            "sensor": sensor,
            "primary": primary,
            "secondary": secondary,
            "native_map": native_map,
            "detections": bank / "detections.json",
            "captions": bank / "captions.json",
        }
        receipt = {
            "status": "completed",
            "map_vertices": len(vertices),
            "primary_vertices": cut,
            "changed_vertices": len(patch["index"]),
            "new_instances": len(objects),
            "inputs": hashes,
            "input_roles": {name: hashes[str(p)] for name, p in roles.items() if p},
            "outputs": files,
            "evidence": stats,
            "added_classes": {
                k: v for k, v in classes.items() if k not in classes_before
            },
            "GT_used": False,
        }
        if materialize:
            dump(
                "result.json",
                dict(
                    receipt,
                    display={"policy": "observed"},
                    scope="multiview observed instance separation",
                ),
            )
        dump("receipt.json", receipt)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in (
        "map",
        "classes",
        "sensor",
        "bank",
        "primary",
        "secondary",
        "output",
    ):
        p.add_argument("--" + option, type=Path, required=option != "secondary")
    p.add_argument("--primary-vertices", type=int, required=True)
    p.add_argument(
        "--native-map",
        type=Path,
        help="Original primary map in row correspondence when using its native camera trajectory",
    )
    p.add_argument("--materialize", action="store_true")
    p.add_argument("--complete-boundaries", action="store_true", help="Extend accepted child objects using multi-view RGB-D ownership evidence.")
    a = p.parse_args()
    execute(
        a.map,
        a.classes,
        a.sensor,
        a.bank,
        a.primary,
        a.secondary,
        a.primary_vertices,
        a.output,
        materialize=a.materialize,
        native_map=a.native_map,
        complete_boundaries=a.complete_boundaries,
    )

"""Use repeated RGB-D object observations to qualify labels proposed on unnamed surfaces."""
import cv2
import numpy as np

from complete_public_gaps import EMPTY_NAMES, STRUCTURES
from lift_scene_objects import projected
from contextlib import closing
from scipy.spatial import cKDTree
from observed_semantic_surface import digest, read
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses


def observed_fill_terms(vertices, classes, indices, *, camera, bank, branches, native_coordinates=None):
    """Return an independent open term on a measured row after three agreeing views."""
    names = {v.strip().lower(): int(k) for k, v in classes.items()}
    ledger = read(bank / "detections.json")
    words = {word.strip().lower() for row in ledger["frames"] for word in row.get("queried_terms", [])}
    words = sorted(words | set(names))
    lookup = {word: k for k, word in enumerate(words)}
    coords = np.column_stack([vertices[k][indices] for k in ("x", "y", "z")])
    colors = np.column_stack([vertices[k][indices] for k in ("red", "green", "blue")]).astype("i2")
    if native_coordinates is not None:
        primary = indices < len(native_coordinates)
        coords[primary] = np.column_stack([native_coordinates[k][indices[primary]] for k in ("x", "y", "z")])
    n = len(indices)
    exposures = np.zeros(n, dtype="i4")
    votes = np.zeros((n, len(words)), dtype="i2")
    seen = {}
    for record in ledger["frames"]:
        frame = int(record["frame_id"])
        file = bank / record["file"]
        if digest(file) != record["sha256"]:
            raise ValueError("Open object mask digest differs from its detection record")
        depth = camera.depth(frame)
        color = camera.color(frame).reshape(-1, 3).astype("i2")
        with np.load(file, allow_pickle=False) as z:
            shape = tuple(z["shape"].tolist())
            if shape != camera.color_shape:
                raise ValueError("Open mask dimensions disagree with the original color image")
            terms = [str(t).strip().lower() for t in z["terms"]]
            scores = z["scores"]
            selected = np.flatnonzero(scores >= .7)
            confidence = np.zeros(shape, "f4")
            ballot = np.full(shape, -1, "i4")
            for j in selected:
                if terms[j] not in lookup:
                    continue
                mask = np.unpackbits(z["masks"][j], count=int(np.prod(shape))).reshape(shape)
                if mask.mean() > .45:
                    continue
                mask = cv2.erode(mask, np.ones((3,3), "u1")).astype(bool)
                replace = mask & (scores[j] > confidence)
                ballot[replace] = lookup[terms[j]]
                confidence[replace] = scores[j]
        if not camera.aligned:
            ballot = cv2.remap(ballot, camera.mx, camera.my, cv2.INTER_NEAREST, borderValue=-1)
        for indices_by_branch, poses in branches:
            if frame not in poses or not len(indices_by_branch):
                continue
            pose = poses[frame]
            j, px = projected(coords[indices_by_branch], pose, camera, depth, color, colors[indices_by_branch], 0)
            j = indices_by_branch[j]
            exposures[j] += 1
            tags = ballot.ravel()[px]
            good = tags >= 0
            rr = j[good]; cc = tags[good]; votes[rr, cc] += 1
            for term in np.unique(cc):
                idx = rr[cc == term]
                if int(term) not in seen:
                    seen[int(term)] = [np.full((n,3), np.nan, "f4"), np.zeros(n, bool)]
                origins, moved = seen[int(term)]
                first = ~np.isfinite(origins[idx,0])
                origins[idx[first]] = pose[:3,3]
                moved[idx] |= np.linalg.norm(origins[idx] - pose[:3,3],axis=1) >= .08
    best = votes.argmax(axis=1)
    support = votes[np.arange(n),best]
    separated = np.zeros(n,bool)
    for code, (_, moved) in seen.items():
        chosen = np.flatnonzero(best == code)
        separated[chosen] = moved[chosen]
    valid = (support >= 3) & (support*2 > exposures) & separated
    return np.array(words)[best[valid]], indices[valid], {"measured":int((exposures>0).sum()),"repeated":int(valid.sum())}


def complete_observed_gaps(vertices, original, classes, rows, *, bank, sensor, trajectory, primary, secondary):
    """Return a sparse public layer, leaving previously named points and split children alone."""
    empty = np.empty(0, dtype="i4")
    blank = dict(index=empty, label_id=empty, instance_id=empty, object_id=empty)
    if not len(rows) or bank is None:
        return blank, classes, {"measured": 0, "repeated": 0, "changed": 0}
    if read(bank / "detections.json")["scene"] != read(trajectory)["sequence_id"]:
        raise ValueError("Open-word mask bank belongs to a different recording")
    primary_poses = estimated_poses(primary or trajectory)[0]
    secondary_poses = estimated_poses(secondary)[0] if secondary else {}
    cut = len(original)
    candidate_rows, terms = [], []
    stats = {"measured": 0, "repeated": 0}
    # Bound the per-term vote and camera-motion tables for large maps.
    with closing(AlignedSensor(sensor)) as camera:
        for start in range(0, len(rows), 30000):
            batch = rows[start:start + 30000]
            groups = [(np.flatnonzero(batch < cut), primary_poses)]
            if secondary:
                groups.append((np.flatnonzero(batch >= cut), secondary_poses))
            found, indices, counts = observed_fill_terms(
                vertices, classes, batch, camera=camera, bank=bank, branches=groups,
                native_coordinates=original if primary is None else None,
            )
            candidate_rows.extend(indices)
            terms.extend(found)
            for key in stats:
                stats[key] += counts[key]
    if not candidate_rows:
        return blank, classes, dict(stats, changed=0)
    lookup = {word.strip().lower(): int(code) for code, word in classes.items()}
    updated = {int(code): word for code, word in classes.items()}
    for term in sorted(set(terms) - set(lookup)):
        code = max(updated) + 1
        updated[code] = str(term)
        lookup[term] = code
    observed = np.array(candidate_rows, dtype="i4")
    labels = np.array([lookup[t] for t in terms], dtype="i4")
    change = labels != vertices["semantic_id"][observed]
    observed = observed[change]
    labels = labels[change]
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    ids = np.zeros(len(labels), dtype="i4")
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        donors = np.flatnonzero((vertices["semantic_id"] == label) & (vertices["instance_id"] > 0))
        if len(donors) < 3:
            continue
        dist, near = cKDTree(xyz[donors]).query(xyz[observed[positions]], k=3, distance_upper_bound=.06)
        valid = np.flatnonzero(np.isfinite(dist[:, -1]))
        neighbors = vertices["instance_id"][donors[near[valid]]]
        same = np.all(neighbors == neighbors[:, 0, None], axis=1)
        ids[positions[valid[same]]] = neighbors[same, 0]
    # Keep an established object label. Only a uniquely supported, nearby
    # existing object may replace a label that the gap fill copied from a plane.
    empty_codes = [int(k) for k, name in classes.items() if name.strip().lower() in EMPTY_NAMES]
    planes = [int(k) for k, name in classes.items() if name.strip().lower() in STRUCTURES]
    current = vertices["semantic_id"][observed]
    keep = np.isin(current, empty_codes) | (
        np.isin(current, planes) & (vertices["instance_id"][observed] <= 0) & (ids > 0)
    )
    stats["withheld_existing_names"] = int(np.count_nonzero(~keep))
    observed, labels, ids = observed[keep], labels[keep], ids[keep]
    used = set(labels.tolist())
    updated = {k: name for k, name in updated.items() if k in used or k in {int(x) for x in classes}}
    layer = dict(index=observed, label_id=labels, instance_id=ids, object_id=np.zeros_like(ids))
    return layer, updated, dict(stats, changed=len(observed), assigned_positive=int(np.count_nonzero(ids)))

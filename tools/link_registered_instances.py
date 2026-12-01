"""Link public point fragments through the real per-frame mask instance grid and measured RGB-D."""

from contextlib import closing
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from lift_scene_objects import projected
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses
from observed_semantic_surface import mask_rows, digest
from complete_public_gaps import (
    APERTURES,
    EMPTY_NAMES as EMPTY,
    STRUCTURES as STUFF,
    VOTE_SYNONYMS as SYNONYMS,
)


def xyz(points):
    return np.column_stack([points[k] for k in ("x", "y", "z")]).astype("f4")


def component_updates(x, eligible, code, seed):
    # Components never connect two different published source IDs/classes, so an
    # image observation for one orphan region cannot color a distant lookalike.
    key = seed[eligible]
    order = np.argsort(key, kind="stable")
    new = {}
    for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        direct = code[group]
        if np.count_nonzero(direct >= 0) < 3:
            continue
        pts = x[eligible[group]]
        vox, voxel_index = np.unique(
            np.floor(pts / 0.03).astype("i4"), axis=0, return_inverse=True
        )
        links = cKDTree(vox).query_pairs(1.75, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(links), "u1"), (links[:, 0], links[:, 1])),
            shape=(len(vox), len(vox)),
        )
        _, component = connected_components(graph, directed=False)
        membership = component[voxel_index]
        for g in np.unique(membership[direct >= 0]):
            at = group[membership == g]
            v = code[at]
            hits = v[v >= 0]
            if len(hits) < max(3, 0.2 * len(at)):
                continue
            word, counts = np.unique(hits, return_counts=True)
            k = counts.argmax()
            if counts[k] * 4 < 3 * len(hits):
                continue
            add = at[v < 0]
            new.update({int(a): int(word[k]) for a in add})
    return new


def mask_owners(
    v,
    raw,
    classes_by_id,
    native_classes,
    *,
    sensor,
    trajectory,
    primary,
    secondary,
    mask_dir,
    index,
):
    classes = {int(k): str(t).strip().lower() for k, t in classes_by_id.items()}
    public_codes = {v: k for k, v in classes.items()}
    raw_lut = np.full(max(map(int, native_classes)) + 1, -1, "i4")
    for k, vv in native_classes.items():
        raw_lut[int(k)] = public_codes.get(SYNONYMS.get(vv.lower(), vv.lower()), -1)
    labels = v["semantic_id"]
    ids = v["instance_id"]
    surface_labels = v["benchmark_semantic_id"]
    surface_ids = v["benchmark_instance_id"]
    aperture = [k for k, n in classes.items() if n in APERTURES]
    unknown = [k for k, n in classes.items() if n in EMPTY]
    stuff = [k for k, n in classes.items() if n in STUFF]
    structural = np.isin(labels, stuff)
    reference_codes = np.unique(surface_labels)
    reference_set = set(map(int, reference_codes))
    open_label = ~np.isin(labels, reference_codes) & ~np.isin(labels, unknown)
    protected = np.isin(labels, aperture)
    id_stride = max(1, int(max(ids.max(), surface_ids.max())) + 1)
    source_name = np.full(len(v), -1, "i4")
    source_name[: len(raw)] = raw_lut[raw["semantic_id"]]
    stable = (labels == surface_labels) & (
        (ids > 0) & (ids == surface_ids) | structural
    )
    # A large genuine open VLM/SAM object may itself own a weak same-name fragment.
    stable |= (
        open_label
        & (ids > 0)
        & (source_name == labels)
        & (v["native_source_instance_id"] > 0)
    )
    stable &= ~protected & ~np.isin(labels, unknown)
    candidates = np.flatnonzero(~stable & ~protected & ~structural)
    seeds = np.flatnonzero(stable)
    stats = dict(
        proposed=len(candidates), anchor_points=len(seeds), votes=0, component_fill=0
    )
    if not len(candidates) or not len(seeds) or mask_dir is None:
        return candidates[:0], candidates[:0], candidates[:0], stats
    geometry = xyz(v)
    point_colors = np.column_stack([v[k] for k in ("red", "green", "blue")]).astype(
        "i2"
    )
    # One measured sample per public ID/class in each 35 mm voxel is enough to
    # vote for a frame owner. Retain all candidate vertices without thinning.
    voxel_keys = np.floor(geometry[seeds] / 0.035).astype("i4")
    _, chosen = np.unique(
        np.column_stack((voxel_keys, labels[seeds], ids[seeds])),
        axis=0,
        return_index=True,
    )
    seeds = seeds[chosen]
    selected = np.sort(np.r_[candidates, seeds])
    is_anchor = np.isin(selected, seeds)
    candidate_position = np.searchsorted(candidates, selected)
    split = int(np.searchsorted(selected, len(raw)))
    groups = [
        (
            0,
            geometry[selected[:split]] if primary else xyz(raw[selected[:split]]),
            estimated_poses(primary or trajectory)[0],
        )
    ]
    if secondary:
        groups.append(
            (split, geometry[selected[split:]], estimated_poses(secondary)[0])
        )
    color = point_colors[selected]
    refs = mask_rows(mask_dir, index)
    packed = []
    tested = np.zeros(len(candidates), "i4")
    centers = np.zeros((2, len(refs), 3), "f4")
    current = labels[selected]
    owner = ids[selected]
    with closing(AlignedSensor(sensor)) as cam:
        for t, r in enumerate(refs):
            frame = int(r["frame_id"])
            f = mask_dir / "frames" / f"{frame:06d}.npz"
            if digest(f) != r["mask_sha256"]:
                raise ValueError(f)
            with np.load(f) as z:
                local = z["local_instance"]
                sem = z["semantic"]
                confidence = z["confidence"]
            # This archive stores the original 32-label pixel grid on depth pixels.
            if local.shape != cam.shape or sem.shape != local.shape:
                raise ValueError(f)
            local, _ = cam.align_mask(local, confidence)
            sem, confidence = cam.align_mask(sem, confidence)
            mid = local[1:-1, 1:-1]
            inside = np.zeros(local.shape, bool)
            inside[1:-1, 1:-1] = (
                (mid > 0)
                & (mid == local[1:-1, :-2])
                & (mid == local[1:-1, 2:])
                & (mid == local[:-2, 1:-1])
                & (mid == local[2:, 1:-1])
                & (confidence[1:-1, 1:-1] >= 0.70)
            )
            depth = cam.depth(frame)
            photo = cam.color(frame).reshape(-1, 3).astype("i2")
            seen = []
            masks = []
            terms = []
            for side, (st, side_points, ps) in enumerate(groups):
                if frame not in ps or not len(side_points):
                    continue
                P = ps[frame]
                centers[side, t] = P[:3, 3]
                j, pixels = projected(side_points, P, cam, depth, photo, color, st)
                ok = inside.ravel()[pixels]
                j = j[ok]
                pixels = pixels[ok]
                seen.append(j)
                masks.append(local.ravel()[pixels])
                terms.append(raw_lut[sem.ravel()[pixels]])
            if not seen:
                continue
            j = np.concatenate(seen)
            mask = np.concatenate(masks)
            term = np.concatenate(terms)
            tested[candidate_position[j[~is_anchor[j]]]] += 1
            mask = mask.astype("i8") * (len(classes) + 1) + np.maximum(term + 1, 0)
            order = np.argsort(mask, kind="stable")
            for group in np.split(order, np.flatnonzero(np.diff(mask[order])) + 1):
                if not len(group):
                    continue
                at = j[group]
                anchor_rows = at[is_anchor[at]]
                dest = at[~is_anchor[at]]
                if len(anchor_rows) < 3 or not len(dest):
                    continue
                measured = term[group[0]]
                if measured < 0 or measured in aperture:
                    continue
                word, counts = np.unique(
                    current[anchor_rows] * id_stride + owner[anchor_rows],
                    return_counts=True,
                )
                w = word[counts.argmax()]
                if counts.max() < 3 or counts.max() * 3 < 2 * len(anchor_rows):
                    continue
                name = w // id_stride
                if name != measured and not (
                    classes.get(measured) == "otherfurniture"
                    and name not in reference_set
                ):
                    continue
                positions = candidate_position[dest]
                packed.append((positions.astype("i4"), int(w), t))
    if not packed or len(refs) < 2:
        return candidates[:0], candidates[:0], candidates[:0], stats
    obs = np.concatenate([x for x, _, _ in packed])
    target = np.concatenate([np.full(len(x), w, "i4") for x, w, _ in packed])
    frame = np.concatenate([np.full(len(x), t, "i4") for x, _, t in packed])
    J = int(target.max()) + 1
    key = obs.astype("i8") * J + target
    sort = np.argsort(key, kind="stable")
    key = key[sort]
    frame = frame[sort]
    breaks = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    last = np.r_[breaks[1:] - 1, len(key) - 1]
    count = last - breaks + 1
    ii = (key[breaks] // J).astype("i4")
    best = (key[breaks] % J).astype("i4")
    side = (candidates[ii] >= len(raw)).astype("i4")
    spaced = (
        np.linalg.norm(
            centers[side, frame[breaks]] - centers[side, frame[last]], axis=1
        )
        >= 0.04
    )
    use = (count >= 2) & (count * 2 > tested[ii]) & spaced
    assignment = np.full(len(candidates), -1, "i4")
    assignment[ii[use]] = best[use]
    stats["votes"] = int(use.sum())
    origin = labels.astype("i8") * id_stride + ids
    more = component_updates(geometry, candidates, assignment, origin)
    if more:
        k, x = zip(*more.items())
        assignment[list(k)] = x
        stats["component_fill"] = len(k)
    good = assignment >= 0
    j = candidates[good]
    word = assignment[good] // id_stride
    number = assignment[good] % id_stride
    # Preserve an independently sourced concrete natural label and its protected
    # apertures. A matching class may still obtain its verified physical owner.
    keep = (~open_label[j] | (labels[j] == word)) & (
        (source_name[j] != labels[j])
        | (v["native_source_instance_id"][j] <= 0)
        | (labels[j] == word)
    )
    j = j[keep]
    word = word[keep]
    number = number[keep]
    return j, word, number, stats


def connected_targets(vertices, indices, owners):
    """Accept only existing same-name owners represented by one local 3D component."""
    semantic = vertices["semantic_id"]
    instances = vertices["instance_id"]
    points = xyz(vertices)
    accepted = np.zeros(len(indices), dtype=bool)
    targets = np.unique(np.column_stack([semantic[indices], owners]), axis=0)
    for name, instance in targets:
        members = np.flatnonzero((semantic == name) & (instances == instance))
        if not len(members):
            continue
        voxels = np.unique(np.floor(points[members] / 0.03).astype("i4"), axis=0)
        pairs = cKDTree(voxels).query_pairs(1.75, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(pairs), "u1"), (pairs[:, 0], pairs[:, 1])),
            shape=(len(voxels), len(voxels)),
        )
        components, _ = connected_components(graph, directed=False)
        if components == 1:
            offered = np.flatnonzero((semantic[indices] == name) & (owners == instance))
            distance, _ = cKDTree(points[members]).query(points[indices[offered]], distance_upper_bound=0.12)
            accepted[offered] = np.isfinite(distance)
    return accepted


def reassign_existing_instance_ids(
    vertices,
    raw,
    classes,
    native_classes,
    *,
    sensor,
    trajectory,
    primary,
    secondary,
    mask_dir,
    native_index,
    connected_only=False,
):
    """Fill a missing ID from a same-name owner corroborated by registered camera masks."""
    indices, terms, owners, audit = mask_owners(
        vertices,
        raw,
        classes,
        native_classes,
        sensor=sensor,
        trajectory=trajectory,
        primary=primary,
        secondary=secondary,
        mask_dir=mask_dir,
        index=native_index,
    )
    keep = (vertices["semantic_id"][indices] == terms) & (vertices["instance_id"][indices] <= 0) & (owners > 0)
    if connected_only and keep.any():
        eligible = np.flatnonzero(keep)
        keep[eligible] = connected_targets(vertices, indices[eligible], owners[eligible])
    indices = indices[keep].astype("i4")
    layer = dict(
        index=indices,
        label_id=terms[keep].astype("i4"),
        instance_id=owners[keep].astype("i4"),
        object_id=vertices["native_object_id"][indices].astype("i4"),
    )
    return layer, dict(**audit, reassigned=len(indices))

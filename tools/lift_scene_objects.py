"""Lift repeated, open-vocabulary SAM object masks onto measured scene vertices.

The input arrays are immutable. The sparse result is relative to the supplied
visible map, so callers can compose it after any prior semantic refinement.
"""

from collections import Counter
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from natural_semantics import normalized
from observed_color_guard import coordinates, rgb
from render_observed_camera import AlignedSensor, digest, read
from retain_witnessed_doors import estimated_poses

BROAD = {"wall", "floor", "unknown", "unlabeled", "otherfurniture", "ceiling"}
NON_OBJECTS = {
    "plastic",
    "wood",
    "metal",
    "fabric",
    "paper material",
    "background",
    "furniture",
    "equipment",
}
MIN_SCORE = 0.70
BASELINE_M = 0.04


def protected(term):
    words = set(normalized(term).split())
    return bool(
        words
        & {
            "door",
            "doors",
            "curtain",
            "curtains",
            "drape",
            "drapes",
            "window",
            "windows",
            "glass",
            "showercurtain",
        }
    )


def image_masks(path, obs, camera, term_ids):
    """Largest-confidence unambiguous mask owner for each interior depth pixel."""
    if digest(path) != obs["sha256"]:
        raise ValueError(f"Changed detection file for frame {obs['frame_id']}")
    h, w = camera.shape
    best = np.zeros((h, w), "f4")
    runner = np.zeros_like(best)
    owner = np.full((h, w), -1, "i4")
    code = np.full((h, w), -1, "i2")
    protected_pixels = np.zeros((h, w), bool)
    with np.load(path, allow_pickle=False) as z:
        sh = tuple(int(v) for v in z["shape"])
        names, scores, packs = z["terms"], z["scores"], z["masks"]
    if (
        sh != camera.color_shape
        or len(names) != obs["count"]
        or packs.shape != (len(names), (sh[0] * sh[1] + 7) // 8)
        or len(scores) != len(names)
    ):
        raise ValueError("Detection mask shape/count does not match the recorded RGB")
    queried = {normalized(x) for x in obs["queried_terms"]}
    for i, (term, score) in enumerate(zip(names, scores)):
        label = normalized(str(term))
        if label not in queried or not np.isfinite(score):
            raise ValueError("Mask term or confidence is inconsistent with its query")
        if score < MIN_SCORE:
            continue
        raw = np.unpackbits(packs[i], count=sh[0] * sh[1]).reshape(sh)
        if not camera.aligned:
            raw = cv2.remap(raw, camera.mx, camera.my, cv2.INTER_NEAREST)
        if protected(label):
            protected_pixels |= raw.astype(bool)
        mask = cv2.erode(
            raw, np.ones((3, 3), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)
        cid = term_ids[label]
        stronger = mask & (score > best)
        different = code != cid
        runner[stronger & different] = best[stronger & different]
        other = mask & ~stronger & different
        runner[other] = np.maximum(runner[other], score)
        owner[stronger] = i
        best[stronger] = score
        code[stronger] = cid
    owner[(best - runner < 0.08) | protected_pixels] = -1
    return owner, [term_ids[normalized(str(t))] for t in names], protected_pixels


def projected(points, pose, camera, depth, observed, colors, start):
    """Same physical row must agree with registered, measured depth and RGB."""
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    x = np.rint(
        camera.k[0, 0] * xyz[:, 0] / np.maximum(0.10, z) + camera.k[0, 2]
    ).astype("i4")
    y = np.rint(
        camera.k[1, 1] * xyz[:, 1] / np.maximum(0.10, z) + camera.k[1, 2]
    ).astype("i4")
    h, w = depth.shape
    j = np.flatnonzero((z > 0.2) & (z < 6.0) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    pix = y[j] * w + x[j]
    measured = depth.ravel()[pix] * 0.001
    ok = (
        camera.color_valid.ravel()[pix]
        & (np.abs(measured - z[j]) <= 0.04 + 0.008 * z[j])
        & (np.abs(observed[pix] - colors[start + j]).mean(axis=1) <= 30)
    )
    return j[ok] + start, pix[ok]


def physical_components(points):
    """Bound connected components using real centroids of occupied 3 cm voxels."""
    if len(points) < 12:
        return []
    _, inverse = np.unique(
        np.floor(points / 0.03).astype("i4"), axis=0, return_inverse=True
    )
    count = np.bincount(inverse)
    if len(count) < 3:
        return []
    centroid = np.column_stack(
        [np.bincount(inverse, weights=points[:, i]) / count for i in range(3)]
    )
    links = cKDTree(centroid).query_pairs(0.055, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(links), "u1"), (links[:, 0], links[:, 1])),
        shape=(len(count), len(count)),
    )
    num, comp = connected_components(graph, directed=False)
    voxelcount = np.bincount(comp)
    labels = comp[inverse]
    return [
        np.flatnonzero(labels == i)
        for i in range(num)
        if voxelcount[i] >= 3 and np.count_nonzero(labels == i) >= 12
    ]


def lift_objects(
    native,
    refined,
    semantic,
    instance,
    classes,
    *,
    sensor,
    native_trajectory,
    discovery_dir,
    primary_trajectory=None,
    secondary_trajectory=None,
    source_index=None,
    corroborating_names=False,
    extend_existing=False,
):
    """Return (index/label_id/instance_id/object_id, class dictionary, evidence receipt)."""
    discovery_dir = Path(discovery_dir)
    ledger = read(discovery_dir / "detections.json")
    cap = discovery_dir / "captions.json"
    if digest(cap) != ledger["caption_sha256"] or read(cap)["scene"] != ledger["scene"]:
        raise ValueError("Detection ledger does not match its source captions")
    nominations = Counter(
        normalized(t) for r in read(cap)["samples"] for t in set(r["terms"])
    )
    terms = sorted({normalized(t) for t in ledger["terms"]})
    if any(nominations[t] < 2 for t in terms):
        raise ValueError("Detection term lacks independent caption nominations")
    families = {}
    if corroborating_names:
        from overlapping_names import alias_groups, paired_masks, queried_groups
        families = alias_groups(terms)
        terms = sorted(set(families.values()))
    term_ids = {t: i for i, t in enumerate(terms)}
    cls = {int(k): v for k, v in classes.items()}
    encoded = {normalized(v): k for k, v in cls.items()}
    sem = np.asarray(semantic)
    inst = np.asarray(instance)
    xyz = coordinates(refined).astype("f4")
    colors = rgb(refined).astype("i2")
    n = len(refined)
    cut = len(native)
    if (
        len(sem) != n
        or len(inst) != n
        or cut > n
        or not np.array_equal(rgb(native), colors[:cut])
        or set(np.unique(sem)) - set(cls)
    ):
        raise ValueError("Visible labels or RGB vertex lineage do not match the map")
    rows = sorted(ledger["frames"], key=lambda r: r["frame_id"])
    if corroborating_names:
        rows = [r for r in rows if queried_groups(r, families)]
    if len({r["frame_id"] for r in rows}) != len(rows) or len(rows) >= 65535:
        raise ValueError("Invalid detection frame sequence")
    known = (
        {r["frame_id"]: r["color_sha256"] for r in read(source_index)}
        if source_index
        else {}
    )
    geometries = [
        (
            0,
            xyz[:cut] if primary_trajectory else coordinates(native).astype("f4"),
            estimated_poses(primary_trajectory or native_trajectory)[0],
        )
    ]
    if secondary_trajectory:
        geometries.append((cut, xyz[cut:], estimated_poses(secondary_trajectory)[0]))
    counts = np.zeros((len(terms), n), "u2")
    trials = np.zeros_like(counts)
    track = np.zeros((len(terms), n), "i4")
    first = np.zeros_like(counts)
    separated = np.zeros((len(terms), n), bool)
    glass_hits = np.zeros(n, "u2")
    centers = [np.zeros((len(rows) + 1, 3), "f4") for _ in geometries]
    tracks = {}
    track_words = {}
    observations = 0
    next_track = 0
    visible_rows = 0
    with closing(AlignedSensor(sensor)) as camera:
        for t, row in enumerate(rows, 1):
            fid = int(row["frame_id"])
            expected = row["rgb_sha256"]
            if not 0 <= fid < len(camera.offsets):
                raise ValueError("Detection outside camera archive")
            if fid in known:
                if known[fid] != expected:
                    raise ValueError("Detection/recorded source image digest differs")
            else:
                import hashlib

                offset, size = camera.color_offsets[fid]
                camera.stream.seek(offset)
                if hashlib.sha256(camera.stream.read(size)).hexdigest() != expected:
                    raise ValueError(
                        "Pass source_index to validate re-encoded RGB in this sensor"
                    )
            if corroborating_names:
                owners, mask_terms, glass, pair_words = paired_masks(
                    discovery_dir / row["file"], row, camera, term_ids, families, digest, protected
                )
                query = {term_ids[v] for v in queried_groups(row, families)}
            else:
                owners, mask_terms, glass = image_masks(
                    discovery_dir / row["file"], row, camera, term_ids
                )
                query = {term_ids[normalized(v)] for v in row["queried_terms"]}
            depth = camera.depth(fid)
            measured = camera.color(fid).reshape(-1, 3).astype("i2")
            regions = {}
            for branch, (start, x, poses) in enumerate(geometries):
                if fid not in poses:
                    continue
                pose = poses[fid].astype("f4")
                centers[branch][t] = pose[:3, 3]
                j, p = projected(x, pose, camera, depth, measured, colors, start)
                visible_rows += len(j)
                for c in query:
                    trials[c, j] += 1
                glass_hits[j[glass.ravel()[p]]] += 1
                who = owners.ravel()[p]
                good = who >= 0
                j, who = j[good], who[good]
                if not len(j):
                    continue
                order = np.argsort(who, kind="stable")
                idx = j[order]
                ids = who[order]
                for inds in np.split(
                    np.arange(len(order)), np.flatnonzero(ids[1:] != ids[:-1]) + 1
                ):
                    regions.setdefault(int(ids[inds[0]]), []).append(
                        (branch, idx[inds])
                    )
            # Exclusively associate each detection in the physical frame with at most
            # one previous 3D track, using supported vertices shared between views.
            proposed = []
            for m, sub in regions.items():
                c = mask_terms[m]
                pts = np.concatenate([j for _, j in sub])
                prev = track[c, pts]
                old, freq = np.unique(prev[prev > 0], return_counts=True)
                strength = int(freq.max()) if len(freq) else 0
                assoc = (
                    int(old[freq.argmax()])
                    if strength >= max(5, 0.65 * freq.sum())
                    else 0
                )
                proposed.append((-strength, m, assoc))
            assigned = set()
            for _, m, assoc in sorted(proposed):
                c = mask_terms[m]
                if not assoc or assoc in assigned:
                    next_track += 1
                    assoc = next_track
                    tracks[assoc] = []
                assigned.add(assoc)
                tracks[assoc].append((fid, m))
                if corroborating_names:
                    track_words.setdefault(assoc, Counter()).update(pair_words[m])
                for branch, js in regions[m]:
                    j = js[(track[c, js] == 0) | (track[c, js] == assoc)]
                    new = first[c, j] == 0
                    track[c, j[new]] = assoc
                    first[c, j[new]] = t
                    prior = first[c, j]
                    d = np.linalg.norm(
                        centers[branch][prior] - centers[branch][t], axis=1
                    )
                    separated[c, j[d >= BASELINE_M]] = True
                    counts[c, j] += 1
                observations += 1
    output_sem = sem.copy()
    output_id = inst.copy()
    next_id = int(inst.max(initial=0))
    objects = []
    attempted = 0
    ambiguous = 0
    unconnected = 0
    if terms:
        best = counts.argmax(axis=0)
        where = np.arange(n)
        vote = counts[best, where]
        tested = trials[best, where]
        all_votes = counts.sum(axis=0)
        broad_ids = [i for i, v in cls.items() if normalized(v) in BROAD]
        soft = np.isin(sem, broad_ids)
        existing_protected = np.isin(sem, [i for i, v in cls.items() if protected(v)])
        # A difficult relabel of an existing named object needs a third witness
        # and stronger agreement than assigning a broad background surface.
        base_ok = (
            (vote >= (3 if extend_existing else 2))
            & separated[best, where]
            & (2 * vote.astype("i4") > tested)
            & (2 * vote.astype("i4") > all_votes)
            & ~existing_protected
            & (glass_hits == 0)
        )
        for c, term in enumerate(terms):
            if term in BROAD or term in NON_OBJECTS or protected(term):
                continue
            oldcode = encoded.get(term, -1)
            replace = (
                soft
                | (sem == oldcode)
                | ((vote >= 3) & (4 * vote.astype("i4") >= 3 * tested))
            )
            eligible = np.flatnonzero(base_ok & (best == c) & replace)
            if len(eligible) < 12:
                continue
            group = track[c, eligible]
            order = np.argsort(group, kind="stable")
            ids = eligible[order]
            owners = group[order]
            stable = np.flatnonzero((sem == oldcode) & (inst > 0))
            nearby = cKDTree(xyz[stable]) if len(stable) >= 2 else None
            for groupidx in np.split(
                np.arange(len(ids)), np.flatnonzero(owners[1:] != owners[:-1]) + 1
            ):
                j = ids[groupidx]
                tid = int(owners[groupidx[0]])
                components = sorted(physical_components(xyz[j]), key=len, reverse=True)
                anchored_track = np.any((sem[j] == oldcode) & (inst[j] > 0))
                for component_number, part in enumerate(components):
                    attempted += 1
                    k = j[part]
                    needs = (sem[k] != oldcode) | (inst[k] <= 0)
                    if not np.any(needs):
                        continue
                    anchored = inst[k][(sem[k] == oldcode) & (inst[k] > 0)]
                    if not len(anchored) and nearby is not None:
                        dist, adj = nearby.query(xyz[k], k=2, distance_upper_bound=0.06)
                        found = np.flatnonzero(np.isfinite(dist[:, 1]))
                        a, b = stable[adj[found]].T
                        touches = (
                            (inst[a] == inst[b])
                            & (np.abs(colors[a] - colors[k[found]]).mean(axis=1) <= 24)
                            & (np.abs(colors[b] - colors[k[found]]).mean(axis=1) <= 24)
                        )
                        if touches.sum() >= max(3, 0.25 * len(k)):
                            anchored = inst[a[touches]]
                    anchors, nn = np.unique(anchored, return_counts=True)
                    if len(anchors) > 1 and nn.max() < 0.80 * nn.sum():
                        ambiguous += 1
                        continue
                    if len(anchors):
                        # Preserve all original positive IDs on already named points.
                        ident = int(anchors[nn.argmax()])
                    else:
                        if extend_existing:
                            continue
                        # Sparse coverage can break one observed SAM object into islands.
                        # Only its largest measured component may introduce an identity.
                        if component_number or anchored_track:
                            unconnected += 1
                            continue
                        next_id += 1
                        ident = next_id
                    if term not in encoded:
                        code = max(cls, default=0) + 1
                        cls[code] = term
                        encoded[term] = code
                    code = encoded[term]
                    change = k[needs]
                    output_sem[change] = code
                    output_id[change] = ident
                    objects.append(
                        dict(
                            term=term,
                            instance_id=ident,
                            reused=bool(len(anchors)),
                            track=tid,
                            verified_points=len(k),
                            changed_points=len(change),
                            min_positive_views=int(vote[change].min()),
                            max_positive_views=int(vote[change].max()),
                            mask_frames=tracks[tid],
                            **({"observed_names": sorted(name for name, count in track_words[tid].items() if count >= 2)}
                               if corroborating_names else {}),
                            min_xyz=xyz[k].min(axis=0).tolist(),
                            max_xyz=xyz[k].max(axis=0).tolist(),
                        )
                    )
    idx = np.flatnonzero((output_sem != sem) | (output_id != inst))
    overlay = dict(
        index=idx.astype("i4"),
        label_id=output_sem[idx].astype("i4"),
        instance_id=output_id[idx].astype("i4"),
        object_id=np.zeros(len(idx), "i4"),
    )
    report = dict(
        caption_sha256=ledger["caption_sha256"],
        detections_sha256=digest(discovery_dir / "detections.json"),
        policy_sha256=digest(Path(__file__)),
        rows=n,
        frames=len(rows),
        terms=len(terms),
        rgbd_visible_observations=visible_rows,
        projected_masks=observations,
        tracks=next_track,
        physical_components=attempted,
        ambiguous_instances=ambiguous,
        unconnected_islands_withheld=unconnected,
        protected_glass_ray_vertices=int(np.count_nonzero(glass_hits)),
        changed_points=len(idx),
        new_instances=sum(not o["reused"] for o in objects),
        min_translation_m=BASELINE_M,
        min_mask_score=MIN_SCORE,
        objects=objects,
    )
    return overlay, cls, report

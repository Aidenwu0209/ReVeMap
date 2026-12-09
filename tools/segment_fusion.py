"""Fuse per-view votes on neighboring geometric segments of an open RGB-D map."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from heavy_rgbd_anchors import original_words
from heavy_rgbd_camera import OPENING, STRUCTURE, WEAK
from heavy_rgbd_association import compatible_owner
from heavy_rgbd_policy import preserve_last_occurrence
from surface_graph import grouped_mode


def geometric_segments(xyz, rgb):
    """Split the surface at discontinuities, then retain compatible links between patches."""
    count = len(xyz)
    tree = cKDTree(xyz)
    normals = np.empty_like(xyz)
    flat = np.zeros(count, bool)
    for start in range(0, count, 18000):
        sl = slice(start, start + 18000)
        _, ix = tree.query(xyz[sl], k=np.arange(1, min(12, count) + 1))
        local = xyz[ix] - xyz[ix].mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))
        normals[sl] = vectors[:, :, 0]
        flat[sl] = (values[:, 1] > 1e-5) & (values[:, 0] < 0.19 * values[:, 1])
    i, j = tree.query_pairs(0.068, output_type="ndarray").T
    delta = xyz[j] - xyz[i]
    color_distance = np.linalg.norm(rgb[i] - rgb[j], axis=1)
    cosine = np.abs(np.einsum("ij,ij->i", normals[i], normals[j]))
    across = np.maximum(
        np.abs(np.einsum("ij,ij->i", delta, normals[i])),
        np.abs(np.einsum("ij,ij->i", delta, normals[j])),
    )
    on_plane = flat[i] & flat[j]
    compatible = (color_distance < 43) & (
        ~on_plane | ((cosine > 0.83) & (across < 0.032))
    )
    i, j = i[compatible], j[compatible]
    # Bounding patch extent prevents an accidental weak link from joining a whole room.
    tile = np.floor((xyz - xyz.min(axis=0)) / 0.30).astype(np.int32)
    inside = np.all(tile[i] == tile[j], axis=1)
    links = coo_matrix(
        (np.ones(inside.sum(), np.uint8), (i[inside], j[inside])), shape=(count, count)
    )
    n, node = connected_components(links, directed=False)
    a, b = node[i[~inside]], node[j[~inside]]
    weights = np.ones(len(a), np.float32)
    boundary = coo_matrix((weights, (a, b)), shape=(n, n)).tocsr()
    boundary = boundary + boundary.T
    boundary.data[boundary.data < 3] = 0
    boundary.eliminate_zeros()
    degree = np.asarray(boundary.sum(axis=1)).ravel()
    return node, boundary.multiply(1 / np.maximum(1, degree)[:, None]).tocsr()


def segment_words(vertices, classes, native, general, indoor, node, graph):
    inverse = general["inverse"]
    n_cells = len(node)
    old = vertices["semantic_id"]
    names = np.array(
        [
            classes.get(str(i), "").strip().casefold()
            for i in range(max(map(int, classes)) + 1)
        ]
    )
    native_words = {x.strip().casefold() for x in native.values()}
    native_id = original_words(vertices, classes, native)
    opened = np.isin(names, list(OPENING | {"blinds"}))
    structure = np.isin(names, list(STRUCTURE))
    masked = np.isin(names, list(WEAK))
    original_mode, top = grouped_mode(inverse, old, n_cells)
    node_count = graph.shape[0]
    labels = np.unique(np.concatenate((old, general["term"], indoor["term"])))
    labels = labels[labels >= 0]
    n_labels = len(labels)

    def histogram(term, weight):
        valid = (term >= 0) & (weight > 0)
        ids = node[valid].astype(np.int64) * n_labels + np.searchsorted(
            labels, term[valid]
        )
        return (
            np.bincount(ids, weights=weight[valid], minlength=node_count * n_labels)
            .reshape(node_count, n_labels)
            .astype("f4")
        )

    def distribution(v):
        return v / np.maximum(v.sum(1, keepdims=True), 1e-6)

    prior = histogram(
        original_mode, top / general["occupancy"] * ~masked[original_mode]
    )

    def visual(evidence):
        quality = evidence["share"] * evidence["prob"]
        weight = np.minimum(evidence["votes"], 3) * quality * (quality >= 0.50)
        return histogram(evidence["term"], weight)

    indoor_hist = visual(indoor)
    broad_hist = visual(general)
    vision = indoor_hist + 0.62 * broad_hist

    def mix(h):
        # Normalize at each patch so a large wall does not dominate a small adjacent object.
        return distribution(h) * np.minimum(h.sum(1, keepdims=True) / 6, 1)

    joint = 1.5 * mix(prior) + 1.25 * mix(indoor_hist) + 0.70 * mix(broad_hist)
    joint = distribution(joint)
    messages = graph @ joint
    belief = distribution(joint + 0.62 * messages)
    choice = belief.argmax(1)
    idx = np.arange(node_count)
    best = labels[choice]
    visual_ratio = distribution(vision)[idx, choice]
    visual_strength = vision[idx, choice]
    prior_ratio = distribution(prior)[idx, choice]
    node_accept = (
        (belief[idx, choice] >= 0.70)
        & (visual_ratio >= 0.62)
        & (visual_strength >= 2.0)
        & ((prior_ratio >= 0.54) | ((visual_ratio >= 0.87) & (visual_strength >= 8)))
    )
    cell_target = best[node]
    seen_nearby = (
        (general["votes"] > 0)
        & (general["term"] == cell_target)
        & (general["share"] >= 0.63)
    )
    seen_indoor = (
        (indoor["votes"] > 0)
        & (indoor["term"] == cell_target)
        & (indoor["share"] >= 0.68)
    )
    group = node[inverse]
    new = best[group]
    native_agrees = native_id == new
    locally_seen = (seen_nearby | seen_indoor)[inverse]
    most = (prior_ratio[group] >= 0.83) & (visual_ratio[group] >= 0.81)
    accept = node_accept[group] & (locally_seen | native_agrees | most)
    strong = (seen_nearby & seen_indoor)[inverse] & (visual_ratio[group] >= 0.84)
    protect = ~np.isin(names[old], list(native_words | WEAK)) | (
        vertices["grounded_name_id"] > 0
    )
    accept &= ~protect & ~opened[old] & (~opened[new] | (native_agrees & strong))
    thing_to_room = ~structure[old] & ~masked[old] & structure[new]
    accept &= ~thing_to_room | (strong & native_agrees)
    accept &= (
        (native_id != old)
        | native_agrees
        | strong
        | ((prior_ratio[group] >= 0.88) & locally_seen)
    )
    chosen = np.where(accept, new, old)
    chosen = preserve_last_occurrence(
        old, compatible_owner(vertices, classes, chosen), len(names)
    )
    return chosen


def segment_owners(vertices, words, classes, general, node, cut):
    """Recover missing assignments from stable, same-name segment and upstream object evidence."""
    owners = vertices["instance_id"]
    native = vertices["native_source_instance_id"]
    inverse = general["inverse"]
    centroid = general["xyz"]
    names = np.array(
        [
            classes.get(str(i), "").strip().casefold()
            for i in range(max(map(int, classes)) + 1)
        ]
    )
    eligible = ~np.isin(
        names[words], list(WEAK | STRUCTURE | {"otherfurniture", "other furniture"})
    )
    known = (owners > 0) & eligible & (vertices["semantic_id"] == words)
    group = node[inverse]

    # The same geometric patch may include the touching surfaces of two differently named objects.
    def owner_consensus(keys, min_support, purity):
        _, g = np.unique(keys, return_inverse=True)
        g = g.ravel()
        n = int(g.max()) + 1
        value, votes = grouped_mode(g[known], owners[known], n)
        total = np.bincount(g[known], minlength=n)
        return np.where((votes >= min_support) & (votes >= purity * total), value, 0)[g]

    patch_id = owner_consensus(group.astype("i8") * len(names) + words, 9, 0.92)
    n_native = int(max(native.max(), 0)) + 1
    branch = np.arange(len(words)) >= cut
    native_key = (branch.astype("i8") * n_native + np.maximum(0, native)) * len(
        names
    ) + words
    native_id = owner_consensus(native_key, 32, 0.94)
    native_id[native <= 0] = 0
    candidate = np.where(native_id > 0, native_id, patch_id)
    take = (
        (owners <= 0)
        & eligible
        & (candidate > 0)
        & ((native_id <= 0) | (patch_id <= 0) | (patch_id == native_id))
    )
    out = owners.copy()
    for code in np.unique(words[take]):
        sources = np.flatnonzero(known & (words == code))
        queries = np.flatnonzero(take & (words == code))
        if not len(sources):
            continue
        # Independent voters are occupied surface cells, not duplicate observations of one map vertex.
        _, selected = np.unique(
            inverse[sources].astype("i8") * (int(owners.max()) + 1) + owners[sources],
            return_index=True,
        )
        refs = sources[selected]
        tree = cKDTree(centroid[inverse[refs]])
        qcells, qmap = np.unique(inverse[queries], return_inverse=True)
        dist, ix = tree.query(centroid[qcells], k=np.arange(1, min(8, len(refs)) + 1))
        qmap = qmap.ravel()
        proposed = candidate[queries]
        d = dist[qmap]
        matching = owners[refs[ix[qmap]]] == proposed[:, None]
        agree = np.sum(matching & (d < 0.21), axis=1)
        disagree = np.any(~matching & (d < np.minimum(0.18, d[:, :1] + 0.07)), axis=1)
        measured = (general["votes"][inverse[queries]] > 0) & (
            general["term"][inverse[queries]] == code
        )
        joint = (native_id[queries] == proposed) & (patch_id[queries] == proposed)
        ok = (agree >= 3) & ~disagree & matching[:, 0]
        ok &= (
            (joint & (d[:, 0] < 0.20))
            | ((native_id[queries] == proposed) & (d[:, 0] < 0.15))
            | ((patch_id[queries] == proposed) & measured & (d[:, 0] < 0.085))
        )
        out[queries[ok]] = proposed[ok]
    return out


def segment_review(vertices, classes, native, general, indoor, cut, *, geometry=None):
    """Review the supplied map, preserving its open class table, measured coordinates and positive IDs."""
    if geometry is None:
        geometry = geometric_segments(general["xyz"], general["rgb"])
    node, graph = geometry
    words = segment_words(vertices, classes, native, general, indoor, node, graph)
    owners = segment_owners(vertices, words, classes, general, node, cut)
    return words, owners

"""Fill explicitly unnamed public vertices from measured neighbors or a coherent registered object."""
import numpy as np
from scipy.spatial import cKDTree


EMPTY_NAMES = {"unknown", "unlabeled", "unlabelled"}
STRUCTURES = {"wall", "floor", "ceiling"}
APERTURES = {"door", "curtain", "window", "showercurtain", "shower curtain"}
# Only used for comparing votes on a gap; never used to rename an existing vertex.
VOTE_SYNONYMS = {"couch": "sofa", "fridge": "refrigerator", "bookcase": "bookshelf",
                 "refridgerator": "refrigerator", "shower curtain": "showercurtain"}


def fill_public_gaps(vertices, classes, native_classes):
    """Return a sparse real-label layer. Every named input vertex and its ID keep their values."""
    names = {int(key): value.strip().lower() for key, value in classes.items()}
    codes = {label: code for code, label in names.items()}
    empty_codes = [code for code, label in names.items() if label in EMPTY_NAMES]
    structure_codes = [code for code, label in names.items() if label in STRUCTURES]
    protected_codes = [code for code, label in names.items() if label in APERTURES]
    actual = vertices["semantic_id"]
    gaps = np.isin(actual, empty_codes)
    targets = np.flatnonzero(gaps)
    layer = {key: np.empty(0, "i4") for key in ("index", "label_id", "instance_id", "object_id")}
    audit = {"unnamed_vertices": len(targets), "from_local_neighbors": 0, "from_registered_objects": 0}
    if not len(targets):
        return layer, audit

    labels = actual.copy()
    instance = vertices["instance_id"]
    for old, canonical in VOTE_SYNONYMS.items():
        if old in codes and canonical in codes:
            labels[actual == codes[old]] = codes[canonical]
    proposed = vertices["benchmark_semantic_id"]
    shape = vertices["benchmark_instance_id"]
    raw = vertices["native_source_semantic_id"]
    witness = np.full(len(vertices), -1, "i4")
    for key, label in native_classes.items():
        tag = label.strip().lower()
        witness[raw == int(key)] = codes.get(VOTE_SYNONYMS.get(tag, tag), -1)

    tracked = (labels == witness) & (vertices["native_source_instance_id"] > 0)
    natural = ~np.isin(labels, np.unique(proposed)) & ~gaps
    structure = np.isin(labels, structure_codes)
    stable = ~gaps & ~np.isin(labels, protected_codes)
    stable &= (labels == proposed) | tracked | (natural & (instance > 0))
    stable &= (instance > 0) | structure
    seeds = np.flatnonzero(stable)
    result = actual[targets].copy()
    owners = instance[targets].copy()
    if len(seeds) >= 3:
        xyz = np.column_stack([vertices[axis] for axis in ("x", "y", "z")]).astype("f4")
        colors = np.column_stack([vertices[name] for name in ("red", "green", "blue")]).astype("i2")
        tree = cKDTree(xyz[seeds])
        for offset in range(0, len(targets), 70000):
            batch = targets[offset : offset + 70000]
            dist, neighbors = tree.query(xyz[batch], k=3, distance_upper_bound=.12)
            within = np.flatnonzero(np.isfinite(dist[:, -1]))
            near = seeds[neighbors[within]]
            word = labels[near[:, 0]]
            agrees = (labels[near] == word[:, None]).all(axis=1)
            consistent = (np.abs(colors[near] - colors[batch[within], None]).mean(axis=2) <= 30).sum(axis=1) >= 2
            oid = instance[near[:, 0]]
            same_object = (oid > 0) & (instance[near] == oid[:, None]).all(axis=1)
            is_structure = np.isin(word, structure_codes)
            keep = agrees & consistent & (same_object | is_structure)
            position = offset + within[keep]
            result[position] = word[keep]
            owners[position] = np.where(is_structure[keep], 0, oid[keep])
            audit["from_local_neighbors"] += len(position)

    # A physical proposal may carry any public noun. Count the unnamed vertices in
    # its denominator, preventing a small named island from repainting a large gap.
    registered = (shape > 0) & ~np.isin(proposed, empty_codes + structure_codes)
    missing = np.isin(result, empty_codes)
    for ident in np.unique(shape[targets[missing & registered[targets]]]):
        region = np.flatnonzero((shape == ident) & registered)
        seen = region[~gaps[region]]
        if not len(seen):
            continue
        terms, votes = np.unique(labels[seen], return_counts=True)
        term = terms[votes.argmax()]
        if term in protected_codes or 3 * votes.max() < 2 * len(region):
            continue
        supporting_ids = instance[seen[labels[seen] == term]]
        positive = supporting_ids[supporting_ids > 0]
        if not len(positive):
            continue
        candidates, counts = np.unique(positive, return_counts=True)
        if 3 * counts.max() < 2 * len(positive):
            continue
        positions = np.flatnonzero(missing & registered[targets] & (shape[targets] == ident))
        result[positions] = term
        owners[positions] = candidates[counts.argmax()]
        audit["from_registered_objects"] += len(positions)
    accepted = ~np.isin(result, empty_codes)
    indices = targets[accepted].astype("i4")
    layer = dict(index=indices, label_id=result[accepted].astype("i4"),
                 instance_id=owners[accepted].astype("i4"), object_id=np.zeros(len(indices), "i4"))
    return layer, audit

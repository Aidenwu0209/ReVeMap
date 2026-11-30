"""Count corroborating names for the same physical mask once per camera view."""

from collections import Counter, defaultdict

import cv2
import numpy as np

from natural_semantics import normalized


# The representative names describe the shared concept. A detached television
# and a monitor remain distinct physical objects even when their terms overlap.
EQUIVALENTS = {
    "display": (
        "screen",
        "display",
        "monitor",
        "tv",
        "television",
        "computer screen",
        "television screen",
        "tv screen",
        "display screen",
    ),
    "trash bin": (
        "trash can",
        "trash bin",
        "garbage bin",
        "garbage can",
        "wastebasket",
        "waste bin",
    ),
    "sofa": ("sofa", "couch"),
    "refrigerator": ("fridge", "refrigerator"),
    "laptop": ("laptop", "laptop computer", "notebook computer"),
    "air conditioner": ("air conditioner", "air conditioning unit", "ac unit"),
    "cart": ("cart", "trolley"),
    "bookcase": ("bookshelf", "bookcase"),
    "box": ("box", "cardboard box", "carton"),
}
KEYS = {name: group for group, names in EQUIVALENTS.items() for name in names}


def preserve_attributed_surfaces(
    native, labels, overlay, classes, native_classes, closed_classes
):
    indices = overlay["index"]
    names = {int(k): normalized(v) for k, v in classes.items()}
    original_names = {int(k): normalized(v) for k, v in native_classes.items()}
    current = labels[indices]
    original = np.full(len(indices), -1, dtype="i4")
    primary = indices < len(native)
    original[primary] = native["semantic_id"][indices[primary]]
    broad = {"wall", "floor", "unknown", "unlabeled", "otherfurniture"}
    keep = np.isin(current, list(map(int, closed_classes)))
    for i, (prior, candidate, raw) in enumerate(
        zip(current, overlay["label_id"], original, strict=True)
    ):
        name = names[int(prior)]
        if KEYS.get(name, name) == names[int(candidate)] or (
            original_names.get(int(raw)) == name and name not in broad
        ):
            keep[i] = False
    return {k: v[keep] for k, v in overlay.items()}


def alias_groups(terms):
    families = defaultdict(set)
    for t in terms:
        term = normalized(t)
        key = KEYS.get(term)
        if key is not None:
            families[key].add(term)
    return {term: k for k, v in families.items() if len(v) >= 2 for term in v}


def queried_groups(row, families):
    terms = {normalized(t) for t in row["queried_terms"]}
    counts = Counter(families[t] for t in terms if t in families)
    return {t for t, n in counts.items() if n >= 2}


def paired_masks(path, row, camera, term_ids, families, digest, protected):
    """Accept only intersecting interiors from comparable masks for distinct prompts."""
    if digest(path) != row["sha256"]:
        raise ValueError("Changed RGB mask artifact")
    h, w = camera.shape
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(int(k) for k in z["shape"])
        masks, names, scores = z["masks"], z["terms"], z["scores"]
        if (
            shape != camera.color_shape
            or len(names) != row["count"]
            or masks.shape != (len(names), (shape[0] * shape[1] + 7) // 8)
            or len(scores) != len(names)
        ):
            raise ValueError("Mask array and sensor image dimensions differ")
        candidates = defaultdict(list)
        glass = np.zeros((h, w), bool)
        queries = {normalized(t) for t in row["queried_terms"]}
        selected = queried_groups(row, families)
        kernel = np.ones((3, 3), "u1")
        for packed, name, score in zip(masks, names, scores, strict=True):
            term = normalized(name)
            if term not in queries or not np.isfinite(score):
                raise ValueError("Invalid mask detection")
            if score < 0.70:
                continue
            family = families.get(term)
            if not protected(term) and family not in selected:
                continue
            mask = np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape)
            if not camera.aligned:
                mask = cv2.remap(mask, camera.mx, camera.my, cv2.INTER_NEAREST)
            if protected(term):
                glass |= mask.astype(bool)
            elif family in selected:
                mask = cv2.erode(
                    mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
                )
                x, y, bw, bh = cv2.boundingRect(mask)
                if bw and bh:
                    candidates[family].append(
                        (
                            term,
                            float(score),
                            mask,
                            int(mask.sum()),
                            x,
                            y,
                            x + bw,
                            y + bh,
                        )
                    )
    owner = np.full((h, w), -1, "i4")
    owner_family = np.full((h, w), -1, "i4")
    ambiguous = np.zeros((h, w), bool)
    best = np.zeros((h, w), "f4")
    ids = []
    words = []
    for family, parts in candidates.items():
        code = term_ids[family]
        for i, (a, sc, m, area, x, y, X, Y) in enumerate(parts):
            for b, sb, n, other, u, v, U, V in parts[:i]:
                if a == b:
                    continue
                x0, y0, x1, y1 = max(x, u), max(y, v), min(X, U), min(Y, V)
                if x0 >= x1 or y0 >= y1:
                    continue
                loc = np.s_[y0:y1, x0:x1]
                inside = (m[loc] & n[loc]).astype(bool)
                inter = int(inside.sum())
                if inter < 0.72 * max(area, other) or inter < 0.65 * (
                    area + other - inter
                ):
                    continue
                ambiguous[loc] |= (
                    inside & (owner_family[loc] >= 0) & (owner_family[loc] != code)
                )
                stronger = inside & (min(sc, sb) > best[loc])
                if not stronger.any():
                    continue
                owner[loc][stronger] = len(ids)
                owner_family[loc][stronger] = code
                best[loc][stronger] = min(sc, sb)
                ids.append(code)
                words.append((a, b))
    owner[ambiguous | glass] = -1
    return owner, ids, glass, words

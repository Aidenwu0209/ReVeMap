"""Features and portable tree-ensemble inference for open-map graph messages."""

import numpy as np
from surface_graph import grouped_mode
from heavy_rgbd_anchors import original_words
from heavy_rgbd_camera import WEAK, OPENING, STRUCTURE
from heavy_rgbd_association import compatible_owner
from heavy_rgbd_policy import preserve_last_occurrence

VOCAB = (
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "showercurtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
)


def normal(w):
    return (
        str(w)
        .strip()
        .casefold()
        .replace("refridgerator", "refrigerator")
        .replace("shower curtain", "showercurtain")
        .replace("other furniture", "otherfurniture")
    )


def candidates(
    vertices, classes, native, g, ind, anc, geom, graph_word, measured, metadata, net
):
    old = vertices["semantic_id"]
    ids = vertices["instance_id"]
    iv = g["inverse"]
    n = len(g["xyz"])
    ng = int(geom.max()) + 1
    width = max(map(int, classes)) + 1
    names = [normal(classes.get(str(k), "")) for k in range(width)]
    standard = np.array(
        [VOCAB.index(w) if w in VOCAB else 20 for w in names], dtype="i4"
    )
    weak = np.isin(names, list(WEAK))
    lock = np.isin(names, [normal(x) for x in OPENING | {"blinds"}])
    struct = np.isin(names, list(STRUCTURE))
    allowed = (
        np.isin(names, [normal(x) for x in native.values()]) & (standard < 20) & ~lock
    )
    own_ids, owner = np.unique(ids, return_inverse=True)
    owner = owner.ravel()
    groupkey = (iv.astype("i8") * width + old) * len(own_ids) + owner
    _, first, rev = np.unique(groupkey, return_index=True, return_inverse=True)
    rev = rev.ravel().astype("i4")
    base = old[first]
    cell = iv[first]
    og = owner[first]
    pos = own_ids[og] > 0
    source = original_words(vertices, classes, native)
    native_mode, count = grouped_mode(rev, np.maximum(0, source + 1), len(first))
    native_mode -= 1
    nat_fraction = count / np.maximum(1, np.bincount(rev))
    mode, pop = grouped_mode(iv, old, n)
    hist = np.bincount(geom.astype("i8") * width + mode, minlength=ng * width).reshape(
        ng, width
    )
    frac = hist / np.maximum(1, hist.sum(1, keepdims=True))
    best = frac.argmax(1)
    oh = np.bincount(
        owner.astype("i8") * width + old, minlength=len(own_ids) * width
    ).reshape(len(own_ids), width)
    of = oh / np.maximum(1, oh.sum(1, keepdims=True))
    dominant = of.argmax(1)
    learned = np.zeros((len(own_ids), width), dtype="f4")
    mdl_ids = np.asarray(net["node_ids"])
    lookup = {i: j for j, i in enumerate(mdl_ids)}
    class_idx = {w: i for i, w in enumerate(names)}
    for j, i in enumerate(own_ids):
        if i <= 0 or int(i) not in lookup:
            continue
        p = net["node_prob"][lookup[int(i)]]
        for k, w in enumerate(metadata["classes"]):
            dest = class_idx.get(normal(w))
            if dest is not None:
                learned[j, dest] += p[k]
    md = learned.argmax(1)
    md[learned.max(1) == 0] = -1
    maskword = measured["cell_word"]
    maskvotes = measured["votes"]
    maskshare = measured["share"]
    graphmode, _ = grouped_mode(rev, graph_word, len(first))
    proposals = np.column_stack(
        [
            ind["term"][cell],
            g["term"][cell],
            anc["local"][cell],
            anc["tree"][cell],
            native_mode,
            best[geom[cell]],
            np.where(pos, dominant[og], -1),
            maskword[cell],
            md[og],
            graphmode,
        ]
    ).astype("i4")
    proposals.sort(axis=1)
    eligible = (
        (proposals >= 0)
        & (proposals != base[:, None])
        & allowed[np.maximum(0, proposals)]
        & ((weak[base] | allowed[base])[:, None])
    )
    eligible[:, 1:] &= proposals[:, 1:] != proposals[:, :-1]
    idx, col = np.nonzero(eligible)
    cand = proposals[idx, col]
    c = cell[idx]
    oldcode = base[idx]
    oo = og[idx]
    have = pos[idx]
    if len(cand) == 0:
        return rev, idx, cand, np.empty((0, 0), dtype="f4")

    def cv(e):
        good = e["votes"][c] > 0
        agree = good & (e["term"][c] == cand)
        retain = good & (e["term"][c] == oldcode)
        return (
            agree,
            retain,
            [
                agree,
                retain,
                np.minimum(4, e["votes"][c]),
                e["share"][c],
                e["prob"][c],
                np.minimum(7, e["seen"][c]),
            ],
        )

    b, bo, bf = cv(ind)
    a, ao, af = cv(g)
    loc = anc["local"][c] == cand
    tree = anc["tree"][c] == cand
    nat = native_mode[idx] == cand
    ngraph = graphmode[idx] == cand
    mask = (maskword[c] == cand) & (maskvotes[c] > 0)
    same = have & (dominant[oo] == cand)
    neural = learned[oo, cand]
    old_neural = learned[oo, oldcode]
    votes = (
        b.astype("i4") + a + loc + tree + nat + ngraph + mask + same + (neural > 0.60)
    )
    useful = (
        (votes >= 2)
        | (mask & (maskvotes[c] >= 2))
        | (b & (ind["votes"][c] >= 2) & (ind["prob"][c] >= 0.74))
        | (nat & (nat_fraction[idx] >= 0.90))
    )
    feats = [
        standard[oldcode],
        standard[cand],
        weak[oldcode],
        struct[oldcode],
        struct[cand],
        have,
        np.log1p(g["occupancy"][c]),
        np.log1p(hist.sum(1)[geom[c]]),
        frac[geom[c], cand],
        frac[geom[c], oldcode],
        np.where(have, of[oo, cand], 0),
        np.where(have, of[oo, oldcode], 0),
        np.where(have, np.log1p(oh.sum(1)[oo]), 0),
        nat,
        native_mode[idx] == oldcode,
        nat_fraction[idx],
        loc,
        anc["local"][c] == oldcode,
        anc["purity"][c],
        np.minimum(15, anc["neighbors"][c]),
        tree,
        anc["tree"][c] == oldcode,
        anc["strength"][c],
        anc["margin"][c],
        anc["floor_plane"][c],
        anc["wall_plane"][c],
        mask,
        maskword[c] == oldcode,
        np.minimum(maskvotes[c], 5),
        maskshare[c],
        np.minimum(8, measured["observed"][c]),
        neural,
        old_neural,
        ngraph,
        votes,
        *bf,
        *af,
    ]
    X = np.column_stack([f[useful] for f in feats]).astype("f4")
    return rev, idx[useful], cand[useful], X


def forest_scores(data, X):
    out = np.zeros(len(X), dtype="f4")
    left = data["children_left"]
    right = data["children_right"]
    ft = data["feature"]
    thr = data["threshold"]
    val = data["value"]
    if not len(X):
        return out
    for start, stop in zip(data["offsets"][:-1], data["offsets"][1:]):
        node = np.full(len(X), start, "i4")
        active = np.arange(len(X))
        while len(active):
            nn = node[active]
            active = active[left[nn] >= 0]
            if not len(active):
                break
            nn = node[active]
            node[active] = start + np.where(
                X[active, ft[nn]] <= thr[nn], left[nn], right[nn]
            )
        out += val[node].astype("f4")
    return out / (len(data["offsets"]) - 1)


def accept(vertices, classes, native, rev, idx, cand, score1, score2, limits):
    old = vertices["semantic_id"]
    width = max(map(int, classes)) + 1
    if not len(idx):
        return old.copy()
    mean = (score1 + score2) / 2
    order = np.lexsort((cand, -mean, idx))
    groups = idx[order]
    first = np.r_[0, 1 + np.flatnonzero(groups[1:] != groups[:-1])]
    win = order[first]
    second = np.minimum(first + 1, len(order) - 1)
    has_second = (second != first) & (groups[second] == idx[win])
    margin = mean[win] - np.where(has_second, mean[order[second]], -1)
    take = (
        (mean[win] >= limits[0])
        & (np.minimum(score1[win], score2[win]) >= limits[1])
        & (margin >= limits[2])
    )
    mapped = np.full(int(rev.max()) + 1, -1, "i4")
    mapped[idx[win[take]]] = cand[win[take]]
    chosen = mapped[rev]
    names = [normal(classes.get(str(k), "")) for k in range(width)]
    ok = np.isin(names, [normal(w) for w in native.values()] + list(WEAK)) & ~np.isin(
        names, [normal(w) for w in OPENING | {"blinds"}]
    )
    word = np.where(
        (chosen >= 0) & ok[old] & (vertices["grounded_name_id"] == 0), chosen, old
    )
    return preserve_last_occurrence(
        old, compatible_owner(vertices, classes, word), width
    )

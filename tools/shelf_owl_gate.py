"""Use detector boxes only with local measured depth and multi-camera object evidence."""

import numpy as np


def in_box(x, y, rect, inset=0):
    x0, y0, x1, y1 = rect
    return (x >= x0 + inset) & (x <= x1 - inset) & (y >= y0 + inset) & (y <= y1 - inset)


def view_votes(pix, depth, front, occluded, boxes):
    h, w = depth.shape
    y, x = np.divmod(pix, w)
    z = depth.ravel()[pix].astype("f4")
    case = np.zeros(len(x), "f4")
    rival = np.zeros_like(case)
    books = np.zeros_like(case)
    board = np.zeros_like(case)
    for det in boxes:
        t = det["term"]
        score = float(det["score"])
        r = np.asarray(det["box"])
        area = (r[2] - r[0]) * (r[3] - r[1]) / (h * w)
        if t == "case":
            if score >= 0.08 and 0.008 < area < 0.91:
                hit = in_box(x, y, r, 2)
                case[hit] = np.maximum(case[hit], score)
        elif t == "rival":
            if score >= 0.12 and area < 0.83:
                hit = in_box(x, y, r, 3)
                rival[hit] = np.maximum(rival[hit], score)
        elif t == "wall":
            if score >= 0.16 and area < 0.50:
                hit = in_box(x, y, r, 3)
                rival[hit] = np.maximum(rival[hit], score)
        elif t in ("books", "board") and score >= 0.065 and 0.0006 < area < 0.85:
            # The photographed board/books must be physically adjacent, on a continuous measured range surface.
            # Use the closest point inside its box. Bounding-box membership alone never casts a point vote.
            xx = np.clip(x, r[0] + 2, r[2] - 2)
            yy = np.clip(y, r[1] + 2, r[3] - 2)
            span = np.hypot(xx - x, yy - y)
            close = span <= max(7, 0.049 * min(h, w))
            local = np.ones(len(x), bool)
            for c in (0.40, 0.75, 1.0):
                px = np.clip(np.rint(x + c * (xx - x)).astype("i4"), 0, w - 1)
                py = np.clip(np.rint(y + c * (yy - y)).astype("i4"), 0, h - 1)
                zz = depth[py, px].astype("f4")
                local &= (zz > 0) & (np.abs(zz - z) < 55 + 0.008 * z)
            hit = close & local
            dest = books if t == "books" else board
            dest[hit] = np.maximum(dest[hit], score)
    competing = (rival >= 0.12) & (rival >= 1.13 * case)
    support = (case >= 0.08) & ((books > 0) | (board > 0)) & ~competing & ~occluded
    return {
        "vote": support,
        "front": support & front,
        "book": support & (books > 0),
        "board": support & (board > 0),
        "veto": competing | occluded,
        "recognized": (case > 0),
        "seen": np.ones(len(x), bool),
    }


def consensus(e, geometry):
    v = e["vote"]
    veto = e["veto"]
    # Persistent wall planes need a foreground step from two independent camera positions.
    separated = (e["front"] >= 1) & (~geometry["wall_like"] | (e["front"] >= 2))
    corroborated_board = (
        geometry["good_owner"]
        & geometry["bracket"]
        & ~geometry["wall_like"]
        & (e["board"] >= 3)
    )
    physical = (
        geometry["good_owner"]
        | geometry["bracket"]
        | geometry["off_plane"]
        | (e["front"] >= 2)
    )
    return (
        (v >= 2)
        & (v >= 2 * veto + 1)
        & (v >= 0.40 * np.maximum(1, e["seen"]))
        & physical
        & (separated | corroborated_board)
    )

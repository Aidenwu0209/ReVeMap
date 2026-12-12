"""Recall an object's measured subregion inside a later group detection.

A verified return in an intermediate view provides a second witness. A later
group mask is never itself allowed to inherit the earlier object's identity.
"""

from collections import defaultdict, deque

import numpy as np
from observation_layout import _coverage, _pose, _project, _roots, side_relations
from observation_places import PastViews


def partial_support(projected, source, target):
    """Keep a distinct, measured subset only when the remainder looks different."""
    if projected is None:
        return None
    x, y, close, measured = projected
    if (
        close.sum() < 32
        or close.sum() < 0.9 * measured.sum()
        or close.sum() < 0.8 * len(x)
    ):
        return None
    mask = target["mask"] > 0
    if (mask[y, x] & close).sum() < 0.85 * close.sum():
        return None
    grid = np.zeros_like(mask)
    grid[y[close], x[close]] = True
    inside = grid & mask
    fraction = inside.sum() / max(1, mask.sum())
    if inside.sum() < 32 or not 0.14 <= fraction <= 0.60:
        return None
    rgb = target["frame"]["rgb"]
    front = np.median(rgb[inside], axis=0)
    back = np.median(rgb[mask & ~inside], axis=0)
    original = np.median(source["frame"]["rgb"][source["mask"] > 0], axis=0)
    # Compare chroma across differently exposed views; contrast within one view.
    chroma = lambda color: color - color.mean()
    contrast = float(np.linalg.norm(front - back))
    if contrast < 65 or np.linalg.norm(chroma(original) - chroma(front)) > 44:
        return None
    return inside, round(contrast, 3)


def resolve(proposals, frames):
    """Require two independent object histories to agree on the same subregion."""
    slots = defaultdict(list)
    for r in proposals:
        slots[r["group_track"]].append(r)
    keep = []
    for group, rows in sorted(slots.items()):
        ids = {v["track_id"] for v in rows}
        if len(ids) < 2 or any(
            p["group_track"] != group and p["track_id"] in ids for p in proposals
        ):
            continue
        best = [
            max(
                (v for v in rows if v["track_id"] == i),
                key=lambda r: (len(r["anchors"]), r["pose_inliers"]),
            )
            for i in sorted(ids)
        ]
        if len({v["prior_return_track"] for v in best}) != len(best):
            continue
        if any(
            abs(r["source_frame"] - s["source_frame"]) < 5
            or abs(r["confirmed_frame"] - s["confirmed_frame"]) < 5
            or frames[r["track_id"]] & frames[s["track_id"]]
            or frames[r["prior_return_track"]] & frames[s["prior_return_track"]]
            for k, r in enumerate(best)
            for s in best[:k]
        ):
            continue
        if not set.intersection(*[{j for i, j in r["anchors"]} for r in best]):
            continue
        cells = set.intersection(*[set(r["cells"]) for r in rows])
        if len(cells) < 32 or len(cells) < 0.75 * min(len(r["cells"]) for r in rows):
            continue
        if any(len(cells) < 0.50 * len(r["cells"]) for r in rows):
            continue
        keep.append(
            {
                "group_track": group,
                "frame_id": best[0]["frame_id"],
                "witnesses": [
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in ("cells", "group_track", "shape", "stride", "frame_id")
                    }
                    for r in best
                ],
                "cells": sorted(cells),
                "shape": best[0]["shape"],
                "stride": 4,
            }
        )
    return [
        r
        for r in keep
        if not any(set(r["cells"]) & set(s["cells"]) for s in keep if r is not s)
    ]


class PartMemory:
    """Bounded, causal keyframe archive indexed by observed objects and neighbors."""

    def __init__(self, capacity=384):
        self.bank = deque(maxlen=capacity)
        self.place = PastViews()
        self.links = {}
        self.last = {}
        self.frames = defaultdict(set)
        self.tests = 0

    def update(self, view, observed, events, recalled):
        now = view["id"]
        for i in observed:
            self.last[i] = now
            self.frames[i].add(now)
        for event in events:
            pair = event["earlier_track"], event["later_track"]
            if event["status"] == "confirmed":
                self.links[pair] = now
            else:
                self.links.pop(pair, None)
        regs = view["regions"]
        if len(regs) < 3 or (root := _roots(view)) is None:
            return []
        cur = {
            "id": now,
            "frame": view["frame"],
            "regions": regs,
            "root": root,
            "place": self.place.descriptor(view["frame"]["descriptors"]),
        }
        self.bank.append(cur)
        linked = {i: j for i, j in self.links if j in regs}
        linked.update({j: i for i, j in self.links if i in regs})
        if len(set(linked.values())) < 2:
            return []
        busy = set(linked.values()) | {i for pair in self.links for i in pair}
        groups = regs.keys() - busy
        if not groups:
            return []
        exclude = set(observed) | set(linked) | {r["track_id"] for r in recalled}
        previous = {
            i: (j, at)
            for (i, j), at in self.links.items()
            if i not in exclude
            and j not in observed
            and now - at >= 5
            and now - self.last[i] >= 30
        }
        if not previous:
            return []
        options = []
        for old in self.bank:
            anchors = old["regions"].keys() & linked.keys()
            candidates = old["regions"].keys() & previous.keys()
            if len(anchors) >= 2 and candidates:
                options.append(
                    (
                        len(anchors) + float(cur["place"] @ old["place"]),
                        old["id"],
                        old,
                        candidates,
                        anchors,
                    )
                )
        found = []
        for _, f, old, candidates, anchors in sorted(options, reverse=True)[:16]:
            self.tests += 1
            pose = _pose(old, cur)
            if not pose:
                continue
            t, n = pose
            inv = np.linalg.inv(t)
            supported = []
            for i in sorted(anchors):
                j = linked[i]
                a, b = old["regions"][i], regs[j]
                if (
                    min(
                        _coverage(_project(a, cur["frame"], t), b),
                        _coverage(_project(b, old["frame"], inv), a),
                    )
                    >= 0.65
                ):
                    supported.append([i, j])
            if len({pair[1] for pair in supported}) < 2:
                continue
            for i in sorted(candidates):
                sibling, at = previous[i]
                if f >= at or sibling in old["regions"]:
                    continue
                source = old["regions"][i]
                projected = _project(source, cur["frame"], t)
                for j in sorted(groups):
                    if j in old["regions"]:
                        continue
                    support = partial_support(projected, source, regs[j])
                    if support is None:
                        continue
                    mask, contrast = support
                    if any(
                        (mask & (r["mask"] > 0)).sum() > 0.04 * mask.sum()
                        for k, r in regs.items()
                        if k != j
                    ):
                        continue
                    found.append(
                        {
                            "track_id": i,
                            "group_track": j,
                            "frame_id": now,
                            "source_frame": f,
                            "prior_return_track": sibling,
                            "confirmed_frame": at,
                            "pose_inliers": n,
                            "anchors": supported,
                            "contrast": contrast,
                            "stride": 4,
                            "shape": list(mask.shape),
                            "cells": np.flatnonzero(mask).tolist(),
                        }
                    )
        kept = resolve(found, self.frames)
        for item in kept:
            j = item["group_track"]
            mask = np.zeros(item["shape"], dtype=np.uint8)
            mask.ravel()[item["cells"]] = 1
            reduced = dict(regs)
            reduced[j] = {"mask": mask, "frame": cur["frame"]}
            edges = side_relations(reduced)
            item["left_of"] = [e["right"] for e in edges if e["left"] == j]
            item["right_of"] = [e["left"] for e in edges if e["right"] == j]
        return kept

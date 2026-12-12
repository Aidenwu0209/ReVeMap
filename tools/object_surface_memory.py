"""Retrieve a measured but undetected surface without inventing a new detection."""

from collections import defaultdict, deque

import numpy as np
from observation_layout import _coverage, _pose, _project, _roots, side_relations
from observation_places import PastViews


def _mask(p, shape):
    if p is None:
        return None
    x, y, close, measured = p
    if close.sum() < 48 or close.sum() < 0.82 * measured.sum():
        return None
    grid = np.zeros(shape, np.uint8)
    grid[y[close], x[close]] = 1
    return grid


def _iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def consensus(candidates, occupied):
    """Two historical views must agree on the same currently measured surface."""
    records = {}
    for i, rows in candidates.items():
        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda x: x[1], reverse=True)
        best = None
        for q, (f, n, anchors, a) in enumerate(rows):
            for g, m, other, b in rows[q + 1 :]:
                if abs(f - g) < 5 or len(anchors | other) < 2:
                    continue
                agreement = _iou(a, b)
                if agreement < 0.55:
                    continue
                shared = a & b
                if shared.sum() < 40 or (occupied & shared).sum() > 0.03 * shared.sum():
                    continue
                if best is None or agreement > best[0]:
                    best = (
                        float(agreement),
                        (shared & ~occupied),
                        [f, g],
                        [n, m],
                        sorted(anchors | other),
                    )
        if best:
            records[i] = best
    # Never silently choose between competing historical IDs.
    rejected = set()
    for i, (_, a, *_) in records.items():
        for j, (_, b, *_) in records.items():
            if i < j and (a & b).sum() > 0.05 * min(a.sum(), b.sum()):
                rejected.update((i, j))
    return {i: v for i, v in records.items() if i not in rejected}


class SurfaceRecall:
    """Keep observed tracks and inferred present-frame support in separate fields."""

    def __init__(self, capacity=256):
        self.bank = deque(maxlen=capacity)
        self.place = PastViews()
        self.links = set()
        self.last = {}
        self.tests = 0

    def update(self, view, observed, links):
        now = view["id"]
        for i in observed:
            self.last[i] = now
        for row in links:
            pair = row["earlier_track"], row["later_track"]
            if row["status"] == "confirmed":
                self.links.add(pair)
            else:
                self.links.discard(pair)
        current = view["regions"]
        if len(current) < 2:
            return []
        root = _roots(view)
        if root is None:
            return []
        cur = dict(
            view, root=root, place=self.place.descriptor(view["frame"]["descriptors"])
        )
        self.bank.append(cur)
        lookup = {i: j for i, j in self.links if j in current}
        lookup.update({j: i for i, j in self.links if i in current})
        if len(set(lookup.values())) < 2:
            return []
        options = []
        for past in self.bank:
            if now - past["id"] < 30:
                continue
            known = lookup.keys() & past["regions"].keys()
            missing = [
                i
                for i in past["regions"]
                if i not in lookup and now - self.last[i] >= 30
            ]
            if known and missing:
                options.append(
                    (
                        len(known) + float(cur["place"] @ past["place"]),
                        past["id"],
                        past,
                        known,
                        missing,
                    )
                )
        candidates = defaultdict(list)
        for _, f, past, known, missing in sorted(options, reverse=True)[:12]:
            self.tests += 1
            pose = _pose(past, cur)
            if not pose:
                continue
            t, n = pose
            if n < 18:
                continue
            inv = np.linalg.inv(t)
            anchors = set()
            for i in known:
                j = lookup[i]
                a, b = past["regions"][i], current[j]
                fw = _coverage(_project(a, cur["frame"], t), b)
                rv = _coverage(_project(b, past["frame"], inv), a)
                if min(fw, rv) >= 0.65:
                    anchors.add(j)
            if not anchors:
                continue
            for i in missing:
                grid = _mask(
                    _project(past["regions"][i], cur["frame"], t),
                    cur["frame"]["depth"].shape,
                )
                if grid is not None:
                    candidates[i].append((f, n, anchors, grid))
        occupied = np.maximum.reduce([r["mask"] > 0 for r in current.values()])
        matched = consensus(candidates, occupied)
        regions = {i: {"mask": v[1], "frame": cur["frame"]} for i, v in matched.items()}
        relations = side_relations(regions)
        return [
            {
                "track_id": i,
                "frame_id": now,
                "source_frames": frames,
                "pose_inliers": inliers,
                "neighbor_tracks": neighbors,
                "agreement": round(iou, 5),
                "shape": list(mask.shape),
                "stride": 4,
                "cells": np.flatnonzero(mask).tolist(),
                "left_of": [e["right"] for e in relations if e["left"] == i],
            }
            for i, (iou, mask, frames, inliers, neighbors) in matched.items()
        ]

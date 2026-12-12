"""Causal re-identification from reciprocal RGB-D surface and nearby object evidence."""

from collections import defaultdict, deque

import cv2
import numpy as np

from observation_identity import measured_points
from observation_places import PastViews


def _pose(past, current):
    """Register independent views, requiring spatially distributed, metric inliers."""
    p, q = past["frame"], current["frame"]
    a, b = past["root"], current["root"]
    if a is None or b is None:
        return None
    matcher = cv2.BFMatcher()
    left = matcher.knnMatch(a, b, k=2)
    right = matcher.match(b, a)
    matches = [
        m
        for m, n in left
        if m.distance < 0.90 * n.distance and right[m.trainIdx].trainIdx == m.queryIdx
    ]
    if len(matches) < 12:
        return None
    u, v = (
        p["pixels"][[m.queryIdx for m in matches]],
        q["pixels"][[m.trainIdx for m in matches]],
    )
    source, valid = measured_points(p, u)
    target, ok = measured_points(q, v)
    keep = valid & ok
    if keep.sum() < 12:
        return None
    cv2.setRNGSeed(17)
    done, rv, tv, idx = cv2.solvePnPRansac(
        source[keep],
        v[keep],
        q["intrinsics"],
        None,
        iterationsCount=1200,
        reprojectionError=4,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not done or idx is None or len(idx) < 12:
        return None
    rot = cv2.Rodrigues(rv)[0]
    ids = np.flatnonzero(keep)[idx.ravel()]
    ids = ids[
        np.linalg.norm(source[ids] @ rot.T + tv.ravel() - target[ids], axis=1) < 0.08
    ]
    if (
        len(ids) < 12
        or np.max(np.ptp(v[ids], axis=0)) < 90
        or np.min(np.ptp(v[ids], axis=0)) < 32
    ):
        return None
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rot, tv.ravel()
    return t, len(ids)


def _project(src, dst, t):
    """Missing depth gives no vote. Count every valid contradictory point."""
    usable = cv2.erode(src["mask"], np.ones((3, 3), np.uint8))
    y, x = np.nonzero(usable)
    xyz, keep = measured_points(src["frame"], np.c_[x, y] * 4)
    if keep.sum() < max(28, 0.10 * len(x)):
        return None
    z = xyz[keep] @ t[:3, :3].T + t[:3, 3]
    k = dst["intrinsics"]
    uv = np.rint(
        (z[:, :2] / np.maximum(0.01, z[:, 2, None]) * k.diagonal()[:2] + k[:2, 2]) / 4
    ).astype(int)
    ok = ((uv >= 0) & (uv < dst["depth"].shape[::-1])).all(axis=1) & (z[:, 2] > 0.2)
    if ok.sum() < max(25, 0.55 * len(z)):
        return None
    x, y = uv[ok].T
    dep = dst["depth"][y, x] * 0.001
    measured = (dep > 0.2) & (dep < 8)
    close = (abs(dep - z[ok, 2]) < 0.05 + 0.02 * dep) & measured
    if close.sum() < 24:
        return None
    return x, y, close, measured


def _coverage(pts, target):
    if pts is None:
        return 0.0
    x, y, close, measured = pts
    inside = target["mask"][y, x] > 0
    agree = (inside & close).sum()
    if agree < 24:
        return 0.0
    return float(min(inside.mean(), agree / measured.sum()))


def _roots(view):
    f = view["frame"]["descriptors"]
    if f is not None and len(f) >= 12:
        return np.sqrt(f / np.maximum(1, f.sum(axis=1, keepdims=True)))
    return None


def side_relations(regions):
    """Direct same-tier left-of edges, relative to this recorded camera."""
    objects = {}
    for i, r in regions.items():
        y, x = np.nonzero(r["mask"])
        if len(x) < 32:
            continue
        x1, x2 = np.percentile(x, [5, 95])
        y1, y2 = np.percentile(y, [5, 95])
        d = r["frame"]["depth"][y, x] * 0.001
        d = d[(d > 0.2) & (d < 8)]
        if len(d) < max(20, 0.10 * len(x)):
            continue
        objects[i] = np.array(
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, np.median(d)]
        )
    links = []
    for i, (x, y, w, h, z) in objects.items():
        for j, (u, v, s, r, q) in objects.items():
            if u - x < max(2, 0.35 * (w + s)) or u - x > 2.75 * (w + s):
                continue
            if abs(v - y) > 0.40 * max(h, r) or abs(z - q) > 0.24 * min(z, q):
                continue
            links.append(
                dict(left=i, right=j, depth_difference_m=round(float(abs(z - q)), 3))
            )
    return links


class LayoutVerifier:
    """Do not alter primary IDs or links. Revoke secondary matches on conflict."""

    def __init__(self, capacity=256, shortlist=12):
        self.index = PastViews()
        self.bank = deque(maxlen=capacity)
        self.frames = defaultdict(set)
        self.primary = set()
        self.extra = set()
        self.shortlist = shortlist
        self.tests = 0

    def update(self, view, observed, events):
        now = view["id"]
        for i in observed:
            self.frames[i].add(now)
        for ev in events:
            pair = ev["earlier_track"], ev["later_track"]
            if ev["status"] == "confirmed":
                self.primary.add(pair)
            else:
                self.primary.remove(pair)
        busy = {i for pair in self.primary for i in pair}
        removed = []
        previous = sorted(self.extra)
        for i, j in previous:
            if (
                i in busy
                or j in busy
                or (i in observed and j in observed)
                or any(
                    u != i and v == j and u in observed and i in observed
                    for u, v in previous
                )
            ):
                self.extra.remove((i, j))
                removed.append(dict(earlier_track=i, later_track=j, status="withdrawn"))
        busy.update(i for p in self.extra for i in p)
        added = []
        if len(view["regions"]) >= 2:
            current = dict(
                view,
                root=_roots(view),
                place=self.index.descriptor(view["frame"]["descriptors"]),
            )
            if current["root"] is not None:
                added = self.propose(current, observed, busy)
                self.bank.append(current)
        return removed + events + added

    def propose(self, cur, observed, busy):
        new = {j for j in cur["regions"] if j not in busy and len(self.frames[j]) <= 5}
        if not new:
            return []
        links = self.primary | {(j, i) for i, j in self.primary}
        eligible = []
        for past in self.bank:
            old = {
                i
                for i in past["regions"]
                if i not in busy | observed and len(self.frames[i]) >= 2
            }
            if not old:
                continue
            anchors = [
                (i, j)
                for i in past["regions"]
                for j in cur["regions"]
                if i == j or (i, j) in links
            ]
            if cur["id"] - past["id"] < 30 or not any(i != j for i, j in anchors):
                continue
            eligible.append(
                (
                    len(anchors) + float(past["place"] @ cur["place"]),
                    past["id"],
                    past,
                    old,
                    anchors,
                )
            )
        out = defaultdict(list)
        for _, _, past, old, anchors in sorted(eligible, reverse=True)[
            : self.shortlist
        ]:
            self.tests += 1
            pose = _pose(past, cur)
            if pose is None:
                continue
            t, n = pose
            inv = np.linalg.inv(t)
            p, q = past["regions"], cur["regions"]
            fw = {i: _project(r, cur["frame"], t) for i, r in p.items()}
            rv = {j: _project(r, past["frame"], inv) for j, r in q.items()}
            supports = [
                (i, j)
                for i, j in anchors
                if min(_coverage(fw[i], q[j]), _coverage(rv[j], p[i])) >= 0.56
            ]
            if not supports:
                continue
            for i in sorted(old):
                for j in sorted(new):
                    if (
                        min(self.frames[i]) >= min(self.frames[j])
                        or self.frames[i] & self.frames[j]
                    ):
                        continue
                    a, b = _coverage(fw[i], q[j]), _coverage(rv[j], p[i])
                    if min(a, b) < 0.50 or max(a, b) < 0.78 or a * b < 0.48:
                        continue
                    k, anchor = supports[0]
                    out[i, j].append(
                        dict(
                            earlier_frame=past["id"],
                            later_frame=cur["id"],
                            pose_inliers=n,
                            forward=round(a, 4),
                            reverse=round(b, 4),
                            earlier_anchor=k,
                            later_anchor=anchor,
                        )
                    )
        result = []
        for (i, j), votes in out.items():
            # Two old fragments may support the same returning object only when
            # they never coexisted, independently match the target, and share
            # a verified neighbouring track across the two observations.
            anchors = {(v["earlier_anchor"], v["later_anchor"]) for v in votes}
            if any(i == u and j != v for u, v in out):
                continue
            if any(
                (
                    self.frames[i] & self.frames[u]
                    or not any(
                        (a["earlier_anchor"], a["later_anchor"]) in anchors for a in ev
                    )
                )
                for (u, v), ev in out.items()
                if v == j and u != i
            ):
                continue
            best = max(votes, key=lambda p: p["forward"] * p["reverse"])
            # A single asymmetric cover is often a group mask. Require a
            # second independently verified view of this particular surface.
            if min(best["forward"], best["reverse"]) < 2 / 3:
                support = [
                    a
                    for (_, v), candidates in out.items()
                    if v == j
                    for a in candidates
                    if a["earlier_frame"] != best["earlier_frame"]
                    and min(a["forward"], a["reverse"]) >= 0.8
                    and (a["earlier_anchor"], a["later_anchor"]) in anchors
                ]
                if not support:
                    continue
                best["support_frame"] = support[0]["earlier_frame"]
            self.extra.add((i, j))
            result.append(
                dict(
                    status="confirmed",
                    earlier_track=i,
                    later_track=j,
                    method="reciprocal_layout",
                    witnesses=[best],
                )
            )
        return result

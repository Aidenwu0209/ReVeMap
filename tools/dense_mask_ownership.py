"""Reuse a registered RGB-D pass to give unowned, named vertices physical IDs."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from heavy_rgbd_camera import STRUCTURE, WEAK
from scipy.spatial import cKDTree
from view_consensus import visible


def frame_votes(indices, pixels, mask, score, words, owners, structure):
    # Exclude boundaries between two instance masks.
    labels = mask.astype("f4")
    kernel = np.ones((3, 3), "u1")
    inner = cv2.erode(labels, kernel) == cv2.dilate(labels, kernel)
    local = mask
    valid = (score >= 0.32) & inner & (local > 0)
    ok = valid.ravel()[pixels]
    idx, px = indices[ok], pixels[ok]
    regions = local.ravel()[px]
    choices = []
    for region in np.unique(regions):
        which = np.flatnonzero(regions == region)
        points = idx[which]
        if len(which) < 16 or np.all(owners[points] > 0):
            continue
        # Count independent pixels, not repeated projections of a dense surface.
        _, first = np.unique(px[which], return_index=True)
        anchors = points[first]
        anchors = anchors[(owners[anchors] > 0) & ~structure[anchors]]
        if len(anchors) < max(12, 0.15 * len(first)):
            continue
        pairs, counts = np.unique(
            np.column_stack([owners[anchors], words[anchors]]),
            axis=0,
            return_counts=True,
        )
        winner = counts.argmax()
        if counts[winner] < max(12, 0.80 * len(anchors)):
            continue
        owner, word = pairs[winner]
        candidate = owners[points] <= 0
        chosen = points[candidate & (words[points] == word)]
        if len(chosen):
            choices.append(
                np.column_stack(
                    [
                        chosen,
                        np.full(len(chosen), owner, dtype=owners.dtype),
                        words[chosen],
                    ]
                )
            )
    return choices


def collapse_group(frames):
    seen = np.unique(np.concatenate([item[0] for item in frames]))
    candidates = [v for _, proposals in frames for v in proposals]
    if not candidates:
        return seen, np.empty((0, 3), "i8")
    votes = np.unique(np.concatenate(candidates), axis=0)
    _, count = np.unique(votes[:, 0], return_counts=True)
    return seen, votes[np.repeat(count == 1, count)]


class OwnershipReview:
    """Only the reader touches the .sens stream. Workers share immutable frame arrays."""

    def __init__(self, vertices, classes, positions, branches, camera, workers):
        if workers < 1:
            raise ValueError("At least one frame worker is required")
        self.words = vertices["semantic_id"]
        self.owners = vertices["instance_id"]
        self.colors = np.column_stack([vertices[k] for k in ("red", "green", "blue")])
        self.structure = np.isin(
            self.words,
            [
                int(k)
                for k, v in classes.items()
                if v.strip().casefold() in STRUCTURE | WEAK
            ],
        )
        self.positions = positions
        self.branches = branches
        self.camera = camera
        self.workers = workers
        self.pending = deque()
        self.observations = defaultdict(list)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def close(self):
        self.pool.shutdown(wait=True)

    def _project(self, frame, depth, photo, mask, score):
        projected = [
            visible(
                self.positions[lo:hi],
                poses[frame],
                self.camera,
                depth,
                photo,
                self.colors,
                lo,
            )
            for lo, hi, poses in self.branches
            if frame in poses
        ]
        idx, px = (np.concatenate(col) for col in zip(*projected))
        proposals = frame_votes(
            idx,
            px,
            mask.reshape(depth.shape),
            score.reshape(depth.shape),
            self.words,
            self.owners,
            self.structure,
        )
        return idx[self.owners[idx] <= 0], proposals

    def _collect(self):
        group, job = self.pending.popleft()
        self.observations[group].append(job.result())

    def submit(self, group, frame, depth, photo, mask, score):
        if len(self.pending) >= 2 * self.workers:
            self._collect()
        future = self.pool.submit(self._project, frame, depth, photo, mask, score)
        self.pending.append((group, future))

    def finish(self, vertices, ids, pairs):
        while self.pending:
            self._collect()
        votes = [collapse_group(group) for group in self.observations.values()]
        attachments = resolve(vertices, votes)
        j, owner, word = attachments.T
        for pair in pairs:
            owner[(word == pair["word"]) & (owner == pair["source"])] = pair["target"]
        ids[j] = owner
        return len(j)


def resolve(vertices, observations):
    """Require repeated agreement and proximity to the same named physical surface."""
    words, owners = vertices["semantic_id"], vertices["instance_id"]
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    seen = np.zeros(len(vertices), "i4")
    ballots = []
    for observed, votes in observations:
        seen[observed] += 1
        if len(votes):
            ballots.append(votes)
    if not ballots:
        return np.empty((0, 3), "i4")
    pairs, support = np.unique(np.concatenate(ballots), axis=0, return_counts=True)
    j, oid, term = pairs.T
    same = words[j] == term
    # The camera-group majority excludes incompatible owners.
    accept = same & (support >= 2) & (support >= 0.55 * seen[j])
    result = []
    for o, t in np.unique(pairs[accept, 1:], axis=0):
        take = accept & (oid == o) & (term == t)
        points = np.flatnonzero((owners == o) & (words == t))
        if len(points) < 5:
            continue
        distance, _ = cKDTree(xyz[points]).query(xyz[j[take]], k=5, workers=1)
        near = distance[:, -1] <= 0.14
        result.append(pairs[take][near])
    if not result:
        return np.empty((0, 3), "i4")
    out = np.concatenate(result)
    return out[np.argsort(out[:, 0])]

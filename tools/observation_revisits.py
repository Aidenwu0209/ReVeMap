"""Verify earlier tracks against returning RGB-D observations in chronological order."""
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

from observation_identity import correspondence, measured_motion, visible_depth_agreement


def registered_pairs(past, current, *, neighborhoods=False):
    pairs = correspondence(past["frame"], current["frame"])
    motion = measured_motion(past["frame"], current["frame"], pairs)
    if motion is None:
        return []
    rotation, translation, inliers = motion
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    inverse = np.linalg.inv(transform)
    proposals = []
    for earlier_id, source in past["regions"].items():
        for later_id, target in current["regions"].items():
            forward = visible_depth_agreement(source, target, transform)
            if forward is None or forward[0] < 0.75 or forward[1] < 0.90:
                continue
            reverse = visible_depth_agreement(target, source, inverse)
            if reverse is None or reverse[0] < 0.75 or reverse[1] < 0.90:
                continue
            proposals.append((earlier_id, later_id, dict(
                earlier_frame=past["id"], later_frame=current["id"], pose_inliers=inliers,
                forward=round(forward[1], 3), reverse=round(reverse[1], 3),
            )))
    sources = Counter(i for i, _, _ in proposals)
    targets = Counter(j for _, j, _ in proposals)
    strict = [(i, j, evidence) for i, j, evidence in proposals
              if i != j and sources[i] == targets[j] == 1]
    if neighborhoods:
        from observation_neighborhoods import supported_pairs
        strict.extend(supported_pairs(past, current, transform, inliers, pairs))
    return strict


class RevisitVerifier:
    def __init__(self, *, neighborhoods=False):
        self.neighborhoods = neighborhoods
        if neighborhoods:
            from observation_places import PastViews
            self.places = PastViews()
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.archive = deque()
        self.frames = defaultdict(set)
        self.first = {}
        self.witnesses = defaultdict(list)
        self.active = set()

    def update(self, frame_id, gray, exposure, observed, regions):
        """Return confirmation and withdrawal events available at this camera instant."""
        for track in observed:
            self.frames[track].add(frame_id)
            self.first.setdefault(track, frame_id)
        changes = []
        for earlier, later in sorted(self.active):
            if earlier in observed and later in observed:
                changes.append(dict(status="withdrawn", earlier_track=earlier, later_track=later))
                self.active.remove((earlier, later))
        if not regions:
            return changes
        points, descriptors = self.sift.detectAndCompute(gray, None)
        frame = dict(exposure, pixels=np.asarray([p.pt for p in points], np.float32).reshape(-1, 2),
                     descriptors=descriptors)
        current = dict(id=frame_id, frame=frame, regions=regions)
        if self.neighborhoods:
            current["place"] = self.places.descriptor(descriptors)
        while self.archive and frame_id - self.archive[0]["id"] > 250:
            expired = self.archive.popleft()
            if self.neighborhoods:
                self.places.add(expired)
        distant = self.places.select(current) if self.neighborhoods else []
        # Short adjacent observations are already handled by the primary tracker.
        for past in (*self.archive, *distant):
            if frame_id - past["id"] < 20:
                continue
            cv2.setRNGSeed(17)
            for i, j, witness in registered_pairs(past, current, neighborhoods=self.neighborhoods):
                key = i, j
                if self.first[i] >= self.first[j] or self.frames[i] & self.frames[j] or key in self.active:
                    continue
                if witness.get("method") in ("registered_neighborhood", "registered_surface_features"):
                    # Two previously co-visible supports are separate from the candidate object.
                    # A new segment may link to several older fragments only if they never coexisted.
                    conflict = any(
                        (later == j and self.frames[earlier] & self.frames[i]) or
                        (earlier == i and self.frames[later] & self.frames[j])
                        for earlier, later in self.active
                    )
                    if not conflict:
                        self.active.add(key)
                        changes.append(dict(status="confirmed", earlier_track=i, later_track=j,
                                            method=witness["method"], witnesses=[witness]))
                    continue
                previous = self.witnesses[key]
                independent = next((item for item in previous
                                    if abs(witness["earlier_frame"] - item["earlier_frame"]) >= 5
                                    and frame_id - item["later_frame"] >= 5), None)
                if independent is not None:
                    self.active.add(key)
                    changes.append(dict(status="confirmed", earlier_track=i, later_track=j,
                                        witnesses=[independent, witness]))
                    del self.witnesses[key]
                else:
                    previous.append(witness)
        self.archive.append(current)
        return changes

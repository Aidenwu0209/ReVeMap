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
    def __init__(self, *, neighborhoods=False, dense=False):
        self.neighborhoods = neighborhoods or dense
        self.dense_sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015) if dense else None
        if self.neighborhoods:
            from observation_places import PastViews
            self.places = PastViews()
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.archive = deque()
        self.frames = defaultdict(set)
        self.first = {}
        self.witnesses = defaultdict(list)
        self.active = set()
        self.extra = set()

    def recover_fragments(self, current, observed):
        """Check a new track against previously stable objects that just went missing."""
        from observation_neighborhoods import supported_pairs
        from observation_places import dense_registration

        now = current["id"]
        busy = {i for pair in self.active | self.extra for i in pair}
        new = {j for j in current["regions"] if self.first[j] == now and j not in busy}
        if not new:
            return []
        changes = []
        for past in reversed(self.archive):
            eligible = {
                i for i in past["regions"]
                if i not in observed and i not in busy and len(self.frames[i]) >= 2
            }
            if not eligible:
                continue
            short = now - past["id"] < 20
            if short and len(observed.intersection(past["regions"])) < 2:
                continue
            registration = dense_registration(past, current)
            if registration is None:
                continue
            for i, j, witness in supported_pairs(past, current, *registration):
                if i not in eligible or j not in new:
                    continue
                if min(witness["forward"], witness["reverse"]) < 0.85:
                    continue
                stable_neighbor = any(
                    k["earlier_track"] == k["later_track"] for k in witness.get("neighbors", [])
                )
                if (short or witness["method"] == "registered_neighborhood") and not stable_neighbor:
                    continue
                if i in busy or j in busy:
                    continue
                self.extra.add((i, j))
                busy.update((i, j))
                witness["descriptor"] = "reciprocal_rootsift"
                changes.append({
                    "status": "confirmed", "earlier_track": i, "later_track": j,
                    "method": witness["method"], "witnesses": [witness],
                })
            if new <= busy:
                break
        return changes

    def dense_changes(self, current, gray, observed):
        """Retire secondary links before publishing stronger or conflicting evidence."""
        from observation_places import low_contrast_features

        withdrawn = []
        occupied = {i for pair in self.active for i in pair}
        for i, j in sorted(self.extra):
            if (i in observed and j in observed) or i in occupied or j in occupied:
                self.extra.remove((i, j))
                withdrawn.append({"status": "withdrawn", "earlier_track": i, "later_track": j})
        current["dense"] = low_contrast_features(gray, self.dense_sift)
        return withdrawn, self.recover_fragments(current, observed)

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
            for i, j in sorted(self.extra):
                if i in observed and j in observed:
                    self.extra.remove((i, j))
                    changes.append({"status": "withdrawn", "earlier_track": i, "later_track": j})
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
                expired.pop("dense", None)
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
        if self.dense_sift is not None:
            withdrawn, recovered = self.dense_changes(current, gray, observed)
            changes = withdrawn + changes + recovered
        self.archive.append(current)
        return changes

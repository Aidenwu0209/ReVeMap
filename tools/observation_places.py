"""A bounded archive of distinctive past RGB-D views and directly measured object features."""

import cv2
import numpy as np

from observation_identity import measured_motion, measured_points


def low_contrast_features(gray, sift):
    """Keep a separate RootSIFT index so ordinary place retrieval is unchanged."""
    points, features = sift.detectAndCompute(gray, None)
    if features is None or len(features) < 20:
        return None
    norm = np.maximum(1, features.sum(axis=1, keepdims=True))
    pixels = np.array([point.pt for point in points], dtype=np.float32)
    return pixels, np.sqrt(features / norm)


def dense_registration(past, current):
    """Estimate a camera transform from reciprocal, depth-checked RootSIFT matches."""
    if past["dense"] is None or current["dense"] is None:
        return None
    x, a = past["dense"]
    y, b = current["dense"]
    matcher = cv2.BFMatcher()
    forward = matcher.knnMatch(a, b, k=2)
    reverse = matcher.match(b, a)
    good = [
        m for m, n in forward
        if m.distance < 0.90 * n.distance and reverse[m.trainIdx].trainIdx == m.queryIdx
    ]
    if len(good) < 20:
        return None
    pairs = x[[m.queryIdx for m in good]], y[[m.trainIdx for m in good]]
    cv2.setRNGSeed(17)
    pose = measured_motion(past["frame"], current["frame"], pairs)
    if pose is None or pose[2] < 20:
        return None
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3], inliers = pose
    return transform, inliers, pairs


class PastViews:
    def __init__(self, capacity=56):
        self.capacity = capacity
        rng = np.random.default_rng(1037)
        self.axes = rng.normal(size=(128, 32)).astype(np.float32)
        self.bank = []

    def descriptor(self, descriptors):
        if descriptors is None or len(descriptors) < 12:
            return None
        features = descriptors[:1100].astype(np.float32, copy=True)
        features -= features.mean(axis=1, keepdims=True)
        signs = (features @ self.axes) >= 0
        words = np.packbits(signs, axis=1)
        hist = np.concatenate([np.bincount(k, minlength=256) for k in words.T])
        vec = np.sqrt(hist).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def add(self, past):
        vec = past["place"]
        if vec is None:
            return
        # Preserve a new area or a new set of measured object regions.
        if self.bank:
            frame, prev = self.bank[-1]
            shared = len(set(frame["regions"]) & set(past["regions"]))
            if (
                past["id"] - frame["id"] < 18
                and vec @ prev >= 0.95
                and shared >= min(len(frame["regions"]), len(past["regions"])) / 2
            ):
                return
        self.bank.append((past, vec))
        if len(self.bank) > self.capacity:
            descriptors = np.stack([x for _, x in self.bank[:-1]])
            similarity = descriptors @ descriptors.T
            row, _ = np.unravel_index(
                np.argmax(np.triu(similarity, k=1)), similarity.shape
            )
            self.bank.pop(int(row))

    def select(self, current):
        vec = current["place"]
        if vec is None:
            return []
        ranks = sorted(
            ((float(other @ vec), p["id"], p) for p, other in self.bank),
            key=lambda k: (-k[0], k[1]),
        )
        return [p for _, _, p in ranks[:8]]


def measured_features(past, current, pairs, transform):
    """Both depth cameras must independently support the same 3D feature pair."""
    if pairs is None:
        return None
    u, v = pairs
    a, ka = measured_points(past["frame"], u)
    b, kb = measured_points(current["frame"], v)
    predicted = a @ transform[:3, :3].T + transform[:3, 3]
    k = current["frame"]["intrinsics"]
    denom = np.maximum(predicted[:, 2, None], 0.01)
    px = predicted[:, :2] / denom * k.diagonal()[:2] + k[:2, 2]
    keep = ka & kb & (np.linalg.norm(px - v, axis=1) < 3.8)
    keep &= np.linalg.norm(predicted - b, axis=1) < 0.04 + b[:, 2] * 0.02
    return np.rint(u[keep] / 4).astype(int), np.rint(v[keep] / 4).astype(int)


def feature_pair(source, target, features):
    if features is None or len(features[0]) < 16:
        return None
    a, b = features
    h, w = source["mask"].shape
    a = np.clip(a, [0, 0], [w - 1, h - 1])
    b = np.clip(b, [0, 0], [w - 1, h - 1])
    inside_a = source["mask"][a[:, 1], a[:, 0]] > 0
    inside_b = target["mask"][b[:, 1], b[:, 0]] > 0
    joint = inside_a & inside_b
    outside = ~inside_a & ~inside_b
    if joint.sum() < 6 or outside.sum() < 10:
        return None
    for image, reg in ((a, source), (b, target)):
        locations = image[joint]
        box_span = (reg["box"][2:] - reg["box"][:2]) / 4
        occupied = np.unique(locations // 3, axis=0)
        if (
            len(occupied) < 5
            or np.any(np.ptp(locations, axis=0) < np.maximum(3, box_span * 0.18))
            or np.any(np.ptp(image[outside], axis=0) < [18, 14])
        ):
            return None
    return dict(object_matches=int(joint.sum()), context_matches=int(outside.sum()))

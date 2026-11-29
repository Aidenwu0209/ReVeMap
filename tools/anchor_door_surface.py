"""Recover locally observed points belonging to a door instance already present in the refined map."""

from collections import Counter

import numpy as np
from observed_color_guard import Sensor, coordinates
from retain_witnessed_doors import estimated_poses, measured_witness, select_crops
from scipy.spatial import cKDTree


def anchored_door_points(
    native,
    tight,
    native_classes,
    classes,
    records,
    trajectory,
    sensor_path,
    base_sem,
    base_inst,
    current_sem,
    current_inst,
    connected=False,
):
    nc = {v: int(k) for k, v in native_classes.items()}
    rc = {v: int(k) for k, v in classes.items()}
    n = len(native)
    did = rc["door"]
    source = native["semantic_id"] == nc["door"]
    conflict = source & np.isin(current_sem[:n], [rc["wall"], rc["otherfurniture"]])
    owners = native["instance_id"]
    restored = []
    ids = []
    audit = []
    sensor = None
    try:
        for rec in records:
            owner = rec["instance_id"]
            if rec["semantic_id"] != nc["door"] or owner <= 0:
                continue
            domain = source & (owners == owner)
            missing = np.flatnonzero(domain & conflict)
            anchors = np.flatnonzero(
                domain & (base_sem[:n] == did) & (base_inst[:n] > 0)
            )
            if len(missing) < 40 or len(anchors) < 80:
                continue
            votes = Counter(current_inst[anchors].tolist())
            tag, hits = votes.most_common(1)[0]
            if hits < 0.8 * len(anchors):
                continue
            support = select_crops(rec, nc["door"])
            if support is None or support[0] < 6 or support[1] < 0.72:
                continue
            if sensor is None:
                poses, up = estimated_poses(trajectory)
                if up is None:
                    break
                sensor = Sensor(sensor_path)
                x = coordinates(native)
                y = coordinates(tight)
                native_tree = cKDTree(x)
            anchors = anchors[current_inst[anchors] == tag]
            if connected:
                anchors = np.flatnonzero(
                    domain & (current_sem[:n] == did) & (current_inst[:n] == tag)
                )
                missing = missing.copy()
            # Fit the local tangent on corroborated door samples, limited to this native owner.
            wave = 0
            while len(missing) >= 24:
                d, j = cKDTree(y[anchors]).query(y[missing], k=8)
                close = (d[:, -1] < 0.21) & (d[:, 0] < 0.18)
                if close.sum() < 24:
                    break
                points = missing[close]
                near = y[anchors[j[close]]]
                centered = near - near.mean(1)[:, None, :]
                _, s, axes = np.linalg.svd(centered, full_matrices=False)
                normals = axes[:, -1]
                residual = np.abs(
                    np.einsum("ij,ij->i", y[points] - near.mean(1), normals)
                )
                smooth = (
                    (np.abs(normals @ up) < 0.45)
                    & (residual < 0.035)
                    & (s[:, 1] > 0.012)
                    & (s[:, 2] < 0.42 * s[:, 1])
                )
                points = points[smooth]
                if len(points) < 24:
                    break
                d, j = native_tree.query(y[points], k=5)
                points = points[(d[:, -1] <= 0.05) & (domain[j].sum(1) >= 4)]
                if len(points) < 24:
                    break
                witness = measured_witness(y[points], support[2], poses, sensor)
                witness &= measured_witness(x[points], support[2], poses, sensor)
                points = points[witness]
                if len(points) < 24:
                    break
                restored.append(points)
                ids.append(np.full(len(points), tag, "i4"))
                audit.append(
                    {
                        "native_id": owner,
                        "assigned_id": int(tag),
                        "surviving_samples": len(anchors),
                        "wave": wave,
                        "directly_supported_points": len(points),
                        "frames": support[0],
                    }
                )
                if not connected:
                    break
                anchors = np.concatenate((anchors, points))
                missing = missing[~np.isin(missing, points)]
                wave += 1
    finally:
        if sensor is not None:
            sensor.close()
    if not restored:
        return np.array([], "i4"), np.array([], "i4"), []
    indices = np.concatenate(restored)
    order = np.argsort(indices)
    return indices[order], np.concatenate(ids)[order], audit

"""Attach independently grounded free-text descriptions to their observed 3D points."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from multiview_surface_labels import observed_pixels
from observed_color_guard import Sensor, coordinates
from observed_semantic_surface import digest, read
from retain_witnessed_doors import estimated_poses


def grounded_regions(
    scene,
    result_dir,
    masks,
    native_index,
    records,
    original,
    output,
    sensor,
    native_poses,
    primary=None,
    secondary=None,
):
    """Return overlapping name regions and a per-name evidence receipt; keep map class IDs intact."""
    result_dir = Path(result_dir).resolve()
    allowed = {
        (int(r["instance_id"]), int(e["frame_id"]), int(e["mask_id"]), e["sha256"])
        for r in records
        for e in r.get("evidence", [])
        if e.get("valid")
        and e.get("executed")
        and e.get("candidate_instance_id") == r["instance_id"]
    }
    confirmed = {
        (r["object_id"], r["term"]): r
        for r in read(result_dir / "object_candidates.json")
        if r["scene"] == scene and r["agreement_confirmed"]
    }
    grouped = defaultdict(lambda: defaultdict(list))
    reference = {r["frame_id"]: r for r in read(native_index)}
    for r in read(result_dir / "paired_frames.json"):
        key = (r["object_id"], r["term"])
        if r["scene"] != scene or key not in confirmed or not r["passes_frame"]:
            continue
        fid = r["frame_id"]
        if (key[0], fid, r["mask_id"], r["source_crop_sha256"]) not in allowed:
            raise ValueError(
                "A proposed free name is not bound to this native instance and crop"
            )
        frame = reference[fid]
        if (
            r["source_rgb_sha256"] != frame["color_sha256"]
            or r["source_mask_sha256"] != frame["mask_sha256"]
        ):
            raise ValueError("Free-name evidence is from a different RGB-D observation")
        grouped[key][fid].append(r)
    n = len(original)
    owner = output["native_source_instance_id"].copy()
    owner[n:] = output["native_object_id"][n:]
    info = []
    indices = []
    ids = []
    supports = []
    sensor_reader = Sensor(sensor)
    poses = [
        estimated_poses(primary or native_poses)[0],
        estimated_poses(secondary)[0] if secondary else {},
    ]
    try:
        for (oid, term), frames in sorted(grouped.items()):
            j = np.flatnonzero(owner == oid)
            yes = np.zeros(len(j), "u2")
            first = np.full(len(j), 2**30, "i4")
            last = np.full(len(j), -1, "i4")
            partition = [np.flatnonzero(j < n), np.flatnonzero(j >= n)]
            coords = [
                coordinates(
                    output[j[partition[0]]] if primary else original[j[partition[0]]]
                ),
                coordinates(output[j[partition[1]]]),
            ]
            witnesses = []
            for fid, observations in sorted(frames.items()):
                src = Path(masks) / "frames" / f"{fid:06}.npz"
                if digest(src) != reference[fid]["mask_sha256"]:
                    raise ValueError("Native instance mask changed")
                with np.load(src, allow_pickle=False) as z:
                    local = z["local_instance"]
                hit_mask = np.zeros(sensor_reader.shape, bool)
                for obs in observations:
                    f = (result_dir / obs["detection_artifact"]).resolve()
                    if (
                        not f.is_relative_to(result_dir)
                        or digest(f) != obs["detection_sha256"]
                    ):
                        raise ValueError("Open-name detection differs from its receipt")
                    with np.load(f, allow_pickle=False) as z:
                        if (
                            str(z["prompt"]) != term
                            or str(z["rgb_sha256"]) != reference[fid]["color_sha256"]
                            or str(z["source_mask_sha256"])
                            != reference[fid]["mask_sha256"]
                        ):
                            raise ValueError("Open-name detection input differs")
                        h, w = map(int, z["shape"])
                        packed = z["masks_packed"][int(obs["detection_index"])]
                        mask = np.unpackbits(packed, count=h * w).reshape(h, w)
                    if mask.shape != local.shape:
                        mask = np.asarray(Image.fromarray(mask.astype(bool)).resize(
                            local.shape[::-1], Image.Resampling.NEAREST
                        ))
                    intersection = mask.astype(bool) & (local == obs["mask_id"])
                    union = mask.astype(bool) | (local == obs["mask_id"])
                    if (
                        intersection.sum() / max(1, union.sum()) < 0.5
                        or intersection.sum() / max(1, (local == obs["mask_id"]).sum())
                        < 0.6
                    ):
                        raise ValueError(
                            "Independent name mask no longer reproduces its accepted overlap"
                        )
                    hit_mask |= intersection
                    witnesses.append(
                        {
                            k: obs[k]
                            for k in (
                                "frame_id",
                                "mask_id",
                                "iou",
                                "source_coverage",
                                "source_crop_sha256",
                                "detection_sha256",
                            )
                        }
                    )
                depth = sensor_reader.depth(fid)
                for loc, xyz, track in zip(partition, coords, poses):
                    if fid not in track or not len(loc):
                        continue
                    ii, pix = observed_pixels(xyz, track[fid], sensor_reader, depth)
                    ii = loc[ii[hit_mask.ravel()[pix]]]
                    yes[ii] += 1
                    first[ii] = np.minimum(first[ii], fid)
                    last[ii] = fid
            keep = (yes >= 2) & (last.astype("i8") - first >= 5)
            code = len(info) + 1
            indices.append(j[keep])
            ids.append(np.full(keep.sum(), code, "i4"))
            supports.append(yes[keep])
            info.append(
                dict(
                    id=code,
                    term=term,
                    native_instance_id=int(oid),
                    native_voted_name=confirmed[(oid, term)]["native_voted_name"],
                    passed_frames=confirmed[(oid, term)]["passed_frames"],
                    tested_frames=confirmed[(oid, term)]["tested_frames"],
                    points=int(keep.sum()),
                    witnesses=witnesses,
                )
            )
    finally:
        sensor_reader.close()

    def join(parts, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.empty(0, dtype)

    ix = join(indices, "i4")
    name_id = join(ids, "i4")
    support = join(supports, "u2")
    best = np.zeros(len(output), "i4")
    strength = np.zeros(len(output), "u2")
    # Equal support leaves the single-name field unassigned. Both names remain
    # accessible via the sparse multi-name index.
    for j, code, counts in zip(indices, ids, supports):
        better = counts > strength[j]
        tie = counts == strength[j]
        best[j[tie]] = 0
        best[j[better]] = code[better]
        strength[j[better]] = counts[better]
    return info, dict(index=ix, name_id=name_id, support=support), best

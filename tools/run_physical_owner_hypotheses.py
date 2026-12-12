"""Refine duplicate IDs from registered RGB-D, native and open masks.

Use the manifest for run_registered_mask_association with map, classes,
registered_streams, native_masks, relations, sensor, plus open_masks pointing
to the packed detections.json. Each file entry provides path and sha256.
Frames can include additional RGB-D-only observations without masks.
External exclusions (including neighbors of reserved views) must be supplied
in excluded_frames. The CLI never creates new IDs and does not rename objects.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from heavy_rgbd_camera import view_groups
from physical_owner_hypotheses import POLICIES, associate
from plyfile import PlyData
from render_observed_camera import AlignedSensor
from run_heavy_rgbd_review import digest, read
from run_registered_mask_association import registered_inputs
from run_segment_graph_review import checked
from threadpoolctl import threadpool_limits
from view_consensus import visible


def capture(v, cl, reg, br, cam, ledger, det, observed, *, registered=None):
    """Read registered measured rays. Vote once per (object, pixel, frame)."""
    native = {int(r["frame_id"]): r for r in read(ledger)}
    free = {int(r["frame_id"]): r for r in read(det)["frames"]}
    groups = view_groups(br, observed)
    n = len(v)
    ids = v["instance_id"]
    w = v["semantic_id"]
    ignored = [
        int(k)
        for k, word in cl.items()
        if word.lower().strip()
        in (
            "wall",
            "floor",
            "ceiling",
            "unknown",
            "unlabeled",
            "unlabelled",
            "void",
            "background",
        )
    ]
    valid = (ids[:n] > 0) & ~np.isin(w[:n], ignored)
    labels, ic = np.unique(
        np.column_stack((w[:n][valid], ids[:n][valid])), axis=0, return_inverse=True
    )
    code = np.zeros(n, "i4")
    code[valid] = ic.ravel() + 1
    rgb = np.column_stack([v[k][:n] for k in ("red", "green", "blue")])
    streams = []
    for lo, hi, poses in br:
        ix = np.flatnonzero(valid[lo:hi]) + lo
        streams.append((ix, reg[ix].astype("f4"), rgb[ix], poses))
    result = []
    contacts = []
    if cam.aligned:
        color_index = np.arange(np.prod(cam.shape))
    else:
        color_index = (
            np.rint(cam.my).astype("i4").ravel() * cam.color_shape[1]
            + np.rint(cam.mx).astype("i4").ravel()
        )
        color_index = np.clip(color_index, 0, np.prod(cam.color_shape) - 1)
    for group, frames in enumerate(groups):
        for f in frames:
            data = (
                registered.read(f) if registered is not None and f in native else None
            )
            dep = cam.depth(f) if data is None else data["depth"]
            color = (cam.color(f) if data is None else data["color"]).reshape(-1, 3)
            pts = []
            pix = []
            for ix, x, r, poses in streams:
                if f in poses:
                    j, p = visible(x, poses[f], cam, dep, color, r, 0)
                    pts.append(ix[j])
                    pix.append(p)
            idx = np.concatenate(pts)
            px = np.concatenate(pix)
            if len(idx) < 2:
                continue
            # One distinct measured ray per candidate ID.
            uid = np.unique(code[idx].astype("i8") * dep.size + px)
            obj, pixel = np.divmod(uid, dep.size)
            stat = np.bincount(obj, minlength=len(labels) + 1)
            for key in np.flatnonzero(stat >= 2):
                result.append((group, f, 0, key, 0, int(stat[key])))
            if f in native:
                q = native[f]
                if data is not None:
                    mask, score = data["instance"], data["confidence"]
                else:
                    with np.load(
                        checked(
                            ledger.parent / "frames" / f"{f:06}.npz", q["mask_sha256"]
                        )
                    ) as z:
                        mask, score = cam.align_mask(
                            z["local_instance"], z["confidence"]
                        )
                local = mask.ravel()[pixel]
                ok = (local > 0) & (score.ravel()[pixel] > 0.3)
                keys, cts = np.unique(
                    local[ok].astype("i8") * (len(labels) + 1) + obj[ok],
                    return_counts=True,
                )
                for k, ct in zip(keys, cts):
                    if ct >= 2:
                        li, c = divmod(k, len(labels) + 1)
                        result.append((group, f, 1, c, li, ct))

            if f in free:
                q = free[f]
                with np.load(checked(det.parent / q["file"], q["sha256"])) as z:
                    packed = z["masks"]
                    scores = z["scores"]
                    if tuple(z["shape"]) != cam.color_shape:
                        raise ValueError("Incompatible packed mask raster")
                color_px = color_index[pixel]
                offsets = color_px // 8
                bits = (7 - color_px % 8).astype("u1")
                for li in np.flatnonzero(scores >= 0.58):
                    hit = ((packed[li, offsets] >> bits) & 1) > 0
                    count = np.bincount(obj[hit])
                    for c in np.flatnonzero(count >= 2):
                        result.append((group, f, 2, c, li + 1, int(count[c])))

            z = dep.ravel()
            valid_pix, first = np.unique(pixel, return_index=True)
            sm = obj[first]
            for step in (1, dep.shape[1]):
                target = valid_pix + step
                pos = np.searchsorted(valid_pix, target).clip(max=len(valid_pix) - 1)
                cross = (valid_pix[pos] == target) & (sm != sm[pos])
                if step == 1:
                    cross &= (valid_pix % dep.shape[1]) < dep.shape[1] - 1
                l, r = sm[cross], sm[pos[cross]]
                if not len(l):
                    continue
                diff = abs(
                    z[valid_pix[cross]].astype("i4")
                    - z[valid_pix[pos[cross]]].astype("i4")
                )
                equal = labels[l - 1, 0] == labels[r - 1, 0]
                left = np.minimum(l, r)[equal]
                right = np.maximum(l, r)[equal]
                delta = diff[equal]
                codes = left * (len(labels) + 1) + right
                for val in np.unique(codes):
                    j = codes == val
                    if j.sum() >= 2:
                        a, b = divmod(val, len(labels) + 1)
                        contacts.append(
                            (
                                group,
                                f,
                                a,
                                b,
                                int((delta[j] <= 22).sum()),
                                int((delta[j] > 65).sum()),
                            )
                        )

    return {
        "labels": labels,
        "records": np.asarray(result, "i4").reshape(-1, 6),
        "contacts": np.asarray(contacts, "i4").reshape(-1, 6),
    }


def run(inputs, output, mode="balanced"):
    """Write a new derived map and a receipt without editing the input."""
    if output.exists():
        raise FileExistsError(output)
    config = read(inputs)

    def ref(row):
        return checked(inputs.resolve().parent / row["path"], row["sha256"])

    classes_path = ref(config["classes"])
    classes = read(classes_path)
    doc = PlyData.read(ref(config["map"]), mmap=False)
    vertices = doc["vertex"].data
    n = config.get("measured_count", len(vertices))
    if type(n) is not int or not 0 < n <= len(vertices):
        raise ValueError("Invalid measured prefix")
    if not np.array_equal(
        vertices["semantic_id"], vertices["display_semantic_id"]
    ) or not set(map(str, np.unique(vertices["semantic_id"]))) <= set(classes):
        raise ValueError("Open map vocabulary differs from the displayed map")
    _, positions, branches = registered_inputs(config, ref, vertices[:n])
    prior = read(ref(config["relations"]))
    ledger = ref(config["native_masks"])
    if (
        prior.get("ledger_sha", config["native_masks"]["sha256"])
        != config["native_masks"]["sha256"]
    ):
        raise ValueError("Wrong mask ledger")
    det = ref(config["open_masks"])
    available = set().union(*(set(poses) for _, _, poses in branches)) - set(
        config.get("excluded_frames", [])
    )
    frames = config.get("frames", sorted(available))
    if (
        not frames
        or frames != sorted(set(frames))
        or min(frames) < 0
        or not set(frames) <= available
    ):
        raise ValueError("Expected unique eligible registered frames")
    with threadpool_limits(1), closing(AlignedSensor(ref(config["sensor"]))) as cam:
        if frames[-1] >= len(cam.color_offsets):
            raise ValueError("Frame out of range")
        evidence = capture(
            vertices[:n], classes, positions, branches, cam, ledger, det, frames
        )
        ids, pairs = associate(
            vertices,
            classes,
            **evidence,
            separate=prior["separate"],
            measured_count=n,
            mode=mode,
        )
    changed = int((ids != vertices["instance_id"]).sum())
    vertices["instance_id"] = ids
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        d = Path(stage) / "derived"
        d.mkdir()
        path = d / "map_labeled.ply"
        doc.write(path)
        shutil.copyfile(classes_path, d / "classes.json")
        np.savez_compressed(d / "observations.npz", **evidence)
        receipt = {
            "inputs_sha256": digest(inputs),
            "map_sha256": digest(path),
            "classes_sha256": digest(classes_path),
            "frames": frames,
            "mode": mode,
            "pairs": pairs,
            "changed_vertices": changed,
        }
        (d / "receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf8"
        )
        d.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=POLICIES, default="balanced")
    args = parser.parse_args()
    print(json.dumps(run(args.inputs, args.output, args.mode), indent=2))

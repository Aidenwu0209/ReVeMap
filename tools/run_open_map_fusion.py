"""Joint CPU review of an open map. Read the manifest documented in docs/open-map-fusion.md."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from drape_observations import count_votes, propose
from multiscale_surface_review import BACKGROUND
from physical_owner_hypotheses import associate
from plyfile import PlyData
from render_observed_camera import AlignedSensor
from rgbd_view_cache import FrameCache, create
from run_heavy_rgbd_review import digest, read
from run_physical_owner_hypotheses import capture
from run_registered_mask_association import registered_inputs
from run_segment_graph_review import checked
from threadpoolctl import threadpool_limits


def fuse(
    vertices,
    classes,
    n,
    positions,
    branches,
    cam,
    source,
    frames,
    native,
    evidence,
    separate,
    surface=None,
):
    """Resolve existing IDs first, then apply supported measured-surface edits."""
    old = vertices["semantic_id"]
    owners, pairs = associate(
        vertices,
        classes,
        **evidence,
        separate=separate,
        measured_count=n,
        mode="surface",
    )
    names = old.copy()
    protected = vertices["grounded_name_id"][:n] > 0
    terms = {v.casefold().strip(): int(k) for k, v in classes.items()}
    sensors = {v.casefold().strip(): int(k) for k, v in native.items()}
    drape = 0
    edits = []
    if {"curtain", "door"} <= terms.keys() & sensors.keys() and frames:
        rgb = np.column_stack([vertices[k][:n] for k in ("red", "green", "blue")])
        pos, neg = count_votes(
            positions, branches, cam, source, frames, rgb, old[:n], terms, sensors
        )
        j, ids = propose(
            positions,
            branches,
            rgb,
            old[:n],
            vertices["instance_id"][:n],
            protected,
            terms["door"],
            terms["curtain"],
            pos,
            neg,
        )
        edits.append((j, ids, np.full(len(j), terms["curtain"], "i4")))
        drape = len(j)
    if surface is not None:
        j, ids, codes, expected = (
            surface[k] for k in ("index", "instance_id", "semantic_id", "old")
        )
        if (
            any(
                t.shape != j.shape or t.dtype.kind not in "iu"
                for t in (j, ids, codes, expected)
            )
            or j.ndim != 1
        ):
            raise ValueError("Invalid patch columns")
        bg = [int(k) for k, v in classes.items() if v.strip().casefold() in BACKGROUND]
        if (
            np.any(j < 0)
            or np.any(j >= n)
            or len(np.unique(j)) != len(j)
            or np.any(vertices["instance_id"][j] > 0)
            or not np.array_equal(old[j], expected)
            or not np.isin(expected, bg).all()
            or np.isin(codes, bg).any()
        ):
            raise ValueError("Surface patch is not on unowned background")
        edits.append((j, ids, codes))
    for j, ids, codes in edits:
        ids = ids.copy()
        for pair in pairs:
            ids[(codes == pair["word"]) & (ids == pair["source"])] = pair["target"]
        if np.any(protected[j]) or np.any(names[j] != old[j]) or np.any(ids <= 0):
            raise ValueError("Conflicting or protected measurement")
        for code in np.unique(codes):
            if not np.isin(ids[codes == code], owners[old == code]).all():
                raise ValueError("Target is not an existing owner of the same term")
        names[j] = codes
        owners[j] = ids
    if not set(np.unique(old)) <= set(np.unique(names)):
        raise ValueError("Correction would retire an existing name")
    changed = int(((old != names) | (vertices["instance_id"] != owners)).sum())
    vertices["instance_id"] = owners
    vertices["semantic_id"] = names
    vertices["display_semantic_id"] = names
    return {
        "pairs": pairs,
        "changed": changed,
        "drape": drape,
        "surface": sum(len(j) for j, _, _ in edits) - drape,
    }


def run(inputs, output, cache, max_gib):
    if output.exists() or cache.resolve() == output.resolve():
        raise FileExistsError(output)
    config = read(inputs)

    def ref(row):
        return checked(inputs.resolve().parent / row["path"], row["sha256"])

    classes_path = ref(config["classes"])
    classes = read(classes_path)
    native = read(ref(config["native_classes"]))
    doc = PlyData.read(ref(config["map"]), mmap="c")
    v = doc["vertex"].data
    n = config.get("measured_count", len(v))
    if (
        type(n) is not int
        or not 0 < n <= len(v)
        or not np.array_equal(v["semantic_id"], v["display_semantic_id"])
        or not set(map(str, np.unique(v["semantic_id"]))) <= set(classes)
    ):
        raise ValueError("Unexpected measured map or vocabulary")
    _, pos, br = registered_inputs(config, ref, v[:n])
    prior = read(ref(config["relations"]))
    ledger = ref(config["native_masks"])
    det = ref(config["open_masks"])
    if prior.get("ledger_sha", digest(ledger)) != digest(ledger):
        raise ValueError("Mismatched evidence for object pairs")
    eligible = set().union(*(set(b[2]) for b in br)) - set(
        config.get("excluded_frames", [])
    )
    frames = config.get("frames", sorted(eligible))
    if (
        not frames
        or frames != sorted(set(frames))
        or frames[0] < 0
        or not set(frames) <= eligible
    ):
        raise ValueError("Expected ordered registered frames")
    observed = sorted(set(frames) & {int(r["frame_id"]) for r in read(ledger)})
    surface = None
    if "surface_changes" in config:
        row = config["surface_changes"]
        if row["map_sha256"] != config["map"]["sha256"]:
            raise ValueError("Surface patch uses another parent")
        with np.load(ref(row), allow_pickle=False) as z:
            surface = dict(z)
    with threadpool_limits(1), closing(AlignedSensor(ref(config["sensor"]))) as cam:
        if not observed or frames[-1] >= len(cam.color_offsets):
            raise ValueError("Missing registered masks or invalid frame")
        sensor = config["sensor"]["sha256"]
        limit = int(max_gib * 2**30)
        if not cache.exists():
            create(cache, cam, ledger, observed, sensor_sha256=sensor, max_bytes=limit)
        source = FrameCache(
            cache, sensor_sha256=sensor, ledger_sha256=digest(ledger)
        ).preload(observed, max_bytes=limit)
        ev = capture(
            v[:n], classes, pos, br, cam, ledger, det, frames, registered=source
        )
        result = fuse(
            v,
            classes,
            n,
            pos,
            br,
            cam,
            source,
            observed,
            native,
            ev,
            prior["separate"],
            surface,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir()
        path = stage / "map_labeled.ply"
        doc.write(path)
        shutil.copyfile(classes_path, stage / "classes.json")
        result.update(
            inputs_sha256=digest(inputs),
            map_sha256=digest(path),
            frames=frames,
            native_frames=observed,
            cache_sha256=digest(cache / "index.json"),
        )
        # The temporal query loader verifies these bindings before accepting
        # historical observations on row-identical derived maps.
        result["inputs"] = {"sensor": sensor, "map": config["map"]["sha256"]}
        result["outputs"] = {
            "map_labeled.ply": result["map_sha256"],
            "classes.json": config["classes"]["sha256"],
        }
        (stage / "receipt.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--cache-max-gib", type=float, default=2.0)
    args = parser.parse_args()
    print(
        json.dumps(run(args.inputs, args.output, args.frame_cache, args.cache_max_gib))
    )

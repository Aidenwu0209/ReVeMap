"""Ground every repeated Qwen scene name on every selected, recorded native RGB frame."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from discover_scene_objects import PROMPT, digest, native_task, read, words, write


def scene_terms(captions, scene, original, requested):
    samples = captions["samples"]
    if captions["scene"] != scene or captions["model"] != "qwen3vl_2b_nf4" or captions["prompt"] != PROMPT:
        raise ValueError("Expected discover_scene_objects.py captions from this native scene")
    ids = [s["frame_id"] for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate nomination frames")
    for row in samples:
        if original.get(row["frame_id"]) != row["rgb_sha256"] or words(row["response"]) != row["terms"]:
            raise ValueError("Caption frame or proposed names differ from their frozen source")
    counts = Counter(t for row in samples for t in set(row["terms"]))
    pool = [t for t in sorted(counts, key=lambda t: (-counts[t], t)) if counts[t] >= 2]
    if requested is None:
        return pool
    if not isinstance(requested, list) or any(not isinstance(t, str) for t in requested):
        raise ValueError("The optional query names file must be a JSON array of strings")
    if set(requested) - set(pool):
        raise ValueError("A requested query was not nominated by two distinct source RGB frames")
    allowed = set(requested)
    return [t for t in pool if t in allowed]


def prior_ledger(folder, scene, cap_sha, checkpoint):
    data = read(folder / "detections.json")
    if data["scene"] != scene or data["caption_sha256"] != cap_sha or data["model"]["checkpoint_sha256"] != checkpoint:
        raise ValueError("Cached detections use a different scene, caption file or SAM 3 checkpoint")
    rows = {r["frame_id"]: r for r in data["frames"]}
    if len(rows) != len(data["frames"]):
        raise ValueError("Duplicate frames in cached detection ledger")
    return rows, data["model"]


def carry_frame(folder, obs, previous, terms, shape):
    items = defaultdict(list)
    if previous is None:
        return items, set()
    file = folder / previous["file"]
    if previous["rgb_sha256"] != obs["sha256"] or digest(file) != previous["sha256"]:
        raise ValueError("Cached image or packed mask SHA-256 mismatch")
    queries = set(previous["queried_terms"])
    if len(queries) != len(previous["queried_terms"]):
        raise ValueError("Duplicate cached queries")
    with np.load(file, allow_pickle=False) as z:
        masks, names, scores = z["masks"], z["terms"], z["scores"]
        if (tuple(z["shape"]) != shape or len(names) != previous["count"]
                or masks.shape != (len(names), (shape[0]*shape[1]+7)//8)
                or len(scores) != len(names) or not np.isfinite(scores).all() or set(names) - queries):
            raise ValueError("Invalid cached masks or prompt ledger")
        for name, mask, score in zip(names, masks, scores):
            if name in terms:
                items[str(name)].append((mask, float(score)))
    return items, queries.intersection(terms)


def infer_terms(processor, image, terms, items):
    w, h = image.size
    state = processor.set_image(image)
    raw = {}
    for term in terms:
        processor.reset_all_prompts(state)
        result = processor.set_text_prompt(prompt=term, state=state)
        scores = result["scores"].detach().float().cpu().numpy().reshape(-1)
        masks = result["masks"].detach().cpu().numpy().reshape(len(scores), h, w)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite SAM 3 confidence")
        raw[term] = len(scores)
        for mask, score in zip(masks, scores):
            if score >= .65 and .00025 <= float(mask.mean()) <= .50:
                items[term].append((np.packbits(mask.ravel().astype(bool)), float(score)))
    return raw


def model_context(config, stack, cached_model):
    import torch
    sys.path.insert(0, config["sam3_source"])
    from pose_pipeline.sam3_mapping import load_model
    from pose_pipeline.sam3_text_cache import cached_text_features

    processor, model = load_model(Path(config["sam3_checkpoint"]), config["sam3_sha256"])
    same = ("checkpoint_sha256", "loaded_image_tensors", "device", "torch", "precision", "seed")
    if cached_model and any(model[k] != cached_model.get(k) for k in same):
        raise ValueError("Cached SAM 3 runtime differs from the live device or runtime. Use --fresh to recompute.")
    stack.enter_context(cached_text_features(processor))
    stack.enter_context(torch.inference_mode())
    stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
    return processor, model


def save_masks(path, terms, items, h, w):
    names = [t for t in terms for _ in items[t]]
    detections = [instance for t in terms for instance in items[t]]
    masks = np.stack([m for m, _ in detections]) if detections else np.empty((0, (h*w+7)//8), dtype="u1")
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        width = max(48, max(map(len, names), default=0))
        np.savez_compressed(f, masks=masks, terms=np.asarray(names, dtype=f"U{width}"),
                            scores=np.asarray([sc for _, sc in detections], dtype="f4"), shape=[h, w])
        tmp = Path(f.name)
    tmp.replace(path)
    return len(names)


def existing_record(path, output, obs, terms):
    row = read(path)
    if (row["frame_id"] != obs["frame_id"] or row["rgb_sha256"] != obs["sha256"]
            or row["queried_terms"] != terms or digest(output / row["file"]) != row["sha256"]):
        raise ValueError(f"Changed partial result for frame {obs['frame_id']}")
    return row


@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".densify.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if not lock.tell():
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def densify(a):
    if a.discovery.resolve() == a.output.resolve():
        raise ValueError("The dense output needs a separate directory from the caption source")
    with output_lock(a.output):
        return densify_locked(a)


def densify_locked(a):
    native = a.native if (a.native / "input_manifest.json").is_file() else a.native / "results"
    base, out = a.discovery.resolve(), a.output.resolve()
    config = read(a.runtime)
    index = native / "evidence/semantic/FRAMES.json"
    source = read(index)
    original = {r["frame_id"]: r["color_sha256"] for r in source}
    if not original or len(original) != len(source):
        raise ValueError("Expected a nonempty, unique native semantic frame index")
    task = native_task(native, a.capture_root, a.semantic_masks, len(source), 1)
    scene, frames = task["scene"], task["frames"]
    if len({f["frame_id"] for f in frames}) != len(frames):
        raise ValueError("Duplicate selected frames")
    cap = base / "captions.json"
    cap_sha = digest(cap)
    terms = scene_terms(read(cap), scene, original, read(a.query_names) if a.query_names else None)
    prior, model = {}, None
    cached = base / "detections.json"
    reuse = cached.is_file() and not a.fresh
    if reuse:
        prior, model = prior_ledger(base, scene, cap_sha, config["sam3_sha256"])
    plan = dict(scene=scene, caption_sha256=cap_sha, original_frames_sha256=digest(index),
                runtime_sha256=digest(a.runtime), checkpoint_sha256=config["sam3_sha256"],
                prior_ledger_sha256=digest(cached) if reuse else None, terms=terms,
                frames=[dict(frame_id=f["frame_id"], rgb_sha256=f["sha256"]) for f in frames],
                confidence_min=.65, area_min=.00025, area_max=.50, implementation_sha256=digest(__file__))
    for subdir in ("masks", "records"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    planfile = out / "PLAN.json"
    if planfile.exists() and read(planfile) != plan:
        raise ValueError("Frozen plan differs. Use a separate output for different inputs.")
    if not planfile.exists():
        write(planfile, plan)
    out_cap = out / "captions.json"
    if not out_cap.exists():
        shutil.copyfile(cap, out_cap)
    if digest(out_cap) != cap_sha:
        raise ValueError("Copied caption file has changed")

    live = None
    rows = []
    audit = out / "sam3_model.json"
    with ExitStack() as stack:
        for obs in frames:
            key = f"{obs['frame_id']:06}"
            record = out / "records" / (key + ".json")
            if record.exists():
                rows.append(existing_record(record, out, obs, terms))
                continue
            if digest(obs["rgb"]) != obs["sha256"]:
                raise ValueError("RGB changed after the plan was generated")
            with Image.open(obs["rgb"]) as im:
                image = im.convert("RGB")
            w, h = image.size
            items, kept = carry_frame(base, obs, prior.get(obs["frame_id"]), set(terms), (h,w))
            missing = [t for t in terms if t not in kept]
            raw = {}
            if missing:
                if live is None:
                    live, model = model_context(config, stack, model)
                    if audit.exists() and read(audit) != model:
                        raise ValueError("Live SAM 3 runtime changed during resume")
                    write(audit, model)
                raw = infer_terms(live, image, missing, items)
            path = out / "masks" / (key + ".npz")
            count = save_masks(path, terms, items, h, w)
            row = dict(frame_id=obs["frame_id"], rgb_sha256=obs["sha256"], file="masks/" + path.name,
                       sha256=digest(path), count=count, queried_terms=terms, reused_terms=sorted(kept),
                       accepted_counts=[len(items[t]) for t in terms], raw_counts=[raw.get(t) for t in terms])
            write(record, row)
            rows.append(row)
    if audit.is_file():
        model = read(audit)
    if model is None:
        model = dict(checkpoint_sha256=config["sam3_sha256"], no_sam_queries=True)
    ledger = out / "detections.json"
    write(ledger, dict(scene=scene, caption_sha256=cap_sha, model=model, terms=terms, frames=rows))
    query_count = len(frames) * len(terms)
    reused = sum(len(row["reused_terms"]) for row in rows)
    summary = dict(scene=scene, plan_sha256=digest(planfile), caption_sha256=cap_sha,
                   detections_sha256=digest(ledger), frames=len(frames), terms=len(terms),
                   query_pairs=query_count, reused_pairs=reused, new_queries=query_count-reused,
                   masks=sum(r["count"] for r in rows),
                   zero_accepted_pairs=sum(n == 0 for r in rows for n in r["accepted_counts"]))
    write(out / "SEALED.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", "--room", type=Path, required=True, help="Sealed native results or their parent scene directory")
    p.add_argument("--discovery", "--base", type=Path, required=True, help="Single-scene output of discover_scene_objects.py propose")
    p.add_argument("--output", "--out", type=Path, required=True, help="New single-scene directory for lift_scene_objects.py")
    p.add_argument("--runtime", type=Path, required=True, help="Native runtime.json (use its sam3_python)")
    p.add_argument("--capture-root", type=Path, help="Relocated color or capture directory")
    p.add_argument("--semantic-masks", type=Path, help="Select only native RGB frames in this directory's FRAMES.json")
    p.add_argument("--query-names", type=Path, help="Optional JSON subset of repeated original Qwen terms")
    p.add_argument("--fresh", action="store_true", help="Recompute all queries even if the source has SAM 3 detections")
    print(densify(p.parse_args()))

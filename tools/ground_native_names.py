"""Ground arbitrary native instance names in real RGB frames with the original SAM3 loader.

The program writes the frozen proposal list before it loads SAM3. A confirmed name
means that an independent text prompt reproduces the source mask in multiple views.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAXONOMY = ROOT / "configs/sam3_indoor_v1.json"
DEFAULT_CHECKPOINT_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
GENERIC = {"", "none", "unknown", "unlabeled", "unlabelled", "unidentified", "not sure",
           "n a", "na", "object", "other", "no object", "unclear", "background", "other object"}
KNOWN_SYNONYMS = {"couch": "sofa", "tool box": "toolbox", "trash can": "trash bin",
                  "garbage bin": "trash bin", "garbage can": "trash bin",
                  "refrigerator": "refridgerator", "computer screen": "monitor"}


def read_json(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def normalize(term):
    return " ".join(re.findall("[a-z0-9]+", unicodedata.normalize("NFKC", str(term)).casefold()))


def spread_frames(frames, budget, preferred=()):
    remaining = set(frames)
    chosen = []
    preferred = set(preferred)
    while remaining and len(chosen) < budget:
        def rank(fid):
            gap = min((abs(fid - prior) for prior in chosen), default=0)
            return (fid in preferred, gap, -fid)
        frame = max(remaining, key=rank)
        chosen.append(frame)
        remaining.remove(frame)
    return sorted(chosen)


def nominate(scene, names_path, reference_frames, taxonomy, max_views, preferred=()):
    frame_list = read_json(reference_frames)
    frame_index = {row["frame_id"]: row for row in frame_list}
    fixed = {normalize(v) for row in read_json(taxonomy)["classes"] for v in
             (row["name"], row["prompt"]) if v}
    observations = []
    for native in read_json(names_path):
        oid = native["instance_id"]
        votes = defaultdict(dict)
        for evidence in native.get("evidence", []):
            if not (evidence.get("valid") is True and evidence.get("executed") is True
                    and evidence.get("candidate_instance_id") == oid and evidence.get("mask_id", 0) > 0):
                continue
            term = normalize(evidence.get("label", ""))
            if term in GENERIC or term in fixed or KNOWN_SYNONYMS.get(term, term) in fixed:
                continue
            fid = evidence["frame_id"]
            if fid not in frame_index:
                raise ValueError(f"Named evidence frame {fid} is absent from the supplied full FRAMES.json")
            prior = votes[term].get(fid)
            def strength(e):
                return (e["projected_instance_share"], e["mask_pixels"], -e["mask_id"])
            if prior is None or strength(evidence) > strength(prior):
                votes[term][fid] = evidence
        for term, evidence in sorted(votes.items()):
            if len(evidence) < 2 or max(evidence) - min(evidence) < 5:
                continue
            ids = spread_frames(evidence, max_views, preferred)
            # If preferred frames almost coincide, keep a distant full-sequence observation.
            if max(ids) - min(ids) < 5:
                distant = max(evidence, key=lambda fid: (abs(fid - ids[0]), -fid))
                ids = sorted(set([ids[0], distant] + [f for f in ids[1:] if f != distant][:max_views-2]))
            for fid in ids:
                crop = evidence[fid]
                frame = frame_index[fid]
                observations.append(dict(scene=scene, object_id=oid, term=term, raw_vlm_label=crop["label"],
                    native_voted_name=native["vlm_name"], nominated_observations=len(evidence),
                    frame_id=fid, mask_id=crop["mask_id"], sam_class_id=crop["sam_class_id"], source_mask_pixels=crop["mask_pixels"],
                    bbox_rgb=crop["bbox_rgb"], source_crop_sha256=crop["sha256"], source_rgb_sha256=frame["color_sha256"],
                    source_mask_sha256=frame["mask_sha256"], projected_instance_share=crop["projected_instance_share"],
                    visible_points=crop["visible_points"]))
    return dict(schema="rgb_free_name_reprompt_v1", scene=scene, names_sha256=digest(names_path),
                expected_frames_sha256=digest(reference_frames), source_taxonomy_sha256=digest(taxonomy),
                max_views_per_name=max_views, min_frame_separation=5, min_agreeing_frames=2,
                min_iou=0.5, min_source_coverage=0.6, reads_gt_or_roi=False, rows=observations)


def find_rgb(fid, row, directory):
    if row and Path(row["color_path"]).is_file():
        return Path(row["color_path"])
    if directory is not None:
        for name in (str(fid), f"{fid:06d}"):
            for suffix in (".jpg", ".png", ".jpeg"):
                candidate = directory / (name + suffix)
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(f"RGB image for frame {fid} is unavailable")


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def detect_prompt(processor, image_state, prompt, height, width):
    processor.reset_all_prompts(image_state)
    result = processor.set_text_prompt(prompt=prompt, state=image_state)
    scores = result["scores"].float().cpu().numpy().reshape(-1)
    masks = result["masks"].cpu().numpy().astype(bool).reshape(len(scores), height, width)
    return scores, masks


def query_image(argv):
    """Query one raw image with any supplied text, even if no native VLM proposed it."""
    p = argparse.ArgumentParser(description=query_image.__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--output", type=Path, required=True, help="New NPZ containing full-resolution packed masks")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", default=DEFAULT_CHECKPOINT_SHA)
    p.add_argument("--sam3-source", type=Path, required=True)
    p.add_argument("--revemap-src", type=Path, default=ROOT / "src")
    a = p.parse_args(argv)
    prompt = a.text.strip()
    if not prompt:
        p.error("--text must contain a nonempty query")
    if a.output.exists():
        p.error(f"Output already exists: {a.output}")
    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(a.sam3_source))
    sys.path.insert(0, str(a.revemap_src))
    from pose_pipeline.sam3_mapping import load_model
    from pose_pipeline.sam3_text_cache import cached_text_features
    model, audit = load_model(a.checkpoint, a.checkpoint_sha256)
    with Image.open(a.image) as raw:
        image = raw.convert("RGB")
    width, height = image.size
    with cached_text_features(model), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        scores, masks = detect_prompt(model, model.set_image(image), prompt, height, width)
    packed = np.packbits(masks.reshape(len(scores), height * width), axis=1)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("xb") as stream:
        np.savez_compressed(stream, masks_packed=packed, confidences=scores, shape=[height, width], prompt=prompt,
                            rgb_sha256=digest(a.image), model_sha256=audit["checkpoint_sha256"])
    print(json.dumps(dict(prompt=prompt, width=width, height=height, detections=len(scores),
                          output_sha256=digest(a.output))))


def ground(args, plan, plan_path):
    import numpy as np
    from PIL import Image
    from scipy.optimize import linear_sum_assignment
    import torch
    sys.path.insert(0, str(args.sam3_source))
    sys.path.insert(0, str(args.revemap_src))
    from pose_pipeline.sam3_mapping import load_model
    from pose_pipeline.sam3_text_cache import cached_text_features

    out = args.output / "results"
    out.mkdir(exist_ok=True)
    plan_sha = digest(plan_path)
    readable = {r["frame_id"]: r for r in read_json(args.semantic_dir / "FRAMES.json")}
    manifest = {r["frame_id"]: r for r in read_json(args.rgb_manifest)["frames"]} if args.rgb_manifest else {}
    by_frame = defaultdict(lambda: defaultdict(list))
    for row in plan["rows"]:
        by_frame[row["frame_id"]][row["term"]].append(row)
    predictions, paired = [], []
    missing = []
    model = None
    audit = dict(started=False)
    if by_frame:
        model, audit = load_model(args.checkpoint, args.checkpoint_sha256)
    write_json(out / "MODEL.json", dict(model=audit, candidate_plan_sha256=plan_sha,
                                        inference_code_sha256=digest(Path(__file__)), confidence_threshold=0.5))
    if model is not None:
        with cached_text_features(model), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for fid, terms in sorted(by_frame.items()):
                mask_path = args.semantic_dir / "frames" / f"{fid:06d}.npz"
                if fid not in readable or not mask_path.is_file():
                    missing.extend(row for group in terms.values() for row in group)
                    continue
                rgb_path = find_rgb(fid, manifest.get(fid), args.rgb_dir)
                src_sha, rgb_sha = digest(mask_path), digest(rgb_path)
                for group in terms.values():
                    for row in group:
                        if (src_sha != row["source_mask_sha256"] or rgb_sha != row["source_rgb_sha256"]
                                or src_sha != readable[fid]["mask_sha256"]):
                            raise ValueError(f"Source hash mismatch in frame {fid}")
                with np.load(mask_path, allow_pickle=False) as src:
                    reference, semantic = src["local_instance"], src["semantic"]
                with Image.open(rgb_path) as raw:
                    image = raw.convert("RGB")
                if manifest.get(fid, {}).get("rotate_ccw", False):
                    image = image.transpose(Image.Transpose.ROTATE_90)
                width, height = image.size
                state = model.set_image(image)
                for term, items in sorted(terms.items()):
                    scores, masks = detect_prompt(model, state, term, height, width)
                    slug = hashlib.sha256(term.encode()).hexdigest()[:20]
                    artifact = Path("detections") / plan["scene"] / f"{fid:06d}" / f"{slug}.npz"
                    target = out / artifact
                    target.parent.mkdir(exist_ok=True, parents=True)
                    packed = np.packbits(masks.reshape(len(scores), height * width), axis=1)
                    with target.with_suffix(".tmp").open("wb") as stream:
                        np.savez_compressed(stream, masks_packed=packed, confidences=scores, shape=[height, width],
                            prompt=term, rgb_sha256=rgb_sha, source_mask_sha256=src_sha, plan_sha256=plan_sha)
                    target.with_suffix(".tmp").replace(target)
                    artifact_sha = digest(target)
                    predictions.append(dict(scene=plan["scene"], frame_id=fid, term=term, detected_masks=len(scores),
                        width=width, height=height, artifact=artifact.as_posix(), sha256=artifact_sha))
                    frame_masks = masks
                    if masks.shape[1:] != reference.shape:
                        h, w = reference.shape
                        frame_masks = np.asarray([np.asarray(Image.fromarray(m).resize((w, h), Image.Resampling.NEAREST),
                                                  dtype=bool) for m in masks], dtype=bool).reshape(len(scores), h, w)
                    grouped = defaultdict(list)
                    for row in items:
                        grouped[row["mask_id"]].append(row)
                    mask_ids = sorted(grouped)
                    overlaps = np.zeros((len(mask_ids), len(scores)))
                    fractions = np.zeros_like(overlaps)
                    purity = np.zeros_like(overlaps)
                    area = frame_masks.sum(axis=(1, 2), dtype=np.int64)
                    for j, mid in enumerate(mask_ids):
                        source = reference == mid
                        pixels = int(source.sum())
                        if not pixels or any(pixels != r["source_mask_pixels"] or not np.all(semantic[source] == r["sam_class_id"])
                                             for r in grouped[mid]):
                            raise ValueError(f"Invalid source mask {mid} in frame {fid}")
                        intersection = frame_masks[:, source].sum(axis=1, dtype=np.int64)
                        overlaps[j] = intersection / np.maximum(1, pixels + area - intersection)
                        fractions[j] = intersection / pixels
                        purity[j] = intersection / np.maximum(1, area)
                    assignments = dict(zip(*linear_sum_assignment(-overlaps))) if len(scores) else {}
                    for j, mid in enumerate(mask_ids):
                        k = int(assignments.get(j, -1))
                        if k >= 0 and overlaps[j, k] == 0:
                            k = -1
                        conflict = len({r["object_id"] for r in grouped[mid]}) > 1
                        iou = float(overlaps[j, k]) if k >= 0 else 0.0
                        cover = float(fractions[j, k]) if k >= 0 else 0.0
                        passed = k >= 0 and iou >= plan["min_iou"] and cover >= plan["min_source_coverage"] and not conflict
                        for row in grouped[mid]:
                            paired.append(dict(**row, detected_masks=len(scores), detection_index=k,
                                confidence=float(scores[k]) if k >= 0 else None, iou=iou, source_coverage=cover,
                                detection_purity=float(purity[j, k]) if k >= 0 else 0.0, detection_artifact=artifact.as_posix(),
                                detection_sha256=artifact_sha, native_owner_conflict=conflict, passes_frame=bool(passed)))

    by_candidate = defaultdict(list)
    for row in paired:
        by_candidate[row["object_id"], row["term"]].append(row)
    all_pairs = {(r["object_id"], r["term"]) for r in plan["rows"]}
    objects = []
    for oid, term in sorted(all_pairs):
        entries = by_candidate.get((oid, term), [])
        source = [r for r in plan["rows"] if (r["object_id"], r["term"]) == (oid, term)]
        passed = sorted(r["frame_id"] for r in entries if r["passes_frame"])
        confirmed = len(passed) >= 2 and passed[-1] - passed[0] >= plan["min_frame_separation"]
        objects.append(dict(scene=plan["scene"], object_id=oid, term=term, native_voted_name=source[0]["native_voted_name"],
            selected_frames=len(source), tested_frames=len(entries), unavailable_frames=len(source)-len(entries),
            passed_frames=len(passed), passed_frame_ids=passed, agreement_confirmed=confirmed,
            mean_iou=float(np.mean([r["iou"] for r in entries])) if entries else None))
    write_json(out / "DETECTION_MANIFEST.json", dict(plan_sha256=plan_sha, model_sha256=digest(out / "MODEL.json"), prompts=predictions))
    write_json(out / "paired_frames.json", paired)
    write_json(out / "missing_evidence.json", missing)
    write_json(out / "object_candidates.json", objects)
    write_csv(out / "paired_frames.csv", paired)
    write_csv(out / "object_candidates.csv", objects)
    write_json(out / "summary.json", dict(candidate_plan_sha256=plan_sha, source_observations=len(plan["rows"]),
               tested_observations=len(paired), missing_observations=len(missing), candidates=len(objects),
               agreement_confirmed=sum(r["agreement_confirmed"] for r in objects), image_text_prompts=len(predictions)))


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog="For an arbitrary text on a single image, use query-image --help.")
    p.add_argument("--native-dir", type=Path, required=True, help="Directory containing native names.json")
    p.add_argument("--semantic-dir", type=Path, required=True, help="FRAMES.json and frames/<frame_id:06>.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", help="Scene ID, defaults to the input manifest or native directory name")
    p.add_argument("--rgb-manifest", type=Path, help="Native input_manifest.json with original image paths and orientations")
    p.add_argument("--rgb-dir", type=Path, help="Override directory for missing original JPEG or PNG files")
    p.add_argument("--expected-frames", type=Path, help="Full November FRAMES.json if semantic-dir only exposes a subset")
    p.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    p.add_argument("--max-views-per-name", type=int, default=4)
    p.add_argument("--preferred-frames", type=Path, help="Optional GT-free frozen frame plan, with a frame_ids list")
    p.add_argument("--nominate-only", action="store_true", help="Freeze all name/instance candidates without GPU inference")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256", default=DEFAULT_CHECKPOINT_SHA)
    p.add_argument("--sam3-source", type=Path, help="Directory containing the official sam3 package")
    p.add_argument("--revemap-src", type=Path, default=ROOT / "src")
    a = p.parse_args()
    if a.max_views_per_name < 2:
        p.error("--max-views-per-name must permit at least two observations")
    if a.rgb_manifest is None and (a.native_dir / "input_manifest.json").is_file():
        a.rgb_manifest = a.native_dir / "input_manifest.json"
    scene = a.scene or (read_json(a.rgb_manifest)["sequence_id"] if a.rgb_manifest else a.native_dir.name)
    source = a.expected_frames or a.semantic_dir / "EXPECTED_FULL_FRAMES.json"
    if not source.is_file():
        source = a.semantic_dir / "FRAMES.json"
    preferred = read_json(a.preferred_frames)["frame_ids"] if a.preferred_frames else ()
    plan = nominate(scene, a.native_dir / "names.json", source, a.taxonomy, a.max_views_per_name, preferred)
    plan["preferred_frames_sha256"] = digest(a.preferred_frames) if a.preferred_frames else None
    a.output.mkdir(exist_ok=True, parents=True)
    saved = a.output / "CANDIDATES_FROZEN.json"
    if saved.exists():
        if read_json(saved) != plan:
            raise ValueError(f"Different inputs or options for existing frozen plan {saved}")
    else:
        write_json(saved, plan)
    if not a.nominate_only:
        if a.checkpoint is None or a.sam3_source is None:
            p.error("--checkpoint and --sam3-source are required for inference")
        ground(a, plan, saved)


if __name__ == "__main__":
    if sys.argv[1:2] == ["query-image"]:
        query_image(sys.argv[2:])
    else:
        main()

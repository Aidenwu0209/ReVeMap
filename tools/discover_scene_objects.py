"""Discover natural object names from recorded RGB, then independently segment the proposed names."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

PROMPT = (
    "Identify the distinct physical objects you can clearly see in this image. "
    "Return up to twelve short English object names in a comma-separated list. "
    "Use specific everyday nouns. Omit colors, locations, guesses and explanations."
)
IGNORE = {
    "wall",
    "walls",
    "floor",
    "floors",
    "ceiling",
    "ceilings",
    "room",
    "rooms",
    "background",
    "unknown",
    "none",
    "object",
    "objects",
    "indoor scene",
    "the image",
}


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, x):
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=p.parent, delete=False
    ) as stream:
        json.dump(x, stream, indent=2)
        temp = Path(stream.name)
    temp.replace(p)


def words(line):
    line = re.sub(r"<think>.*?</think>", "", line, flags=re.DOTALL | re.I)
    items = []
    for chunk in re.split(r"[,\n;|]", line.lower()):
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)]|a |an |the )\s*", "", chunk).strip(
            " .:\"'[]*-"
        )
        if (
            re.fullmatch(r"[a-z][a-z -]{1,42}", item)
            and len(item.split()) <= 4
            and item not in IGNORE
        ):
            items.append(item)
    return list(dict.fromkeys(items))[:12]


def native_task(
    native, capture_root=None, mask_dir=None, sample_count=64, nomination_count=32
):
    """Use the same recorded frame identifiers and color files as the native semantic run."""
    if min(sample_count, nomination_count) < 1 or nomination_count > sample_count:
        raise ValueError(
            "The nomination count must be between one and the frame budget"
        )
    receipt = read(native / "PREDICTIONS_SEALED.json")
    manifest = read(native / "input_manifest.json")
    original = {
        int(r["frame_id"]): r for r in read(native / "evidence/semantic/FRAMES.json")
    }
    selected = read(mask_dir / "FRAMES.json") if mask_dir else list(original.values())
    selected = sorted(selected, key=lambda r: r["frame_id"])
    if not selected:
        raise ValueError("The capture has no semantic frames")
    positions = np.unique(
        np.linspace(0, len(selected) - 1, min(sample_count, len(selected)))
        .round()
        .astype(int)
    )
    nominate = set(
        positions[
            np.unique(
                np.linspace(
                    0, len(positions) - 1, min(nomination_count, len(positions))
                )
                .round()
                .astype(int)
            )
        ]
    )
    source = {int(r["frame_id"]): r for r in manifest["frames"]}
    frames = []
    for j in positions:
        row = selected[j]
        fid = int(row["frame_id"])
        if row["color_sha256"] != original[fid]["color_sha256"]:
            raise ValueError("Selected RGB frame differs from its source")
        rgb = Path(source[fid]["color_path"])
        options = [rgb] if rgb.is_absolute() else [native / rgb]
        if capture_root:
            options.extend([capture_root / rgb.name, capture_root / "color" / rgb.name])
        candidate = next(
            (p for p in options if p.is_file() and digest(p) == row["color_sha256"]),
            None,
        )
        if candidate is None:
            raise FileNotFoundError(
                f"Recorded color image {fid} with the original digest is required"
            )
        frames.append(
            dict(
                frame_id=fid,
                rgb=str(candidate.resolve()),
                sha256=row["color_sha256"],
                nominate=bool(j in nominate),
            )
        )
    return dict(scene=receipt["scene"], frames=frames)


def caption(model, image):
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    data = model.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to("cuda")
    if "pixel_values" not in data:
        raise ValueError("Caption input has no RGB image tensor")
    for k, v in data.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            data[k] = v.to(model.dtype)
    with torch.inference_mode():
        seq = model.model.generate(
            **data, do_sample=False, max_new_tokens=80, use_cache=True
        )
    return model.processor.batch_decode(
        seq[:, data["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]


def verify_captions(path, task, key):
    record = read(path)
    expected = [(f["frame_id"], f["sha256"]) for f in task["frames"] if f["nominate"]]
    actual = [(f["frame_id"], f["rgb_sha256"]) for f in record["samples"]]
    if (
        record["scene"] != task["scene"]
        or record["model"] != key
        or record["prompt"] != PROMPT
        or expected != actual
    ):
        raise ValueError(f"Existing captions have different inputs: {path}")
    return record["samples"]


def propose(config, tasks, out_root):
    from pose_pipeline.semantic_runtime.common import model_spec
    from pose_pipeline.semantic_runtime.vlm import TransformersNamer

    key = "qwen3vl_2b_nf4"
    model = TransformersNamer(model_spec(key), config["models"][key])
    for task in tasks:
        d = out_root / task["scene"]
        d.mkdir(exist_ok=True, parents=True)
        out = d / "captions.json"
        if out.exists():
            verify_captions(out, task, key)
            continue
        samples = []
        for frame in task["frames"]:
            if not frame["nominate"]:
                continue
            p = Path(frame["rgb"])
            if digest(p) != frame["sha256"]:
                raise ValueError("RGB input changed")
            with Image.open(p) as f:
                response = caption(model, f.convert("RGB"))
            samples.append(
                dict(
                    frame_id=frame["frame_id"],
                    rgb_sha256=frame["sha256"],
                    response=response,
                    terms=words(response),
                )
            )
        write(
            out,
            dict(
                scene=task["scene"],
                model=key,
                load=model.audit,
                prompt=PROMPT,
                samples=samples,
            ),
        )
        print(task["scene"], len(samples), "captions", flush=True)


def segment(config, tasks, out_root):
    import torch

    sys.path.insert(0, config["sam3_source"])
    from pose_pipeline.sam3_mapping import load_model
    from pose_pipeline.sam3_text_cache import cached_text_features

    processor, model = load_model(
        Path(config["sam3_checkpoint"]), config["sam3_sha256"]
    )
    with (
        cached_text_features(processor),
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for task in tasks:
            d = out_root / task["scene"]
            out = d / "detections.json"
            cap = verify_captions(d / "captions.json", task, "qwen3vl_2b_nf4")
            nominations = Counter(term for row in cap for term in set(row["terms"]))
            # Global frequency controls work, neighboring observations still get to
            # propose local objects that leave the camera's field of view quickly.
            pool = [
                t
                for t, n in sorted(
                    nominations.items(), key=lambda pair: (-pair[1], pair[0])
                )
                if n >= 2
            ][:28]
            if out.exists():
                saved = read(out)
                expected = []
                for obs in task["frames"]:
                    near = sorted(
                        cap, key=lambda r: abs(r["frame_id"] - obs["frame_id"])
                    )[:2]
                    chosen = list(
                        dict.fromkeys(t for r in near for t in r["terms"] if t in pool)
                    )
                    if chosen:
                        expected.append((obs["frame_id"], obs["sha256"], chosen))
                actual = [
                    (f["frame_id"], f["rgb_sha256"], f["queried_terms"])
                    for f in saved["frames"]
                ]
                if (
                    saved["scene"] != task["scene"]
                    or saved["caption_sha256"] != digest(d / "captions.json")
                    or saved["terms"] != pool
                    or expected != actual
                ):
                    raise ValueError(f"Existing masks have different inputs: {out}")
                for row in saved["frames"]:
                    if digest(d / row["file"]) != row["sha256"]:
                        raise ValueError("Existing scene object mask has changed")
                continue
            records = []
            folder = d / "masks"
            folder.mkdir(exist_ok=True)
            for obs in task["frames"]:
                fid = obs["frame_id"]
                p = Path(obs["rgb"])
                near = sorted(cap, key=lambda r: abs(r["frame_id"] - fid))[:2]
                chosen = list(
                    dict.fromkeys(t for r in near for t in r["terms"] if t in pool)
                )
                if not chosen:
                    continue
                if digest(p) != obs["sha256"]:
                    raise ValueError("RGB input changed")
                with Image.open(p) as f:
                    image = f.convert("RGB")
                w, h = image.size
                state = processor.set_image(image)
                pieces = []
                labels = []
                scores = []
                for term in chosen:
                    processor.reset_all_prompts(state)
                    res = processor.set_text_prompt(prompt=term, state=state)
                    sc = res["scores"].detach().float().cpu().numpy().reshape(-1)
                    masks = res["masks"].detach().cpu().numpy().reshape(len(sc), h, w)
                    for m, score in zip(masks, sc):
                        area = float(m.mean())
                        if score >= 0.65 and 0.00025 <= area <= 0.50:
                            pieces.append(np.packbits(m.ravel().astype(bool)))
                            labels.append(term)
                            scores.append(float(score))
                arr = (
                    np.stack(pieces)
                    if pieces
                    else np.empty((0, (h * w + 7) // 8), "u1")
                )
                file = folder / f"{fid:06}.npz"
                np.savez_compressed(
                    file,
                    masks=arr,
                    terms=np.asarray(labels, dtype="U48"),
                    scores=np.asarray(scores, "f4"),
                    shape=[h, w],
                )
                records.append(
                    dict(
                        frame_id=fid,
                        rgb_sha256=obs["sha256"],
                        file="masks/" + file.name,
                        sha256=digest(file),
                        count=len(labels),
                        queried_terms=chosen,
                    )
                )
            write(
                out,
                dict(
                    scene=task["scene"],
                    caption_sha256=digest(d / "captions.json"),
                    model=model,
                    terms=pool,
                    frames=records,
                ),
            )
            print(
                task["scene"],
                sum(r["count"] for r in records),
                "mask detections",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tasks", type=Path)
    src.add_argument(
        "--native", type=Path, help="Sealed native result with its RGB manifest"
    )
    p.add_argument(
        "--capture-root",
        type=Path,
        help="Original RGB or capture directory if the recording moved",
    )
    p.add_argument(
        "--semantic-masks",
        type=Path,
        help="Restrict frames to this verified native mask index",
    )
    p.add_argument("--frame-budget", type=int, default=64)
    p.add_argument("--nomination-budget", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("propose", "segment"), required=True)
    a = p.parse_args()
    tasks = (
        read(a.tasks)
        if a.tasks
        else [
            native_task(
                a.native,
                a.capture_root,
                a.semantic_masks,
                a.frame_budget,
                a.nomination_budget,
            )
        ]
    )
    (propose if a.stage == "propose" else segment)(read(a.runtime), tasks, a.output)

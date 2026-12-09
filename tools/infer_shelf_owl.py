"""Run pretrained OWLv2 on registered full RGB frames using only CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

QUERIES = [
    ("case", "a wooden bookcase or bookshelf"),
    ("case", "a bookcase filled with books"),
    ("books", "a row of books on a bookshelf"),
    ("books", "stacked books and book spines"),
    ("board", "a horizontal shelf board on a bookshelf"),
    ("board", "a vertical wooden bookshelf side panel"),
    ("wall", "a bare wall"),
    ("rival", "a sofa or upholstered couch"),
    ("rival", "a television screen"),
    ("rival", "a cabinet with closed doors"),
    ("rival", "a door in a doorway"),
]


def sha(p):
    with Path(p).open("rb") as z:
        return hashlib.file_digest(z, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, d):
    p = Path(p)
    tmp = p.with_suffix(".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps(d), encoding="utf8")
    tmp.replace(p)


def run(assets, frames_path, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assets = Path(assets)
    frames_path = Path(frames_path)
    folder = frames_path.parent
    lock = read(assets / "official.json")
    for k, h in lock["files"].items():
        if sha(assets / k) != h:
            raise ValueError(f"OWLv2 assets changed: {k}")
    processor = Owlv2Processor.from_pretrained(assets, local_files_only=True)
    model = (
        Owlv2ForObjectDetection.from_pretrained(assets, local_files_only=True)
        .cpu()
        .eval()
    )
    assert all(p.device.type == "cpu" for p in model.parameters())
    j = read(frames_path)
    records = []

    for row in j["frames"]:
        imfile = folder / row["image"]
        assert sha(imfile) == row["image_sha256"]
        im = Image.open(imfile).convert("RGB")
        w, h = im.size
        inputs = processor(
            images=im,
            text=[[k[1] for k in QUERIES]],
            return_tensors="pt",
            images_kwargs={"size": {"height": 640, "width": 640}},
        )
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            pred = model(**inputs, interpolate_pos_encoding=True)
        pred.logits = pred.logits.float()
        pred.pred_boxes = pred.pred_boxes.float()
        obj = processor.image_processor.post_process_object_detection(
            pred, threshold=0.045, target_sizes=torch.tensor([[h, w]])
        )[0]
        boxes = obj["boxes"]
        conf = obj["scores"]
        labels = obj["labels"]
        boxlist = []
        for label, (group, query) in enumerate(QUERIES):
            use = torch.nonzero(labels == label).flatten()
            if not len(use):
                continue
            for i in use[nms(boxes[use], conf[use], 0.42)[:8]]:
                xy = boxes[i].detach().cpu().numpy().astype(float)
                xy[[0, 2]] = np.clip(xy[[0, 2]], 0, w - 1)
                xy[[1, 3]] = np.clip(xy[[1, 3]], 0, h - 1)
                if min(xy[2] - xy[0], xy[3] - xy[1]) < 5:
                    continue
                boxlist.append(
                    {
                        "term": group,
                        "prompt": query,
                        "score": round(float(conf[i]), 6),
                        "box": np.round(xy, 2).tolist(),
                    }
                )
        records.append(
            {
                "frame": row["frame"],
                "image_sha256": row["image_sha256"],
                "boxes": boxlist,
            }
        )
    save(
        output,
        {
            "scene": j["scene"],
            "device": "cpu",
            "weights": lock["files"]["model.safetensors"],
            "revision": lock["revision"],
            "queries": QUERIES,
            "input_manifest_sha256": sha(frames_path),
            "records": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.assets, a.frames, a.output)

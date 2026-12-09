"""Run one local SegFormer checkpoint on recorded RGB using CPU tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    import torch
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = (
        SegformerForSemanticSegmentation.from_pretrained(
            str(args.checkpoint), local_files_only=True
        )
        .cpu()
        .eval()
    )
    pre = json.loads((args.checkpoint / "preprocessor_config.json").read_bytes())
    mean = torch.tensor(pre["image_mean"])[None, :, None, None]
    std = torch.tensor(pre["image_std"])[None, :, None, None]
    args.output.mkdir(parents=True, exist_ok=True)
    frames = json.loads(args.frames.read_bytes())
    for row in frames:
        path = args.frames.parent / row["image"]
        with Image.open(path) as source:
            rgb = source.convert("RGB")
            array = np.array(rgb.resize((448, 448), Image.Resampling.BILINEAR))
        # Pre-resized images retain the registered full-frame dimensions for projection.
        height, width = row.get("source_shape", (rgb.height, rgb.width))
        if min(height, width) < 2:
            raise ValueError(f"Invalid registered image dimensions for {path}")
        image = (
            torch.from_numpy(array).permute(2, 0, 1)[None].float() / 255 - mean
        ) / std
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16),
        ):
            logits = model(pixel_values=image).logits
        scores = F.interpolate(
            logits.float(),
            size=(height // 2, width // 2),
            mode="bilinear",
            align_corners=False,
        )
        p, ids = torch.softmax(scores, dim=1).topk(2, dim=1)
        np.savez_compressed(
            args.output / (str(row["frame"]) + ".npz"),
            labels=ids[0].to(torch.uint8).numpy(),
            prob=(p[0] * 255).round().to(torch.uint8).numpy(),
        )
    labels = {str(k): v for k, v in model.config.id2label.items()}
    (args.output / "model.json").write_text(
        json.dumps(
            {
                "id2label": labels,
                "device": "cpu",
                "frames": len(frames),
                "precision": "bfloat16" if args.bf16 else "float32",
            }
        )
    )


if __name__ == "__main__":
    main()

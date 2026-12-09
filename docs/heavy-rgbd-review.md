# CPU RGB-D surface review

Run this optional export after the existing CPU accuracy review. It uses two SegFormer checkpoints on recorded RGB. Each measured 3D surface receives one vote per camera-position group. A scene-local forest and nearby observations check the proposed word. Previously unowned points can join an already observed physical instance along a continuous surface. All existing positive IDs and non-native open words are preserved. The class table and measured geometry are copied with the export.

Install the map-side dependencies from the checkout with `python -m pip install -e ".[cpu-surface]"`. The image process needs CPU-capable PyTorch and Transformers; `--vision-python` can point to a separate environment. Supply the extracted local model directories for the [general ADE20K checkpoint](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) and the [authors' ScanNet fine-tuned SegFormer-B4, listed under Checkpoints](https://github.com/joaomcm/Semantic-3D-Mapping-Uncertainty-Calibration). Inference is offline. The checked weights used for the RGB-D comparison have SHA-256 prefixes `187ca07bea00` and `2e0b6574`, respectively.

```sh
python tools/run_heavy_rgbd_review.py \
  --inputs scene-inputs.json --base-map cpu-reviewed-map/map_labeled.ply \
  --general-model /models/segformer-b2-ade --indoor-model /models/segformer-b4-scannet \
  --vision-python /opt/vision/bin/python --model-workers 2 --output heavy-reviewed-map
```

The scene-input manifest uses the existing CPU review fields `sensor`, `map`, `classes`, `native_classes` and `primary_trajectory`. Optional fields include `primary_vertices`, `registered_primary_map`, `secondary_trajectory`, `excluded_frames` and per-file `sha256`. Relative paths resolve next to the manifest. Without `--base-map`, the manifest's map is reviewed. For the paired alternative instance policy, `--anchor-map` takes the stable map in the same vertex order used to fit local appearance.

The default selects up to 24 views spread across registered camera positions; use `--max-views 36` for a longer recording. To reproduce an evaluated camera set, pass `--frames views.json` with a list of frame numbers. The indoor model uses alternating frames in that list. The default image workers use two CPU threads per model. `--model-workers 2` executes both models concurrently. Their memory use overlaps. The evaluated indoor checkpoint uses CPU bfloat16. `--indoor-precision float32` is available for other CPUs.

The new directory contains `map_labeled.ply`, the original open vocabulary in `classes.json`, and `receipt.json` with model and map checksums and the camera IDs. The optional live keyboard overlay was evaluated separately from this static export.

Use the same map and recorded cameras to [build the optional relationship graph](observed-relations.md).

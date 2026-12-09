# Review curtain proposals on a measured physical map

A fabric hanging on a door can be the visible surface of the same physical door. The optional CPU review preserves that door and its original instance ID. It promotes curtain to the physical label where original curtain anchors continue across a broad, connected surface and the independent RGB-D proposal matches that surface. The source map supplies the vocabulary, coordinates, RGB and physical IDs.

## Run from a new recording

The main entry point builds its own independent-view proposals from the RGB-D sensor file and local model checkpoints. It then verifies repeated material folds and protects the underlying physical door. The existing map geometry and open vocabulary supply the object names. Optionally provide the original native and open mask ledgers from the same recording to include their independent evidence.

```bash
python tools/run_curtain_review.py \
  --inputs scene-inputs.json --base-map r9/map_labeled.ply \
  --general-model /models/segformer-b2-ade20k \
  --indoor-model /models/segformer-b4-scannet \
  --vision-python /path/to/vision/python --threads 2 \
  --output curtain-from-rgbd
```

Use the same local checkpoint directories and model environment as the heavy RGB-D review. The map environment needs NumPy, SciPy, OpenCV, Pillow, plyfile and threadpoolctl. The vision interpreter also needs CPU-capable PyTorch and Transformers. The physical result is `curtain-from-rgbd/physical/map_labeled.ply`. Surface records are in the same `physical` subdirectory. `proposal/` and `folds/` retain the checked intermediate votes with their source-map hashes. `observations.json` records the actual camera IDs and model receipts. Source-ledger hashes are available when using the optional `sha256` map.

A single-camera scene manifest can use the following fields. `map` identifies the geometry in registration order. `classes` is the vocabulary for the reviewed map. `native_masks` points to the original per-frame semantic mask ledger. Its sibling `frames/` directory contains semantic and confidence arrays. `open_detections` points to the original per-frame queries and detection masks. Omitting either ledger removes that source's votes. New data may leave `excluded_frames` empty.

```json
{
  "scene": "room-07",
  "map": "registration/map_labeled.ply",
  "classes": "r9/classes.json",
  "sensor": "capture/room-07.sens",
  "primary_trajectory": "registration/primary_trajectory.json",
  "native_classes": "native/classes.json",
  "native_masks": "native/semantic/FRAMES.json",
  "open_detections": "observations/detections.json",
  "excluded_frames": []
}
```

The default automatically selects up to 24 historical positions and 42 additional cameras. Independent final votes use registered positions at least 12 cm apart. The historical and additional selection budgets are configurable through `--max-history` and `--max-additional`. The native masks and open detections contribute only at the cameras selected for the candidate surface. For reproducibility with previously captured inputs, pass an existing camera list under `--history-frames` and set `previous_frames` to all camera IDs already used by the earlier collectors. `excluded_frames` protects each listed image and its three neighbors on either side in candidate inference. The optional `additional_excluded_frames` preserves any extra holds belonging to the additional-image collector. The additional and historical B4 observations use disjoint camera IDs.

After one raw run, reuse its verified per-camera model outputs to avoid recomputing the neural networks. This command still projects the raw depth and RGB, rebuilds the candidate and checks the physical door.

```bash
python tools/run_curtain_review.py \
  --inputs scene-inputs.json --base-map r9/map_labeled.ply \
  --observations curtain-from-rgbd/camera-models/catalog.json \
  --output curtain-from-existing-masks
```

## Run with an existing proposal

Run the review after a multiview door-to-curtain proposal. Pass the source map and the scene registration manifest used by the RGB-D tools. The proposal receipt must bind the exact source-map SHA-256, vocabulary SHA-256, NPZ SHA-256 and number of proposed changes through `parent_sha256`, `parent_vocab_sha256`, `patch_sha256` and `changes`. The NPZ contains sorted original vertex indices under `vertex`, the proposed existing curtain code under `semantic_id`, and the original physical owner under `instance_id`. An optional second patch with measured fold support must be a subset of that proposal and use the same source map.

```bash
python tools/review_curtain_support.py \
  --inputs scene-inputs.json --base-map r9/map_labeled.ply \
  --classes r9/classes.json \
  --proposal proposed.npz --proposal-receipt proposed.json \
  --folds measured-folds.npz --fold-receipt measured-folds.json \
  --output-dir curtain-reviewed
```

`map_labeled.ply` is the complete physical result. `patch.npz` has the same sparse format as the input proposal. `observed_surfaces.npz` stores separately measured fabric on retained physical doors using `vertex`, `surface_semantic_id` and `physical_instance_id`. `review.json` lists hashes, component sizes and the measured surface-vertex count per positive physical instance. Omitting the two fold arguments leaves the optional surface archive empty.

The registration manifest uses the existing fields `map`, `classes`, `primary_trajectory`, optional `primary_vertices`, `registered_primary_map`, `secondary_trajectory` and optional per-file `sha256`. Its map must match vertex coordinates, colors and order of the reviewed input. The accessory reads already computed independent-view proposals. Runtime measurements of this command exclude their generation.

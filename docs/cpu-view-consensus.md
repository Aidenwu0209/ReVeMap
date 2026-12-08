# CPU cross-view label review

Run this optional pass after producing an open-vocabulary PLY. It uses the recorded RGB-D stream, estimated camera trajectories, cached native instance masks, and any paired free-text detections. The result contains a derived PLY, the original vocabulary, and a list of proposed changes for review.

```sh
python tools/run_cpu_consensus.py --inputs scene-inputs.json --output reviewed-map --views 2
```

Use these fields in `scene-inputs.json`. Relative paths resolve from the JSON file. The input map must contain the open display and instance fields.

```json
{
  "map": "product/map_labeled.ply",
  "classes": "product/classes.json",
  "native_classes": "native/classes.json",
  "sensor": "capture/scene.sens",
  "native_frames": "native/evidence/semantic/FRAMES.json",
  "native_masks": "camera_masks",
  "primary_trajectory": "poses/primary_trajectory.json",
  "detections": "open_masks/detections.json",
  "excluded_frames": []
}
```

The native mask folder contains `FRAMES.json` and `frames/NNNNNN.npz`. A dual-source map also needs `primary_vertices` and `secondary_trajectory`. If the primary map has since been transformed, supply `registered_primary_map` in its original sensor coordinate system. The optional `detections` index points to paired free-text masks from the same recording. Use `excluded_frames` to reserve independent images for review. An optional `sha256` dictionary specifies expected digests for input files by field name. `mask_index_sha256` verifies the native mask inventory.

Each registered image contributes up to one vote per vertex. Eligible observations agree with measured depth and color. A change requires an existing target instance, at least three supporting frames, at least 80% support, 8 cm of camera displacement, a span of ten frame indices, and compatible neighboring geometry. Door, window, and curtain label changes require four unanimous frames. The pass protects existing free-text terms outside the native vocabulary and keeps an instance when a proposed transfer would remove more than a fifth of its original points.

`reviewed-map/map_labeled.ply` exposes the accepted open labels and object IDs. The pass uses the existing geometry and can only redistribute already observed names and owners. It cannot recover an object from a surface with no mapped points. Two files describe how the map was produced.

- `classes.json` and `receipt.json` with input and product digests.
- `review-proposals.npz` with one row per simple-majority proposal. The `vertex`, `old_id`, `old_semantic_id`, `proposed_id`, `proposed_semantic_id`, and `applied` arrays have the same length. Each `applied` flag shows whether the stricter check accepted that change.

Separate scenes can run simultaneously in separate output directories. The `--views` flag controls concurrent camera readers within a scene. The pass runs on the CPU and reuses cached model predictions.

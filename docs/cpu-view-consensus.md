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


## Review competing labels and recover measured object surfaces

Use the original open map as input. The optional accuracy review checks both the current label and the proposed label across camera positions, including evidence for room surfaces. A dense semantic check can correct a local name while keeping its physical instance. Overwriting a conflicting foreground name requires stronger agreement. Add `--preserve-instance-ids` to keep every positive instance ID already established by the strict pass across later naming changes. Previously unowned points can still receive an existing ID when the geometry supports it. Without that option, matching evidence can also transfer ownership. Existing free-text words and persistent IDs are preserved across the labeled map.

```sh
python tools/run_cpu_consensus.py --inputs scene-inputs.json --output accuracy-map --review-accuracy --preserve-instance-ids --measured-object laptop
```

The two options can be used independently. The map and the candidate ledger have the same file formats as the original CPU pass. With the accuracy option, the ledger also includes accepted corrections outside the original simple-majority candidates. Reserve evaluation frames with `excluded_frames` in the input manifest.

`--measured-object` looks for paired cached free-text masks containing the requested word. An existing instance anchors the measurement. An accepted point comes from an actual depth sample corroborated by another frame with a matching silhouette, a compatible RGB value, and a camera displacement of at least 5.5 cm. The two points of observation must be at least eight frame indices apart. For other objects, supply names already present on their geometry with repeated `--anchor-term` or `--part-term` arguments. Laptop queries include common names for its screen and keyboard.

The optional observation layer is in `observed_object/`. The original vertex indexing in the labeled map remains usable for comparisons and downstream registration.

| File | Contents |
| --- | --- |
| `confirmed-additions.ply` | Measured points eligible to display in the same global map frame. At least 12 original points and at least half of the existing instance must already use the queried object name. |
| `measured-evidence.ply` | All corroborated measurements, including associations held for review. The `auto_apply` field marks the confirmed subset. |
| `classes.json` and `objects.json` | Per-layer vocabulary, object name, source instance, and supported visible part names. |

Use `semantic_id` for the whole-object display and `surface_semantic_id` to inspect measured parts. `object_name_id` and `instance_id` support an object query that returns all its parts. `source_frame` and `witness_frame` link each new point to two recorded observations. A scene without corroborating measurements produces an empty layer. The source map and registered camera streams must have a verifiable rigid correspondence for measured points to be exported into a transformed branch.

## Review neighboring surfaces with raw RGB-D views

```sh
python tools/run_cpu_consensus.py --inputs scene-inputs.json --output surface-map --surface-review conservative --preserve-instance-ids --measured-object laptop
```

`--surface-review` enables accuracy review. Choose `conservative` to require additional camera or same-instance evidence before changing an established name. Choose `expanded` to accept more local geometric corrections on named surfaces. Both settings use two neighborhood scales, raw color and depth between the candidate and nearby points, and votes from distinct camera positions. A newly owned point must connect to an existing instance. Free-text terms from the source vocabulary participate in the review; the source class file travels with the output.

Use `excluded_frames` for frames withheld from every stage. Use `surface_excluded_frames` for additional frames reserved specifically when comparing with an existing accuracy-review export. The receipt lists the independent raw frames used by each geometry branch. The CPU review reads existing predictions and recorded images and runs without GPU inference.

When the measured object has an established visible part name, the surface pass can confirm additional depth samples seen from a consistent side of the object. For those samples, `semantic_id` displays the visible part, `object_name_id` retains the whole-object name, and `instance_id` links them to the original object. Inconsistent viewing directions leave the samples in `measured-evidence.ply` for inspection.

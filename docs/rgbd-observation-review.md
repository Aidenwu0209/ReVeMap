# RGB-D observation review

Run this optional CPU pass after open naming on a registered point map. It leaves the input map, class vocabulary, raw masks, stored capture poses and device calibration in place.

```bash
python tools/run_track_binding.py manifest.json output_review --review-rgbd
```

Use a fresh destination. The input JSON contains `measured_count` and six file records named `map`, `classes`, `native_classes`, `sensor`, `ledger` and `registration`. Each record contains `path` and the file's `sha256`. Paths resolve relative to the manifest. Use the same sensor, label dictionaries and per-frame ledger as the depth fusion pass. Each ledger row identifies a frame, with the verified mask NPZ in the sibling frames directory. The map is a single vertex element with positions, RGB, semantic_id, display_semantic_id, instance_id, naming_support and grounded_name_id.

The registration NPZ stores the primary positions as `registered` (N × 3), selected `frames` with original camera-to-world `poses`, and `other_frames` with `other_poses` for a secondary stream. The secondary positions are the existing map positions between N and measured_count. Use empty secondary arrays if unavailable. Only select frames with available masks. Reserve evaluation frames before producing the manifest. A measured map may have an unregistered tail. The remaining vertices stay outside direct voting.

The combined pass fits bounded primary pose updates, checks repeated views, separates raw RGB-D mask surfaces, tests contacts and parallel planes, and reconciles labels and ownership. It does not rename grounded points. The output includes `map_labeled.ply`, `classes.json`, sparse before/after fields in `changes.npz`, a primary pose sidecar and a receipt. The original association-only path omits `--review-rgbd` and can also read a verified pose_update. Use one BLAS thread per process when parallelizing scenes.

For camera display, keep a separate base raster and corrected primary candidate. Obtain structural evidence with `structure_witness.structure_counts` from primary RGB-D frames and the updated poses, apply `eligible_projection` to the original camera labels and pass the pixel eligibility mask into `supported_reprojection.complete_view`. This only fills gaps with compatible depth and color. Never count this as new map geometry. For the separately registered equipment stream use `verified_rgbd_pose.fuse_level_views` with the device calibration intact. A new camera needs its own validated pose. Applying a correction on one side of a camera pair can degrade cross-view agreement.

This command does not regenerate the graph or temporal history. Rebuild spatial queries against the new map hash. Preserve the original acquisition history for memory replay. Local mask corrections used for review do not replace the model's source files.

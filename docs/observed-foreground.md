# Review measured foreground on a fitted surface

Use this optional CPU pass when a registered part projects behind a measured surface. It accepts the camera packet used by `render_registered_map.py` and the source views used by `fit_registered_surface.py`. Each source view needs a distinct recorded frame from the target. The fitted vertices must form a suffix of the last registered submap. Set `FIRST_NEW` to the zero-based index of its first fitted vertex.

```sh
python tools/review_observed_foreground.py map_labeled.ply cameras sources "$FRAME" live.npz --first-new-vertex "$FIRST_NEW"
```

The program verifies the parent projection, tests aligned depth against the fitted surface and projects the measured foreground into the source cameras. It requires depth confirmation in one source, support in another at least 10 cm away, and a consistent nearby name and owner on the original map. Conflicting measured part evidence suppresses the correction. Missing foreground measurements yield no updates.

The output contains sparse `pixel_y`, `pixel_x`, `live_depth_m`, `semantic_id` and `instance_id` arrays, plus the original vocabulary and parent hashes. Apply these arrays only to the corresponding live frame. Use `live_depth_m` for the observed 3D point. `supporting_vertex` indexes a neighbouring point that supplied the name and owner. `source_vertex` records the original projected vertex. The PLY retains its original geometry and labels.

For repeated calls, cache the map, registered source packet and RGB-D frames in memory. The `review` function accepts a verified vertex-index projection from the same camera and emits the sparse arrays without reloading the map.


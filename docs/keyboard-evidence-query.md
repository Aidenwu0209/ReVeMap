# Query a recorded keyboard observation

Open `index.html` in the extracted keyboard lookup package to choose the scene, frame and physical object. The viewer shows the full RGB, the region retrieved from that camera and the earlier images used to associate the part with the laptop. It works offline.

The same packet supports a local query.

```shell
python tools/query_observed_part.py --directory keyboard-lookup --scene 174549 --frame 376 --owner 51
python tools/query_observed_part.py --directory keyboard-lookup --scene 194304 --frame 549 --owner 93
```

The default `past_device` lookup checks the observation times against the query frame. In the first example the lookup returns current-camera pixels and the two earlier views that supported the identity. In the second it returns the last supporting views, frames 511 and 509, with zero currently visible pixels. A previously established device ID and a packet containing that recording are the inputs to this lookup.

The output is a localization aid. In the first example it covers 218 annotated keyboard pixels and 120 annotated pixels of the box below the laptop. The physical open map is published separately from those query masks. In an additional set of 29 withheld photos, three visible keyboards still lacked a correct device binding. Fifteen of 26 out-of-view photos had an earlier part record, and none returned a currently visible device.

## Render a registered 3D submap

Use the completed PLY and its original vocabulary with the camera packet. The result covers the entire recorded field of view.

```shell
python tools/render_registered_map.py workshop-confirmed/map_labeled.ply workshop-submap 448 frame448.npz
python tools/render_registered_map.py workshop-confirmed/map_labeled.ply workshop-submap 508 frame508-original.npz --recorded-only
```

The NPZ contains `vertex_index`, `semantic_id` and `instance_id`. Uncovered pixels carry −1. Read `classes_json` with `json.loads(str(data["classes_json"]))` to recover the original names for the numeric IDs. The command reads `classes.json` next to the PLY by default. Use `--classes PATH` to supply another location. The camera packet binds its input PLY by SHA-256. When a portable map receipt is present, the tool also checks the vocabulary against that receipt. The output records both digests, the vertex raster digest and whether registration and sensor depth were available.

For another scene, supply `cameras.json` with `map_sha`, a 3×3 or 4×4 pinhole intrinsic matrix `K`, and ordered `ranges` covering the complete PLY. Each range is `[first_vertex, end_exclusive, pose_name]`. In `frames`, each frame ID maps pose names to camera-to-world matrices in metres. Define a submap with `"submaps": {"instrument": {"recorded": "primary", "corrected": "registered_instrument", "on_missing": "skip"}}` and use `instrument` for its vertex range. A `skip` rule omits those vertices in frames without a valid correction. Set `on_missing` to `recorded` for ranges that can use their acquisition pose in those frames. Existing workshop packets use the built-in `device` rule with `primary`, `registered_primary` and `skip`. Ordinary ranges keep their recorded pose. The optional `--recorded-only` switch projects eligible submaps with their recorded pose. The normal mode verifies a frame’s reference raster SHA when supplied, including frames where the submap is omitted. The NPZ records how many vertices were skipped.

An optional `frames/<frame>.npz` supplies aligned `depth_mm`. The z-buffer projects geometry 0.22–5.5 m from the camera onto pixel centres and their four immediate neighbours. A measured depth in (0.18, 10) m rejects a rendered surface when the difference exceeds the larger of 7.5 cm and 2% of the measurement. Pixels without measured depth retain the geometric projection. For RGB-only packets, include `rgb` in the frame NPZ or set `"shape": [height, width]` in the frame metadata or at the top level of `cameras.json`.


## Fit a registered part surface

These optional CPU commands fit a textured part supported by another surface, or estimate a free plane from individual depth samples. Both write metric XYZ, RGB, per-point camera support, distances to supported depth samples and the fitted plane to a new NPZ. Coordinates use the frame of the supplied anchors. Each part can retain its existing physical owner and open name when the geometry is attached to the map.

```shell
python tools/fit_supported_surface.py public-sources supported-part.npz
python tools/fit_registered_surface.py public-sources free-plane-part.npz
```

Supply a `sources.json` manifest, N×3 anchor coordinates in metres and one NPZ per observation. The manifest names the `anchors`, the `anchor_segment`, and a `views` list with `file` and `segment` fields. Optional `anchors_sha`, `views[].sha256` and `views[].source_frame` fields record source integrity and frame identity. Each NPZ contains pinhole `K`, camera-to-world `pose` in the anchor frame, aligned `depth_m`, uint8 `rgb` and four masks. `body` covers the object, `direct` marks direct part evidence, `region` is its candidate surface and `support` covers the furniture holding the object. Both the anchor segment and the other registered segment supply observations. Render the fitted geometry using its own registered submap poses.

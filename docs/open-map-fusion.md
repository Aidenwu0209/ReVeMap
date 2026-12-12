# Registered CPU fusion and revisits

Use this optional review after the existing open map, masks, pose estimates and object evidence have been generated. It keeps the map geometry, the class dictionary and the original evidence fields. It updates the displayed and working names together. The review uses existing names and IDs. An object never named or detected upstream needs new upstream evidence.

## Review one recording

Use a fresh output directory for each command. File references contain a path relative to the manifest and a SHA-256 digest. Use a different frame cache for each sensor and native mask ledger.

```sh
python tools/run_multiscale_surface_review.py surfaces.json output/surface
python tools/run_open_map_fusion.py fusion.json output/map --frame-cache /dev/shm/review-room1
```

The first step is optional. Its manifest requires the original `map`, `classes`, `measured_count`, `geometry` (4 cm grid xyz and inverse), `anchors` (floor_plane and wall_plane), `fresh` (term, votes and share) and two disjoint arrays of frame IDs named `frames` and `fresh_frames`. Supply `masks` (sparse pairs, votes and seen) or regenerate those proposals using `sensor`, `native_masks`, `native_classes` and `registered_streams`. Use the same measured prefix and camera registration throughout. Check both banks against the reserved frames before generating evidence.

The joint review takes the registered association manifest with the following fields.

| Field | Contents |
|---|---|
| map, classes | Original labeled PLY with matching semantic_id and display_semantic_id, and the open vocabulary JSON |
| sensor, native_masks, native_classes | Registered RGB-D sensor, native FRAMES.json with per-frame mask digests, native vocabulary JSON |
| open_masks, relations | Packed detections.json and the association ledger with `separate` object pairs |
| measured_count | Length of the measured prefix before any appended geometry |
| registered_streams | Sorted streams with begin, end, trajectory and optional registered_geometry. Intervals are half open |
| frames, excluded_frames | Sorted eligible camera IDs, including additional open or depth views, and all reserved IDs including any guard interval |
| surface_changes | Optional reference to changes.npz with path, sha256 and map_sha256 from the original parent. Use patch_sha256 from the surface receipt as sha256 |

The output contains a derived PLY, classes and a receipt. Scoring projections to a benchmark vocabulary are separate. The same-name ID review uses the conservative `surface` policy. It remaps surface proposals through accepted merges. The background step requires independent surface agreement and an existing object. It skips protected names. A drape correction additionally requires a broad backdrop, witnessed fabric, no observed door support and a compatible owner and color. If either vocabulary lacks both relevant names, other objects can still be reviewed.

Build the frame cache once for the largest eligible set before reusing a subset. A cache with incomplete coverage or inconsistent recording identity must be replaced using a new directory. Keep caches private, as they contain the original camera observations. The per-scene cap defaults to 2 GiB and can be changed using `--cache-max-gib`. The joint review also keeps one decoded copy in each worker. Allow additional memory for vertices, masks, graph edges and sensor I/O. A short single-pass job may be faster without caching in the earlier registered association tool.

## Query observations after leaving the scene

```sh
python tools/build_object_memory.py --query-directory observations/box --sensor room.sens --map original --layout-revisits --output output/memory
```

Use the original map directory recorded in the observation receipt. For a derived map, use `--map derived/SCENE --source-map original/SCENE`. Both directories must carry the recording name and have matching XYZ, RGB and vertex order. The loader verifies the map receipts against the observation and recording. If earlier geometry changed, query the original timeline in its original map context.

The optional verifier checks neighboring tracks and bidirectional registered mask coverage. It can withdraw a prior association when a primary track conflicts with it. Current observations and last known locations stay distinct. At query time, `last_same_tier_relations` includes its observation frame, whether the relation is current and its camera-relative left or right direction. Track IDs belong to the query timeline. Keep them separate from static map IDs. A link to an older track does not imply that the object is currently visible.

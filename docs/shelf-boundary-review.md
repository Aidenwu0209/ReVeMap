# Multi-camera shelf boundary review

This optional CPU command reviews wall and unlabelled points bordering shelf geometry in an existing open-vocabulary map. It uses the previous surface on the same geometry, estimated camera poses, measured RGB and depth, open detector masks, and per-frame segmentation probabilities. Its output uses the original scene vocabulary and instance assignments.

```sh
python tools/run_shelf_boundary_review.py --policy contour --inputs shelf-inputs.json --output reviewed-shelf
```

The command writes `map_labeled.ply`, `classes.json`, `shelf_update.npz` and `receipt.json` in a fresh directory. The receipt contains parent and result hashes, the actual camera frame IDs and counted camera groups. The sparse update uses original vertex indices and carries the resulting `semantic_id` and `instance_id`.

## Input manifest

Paths can be absolute or relative to `shelf-inputs.json`. A file reference uses `{"path":"path/to/file","sha256":"<file SHA-256>"}`. Use the original hashes recorded when each input was produced.

| Field | Required data |
|---|---|
| `scene` | Stable scene identifier. |
| `classes` | The current open-vocabulary JSON file mapping stringified integer IDs to the exact scene names. |
| `map` | The current labelled PLY, including instance IDs, displayed semantic IDs and `grounded_name_id`. Add `classes_sha256` to this file reference. |
| `previous_map` | Prior labelled PLY with the same coordinates, RGB and vertex order. Add the same vocabulary hash. |
| `seed_map` | Optional historical labelled surface on identical geometry and vocabulary. The command uses `previous_map` if this field is omitted. |
| `surface_observations` | NPZ file with per-vertex voxel indices and per-voxel XYZ and RGB. The default array names are `general_inverse`, `general_xyz`, `general_rgb`. Set `"prefix": ""` for `inverse`, `xyz`, `rgb`. |
| `sensor` | Registered RGB-D `.sens` recording. Depth observations must be in millimetres. |
| `registered_streams` | List of non-overlapping vertex ranges, each with integer `begin` (inclusive), `end` (exclusive), and a `trajectory` file reference. Estimated poses must use `T_world_camera_m`. A branch collected in another camera coordinate system supplies its `registered_geometry` PLY with the same vertex order and RGB. |
| `masks` | Four named sources, described below. The per-frame mask bytes are checked against the index whenever that frame contributes. |
| `excluded_frames` | Integer frame IDs reserved for inspection or scoring. The command also excludes the three neighboring frame indices on both sides. |

Each `masks` source has an `index` file reference. The mask files are relative to the index directory by default. An optional `directory` field overrides that directory.

- `open` uses ReVeMap's open-text detection index. Its `frames` list supplies `frame_id`, `count`, `file` and `sha256`. Each referenced NPZ contains bit-packed masks, literal terms, confidence scores and original RGB resolution.
- `general`, `indoor` and `fresh` use per-frame top-two semantic masks. Each index stores a `frames` list with an integer `frame`, its NPZ byte hash `sha` and an optional `file` basename. The default filename is the six-digit frame number plus `.npz`. Each NPZ stores `labels` and `prob` in matching `(2, H, W)` arrays, with confidence encoded from 0 to 255. These masks are on the depth-aligned RGB image. Each source supplies `label_map`, a file reference to the class dictionary. Use its optional `field` to select a nested dictionary such as `id2label` or `labels`.
- `fresh` supplies the additional measured camera positions. Keep their acquisition frame ID and input RGB hash in the source receipts. Multiple frames from the same camera position contribute one vote.

## Area policy

Only a wall or weakly labelled point can be reassigned. A grounded named point keeps its original label. Candidate points lie within 11.5 cm of mapped shelf geometry, or within 17 cm where an earlier surface explicitly named a shelf. The map must contain the target literal already. A literal such as `shelf` retains its spelling.

A projected point must agree with both its measured depth and its recorded RGB. The procedure groups nearby camera origins within 12 cm to prevent repeated frames from carrying excess weight. Restoring an earlier shelf requires at least two independent supporting groups, evidence from a fresh semantic mask or a raw open detector mask, and substantially more support than contradictory evidence. Extending beyond an earlier label requires at least three supporting groups, fresh evidence, measured RGB-D continuity to an existing shelf and zero opposing camera groups. Geometry and instance IDs are copied from the input.

The recorded-view checks have a specific scope. An unseen shelf without a local map anchor receives no change. Final placement can be inspected by comparing the resulting open map and the original RGB from a reserved frame.

## Contour policy

Select `--policy contour` to reproduce the prior-shelf experiment. This policy checks points whose previous literal was a shelf and whose current label is a wall or weak. Current shelf core cells must exist nearby. It estimates a local plane from persistent wall cells and samples the original RGB-D recording for each candidate and its putative shelf interior. A local depth normal rejects grazing camera angles. A measured depth step must place the shelf side in front of its surroundings. RGB and depth continuity between the candidate and the interior block jumps onto an occluding surface. At least two separated cameras must support the change. The `--policy area` option reproduces the broader rule above.

The area and contour policies remain evaluation options. The separately evaluated [OWLv2 shelf review](shelf-owl-review.md) uses new camera positions and additional object evidence. Across the original 142 ScanNet scenes the area policy corrected 35 reference points and newly mislabelled 15 true wall points. Its 8 cm bookshelf boundary band contained four improvements and seven losses. The contour policy preserved all 836 originally correct wall points within its eligible registered area and had an unchanged boundary score. Neither policy restored any of the 365 registered shelf points that R8 correctly labelled and R9 labelled wall. Both policies left all eight additional ScanNet and all eight Orbbec maps unchanged.
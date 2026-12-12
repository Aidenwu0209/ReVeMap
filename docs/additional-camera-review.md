# Additional registered camera views

The optional review revisits the recorded RGB-D sequence after the open map has been exported. Camera selection uses distance between the estimated positions and viewing directions. It excludes previous observations and the three frames on either side of every held-out camera. The CPU model supplies one source of evidence for editing existing map labels. Each edit also needs an agreeing historical semantic observation and support from a measured physical mask or the established word of the same object.

## Collect observations

Run from the repository root with a local SegFormer checkpoint. The geometry interpreter needs the normal ReVeMap CPU dependencies. A separate interpreter can supply PyTorch and Transformers.

```shell
python tools/collect_additional_rgb_views.py cameras.json additional-views --checkpoint path/to/checkpoint --inference-python path/to/torch-python --views 42 --threads 2 --bf16
```

The camera JSON supplies `scene`, `sensor`, `primary_trajectory`, optional `secondary_trajectory`, `previous_frames` and `excluded_frames`. Camera paths are relative to the manifest. `previous_frames` is the union of all cameras already used for the earlier predictions. Optional `sha256` entries bind the sensor and trajectory inputs. The published experiment used at most 42 additional views per ScanNet scene and 76 per Orbbec recording. Four two-thread CPU workers processed different scenes. Each scene writes its full-frame camera selection and a mask receipt under `additional-views/masks`.

## Review an existing map

```shell
python tools/run_additional_surface_review.py review-inputs.json reviewed-map
```

The review manifest binds these files by path and SHA-256. It takes the original open map as the parent for all three independent review commands.

| Field | Contents |
| --- | --- |
| `scene`, `excluded_frames` | Scene identifier and the reserved camera indices used for collection |
| `map`, `classes`, `native_classes`, `sensor` | Registered parent PLY, its open word dictionary, the native mask dictionary and the recorded sensor archive |
| `general`, `indoor` | The original 4 cm surface observations and earlier indoor votes. Set `prefix` to `general_` or `indoor_` when passing the combined `surface_observations.npz` |
| `fresh_frames`, `model_labels` | The collector's `masks/receipt.json` and `masks/model.json` |
| `native_masks` | The original `FRAMES.json` index with `frame_id` and `mask_sha256` fields. Its `frames` directory holds six-digit NPZ files containing `local_instance`, `semantic` and `confidence` |
| `registered_streams` | Ordered entries with `begin`, `end` and a hash-bound estimated `trajectory`. An optional `registered_geometry` is the original, same-vertex-order camera-space PLY for that interval |

Each file entry has the form `{"path": "directory/file", "sha256": "..."}`. The output directory contains the edited PLY, original word dictionary and a receipt. Original physical identities are retained. The tool can consume recorded additional-view packets produced on another computer.

The shelf review and the physical-door review can run against the same parent. Apply the validated edits together with their receipts. Contradictory assignments to the same vertex are reported before producing an output. Material observations and query memories remain available in their originating directories.

```shell
python tools/compose_open_reviews.py parent/map_labeled.ply parent/classes.json published-map --review reviewed-map/receipt.json --review shelf-review/receipt.json --review curtain-review/review.json
```

The released camera selection and segmentation were replayed from the raw sensor on one ScanNet scene and one Orbbec recording. All 105 camera mask files and both reviewed map hashes matched. The composition step also reproduced both shelf recovery scenes and the second-floor curtain scene. See the [bookcase procedure](shelf-owl-review.md) and the [physical-door procedure](curtain_support.md).


## Review physical instance IDs

Pass `--save-instance-evidence` to the additional camera review to export per-cell votes, native ownership and pairs of IDs observed together or separately. Use that evidence with the composed open map from the same reconstruction.

```shell
python tools/run_additional_surface_review.py recording/additional-views.json derived/camera-review --save-instance-evidence
python tools/run_instance_fragment_review.py \
  --map derived/r10/map_labeled.ply --classes derived/r10/classes.json \
  --cells derived/camera-review/instance-evidence/cells.npz \
  --fresh derived/camera-review/instance-evidence/fresh.npz \
  --observations derived/camera-review/instance-evidence/owners.npz \
  --relations derived/camera-review/instance-evidence/relations.json \
  --output derived/instance-review
```

Open the resulting `map_labeled.ply` in the instance view. The receipt records how many vertices changed physical ownership and which old IDs were retired. Adjacent chairs can still merge when no camera observation separates them. The output carries the input coordinates, colors and open semantic names.


### Reconcile connected components of an existing map

For an already refined map, run the same command with `--method consensus` and a new `--output` directory. The inputs are the actual RGB-D voxel grid, additional-camera labels, measured native owner votes and co-visible separation ledger from the command above. A 6.9 cm voxel graph groups nearby pieces of each supported word. A fragment can join an existing owner through native observations or close spatial overlap. Pairs seen as separate objects in one frame are protected. The output retains the full open dictionary and every per-point semantic name.

The default consensus mode protects desk and device owners, including all other parts attached to the same physical instance. For the ScanNet assessment that also reviewed desk owners, use `--review-desk-owners`. When a PLY has later depth additions, the camera evidence must cover the original vertex prefix in its original order. An appended point can inherit an update within 5.5 cm if its previous word and owner agree with the updated surface.

### Recheck object IDs with registered masks

Run this optional stage from the source checkout after the consensus review.

```shell
python tools/run_registered_mask_association.py recording/association.json derived/mask-review --attach-unowned --frame-workers 2
```

The input JSON uses `{"path": "relative/file", "sha256": "..."}` for each file. Supply `map`, `classes`, `sensor` (the original .sens), `native_classes`, `native_masks` (the native FRAMES.json), and `relations` (the previous separate-pair ledger). Each entry in `registered_streams` has a zero-based `begin`, exclusive `end`, a trajectory file reference and optionally a `registered_geometry` PLY in camera coordinates. Set `measured_count` to the size of the original vertex prefix. An optional `source_map` preserves the identities before consensus. Use either an ordered subset of ledger frame IDs in `frames` or the `excluded_frames` list to reserve evaluation views. Each native frame entry must supply `frame_id` and `mask_sha256` for its six-digit NPZ under `frames/` next to the ledger.

The command checks which same-name objects share masks across camera positions. Separate observations veto merging. For ScanNet reproductions, add `--review-desk-owners` to include desks and electronics in this step. Orbbec uses the default protection. The optional attachment pass looks for unowned vertices of the same open name in at least two groups and checks their distance to five points of the proposed owner. A single reader shares each decoded RGB-D frame and aligned mask between both checks. Each worker can queue up to two projections. When reviewing many scenes in parallel, use one frame worker per scene to limit contention.

Review `receipt.json` for accepted pairs and attachment counts, `observations.npz` for camera support and `map_labeled.ply` with `classes.json` for the final map. Uncertain regions can still receive the wrong ID when a detector groups adjacent objects from multiple positions. For fitted parts in a live view, see [measured foreground review](observed-foreground.md).

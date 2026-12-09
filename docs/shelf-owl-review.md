# CPU review of shelf boundaries with OWLv2

Use this optional review after the open no-node map is available. It checks the specific case where the preceding surface labelled a point as a shelf and the current map calls it a wall. Only that point's existing prior literal can be restored. The camera selection and detector have no access to scene annotations.

```sh
python tools/run_shelf_owl_review.py --inputs inputs.json --assets /models/owlv2 --detector-python /path/to/vision/python --output shelf-result
```

The map environment needs NumPy, SciPy, OpenCV, Pillow, plyfile and threadpoolctl. The detector interpreter needs CPU PyTorch, torchvision, transformers and Pillow. The measured detector was `google/owlv2-base-patch16-ensemble`, revision `cfd3195ba4ea9592eec887ded089f4c08eff231d`. The assets directory must include the weights and tokenizer together with `official.json`, whose `files` dictionary contains their SHA-256 hashes and whose `revision` identifies the model revision. The detector checks every listed file and runs on one CPU thread.

## Scene manifest

Use the `map`, `previous_map`, `classes`, `surface_observations`, `sensor`, `registered_streams` and `excluded_frames` fields described in the [shelf boundary manifest](shelf-boundary-review.md). The two input PLYs must use the same geometry, RGB order and word IDs. Provide two further integer frame lists under `owl_camera_exclusions`.

| Field | Frame IDs to supply |
|---|---|
| `previous_voting_frames` | All prior RGB, dense-mask, open-mask and geometry review camera frames. The selector excludes their three neighboring frames on each side. |
| `native_semantic_frames` | Frames already used by the backbone's semantic stage. The selector excludes the exact frame IDs. |

Populate `excluded_frames` with every camera reserved for scoring, human review or previously published comparison images. The selector excludes the three adjacent frames on both sides. When applicable, use empty lists for sources with no frames. The run consumes its own newly selected RGB-D observations and requires no precomputed OWLv2 output.

## Camera and geometry checks

The selector tests up to 120 available estimated poses in fixed temporal order and chooses up to eight positions at least 20 cm apart. It favors positions that cover prior shelf-to-wall vertices in measured depth and RGB. Local depth slopes remove grazing views. OWLv2 examines each complete depth-aligned RGB frame with prompts for bookcases, books, shelf boards, side panels, walls and confusable furniture.

A box alone cannot change a map label. A point vote also requires nearby books or a shelf board with measured depth continuity, a compatible bookcase box, and no stronger competing object. The final decision requires two independent camera positions and evidence separating the shelf from the wall. An apparently planar wall requires stronger repeated foreground depth steps. Previously named open objects, positive instance IDs, point positions and the word dictionary are preserved.

The output contains the updated PLY, vocabulary, sparse update, selected RGB frames, per-frame projection checks, the actual detector records and a receipt with hashes. Compare maps on reserved camera frames. A small change on a shelf upright can cover several projected image pixels when the surface rasterizer displays neighboring pixels.

## Measured scope

In the original 142 ScanNet scenes, 365 registered reference samples had changed from a correct shelf label in R8 to wall in R9. This review recovered four of them across two scenes, including three within the 8 cm reference shelf-boundary band. None of the 891 previously correct candidate wall samples became wrong. The full original-set bookshelf IoU moved from 60.70225% to 60.70292%. The eight additional ScanNet and eight Orbbec maps had no accepted edits. These results measure localized repairs across 57 edited map vertices; four edited reference samples carried a valid ScanNet evaluation label.

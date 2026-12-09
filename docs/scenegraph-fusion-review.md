# CPU graph review of an open RGB-D map

This optional export checks semantic and instance suggestions against independently observed surfaces. It starts from a ReVeMap CPU surface map. The upstream detector, open-text naming model and geometric reconstruction supply the map, physical instance IDs and vocabulary.

The method groups adjacent 4 cm cells into patches using color and surface normals, sends bounded votes between touching patches, and projects the original open-text masks back onto the measured map. Distinct camera positions supply separate votes. Two CPU tree ensembles estimate when a suggestion should replace a native map term. Features include the current word, geometry, existing owner, local appearance, camera masks, both RGB networks and the geometric node probabilities from the authors’ SceneGraphFusion network. The graph computation and ONNX execution use the CPU. ReVeMap retains literal open names and grounded names. A previously unowned point can join an existing physical ID, and openings retain their previous ownership. Scores from the author's 20-class model serve as evidence inside this decision. New free-form names still enter through ReVeMap’s upstream open-text path. [SceneGraphFusion paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Wu_SceneGraphFusion_Incremental_3D_Scene_Graph_Prediction_From_RGB-D_Sequences_CVPR_2021_paper.pdf) · [Author implementation and weights](https://github.com/ShunChengWu/SceneGraphFusion)

## Run from a checkout

Install the map-side requirements with `python -m pip install -e ".[cpu-surface]"`. Use the existing vision environment for the two RGB networks. To include the original network, install `onnxruntime` and extract the authors’ 2021 traced ONNX model directory locally. Use fresh output directories for each command.

```sh
python tools/run_heavy_rgbd_review.py --inputs scene-inputs.json \
  --base-map cpu-reviewed-map/map_labeled.ply --save-fusion-evidence \
  --general-model /models/segformer-b2-ade --indoor-model /models/segformer-b4-scannet \
  --vision-python /opt/vision/bin/python --model-workers 2 --output cpu-surface

python tools/sgf_onnx_witness.py --map cpu-surface/map_labeled.ply \
  --classes cpu-surface/classes.json --model-dir /models/CVPR21/traced \
  --cameras registered-camera-centers.json --threads 1 --output sgf-evidence

python tools/run_segment_graph_review.py --surface cpu-surface \
  --inputs scene-inputs.json --detections original-open-masks/detections.json \
  --witness sgf-evidence/witness.json --output graph-reviewed-map
```

To run the graph review using ReVeMap’s surface and camera evidence alone, skip the second command and omit `--witness` in the last one. This variant uses the same calibration and records a null witness hash. On the original 142 maps, adding the author node probabilities improved project PQ by 0.0204 percentage points and pooled PQ by 0.0191. On the additional eight, omitting them raised project PQ from 55.2444% to 55.4449% and pooled PQ from 48.0615% to 48.1333%.

Use `--frames views.json` on the first command to reproduce a saved set of camera frames. The witness accepts either registered camera poses or a JSON object with metric `centers_m` and a three-vector `up`, in the map's coordinate system. Repeat `--cameras` for a second registered stream. The last command uses the detector’s original per-frame masks, their receipts, and registered trajectories for the same recording. Set `scene` in the input manifest when the sensor filename differs from the detector scene name. The default camera budget for this stage is 32 for ScanNet and 48 for Orbbec. The upstream evidence packet records hashes of the sensor and registration files. The output includes the reviewed PLY, the original class table and a receipt of the input hashes, independent position groups, chosen calibration model, word edits and new attachments. [Surface review input format](heavy-rgbd-review.md)

## Interpretation

The bundled two ensembles were fitted on proposals from 12 designated ScanNet development captures. Three room-disjoint folds supply predictions for those rooms, including other takes of the same room. Other captures use the pair fitted on all 12. Running inference on a new recording requires the map and its measured observations. Source records used in the benchmark have been examined in earlier rounds. The measured benefit therefore applies to these paired replays.

On the 142-scene R8 stable parent, matched reference-point accuracy rose from 82.8751% to 83.0839%, and project / pooled COCO-style PQ from 46.4131% / 41.5722% to 46.5626% / 41.9566%. Across eight further scans the same measures went from 83.3634% to 83.3849% and from 55.3226% / 47.1196% to 55.2444% / 48.0615%. These are paired map-export comparisons on fixed upstream predictions. Across all 158 maps every previously open-labeled vertex kept its literal word, all original positive IDs remained intact, and door IoU was unchanged. Separate optional query paths use measured floor and object-part relations and past-only evidence for re-identification. [Relationship export](observed-relations.md) · [Temporal object query](temporal-object-query.md)

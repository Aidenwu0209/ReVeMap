# Relations from recorded RGB-D views

Build the optional relationship graph on the CPU after reviewing an open-vocabulary map. The output uses a separate JSON file. A physical ID still refers to the same map instance. A surface such as a keyboard can become a graph endpoint with its measured owner.

```sh
python tools/fuse_observed_relations.py \
  --inputs scene-inputs.json --base-map reviewed/map_labeled.ply \
  --frames camera-frames.json --output observed-graph.json
revemap query-scene --graph observed-graph.json --relation selective_near --reference-id 5
```

The [CPU RGB-D manifest](heavy-rgbd-review.md) supplies the recorded sensor, map, open word table and camera trajectories. The tool uses local NumPy, SciPy, OpenCV and plyfile. It can select poses itself when `--frames` is omitted. To retain names and geometry from an existing graph, add `--base-graph scene_graph.json`. Its provenance must match the reviewed PLY. If it has map-bound observation regions, also supply their `--regions graph_regions.npz` archive. Use a fresh output filename.

| Question or relation | Evidence used |
| --- | --- |
| `near` | Ordinary measured-graph proximity, with its original behavior. |
| `find chairs reliably near #5` (`selective_near`) | An optional threshold fitted on 35 development ScanNet scans. It considers both objects' observed surface distances and camera observations. Some true neighbors fall below this threshold. |
| `find chairs observed near #5` (`confirmed_near`) | At least two camera positions 12 cm apart observed the two surfaces close together. |
| `find keyboard part of #93` | Recorded measurements tie a named part to that physical device. Its measured whole-object word must match the map's label or grounded open name for the owner. The response carries a graph-only part endpoint ID. |
| `find objects on the same device as #140` | Returns the common physical owner and its other measured parts if #140 is a measured part. |
| `above`, `supported_by` | A verified up direction and a locally measured footprint can establish a relation to the newly observed floor. Other new surface-contact proposals are kept under `view_support_candidates` for inspection. |

The raw part input is optional. Pass `--parts parts.json` with `map_sha256` and a `layers` array. Each layer supplies `classes`, `classes_sha256`, `ply` and `ply_sha256`; paths resolve next to the manifest. The measured PLY supplies XYZ, a physical owner (`instance_id`), `surface_semantic_id`, `object_name_id`, camera `branch`, `source_frame`, `witness_frame`, `views` and `witness_depth_error` in metres. Use measured part layers in the reviewed map coordinate system. An accepted part covers at least six occupied 1.5 cm cells and its measurements have independent camera positions. Ordinary object counts retain physical instances and existing graph regions. The view evidence is computed from a completed map and its recorded trajectory.

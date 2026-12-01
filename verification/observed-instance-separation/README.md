# Split a repeatedly observed object from its parent instance

`revemap split-observed-instances` takes a completed observed product, its original RGB-D sensor stream and the caption/SAM3 bank already exported with the product. It creates a new published directory. Coordinates, RGB and the original closed benchmark arrays retain their source row order. Each new positive ID records its parent, supporting frames and physical separation evidence.

```bash
revemap split-observed-instances --scene /data/observed/room --sensor /data/room.sens --output /data/separated/room
revemap build-scene-graph --result /data/separated/room --output /data/room-graph.json
revemap review /data/separated
```

For a compatible upstream relabeling, add `--refined-scene /data/refined/room`. Its `receipt.json` binds `original_sha256`, `map_sha256` and `classes_sha256` to the observed source, revised PLY and vocabulary. The split uses these actual revised instance IDs. `--graph-regions` reprojects the graph evidence on the final map when the graph-region module is installed. `--sealed-split` accepts an already inferred sparse patch with matching input and output digests.

The exporter synchronizes `map_labeled.ply`, `map_natural_labeled.ply`, both vocabularies, `panoptic.npz` and the sparse display overlays. It binds the included registered observations to the derived result. A compact review distribution can include the final map, vocabulary, result, primary trajectory and graph regions. Full re-inference also needs the original sensor stream and camera mask archive.

## Ownership evidence

Two caption-nominated terms must yield overlapping SAM3 masks. The rule projects the measured depth to the existing instance with the matching acquisition trajectory. It requires at least three frames, camera displacement, repeated positive surface observations, evidence for the remaining parent, a bounded physical component and a measurable gap or protrusion. A separate image mask must jointly cover visible fragments of the same label and parent in two displaced views before the fragments share a final ID. The code has no table, laptop, bicycle, scene, frame, or object-ID list.

The sparse patch records both the original and new semantic and instance IDs. `apply_split(vertices, patch, reverse=True)` reconstructs every modified field and checks the expected incoming values. `added_classes` records vocabulary entries introduced during inference. The original result stays available.

## Recorded cases and scope

In the 17:54:16 Orbbec recording, native R/G/A assigned neither bound endpoint a positive ID at frame 303. Four 3D views assigned the tabletop to #27 and left the laptop without an instance. The subsequent surface extension first assigned #27 to all 98 sampled laptop pixels. The ordinary public map eventually contained #27 at 87 of those samples. The final split assigned those 87 to laptop #149 and retained all 49 tabletop samples at #27. Four distinct mask frames (295, 300, 305, 310) support the 178 changed vertices. The known example was used for development. The registered depth samples in frame 303 served as a separate-view check.

The earliest version split one bicycle into two fragments on the 17:45:49 recording. RGB inspection showed one bicycle. The same image mask jointly supported both mapped fragments. The final rule unifies all 533 vertices under one new ID. A coplanar patch on a tabletop was rejected by the physical separation test. The five recovered labels in eight Orbbec recordings are instance proposals; endpoint correctness for the known laptop/table pair does not certify every proposal.

Both ScanNet cohorts use the published full-GT 5 cm evaluation. Identity is evaluated after freezing predictions. The initial split alone changed ScanNet142 project PQ from 46.551725 to 46.547664 percent and pooled COCO PQ from 41.420077 to 41.415904 percent. Raw literal name agreement gained 1,353 points and lost 223. The separate eight-scene cohort was unchanged. Those values apply to the initial split and its own baseline. Keep the final combined-product results and the independent physical audit alongside these controls.

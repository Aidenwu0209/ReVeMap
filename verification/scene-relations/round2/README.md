# RGB-D relation queries on the final open-set map

The final four first- and third-floor recordings answered seven of 17 frozen positive physical relations. The original map answered one. Six of 23 explicit negatives became answerable and were rejected correctly. Seventeen negatives remained unresolved. The two additional recordings contained seven positive and eight negative questions. All remained unresolved.

| Frozen RGB group | Positive queries | Original | Split only | Relations only | Final product | Resolved true negatives, original → final | Explicit false edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| Second-floor development, 2 recordings | 13 | 2 | 2 | 3 | 3 | 4 → 6 | 0 → 0 |
| First-/third-floor paired replay, 4 recordings | 17 | 1 | 2 | 4 | 7 | 0 → 6 | 0 → 0 |
| Additional first-/third-floor recordings, 2 | 7 | 0 | 0 | 0 | 0 | 0 → 0 | 0 → 0 |

The controlled split-only and relations-only runs used the original published map as their common parent. The final combined arm was remeasured on all eight complete products following unnamed-class filling and the final object split. The original six RGB annotations were reused verbatim. Two additional recordings were annotated from original color images before candidate graphs were generated. The laptop failure on the four-recording group informed the later local-plane rule. Report those four as a paired replay. This suite scores physical endpoint correspondence, even when a detector misnames a physical object. In the second-floor development example the white stand binds to a region named “box”. Its physical near edge must not be reported as a correct text query for “stand”.

[All RGB marks](rgb_frozen.json) · [RGB freeze](RGB_SEAL.json) · [Per query](per-query.csv) · [Outcome counts](summary.json) · [Eight formal product receipts](OFFICIAL_VERIFIED.json)

## What changes in a graph

- Near requires witnesses on both measured surfaces. Three voxels from one object clustered around a single stray point of the second object no longer create an edge when both objects have sufficient measurements.
- Distributed patches labeled floor can establish up when camera orientations, camera height and the two-dimensional extent of the plane agree. Vertical relations remain unresolved without sufficient evidence.
- A local surface can support a smaller object when a horizontal measured patch covers its bottom and extends outside its footprint. This handles tables carrying tall clutter or adjoining surfaces. A fitted plane and gravity are geometric evidence. Individual physical forces are not measured.
- Registered RGB-D product export creates a sparse graph-only region index from existing masks and the two estimated trajectories. A track must overlap in separate frame IDs. Measured map vertices are assigned only in previously unassigned cells. Each core cell has at least two mask-depth observations. A once-observed cell may extend a core by at most two 4 cm grid steps. Detector terms, source frames, geometry and hashes remain queryable. A region may cover only the visible part of an object.

For first-floor-left frame 303, 87 of 98 valid depth samples selected laptop instance 149. All 49 table samples selected map instance 27. The support edge had 13 measured bottom cells, a 6.81 mm median gap and 97 occupied 5 cm plane cells beyond the laptop footprint. On third-floor-left frame 0, a box and bar tabletop acquired graph endpoints 95 and 109. Near, above and supported-by became queryable. The stool and display cabinet remained unresolved. The two extra recordings did not gain an answer.

[Direct CLI response for laptop #149](official_laptop_query.json)

## Use the ordinary release or reconstruct an archive index

New observed registered RGB-D products compute `observations/graph_regions.npz` after the final labeled PLY has been written and bind it in `result.json`. The ordinary graph build and review GUI load the index and verify its recorded SHA-256. Separate color/depth grids keep the existing map-only graph on automatic export. Existing maps without detections or the second estimated trajectory keep their instance graph.

```bash
revemap build-scene-graph --result "$ROOM" --output "$OUT/graph.json"
revemap query-scene --graph "$OUT/graph.json" --relation supported_by --reference-id 27 --label laptop
```

For an older complete product with both trajectories and the archived detector masks, the following command checks the recorded sensor and published files, then builds a separate index for the same PLY. Pick a fresh output path.

```bash
python tools/graph_observation_regions.py --scene "$ROOM" --sensor "$CAPTURE" --output "$OUT/graph_regions.npz"
revemap build-scene-graph --result "$ROOM" --observation-regions "$OUT/graph_regions.npz" --output "$OUT/archive-graph.json"
```

Use `endpoint_ids` as graph references. `instance_ids` contains positive IDs in the labeled PLY. `region_ids` contains graph-only observations. Their returned objects give the graph endpoint ID, metric coordinates and recorded frame IDs. PLY point labels remain available for map inspection. The geometry index occupies 25–344 kB per recording in this cohort.

## Independent reference measurements

On 35 ScanNet validation rooms, both policies consumed the identical current open product per room and were sealed before reference-mesh scoring. A reference pair needed three vertices within 40 cm for a positive or surface clearance above 60 cm for a negative. Object matching required IoU above 0.5. Out of 536 reference instances, 330 had a matched product instance. Near true positives remained 306, false positives fell from 62 to 55, true negatives rose from 1,405 to 1,412 and false negatives stayed at 321. The 2,990 negatives lacking matched endpoints were counted separately. The overlapping-box hard-negative subset stayed at 18 false positives. The score file uses the common evaluator’s arm names. `boxes` denotes the previous measured implementation in this paired run, and `measured` denotes the new bidirectional rule.

The independent 3DSSG fixed-box replay supplied no surface samples. The measured policies produced the same 307/583 support and 343/763 above on 35 rooms, with zero direction contradictions. The remaining 371 unlisted support predictions were not treated as verified positives.

[ScanNet score](scannet35-summary.json) · [All scored ScanNet pairs](scannet35-pairs.csv) · [Object matching per room](scannet35-overlap.csv) · [3DSSG scorer and fixed input definition](../README.md)

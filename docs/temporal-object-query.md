# Querying object observations through a recorded time

The regular free-text query, `tools/locate_text_in_map.py`, writes `memory.json` next to its static `query_points.ply`. A query can observe a small object in RGB even when there are too few consistent measured vertices to return a 3D component. Each positive frame has an original image, hash and dimensions in the query receipt's `memory_images` array.

Use `--cached-observations old-query` to replay the same query without running SAM3 again. This verifies the recorded phrase, model, map, original frames, observation index and each mask before running the usual static and temporal outputs.

To read the query at frame 170, supply the room ID and the expected SHA-256 of the published `map_labeled.ply` from the room receipt.

```bash
revemap query-memory --memory query/memory.json --scene "$ROOM" --map-sha256 "$MAP_SHA" --frame 170
```

Use `--timestamp-us` instead of `--frame` to select a capture-clock instant. The clock uses the RGB sensor timestamps. A frame query also works with recordings that lack a usable clock. For an existing text query, the following CPU replay consumes the archived per-frame SAM3 masks and original RGB-D input. Supplying the original color directory also archives the corresponding original image files.

```bash
python tools/build_object_memory.py --query-directory old-query --map published-room \
  --sensor room.sens --capture-root capture/color --output replay
```

For an [R18 reviewed map](rgbd-observation-review.md#回看关系与历史记录), add `--source-map original/ROOM` and point `--map` to `reviewed/ROOM`. Keep the room name, sensor, vertex order, coordinates and colors unchanged. Attach the newly generated memory to the reviewed map.

## Checking a return to an earlier object

Add `--verify-revisits` to the free-text query or CPU replay to look for previously seen objects across gaps of 20–250 original frames. This optional check spends additional CPU time matching RGB-D frame pairs. A query can return `revisit_evidence` once two different earlier/later frame pairs support the same link. The evidence records the confirmation frame, earlier and later source frames, forward and reverse mask support and the linked track’s last measured box. The original track IDs are preserved. If both tracks later occur together, their link is withdrawn from that frame onward. In the recording viewer, select a track and click the linked track to open its original image at the queried time.

## Viewer contract

```python
from revemap.temporal_memory import evidence_image, load_memory, query_at

memory = load_memory("query/memory.json", scene=room_id, observed_map_sha256=ply_sha)
answer = query_at(memory, frame_id=170)
for item in answer["objects"]:
    last = item["last_seen"]
    original = evidence_image("query/memory.json", last["frame_id"],
                              scene=room_id, observed_map_sha256=ply_sha)
```

- `visible_now` requires a positive mask at the requested instant. The last observed RGB bounding box uses exclusive upper bounds in original image pixels. A lookup between observations returns `last_seen`. An empty list means the query has no observed track up to that time.
- Each `track_id` identifies an observation history for this query and recording. Matching uses image motion or geometrically consistent local depth. Ambiguous matches start separate histories. A single physical object can therefore have multiple tracks. Same-name tracks can appear together in a frame.
- `reason` distinguishes a direct observation, departure from the view, a surface measured closer than the historical center (`possible_occlusion`), missing depth, an unsampled detector frame, and inconsistent depth at the historical position. The cause of a nearer depth cannot be inferred from that ray alone. Its previous box, timestamp and position remain available.
- `location.status` is `image_only`, `single_view_estimate`, `multiview_consistent` or `historical_disputed`. An estimated position describes the last direct observation. Two agreeing depth observations separated by at least 4 cm can provide a consistent local center. A farther measured surface in two consecutive frames can dispute a previously supported center. Such a conflict alone cannot establish object motion.
- Values in `xyz_m` use the first camera of the named local odometry segment as origin. After an unverifiable camera motion the builder starts a new segment. Draw the RGB box on its recorded image. A separate registration is needed to plot local positions on a published point cloud.
- The builder uses RGB-D frames in acquisition order, neighboring camera motions and the current frame's original detections. It reads no final poses, complete-map label assignments, or future masks to decide a past state. The published map digest binds the recording to the selected product. It supplies no geometrical information to tracking.


## Identity and position evidence

Two detections can share a track through measured depth, image motion or correspondence between earlier and current masks. Local registration compares both the foreground overlap and the agreement of pixel intensities. A newly seen singleton can also match a recent isolated silhouette when its shape, foreground color and contrast with its surroundings agree. This last case is reported as `short_term_appearance_hypothesis`. The rule considers at most four earlier views per track and abstains when two candidate identities have similar scores. Co-observed same-name tracks are ineligible for the singleton rule.

The direct observation's `identity_evidence` records the source view and the measurements used by appearance matching. Its `runner_up_margin` compares candidate costs. These are association heuristics. An object without a reliable depth center has no local or global XYZ. For an available depth center, `last_seen.surface_covariance_m2` describes variation of the visible surface in its local odometry axes, with a range-dependent floor. It supplies the scale for checking spatial disagreement. It is not a calibrated posterior probability of identity or a global map covariance.

A nearer depth at a recorded position can yield `nearer_surface_unconfirmed`. If recent image features remain traceable, the status can be `nearer_surface_with_image_features`. Neither promotes the object to current visibility. Geometric evidence carries its own measurement frame, which may precede the requested instant.

To replay masks archived for an older published map on an instance-relabeled successor, add `--source-map original-room` and use `--map current-room`. Both room directories must carry the recording's scene ID. The CLI hashes both maps, verifies the source recording and successor receipt, and checks every ordered XYZ and original RGB row. The new timeline and image receipt bind to the successor PLY. Track IDs belong to the text query. They remain distinct from instance IDs in the map.

## Recorded checks

Eight Orbbec recordings contributed 14 fixed-query replays (9,495 frame-query instants). Thirteen replays truncated in advance reproduced the full output prefix. A bicycle saddle observed in five frames generated four tracks before and two after. The first four observations share one current track; the fifth view is still split. At frame 173 the saddle is visible in RGB but the previous center has a nearer measured surface, which is reported as unconfirmed.

Among manually marked observations with a detection at both endpoints, same-object links improved from 6/10 to 8/10, with zero links between 16 different-object pairs in both versions. Only 24/45 positive locations received a detector mask. Neither version hit any of the 37 marked background locations. Including undetected endpoints, the same-object link counts are 6/24 and 8/24.

A separate set of 150 ScanNet chair windows replayed 2,350 original RGB-D frames. Instance references used the annotated mesh and recorded camera poses after prediction. Correct links between unambiguously detected views improved from 69/124 to 104/124, with 0/270 different-object pairs incorrectly linked in both versions. The retained official filtered 2D instance images for 16 of the scans independently yield 6/15 to 11/15 and 0/33 false links. The 150 recordings had 172 visible chair reappearances, including the ones upstream masks missed. Only 55 windows had a strictly increasing capture clock throughout; other windows support lookup by original frame order.

The machine-readable counts are in [the paired validation record](../verification/temporal-memory/paired-windows.json).

The optional `--graph-revisits` flag also checks a returning region against registered depth on both sides. It accepts either two other disjoint, reciprocally matched object regions or distributed RGB-D feature matches on both the object and its surroundings. A bounded archive retains up to 56 distinctive earlier camera views per text query and retrieves up to eight for geometric verification after the recent 250-frame window. Each accepted link exposes the original observation and evidence frame in the same as-of query. It can be withdrawn when later observations contradict the link. Previously separate track IDs remain available for comparison.

For a second CPU pass, use `--dense-revisits` with `build_object_memory.py` or `locate_text_in_map.py`. This enables graph verification and checks newly split tracks against the previous 250 frames with low-contrast RootSIFT features. The earlier track must have appeared at least twice. Registration needs at least 20 RGB-D inliers and 85% mask support in each direction. Neighborhood matches require one independently tracked neighbor to retain its identity. For gaps under 20 frames the camera must also retain at least two tracks. The query exposes the added witness as `descriptor: reciprocal_rootsift`. A later joint observation or a stronger graph link retires the secondary link. This pass adds CPU time and a bounded in-memory feature cache. It does not produce detections for missing masks.

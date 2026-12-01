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


## Recorded checks

Five original Orbbec text queries were replayed through 2,222 camera instants. All 44 positive sampled frames had a recoverable original RGB image. Five independent truncated replays reproduced the full timeline up to their cutoffs. Looking up each recorded timestamp returned the same object states as looking up the corresponding frame.

The bicycle saddle was detected at frame 140, its predicted center left the image at frame 159, and observation 165 was associated with the earlier track. At 173 the saddle can still be seen in the original RGB. The RGB-D estimator reported a nearer surface at the historical center. The result conveys possible occlusion and points back to the last positive mask. It cannot establish that the saddle was hidden. Five positive saddle frames generated four tracks, so the counts describe association fragments. The static free-text query produced zero saddle points. The negative grand piano query produced no tracks in 404 frames.

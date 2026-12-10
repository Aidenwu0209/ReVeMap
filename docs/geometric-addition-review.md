# Review proposed 3D additions against independent camera poses

Use this optional CPU stage after generating candidate depth samples and before appending them to a map. It outputs one boolean per input proposal. Apply the mask to every field of the candidate batch, including RGB, original semantic name or ID, and physical instance ID. Existing map vertices keep their positions and labels.

```shell
python tools/capture_geometry_guard.py recording.sens proposals.npz cameras.json evidence
python tools/review_geometric_additions.py evidence keep.npz
```

The first command reads v4 sensor depth, RGB and calibration together with your estimated pose streams. It estimates a separate anchor-connected camera graph with RGB-D feature matches. It stores the measured depth and color of each candidate ray, calibrated camera poses, source hashes and graph connectivity in a new directory. The second command reprojects the candidates, verifies the recorded samples and makes the decision. Replaying a complete evidence packet needs only the second command.

The NPZ arrays are `xyz` (N × 3 final-map coordinates in metres), `rgb` (N × 3 unsigned bytes), and `source_kind` (N integers). Zero marks a measured depth point eligible for removal. Other provenance values pass through. Provide `registered_xyz` when the map has a previous deformation; these coordinates project into the native primary camera/world frame. When these two coordinate frames coincide the field can be omitted.

In `cameras.json`, `primary` and optional `secondary` map frame numbers to 4 × 4 camera-to-world matrices in the same initial world frame. `tracking_frames` is the ordered list of unique images for independent RGB-D tracking. `observation_frames` lists the subset for raw depth and color comparisons. Choose construction views separately from held-out evaluation frames. All image measurements use the aligned depth grid.

Removal requires repeated geometric conflict, average 3D displacement of at least 40 cm, displacement greater than 30 cm in at least three quarters of secondary comparisons, direction agreement of at least 0.90, a camera-position bounding-box diagonal of at least 15 cm, neighbourhood disagreement of at least 0.60 and zero anchor-connected confirmations. A scene where both native tracks drift together can still retain erroneous samples. Map updates should be checked for lost correctly positioned surfaces as well as rejected outliers.

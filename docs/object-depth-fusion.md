# Registered object surfaces and query options

These optional CPU passes reuse an open point map with registered camera poses, masks and depth measurements. They write new directories and leave the original app defaults unchanged.

## Local surface reconstruction

Run `python tools/run_object_depth_fusion.py manifest.json result`. Each file entry in the manifest has a path relative to the manifest or absolute and a SHA-256 hex digest. For example, `"classes": {"path":"classes.json","sha256":"..."}`. Supply these entries.

- `map` is a labeled point PLY in the joint map review format. `classes` is its open ID-to-name dictionary. The integer field `measured_count` gives the measured prefix before previously added geometry.
- `sensor` points to the source .sens file. `ledger` references FRAMES.json with frame_id and mask_sha256 for each frame. Its sibling frames/ directory holds zero-padded six-digit NPZ files containing local_instance, semantic and confidence. `native_classes` gives the camera mask ID-to-name dictionary.
- `registration` is an NPZ with registered (N by 3 camera-side positions in vertex order for the primary map prefix), frames (unique ascending frame IDs), poses (one 4 by 4 camera-to-world transform per frame), other_frames and other_poses for a second estimated trajectory aligned to the output map. Leave out evaluation-only frames. Missing cross-trajectory evidence blocks publication of that local surface.

The review groups cameras by position. Local depth and aligned RGB measurements must agree across different groups. Instance votes use matched surface evidence from each mask. Independent trajectories, neighborhood consistency and local deformation variation guard against drift. Protected names, measured floor labels and existing owners are retained. An unassigned point can inherit an observed owner. New points carry an existing name and ID. No reference geometry or benchmark labels enter these decisions.

Outputs are map_labeled.ply, classes.json, changes.npz and receipt.json. The delta uses the original vertex order, followed by newly measured surfaces. The registered field accompanies each added point for camera-side evaluation. Use separate trajectory ranges for any previously fitted submap. [Hinged devices](hinged-device.md) describes the additional model for a registered device.

## Relations and memory

Enable `--multi-hypothesis` on tools/run_contact_consensus.py to keep multiple plausible endpoints. Use tools/contact_hypotheses.py for query-time consensus. Ambiguous outcomes remain unknown. Query results never change map IDs.

Enable `--part-recall` on tools/build_object_memory.py for time-local evidence inside mixed masks. Use `query_at(..., evidence_limit=4)` to include recent historical views. A recalled part is a localization hint for the current frame. It does not transfer an entire mixed mask or update the last directly observed position. Keep direct detections, historical evidence and present-frame confirmations separate in reports.

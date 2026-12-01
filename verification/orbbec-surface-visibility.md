# Surface visibility in eight real Orbbec recordings

The optional CPU command integrates a complete estimated trajectory and registered RGB-D stream at 2 cm voxel size, 8 cm TSDF truncation and a 4.5 m depth limit. It then checks the reconstructed surface against the measured depth images. Install the project's `geometry` extra for Open3D.

## Use a completed mapping run or GUI session

Pass the original `run-rgbd --output` directory, a completed semantic pipeline directory, or the GUI session directory containing `session.json`. Give the filtered result a new directory outside the input run.

```bash
revemap filter-rgbd-surface --run "$FINISHED_RUN" --output "$FILTERED_OUTPUT"
```

For a GUI session, `--session "$FINISHED_SESSION"` is an alias for `--run`. The command selects the session's completed attempt. It checks the recorded sequence, camera convention, frame timestamps, manifest and trajectory hashes, mesh and point-map hashes, and completion receipts. When the recording includes an `INPUTS.json` inventory, it checks every original color and depth file against the inventory. These files must still be accessible at the paths recorded in the RGB-D manifest.

A completed geometry run supplies its verified RGB point cloud. A completed semantic pipeline with bound artifacts supplies its final labeled point map and copies its class vocabulary alongside the result. An older run with no stored mesh can reconstruct one from its original frames and recorded TSDF parameters. A legacy result with no independently bound semantic map supplies its verified RGB fusion cloud. The receipt identifies the selected inputs under `source_run`.

The directory-only command completed on four existing outputs. All retained point records matched the corresponding original rows across every vertex field. Both semantic vocabularies matched their source files byte for byte. [Verification receipts and output hashes](orbbec-surface-run-replay.json)

| Actual input | Frames | Source image hashes checked | Surface used | Retained mesh vertices | Retained point-map rows |
|---|---:|---:|---|---:|---:|
| Ordinary `run-rgbd` output | 404 | 808 | Existing TSDF | 621,721 | 616,018 |
| Complete semantic pipeline, same recording | 404 | 808 | Published TSDF | 621,721 | 672,247 |
| GUI session with a selected processing attempt | 808 | 1,616 | Published TSDF | 437,577 | 428,824 |
| Earlier GUI session | 80 | 160 | Reintegrated from the recorded inputs | 86,823 | 82,408 |

## Supply custom inputs

```bash
revemap filter-rgbd-surface \
  --manifest "$RGBD_MANIFEST" --trajectory "$ESTIMATED_TRAJECTORY" \
  --output "$NEW_OUTPUT"
```

To filter a completed mesh and retain semantic, instance and RGB vertex fields from a point map, supply both in the same world frame as the estimated cameras.

```bash
revemap filter-rgbd-surface \
  --manifest "$RGBD_MANIFEST" --trajectory "$ESTIMATED_TRAJECTORY" \
  --mesh "$NATIVE_MESH" --map "$NATIVE_POINT_MAP" --output "$NEW_OUTPUT"
```

The outputs are `mesh.ply`, `keep.npz`, `result.json`, and `map_labeled.ply` when point data is present. The latter preserves the supplied point PLY's original fields and order among retained vertices. Fresh TSDF fusion supplies an RGB point cloud. `mesh_keep` and `map_keep` index their respective original inputs. The receipt records input and output SHA-256 values, the selected source frame IDs, and the number of kept or removed cells. For a source mesh integrated from a known subset, pass those same IDs as a JSON array using `--frame-ids`. A trajectory in another coordinate frame requires a matching reconstruction.

## Depth evidence

A representative measured vertex is tested in each 3 cm cell using every sixth eligible fusion frame and the last eligible frame. The representative is the first input vertex in that cell. The source of each vote is registered integer depth in native pixels. All nine pixels centered on a projection must have valid depths between 0.25 and 4.5 m and a depth span below 8 cm. At predicted camera depth `z` in meters, a surface vote needs an absolute depth residual at most `0.045 + 0.005z` m. A free-space vote needs the measured surface to lie more than `0.11 + 0.008z` m behind the prediction. Observed occluders cast no free-space vote. The cell is removed when at least three observations see free space and their count exceeds its surface votes. Deleted mesh vertices also remove incident triangles.

## Real full-room refusion

All 5,885 RGB-D pairs across the eight recordings were checked against their capture SHA-256 values. They have 640 × 480 registered color and depth. For each recording, the central frame of each of 16 equal temporal bins was withheld from TSDF integration and visibility votes. The 128 held-out depth images yielded 1,438,809 stable measured test rays. Trajectory estimation used all exposures. The table gives recording-weighted means. Accuracy is the fraction of all valid measured rays with a map intersection within 8 cm of the observed depth. The foreground error counts intersections over 12 cm in front of the depth measurement. Coverage counts any finite mesh intersection.

| Estimated cameras | Surface | Within 8 cm (%) | Foreground error (%) | Coverage (%) |
|---|---|---:|---:|---:|
| Original native | TSDF | 79.01 | 11.68 | 99.14 |
| Original native | TSDF and visibility filter | 81.25 | 7.98 | 98.97 |
| Joint RGB-D graph | Fresh TSDF | 81.03 | 11.48 | 99.22 |
| Joint RGB-D graph | Fresh TSDF and visibility filter | 83.42 | 7.76 | 99.04 |
| DROID–ORB half trajectory | Fresh TSDF | 78.25 | 12.10 | 99.15 |
| DROID–ORB half trajectory | Fresh TSDF and visibility filter | 80.62 | 8.32 | 98.97 |

On the fixed original trajectory, seven recordings improved in the 8 cm metric. Middle of the second floor changed from 90.74% to 90.64% while foreground error fell from 1.47% to 1.09%. The full first-floor scan reached 86.46% with the original trajectory and filter, compared with 84.31% on the joint trajectory with the same filter. Camera estimates and their native world frame remain part of each comparison. These recordings have no independently surveyed full-room surface.

An independent image/depth return measurement on the first floor gave a camera separation of 0.265 m between frames 6 and 364, while the native and joint estimates gave 4.039 m and 3.999 m. A diagnostic endpoint graph reduced the separation to 0.198 m and the rotation error to 1.55°, but held-out whole-room accuracy with filtering fell from 82.50% to 69.97%. The surface command uses the explicitly supplied trajectory.

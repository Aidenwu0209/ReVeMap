"""Capture real camera measurements for an independent review of proposed additions."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from geometry_guard_tracking import anchored_poses
from render_observed_camera import AlignedSensor, digest, read
from render_registered_map import camera_pose
from review_geometric_additions import proposals, rays


def capture(sensor_path, proposal_path, trajectories, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    spec = read(trajectories)
    primary = {int(f): camera_pose(pose) for f, pose in spec["primary"].items()}
    secondary = {
        int(f): camera_pose(pose) for f, pose in spec.get("secondary", {}).items()
    }
    tracking, observations = spec["tracking_frames"], spec["observation_frames"]
    for frames in (tracking, observations):
        if any(type(f) is not int or f < 0 for f in frames) or frames != sorted(
            set(frames)
        ):
            raise ValueError("Expected unique nonnegative frames in ascending order")
    if not set(observations) <= set(tracking) <= set(primary):
        raise ValueError("Every observation needs a tracking frame with a primary pose")
    with np.load(proposal_path, allow_pickle=False) as data:
        world, native, rgb, kind = proposals(data)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "packet"
        (directory / "frames").mkdir(parents=True)
        proposal_file = directory / "proposals.npz"
        np.savez_compressed(
            proposal_file, xyz=world, registered_xyz=native, rgb=rgb, source_kind=kind
        )
        with closing(AlignedSensor(sensor_path)) as sensor:
            k = sensor.k
            shape = sensor.shape
            if tracking and tracking[-1] >= len(sensor.color_offsets):
                raise ValueError("Tracking frame outside this recording")
            graph, hops, details = anchored_poses(sensor, tracking, primary)
            frames = []
            for f in observations:
                _, indices, uv = rays(native, kind, primary[f], k, shape)
                u, v = uv.T
                depth = sensor.depth(f)
                color = sensor.color(f)
                filename = f"frames/{f}.npz"
                np.savez_compressed(
                    directory / filename,
                    vertex=indices.astype("i4"),
                    uv=uv.astype("i4"),
                    depth_mm=depth[v, u],
                    rgb=color[v, u].astype("u1"),
                )
                frames.append(
                    {
                        "frame": f,
                        "primary": primary[f].tolist(),
                        "secondary": secondary[f].tolist() if f in secondary else None,
                        "rgbd_pose": graph[f].tolist() if f in graph else None,
                        "rgbd_hops": hops.get(f),
                        "observations": filename,
                        "sha": digest(directory / filename),
                    }
                )
        meta = {
            "K": k.tolist(),
            "shape": list(shape),
            "frames": frames,
            "proposal_sha": digest(proposal_file),
            "input_sensor_sha256": digest(sensor_path),
            "input_trajectories_sha256": digest(trajectories),
            "tracking": details,
        }
        (directory / "manifest.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        directory.rename(output)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("recording", "proposals", "trajectories", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            capture(args.recording, args.proposals, args.trajectories, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

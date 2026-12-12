"""Locate a user-supplied description on the measured map using its original RGB-D frames."""

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from discover_scene_objects import digest, native_task, read


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def segment(plan_path, runtime):
    from PIL import Image
    from densify_scene_objects import infer_terms, model_context, save_masks

    plan = read(plan_path)
    term, root = plan["query"], plan_path.parent
    (root / "masks").mkdir()
    rows = []
    with ExitStack() as stack:
        processor, model = model_context(read(runtime), stack, None)
        for obs in plan["frames"]:
            image_path = Path(obs["rgb"])
            if digest(image_path) != obs["sha256"]:
                raise ValueError("The selected RGB image changed")
            with Image.open(image_path) as f:
                image = f.convert("RGB")
            items = {term: []}
            infer_terms(processor, image, [term], items)
            items[term] = [(m, sc) for m, sc in items[term] if sc >= 0.70]
            file = root / "masks" / f"{obs['frame_id']:06d}.npz"
            count = save_masks(file, [term], items, image.height, image.width)
            rows.append(
                dict(
                    frame_id=obs["frame_id"],
                    rgb_sha256=obs["sha256"],
                    file="masks/" + file.name,
                    sha256=digest(file),
                    detections=count,
                )
            )
    write(root / "observations.json", dict(query=term, model=model, frames=rows))


def pixel_mask(directory, row, camera):
    import cv2

    path = directory / row["file"]
    if digest(path) != row["sha256"]:
        raise ValueError("Changed text-query mask")
    mask = np.zeros(camera.shape, bool)
    with np.load(path, allow_pickle=False) as z:
        shape = tuple(z["shape"])
        if tuple(camera.color_shape) != shape or len(z["masks"]) != row["detections"]:
            raise ValueError("The detection mask does not match the recorded image")
        kernel = np.ones((3, 3), np.uint8)
        for packed in z["masks"]:
            pixels = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape)
            if not camera.aligned:
                pixels = cv2.remap(pixels, camera.mx, camera.my, cv2.INTER_NEAREST)
            mask |= cv2.erode(
                pixels, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
            ).astype(bool)
    return mask


def supported_rows(visible, positive, separated, xyz):
    from lift_scene_objects import physical_components

    candidates = np.flatnonzero(
        (positive >= 3) & separated & (positive.astype("i4") * 2 > visible)
    )
    if len(candidates) < 12:
        return candidates[:0]
    pieces = physical_components(xyz[candidates])
    return np.sort(candidates[np.concatenate(pieces)]) if pieces else candidates[:0]


def locate(directory, native, map_dir, sensor, receipt):
    from plyfile import PlyData, PlyElement
    from lift_scene_objects import BASELINE_M, projected
    from observed_color_guard import coordinates, rgb
    from render_observed_camera import AlignedSensor
    from retain_witnessed_doors import estimated_poses

    def checked(rel):
        path = map_dir / rel
        if digest(path) != receipt["outputs"][rel]:
            raise ValueError(f"Published map input changed: {rel}")
        return path

    cloud = PlyData.read(checked("map_labeled.ply"))["vertex"].data
    original = PlyData.read(native / "A.ply")["vertex"].data
    cut = len(original)
    xyz = coordinates(cloud).astype("f4")
    colors = rgb(cloud).astype("i2")
    if receipt["primary_vertices"] != cut or not np.array_equal(
        rgb(original), colors[:cut]
    ):
        raise ValueError("Map rows differ from the native source")
    regular = "observations/native_trajectory.json"
    primary = "observations/primary_trajectory.json"
    secondary = "observations/secondary_trajectory.json"
    if primary in receipt["outputs"]:
        views = [(0, xyz[:cut], estimated_poses(checked(primary))[0])]
    else:
        views = [
            (
                0,
                coordinates(original).astype("f4"),
                estimated_poses(checked(regular))[0],
            )
        ]
    if secondary in receipt["outputs"]:
        views.append((cut, xyz[cut:], estimated_poses(checked(secondary))[0]))
    observations = read(directory / "observations.json")["frames"]
    if len(observations) >= np.iinfo("u2").max:
        raise ValueError("Too many sensor observations")
    visible = np.zeros(len(cloud), "u2")
    positive = np.zeros_like(visible)
    separated = np.zeros(len(cloud), bool)
    first = np.empty((len(cloud), 3), "f4")
    with closing(AlignedSensor(sensor)) as camera:
        for row in observations:
            f = row["frame_id"]
            depth = camera.depth(f)
            color = camera.color(f).reshape(-1, 3).astype("i2")
            mask = pixel_mask(directory, row, camera).ravel()
            for start, points, poses in views:
                if f not in poses or not len(points):
                    continue
                pose = poses[f].astype("f4")
                j, pixel = projected(points, pose, camera, depth, color, colors, start)
                visible[j] += 1
                hit = j[mask[pixel]]
                first[hit[positive[hit] == 0]] = pose[:3, 3]
                separated[hit] |= (
                    np.linalg.norm(first[hit] - pose[:3, 3], axis=1) >= BASELINE_M
                )
                positive[hit] += 1
    rows = supported_rows(visible, positive, separated, xyz)
    generated = directory / "query_points.ply"
    PlyData([PlyElement.describe(cloud[rows], "vertex")]).write(generated)
    np.savez_compressed(
        directory / "points.npz",
        index=rows,
        positive_views=positive[rows],
        visible_views=visible[rows],
    )
    return len(rows), digest(generated)


def copy_observations(source, destination, frames, scene, name, model_sha, map_sha):
    receipt = read(source / "result.json")
    index = source / "observations.json"
    if (
        receipt.get("scene") != scene
        or receipt.get("query") != name
        or receipt.get("observed_map_sha256") != map_sha
        or receipt.get("sam3_checkpoint_sha256") != model_sha
        or digest(index) != receipt.get("observation_sha256")
    ):
        raise ValueError("Cached masks do not match the scene, phrase, map and model")
    rows = read(index)
    expected = [(r["frame_id"], r["sha256"]) for r in frames]
    if (
        rows.get("query") != name
        or [(r["frame_id"], r["rgb_sha256"]) for r in rows["frames"]] != expected
    ):
        raise ValueError(
            "Cached observations do not match the selected original images"
        )
    (destination / "masks").mkdir()
    for row in rows["frames"]:
        rel = "masks/{:06d}.npz".format(row["frame_id"])
        if row["file"] != rel or digest(source / rel) != row["sha256"]:
            raise ValueError("Cached mask path or bytes changed")
        shutil.copyfile(source / rel, destination / rel)
    shutil.copyfile(index, destination / "observations.json")


def run(
    name,
    native,
    map_dir,
    sensor,
    runtime,
    output,
    capture_root=None,
    cached_observations=None,
    verify_revisits=False,
    graph_revisits=False,
    dense_revisits=False,
):
    from refine_rgb_conflicts import discovery_colors

    if not name.strip() or "\x00" in name:
        raise ValueError("Enter a nonempty object description")
    if output.exists():
        raise FileExistsError(output)
    record = read(map_dir / "result.json")
    scene = read(native / "PREDICTIONS_SEALED.json")["scene"]
    if (
        record.get("display", {}).get("policy") != "observed"
        or digest(native / "PREDICTIONS_SEALED.json") != record["native_seal"]
        or digest(sensor) != record["inputs"]["sensor"]
    ):
        raise ValueError(
            "Supply the native run and RGB-D recording used by this observed map"
        )
    mask_dir = map_dir / "observations/semantic"
    if (
        digest(mask_dir / "FRAMES.json")
        != record["outputs"]["observations/semantic/FRAMES.json"]
    ):
        raise ValueError("Changed original observation index")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        dest = work / "result"
        dest.mkdir()
        colors = discovery_colors(native, sensor, mask_dir, capture_root, work)
        count = len(read(mask_dir / "FRAMES.json"))
        task = native_task(native, colors, mask_dir, count, 1)
        plan = dest / "query.json"
        write(plan, dict(scene=scene, query=name, frames=task["frames"]))
        env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))
        if cached_observations is None:
            subprocess.run(
                [
                    read(runtime)["sam3_python"],
                    str(Path(__file__).resolve()),
                    "--segment-plan",
                    str(plan),
                    "--runtime",
                    str(runtime),
                ],
                check=True,
                env=env,
            )
        else:
            copy_observations(
                cached_observations,
                dest,
                task["frames"],
                scene,
                name,
                read(runtime)["sam3_sha256"],
                record["outputs"]["map_labeled.ply"],
            )
        points, sha = locate(dest, native, map_dir, sensor, record)
        from build_object_memory import archive_images, build, save

        memory = dest / "memory.json"
        context = {
            "sensor_sha256": record["inputs"]["sensor"],
            "observed_map_sha256": record["outputs"]["map_labeled.ply"],
            "observation_sha256": digest(dest / "observations.json"),
        }
        save(memory, build(
            dest, sensor, scene, name, context=context, verify_revisits=verify_revisits,
            graph_revisits=graph_revisits, dense_revisits=dense_revisits,
        ))
        memory_images = archive_images(
            dest, {r["frame_id"]: r["rgb"] for r in task["frames"]}
        )
        observations = read(dest / "observations.json")["frames"]
        # The portable receipt uses frame IDs and RGB hashes rather than temporary image paths.
        write(
            plan,
            dict(
                scene=scene,
                query=name,
                frames=[
                    dict(frame_id=f["frame_id"], rgb_sha256=f["sha256"])
                    for f in task["frames"]
                ],
            ),
        )
        result = dict(
            scene=scene,
            query=name,
            source="user_text",
            observation_source="sam3"
            if cached_observations is None
            else "verified_cached_sam3",
            sam3_checkpoint_sha256=read(runtime)["sam3_sha256"],
            observed_map_sha256=record["outputs"]["map_labeled.ply"],
            sensor_sha256=record["inputs"]["sensor"],
            memory_sha256=digest(memory),
            memory_images=memory_images,
            runtime_sha256=digest(runtime),
            observation_sha256=digest(dest / "observations.json"),
            points_sha256=digest(dest / "points.npz"),
            frames=count,
            positive_frames=sum(f["detections"] > 0 for f in observations),
            matched_points=points,
            query_ply_sha256=sha,
            minimum_positive_views=3,
            minimum_camera_translation_m=0.04,
        )
        write(dest / "result.json", result)
        dest.rename(output)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--segment-plan", type=Path, help=argparse.SUPPRESS)
    for arg in (
        "native",
        "map",
        "sensor",
        "output",
        "capture-root",
        "cached-observations",
    ):
        ap.add_argument("--" + arg, type=Path)
    ap.add_argument("--dense-revisits", action="store_true", help="Use graph verification and a second RGB-D pass for split tracks.")
    ap.add_argument("--graph-revisits", action="store_true", help="Use neighboring RGB-D objects to confirm causal reacquisition.")
    ap.add_argument("--verify-revisits", action="store_true", help="Verify links to earlier tracks using multiple RGB-D frame pairs")
    ap.add_argument("--name", help="Free-text object description for SAM 3")
    args = ap.parse_args()
    if args.segment_plan:
        segment(args.segment_plan, args.runtime)
    else:
        if not all((args.name, args.native, args.map, args.sensor, args.output)):
            ap.error("--name, --native, --map, --sensor and --output are required")
        print(
            json.dumps(
                run(
                    args.name,
                    args.native,
                    args.map,
                    args.sensor,
                    args.runtime,
                    args.output,
                    args.capture_root,
                    args.cached_observations,
                    verify_revisits=args.verify_revisits, graph_revisits=args.graph_revisits,
                    dense_revisits=args.dense_revisits,
                ),
                indent=2,
            )
        )

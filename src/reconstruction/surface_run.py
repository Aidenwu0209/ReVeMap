"""Resolve completed ReVeMap geometry, CLI pipeline and GUI session outputs."""

import json
from pathlib import Path

from pose_pipeline.contracts import load_manifest, sha256_file
from pose_pipeline.rgbd_mapping import _completed_result


def resolve_run(root):
    root = Path(root).resolve()
    session = (root / "session.json").is_file()
    pipeline = root
    if session:
        from pose_pipeline.device_gui import completed_result, pipeline_path

        completed_result(root)
        pipeline = pipeline_path(root)
    gui_path = pipeline / "GUI_RESULT.json"
    semantic = gui_path.is_file()
    mapping = pipeline / "mapping" if semantic else pipeline
    record_path = mapping / "mapping_result.json"
    if not record_path.is_file():
        raise ValueError(
            "Expected a completed run-rgbd output, pipeline or GUI session"
        )
    record = json.loads(record_path.read_text())
    manifest = Path(record["manifest"]).resolve()
    verified = _completed_result(manifest, mapping)
    for field in (
        "schema",
        "status",
        "sequence_id",
        "gt_consumed",
        "identity_fallback_used",
        "raw_frame_count",
        "integrated_frame_count",
        "manifest_sha256",
        "trajectory_sha256",
        "final_cloud_sha256",
    ):
        if record.get(field) != verified[field]:
            raise ValueError("Mapping receipt mismatch: " + field)
    trajectory = Path(verified["trajectory"]).resolve()
    cloud = Path(verified["final_cloud"]).resolve()
    if (
        trajectory != Path(record["trajectory"]).resolve()
        or cloud != Path(record["final_cloud"]).resolve()
    ):
        raise ValueError("Mapping paths disagree with the completed fusion")
    mesh = Path(verified["mesh"]).resolve() if verified.get("mesh") else None
    hashes = {
        "manifest": verified["manifest_sha256"],
        "trajectory": verified["trajectory_sha256"],
        "map": verified["final_cloud_sha256"],
    }
    if mesh:
        if record.get("mesh") and Path(record["mesh"]).resolve() != mesh:
            raise ValueError("Recorded mesh path disagrees with the completed fusion")
        if (
            record.get("mesh_sha256", verified["mesh_sha256"])
            != verified["mesh_sha256"]
        ):
            raise ValueError("Mapping mesh digest mismatch")
        hashes["mesh"] = verified["mesh_sha256"]
    fusion_receipt = mapping / "fusion/refusion_result.json"
    fusion = json.loads(fusion_receipt.read_text())
    parameters = {
        key: float(fusion[key])
        for key in ("voxel_length_m", "sdf_trunc_m", "depth_trunc_m")
    }
    guards = [record_path, fusion_receipt]
    run_status = mapping / "run_status.json"
    if run_status.is_file():
        if json.loads(run_status.read_text()).get("status") != "completed":
            raise ValueError("RGB-D mapping run is not completed")
        guards.append(run_status)
    inputs_index = pipeline / "INPUTS.json"
    if (
        not semantic
        and mapping.name == "mapping"
        and (mapping.parent / "GUI_RESULT.json").is_file()
    ):
        inputs_index = mapping.parent / "INPUTS.json"
    checked_rgbd = 0
    if inputs_index.is_file():
        recorded = json.loads(inputs_index.read_text())
        if recorded.get(str(manifest)) != hashes["manifest"]:
            raise ValueError("RGB-D input inventory belongs to another manifest")
        for frame in load_manifest(manifest).frames:
            for path in (frame.color_path, frame.depth_path):
                if recorded.get(str(path)) != sha256_file(path):
                    raise ValueError(f"Recorded sensor frame changed: {path}")
                checked_rgbd += 1
        guards.append(inputs_index)
    point_source = "fusion_cloud"
    classes = None
    if semantic:
        gui = json.loads(gui_path.read_text())
        complete_path = pipeline / "COMPLETE.json"
        complete = (
            json.loads(complete_path.read_text()) if complete_path.exists() else {}
        )
        if gui.get("status", complete.get("status")) != "completed":
            raise ValueError("Semantic pipeline is not completed")
        if Path(gui["trajectory"]).resolve() != trajectory:
            raise ValueError(
                "Semantic result and mapping have different estimated trajectories"
            )
        guards.append(gui_path)
        if complete_path.exists():
            guards.append(complete_path)
        inventory = pipeline / "ARTIFACTS.json"
        if inventory.is_file():
            from pose_pipeline.artifacts import load_artifacts

            bundle = load_artifacts(
                inventory,
                manifest_path=manifest,
                trajectory_path=trajectory,
                require_provenance=True,
            )
            cloud = bundle["paths"]["map"]
            if cloud != Path(gui["final_cloud"]).resolve():
                raise ValueError(
                    "Semantic point map and completed artifact inventory disagree"
                )
            hashes["map"] = bundle["manifest"]["files"]["map"]["sha256"]
            classes = bundle["paths"]["classes"]
            if classes != Path(gui["classes"]).resolve():
                raise ValueError(
                    "Semantic class vocabulary differs from the completed result"
                )
            hashes["classes"] = bundle["manifest"]["files"]["classes"]["sha256"]
            point_source = "completed_semantic_map"
            guards.append(inventory)
        surface = pipeline / "SURFACE.json"
        if surface.is_file():
            from pose_pipeline.surface import SCHEMA

            published = json.loads(surface.read_text())
            if published.get("schema") != SCHEMA:
                raise ValueError("Unsupported published mesh index")
            entries = published["files"]
            if not inventory.is_file():
                published_map = (pipeline / entries["map"]["path"]).resolve()
                if (
                    published_map != Path(gui["final_cloud"]).resolve()
                    or sha256_file(published_map) != entries["map"]["sha256"]
                ):
                    raise ValueError(
                        "Published surface and semantic point map disagree"
                    )
                cloud, hashes["map"] = published_map, entries["map"]["sha256"]
                point_source = "completed_semantic_map"
            for key, expected in (
                ("input_manifest", hashes["manifest"]),
                ("trajectory", hashes["trajectory"]),
            ):
                if entries[key]["sha256"] != expected:
                    raise ValueError("Published mesh belongs to a different " + key)
            if inventory.is_file() and entries["map"]["sha256"] != hashes["map"]:
                raise ValueError(
                    "Published mesh belongs to a different semantic point map"
                )
            candidate = (pipeline / entries["mesh"]["path"]).resolve()
            receipt_path = (pipeline / entries["refusion"]["path"]).resolve()
            receipt = json.loads(receipt_path.read_text())
            if (
                sha256_file(receipt_path) != entries["refusion"]["sha256"]
                or not candidate.is_relative_to(pipeline)
                or receipt.get("status") != "completed"
                or receipt.get("gt_consumed") is not False
                or receipt.get("identity_fallback_used") is not False
                or receipt.get("integrated_frame_count") != verified["raw_frame_count"]
                or receipt.get("mesh_sha256") != entries["mesh"]["sha256"]
                or receipt.get("manifest_sha256") != hashes["manifest"]
                or receipt.get("trajectory_sha256") != hashes["trajectory"]
                or sha256_file(candidate) != entries["mesh"]["sha256"]
            ):
                raise ValueError("Published surface does not match its RGB-D fusion")
            mesh, hashes["mesh"] = candidate, entries["mesh"]["sha256"]
            guards.extend((surface, receipt_path))
    state = {
        "source": str(root),
        "pipeline": str(pipeline),
        "kind": "gui_session"
        if session
        else ("semantic_pipeline" if semantic else "run_rgbd"),
        "point_source": point_source,
        "classes": str(classes) if classes else None,
        "sequence_id": verified["sequence_id"],
        "sensor_files_checked_against_inventory": checked_rgbd,
        "integrated_frames": verified["integrated_frame_count"],
        "expected": hashes,
        "fusion_parameters": parameters,
        "receipts": {str(p): sha256_file(p) for p in guards},
    }
    return manifest, trajectory, mesh, cloud, state


def verify_run(state, actual):
    if any(actual.get(k) != v for k, v in state["expected"].items()):
        raise ValueError(
            "Resolved geometry, map or trajectory changed during filtering"
        )
    if any(sha256_file(Path(p)) != digest for p, digest in state["receipts"].items()):
        raise ValueError("Completed run receipt changed during filtering")
    if state["kind"] == "gui_session":
        from pose_pipeline.device_gui import pipeline_path

        root = Path(state["source"])
        if (
            json.loads((root / "session.json").read_text()).get("status") != "completed"
            or str(pipeline_path(root)) != state["pipeline"]
        ):
            raise ValueError("GUI session selected a different completed pipeline")

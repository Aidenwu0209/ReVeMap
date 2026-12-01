"""Apply observed-color and optional door protection to a sealed ReVeMap refinement.

Example:
    python tools/refine_rgb_conflicts.py --native /path/to/main/results \
        --refined /path/to/tight --sensor /path/to/recording.sens --output /new/map

The observed policy accepts archived --scene-objects and --supporting-scene-objects.
For a new capture it uses the native run's runtime.json (or --discovery-runtime)
to run the original caption model, SAM3 and paired-prompt discovery. A moved
capture can supply its original RGB directory with --discovery-capture-root.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
from collections import Counter
from contextlib import ExitStack, closing
from tempfile import TemporaryDirectory

import numpy as np
from observed_color_guard import predict
from plyfile import PlyData

ASSEMBLY_POLICIES = ("assembly_locked", "assembly_guarded", "assembly_connected")
DOOR_POLICIES = ("spatial", "idguard", *ASSEMBLY_POLICIES)


def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def find_discovery_runtime(native, explicit):
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit.resolve()
    room = native.parent
    candidates = [native / "runtime.json", native / "evidence/runtime.json",
                  room / "run/runtime.json", room / "pipeline_01/runtime.json", room / "runtime.json"]
    if room.parent.name == "rooms":
        candidates.append(room.parent.parent / "runtime.json")
    receipt = room / "inference.json"
    if receipt.is_file():
        run = json.loads(receipt.read_bytes())
        if run.get("output"):
            run_dir = room / Path(run["output"])
            candidates.append(run_dir / "runtime.json")
        command = run.get("command", [])
        if isinstance(command, list) and "--runtime" in command:
            position = command.index("--runtime") + 1
            if position < len(command):
                candidates.append(room / Path(command[position]))
    return next((p.resolve() for p in candidates if p.is_file()), None)


def discovery_colors(native, sensor, selected_masks, capture_root, workspace):
    """Locate original frame files, or recover the identical compressed sensor bytes."""
    from observed_color_guard import Sensor
    manifest = json.loads((native / "input_manifest.json").read_bytes())
    frames = {int(f["frame_id"]): Path(f["color_path"]) for f in manifest["frames"]}
    source = native / "evidence/semantic/FRAMES.json"
    index = selected_masks / "FRAMES.json" if selected_masks else source
    alt = workspace / "recorded_rgb"
    files = []
    all_at_native_paths = True
    with ExitStack() as resources:
        camera = None
        for row in json.loads(index.read_bytes()):
            fid, expected = int(row["frame_id"]), row["color_sha256"]
            path = frames[fid]
            locations = [native / path]
            if manifest.get("root"):
                locations.append(Path(manifest["root"]) / path)
            if capture_root:
                locations.extend([capture_root / path.name, capture_root / "color" / path.name])
            found = next((p for p in dict.fromkeys(locations) if p.is_file() and digest(p) == expected), None)
            if found is None:
                if camera is None:
                    camera = resources.enter_context(closing(Sensor(sensor)))
                offset, size = camera.color_offsets[fid]
                camera.stream.seek(offset)
                data = camera.stream.read(size)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise FileNotFoundError(f"Original RGB for frame {fid} is required. Supply --discovery-capture-root.")
                alt.mkdir(exist_ok=True)
                found = alt / path.name
                if found.exists() and digest(found) != expected:
                    raise ValueError(f"Conflicting recorded RGB filename {path.name}")
                found.write_bytes(data)
            files.append((path.name, found, expected))
            all_at_native_paths &= found == native / path
    if all_at_native_paths:
        return None
    # Both discovery stages accept one relocated color root; keep mixed sources together.
    alt.mkdir(exist_ok=True)
    for name, found, expected in files:
        dest = alt / name
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"Conflicting recorded RGB filename {name}")
        else:
            shutil.copyfile(found, dest)
    return alt


def discover_objects(native, refined, sensor, masks, sparse, supporting, runtime, capture_root, workspace):
    from observed_map_product import scene_evidence
    sparse_path = scene_evidence(sparse, native, refined, "scene_objects", "detections.json")
    support_path = scene_evidence(supporting, native, refined, "supporting_scene_objects", "detections.json")
    runtime = find_discovery_runtime(native, runtime)
    scene = json.loads((native / "PREDICTIONS_SEALED.json").read_bytes())["scene"]
    if Path(scene).name != scene or scene in {"", ".", ".."}:
        raise ValueError("Invalid native scene identifier")
    modes = ["archive" if p else "unavailable" for p in (sparse_path, support_path)]
    sources = [str(p.resolve()) if p else None for p in (sparse_path, support_path)]
    tools = Path(__file__).resolve().parent
    generations = {}
    query_plan = {}
    def launch(stage, python, script, arguments):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tools.parent / "src"), env.get("PYTHONPATH")]))
        subprocess.run([str(python), "-u", str(tools / script), *map(str, arguments)], env=env, check=True)
        generations[stage] = {"script": script, "sha256": digest(tools / script), "python": str(python)}
    if runtime is not None and (sparse_path is None or support_path is None):
        config = json.loads(runtime.read_bytes())
        common = None
        def source_arguments():
            nonlocal common
            if common is None:
                colors = discovery_colors(native, sensor, masks, capture_root, workspace)
                common = ["--runtime", runtime, "--native", native]
                if colors:
                    common.extend(["--capture-root", colors])
                if masks:
                    common.extend(["--semantic-masks", masks])
            return common
        if sparse_path is None:
            out = workspace / "sparse"
            dataset = str(json.loads((native / "input_manifest.json").read_bytes()).get("dataset", "")).lower()
            budget = ["--frame-budget", 32, "--nomination-budget", 12] if dataset.startswith("scannet") else []
            for stage, python in (("propose", config["vlm_python"]), ("segment", config["sam3_python"])):
                launch(stage, python, "discover_scene_objects.py", [*source_arguments(), *budget, "--output", out, "--stage", stage])
            sparse_path, modes[0] = out / scene, "generated"
        if support_path is None:
            from densify_scene_objects import scene_terms
            original = json.loads((native / "evidence/semantic/FRAMES.json").read_bytes())
            colors = {r["frame_id"]: r["color_sha256"] for r in original}
            pool = scene_terms(json.loads((sparse_path / "captions.json").read_bytes()), scene, colors, None)
            query_plan = {"scope": "all_repeated_scene_names", "query_term_count": len(pool), "query_terms": pool}
            if pool:
                support_path = workspace / "dense" / scene
                selection = workspace / "supporting_queries.json"
                selection.write_text(json.dumps(pool))
                launch("densify", config["sam3_python"], "densify_scene_objects.py",
                       [*source_arguments(), "--discovery", sparse_path, "--output", support_path, "--query-names", selection])
                modes[1] = "generated"
            else:
                support_path, modes[1], sources[1] = sparse_path, "no_repeated_names", sources[0]
                query_plan["skip_reason"] = "No object name was nominated in two distinct recorded frames"
    elif sparse_path is None and support_path is not None:
        raise ValueError("A supporting archive requires the original first-pass --scene-objects "
                         "archive or a --discovery-runtime to generate that first pass.")
    if support_path is None and sparse_path is not None:
        support_path, modes[1], sources[1] = sparse_path, "sparse_archive", sources[0]
    records = {}
    selected_index = (masks or native / "evidence/semantic") / "FRAMES.json"
    selected_ids = {r["frame_id"] for r in json.loads(selected_index.read_bytes())} if selected_index.is_file() else None
    for key, archive, mode, source_path in zip(("sparse", "supporting"), (sparse_path, support_path), modes, sources):
        row = {"source": mode}
        if archive is not None:
            from lift_scene_objects import protected
            from natural_semantics import normalized
            from overlapping_names import alias_groups
            det = json.loads((archive / "detections.json").read_bytes())
            cap = json.loads((archive / "captions.json").read_bytes())
            cap_sha = digest(archive / "captions.json")
            if det["scene"] != scene or det["caption_sha256"] != cap_sha or cap["scene"] != scene:
                raise ValueError(f"Discovery archive belongs to different scene or captions: {archive}")
            nominations = {r["frame_id"]: set(r["terms"]) for r in cap["samples"]}
            if len(nominations) != len(cap["samples"]):
                raise ValueError("Duplicate discovery nomination frame")
            repeated = {t for t,n in Counter(t for terms in nominations.values() for t in terms).items() if n>=2}
            families = alias_groups(repeated)
            paired = {t for t in repeated if normalized(t) in families or protected(t)} if families else set()
            # Classify supplied archives by the actual prompts in each RGB frame.
            frame_queries = [set(r["queried_terms"]) for r in det["frames"]]
            scope = "selected_names_per_recorded_frame"
            if not frame_queries:
                scope = "no_detection_frames"
            elif all(q == repeated for q in frame_queries):
                scope = "all_repeated_names_per_recorded_frame"
            elif paired and all(q == paired for q in frame_queries):
                scope = "paired_and_protected_names_per_recorded_frame"
            row.update(captions_sha256=cap_sha, detections_sha256=digest(archive / "detections.json"),
                       detection_frames=len(det["frames"]), query_scope=scope, nominated_repeated_terms=len(repeated),
                       queried_distinct_terms=len(set().union(*frame_queries)))
            if selected_ids is not None:
                row["selected_native_frames"] = len(selected_ids)
                row["all_selected_frames_queried"] = {r["frame_id"] for r in det["frames"]} == selected_ids
            if source_path:
                row["path"] = source_path
        records[key] = row
    records["stages"] = generations
    if query_plan:
        records["supporting_query_plan"] = query_plan
    if generations:
        records["native_manifest_sha256"] = digest(native / "input_manifest.json")
        records["frame_index_sha256"] = digest(selected_index)
    if runtime:
        records["runtime"] = {"path": str(runtime), "sha256": digest(runtime)}
    return sparse_path, support_path, records


def protect_doors(
    orig, base, native_classes, classes, names, sensor, trajectory, previous, policy
):
    from door_spatial import filter_restore
    from retain_witnessed_doors import apply_proposals, propose

    old_idx, old_sem, old_inst = previous
    if "door" not in native_classes.values() or not {
        "wall",
        "door",
        "otherfurniture",
    }.issubset(classes.values()):
        return old_idx, old_sem, old_inst, []
    sem = base["semantic_id"].copy()
    inst = base["instance_id"].copy()
    sem[old_idx] = old_sem
    inst[old_idx] = old_inst
    proposals = propose(
        orig, base, native_classes, classes, names, sensor, trajectory, sem
    )
    ix, _, tags, objects = apply_proposals(
        orig, base, native_classes, classes, sem, inst, proposals, "balanced"
    )
    ix, tags, details = filter_restore(
        orig, base, native_classes, classes, sem, inst, ix, tags, objects
    )
    category = {label: int(code) for code, label in classes.items()}
    if policy in ("idguard", *ASSEMBLY_POLICIES):
        from door_identity import filter_identities

        native_door = next(
            int(k) for k, label in native_classes.items() if label == "door"
        )
        guarded_ix, guarded_tags, decisions = filter_identities(
            orig,
            base,
            native_door,
            category["door"],
            sem,
            inst,
            ix,
            tags,
            details,
            names,
            trajectory,
            sensor,
        )
        if policy == "idguard":
            ix, tags, details = guarded_ix, guarded_tags, decisions
        else:
            from door_assemblies import assemble_leaves

            ix, tags, leaves = assemble_leaves(
                orig,
                base,
                native_classes,
                classes,
                names,
                trajectory,
                sensor,
                sem,
                inst,
                ix,
                tags,
                details,
                guarded_ix,
                guarded_tags,
                locked=policy == "assembly_locked",
                partial_evidence=policy == "assembly_connected",
            )
            details = {"spatial": details, "identity": decisions, "leaves": leaves}
    if np.intersect1d(old_idx, ix).size or not np.all(
        np.isin(sem[ix], [category["wall"], category["otherfurniture"]])
    ):
        raise ValueError("Door recovery conflicts with a protected surface")
    # Preserve the integer width until the caller checks the destination type.
    combined = np.union1d(old_idx, ix)
    new_tags = inst.astype("i8")
    new_tags[ix] = tags
    baseline_sem = sem.copy() if policy in ASSEMBLY_POLICIES else None
    sem[ix] = category["door"]
    if policy in ASSEMBLY_POLICIES:
        from door_fragments import merge_door_fragments

        moved, target, details["fragments"] = merge_door_fragments(
            orig,
            base,
            native_classes,
            classes,
            names,
            trajectory,
            sensor,
            baseline_sem,
            inst,
            sem,
            new_tags,
        )
        if np.any(sem[moved] != category["door"]) or np.any(target <= 0):
            raise ValueError("Fragment reassignment requires a valid door instance")
        new_tags[moved] = target
        if policy == "assembly_connected":
            from anchor_door_surface import anchored_door_points

            added, existing, details["anchors"] = anchored_door_points(
                orig,
                base,
                native_classes,
                classes,
                names,
                trajectory,
                sensor,
                baseline_sem,
                inst,
                sem,
                new_tags,
                connected=True,
            )
            if not np.all(
                np.isin(sem[added], [category["wall"], category["otherfurniture"]])
            ) or not np.all(np.isin(existing, new_tags[sem == category["door"]])):
                raise ValueError("An anchored surface must extend an existing door")
            sem[added] = category["door"]
            new_tags[added] = existing
        combined = np.flatnonzero(
            (sem != base["semantic_id"]) | (new_tags != base["instance_id"])
        )
    return combined, sem[combined], new_tags[combined], details


def run(native, refined, sensor, output, door_protection="assembly_connected", natural_semantics=False,
        display_policy="observed", semantic_masks=None, primary_trajectory=None, secondary_trajectory=None,
        grounded_names=None, name_source_masks=None, scene_objects=None, supporting_scene_objects=None,
        discovery_runtime=None, discovery_capture_root=None, interior_policy="off", public_gap_policy="fill-unnamed",
        public_instance_policy="off", complete_boundaries=False, observed_gap_terms=False):
    if interior_policy not in ("off", "observed", "empty-only"):
        raise ValueError("Unknown object interior policy")
    if display_policy not in ("observed", "closed"):
        raise ValueError("Unknown display policy")
    if door_protection is not None and door_protection not in DOOR_POLICIES:
        raise ValueError("Unknown door protection policy")
    if output.exists():
        raise FileExistsError(output)
    read = lambda path: json.loads(path.read_bytes())
    original = read(native / "PREDICTIONS_SEALED.json")["files"]
    refinement = read(refined / "result.json")
    if refinement.get("GT_used") is not False:
        raise ValueError("Expected a sealed refinement from estimated geometry")
    for folder, files, names in [
        (native, original, ("A.ply", "names.json", "trajectory.json", "classes.json")),
        (
            refined,
            refinement["outputs"],
            ("map_labeled.ply", "classes.json", "panoptic.npz"),
        ),
    ]:
        for name in names:
            if digest(folder / name) != files[name]:
                raise ValueError(f"Seal mismatch for {folder / name}")
    if digest(sensor) != refinement["inputs"]["sensor"]:
        raise ValueError("Sensor recording differs from the selected refinement")
    native_classes = read(native / "classes.json")
    classes = read(refined / "classes.json")
    cloud = PlyData.read(refined / "map_labeled.ply", mmap=False)
    base = cloud["vertex"].data
    orig = PlyData.read(native / "A.ply")["vertex"].data
    if refinement["primary_vertices"] != len(orig):
        raise ValueError(
            "Native primary prefix length differs from the refinement receipt"
        )
    with np.load(refined / "panoptic.npz", allow_pickle=False) as archive:
        semantic = archive["semantic"]
        instance = archive["instance"]
    if not (
        np.array_equal(base["semantic_id"], semantic.astype("i4") + 1)
        and np.array_equal(base["instance_id"], instance)
    ):
        raise ValueError("Panoptic arrays do not match the refined PLY")
    names = read(native / "names.json")
    trajectory = native / "trajectory.json"
    idx, sem, ids, audit = predict(
        orig,
        base,
        native_classes,
        classes,
        names,
        sensor,
        trajectory,
    )
    if door_protection:
        idx, sem, ids, door_audit = protect_doors(
            orig,
            base,
            native_classes,
            classes,
            names,
            sensor,
            trajectory,
            (idx, sem, ids),
            door_protection,
        )
    if (
        len(idx) != len(np.unique(idx))
        or np.any(ids <= 0)
        or np.any(ids > np.iinfo(instance.dtype).max)
    ):
        raise ValueError("Invalid sparse instance assignments")
    base["semantic_id"][idx] = sem
    base["instance_id"][idx] = ids
    semantic[idx] = sem - 1
    instance[idx] = ids
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "result"
        dest.mkdir()
        if display_policy == "observed":
            from observed_map_product import resolve_observations, scene_evidence, write_default
            observations = resolve_observations(native, refined, refinement, semantic_masks,
                                                primary_trajectory, secondary_trajectory)
            scene_objects, supporting_scene_objects, discovery = discover_objects(
                native, refined, sensor, observations[0], scene_objects, supporting_scene_objects,
                discovery_runtime, discovery_capture_root, Path(temp))
            grounded_names = scene_evidence(grounded_names,native,refined,"grounded_names","object_candidates.json")
            display_record = write_default(dest, native, orig, base, native_classes, classes,
                                           names, sensor, *observations, grounded_names, name_source_masks, scene_objects,
                                           supporting_scene_objects=supporting_scene_objects, interior_policy=interior_policy,
                                           public_gap_policy=public_gap_policy,
                                           public_instance_policy=public_instance_policy, complete_boundaries=complete_boundaries,
                                           observed_gap_terms=observed_gap_terms)
        else:
            cloud.write(dest / "map_labeled.ply")
            np.savez_compressed(dest / "panoptic.npz", semantic=semantic, instance=instance)
            (dest / "classes.json").write_bytes((refined / "classes.json").read_bytes())
        if natural_semantics and display_policy == "closed":
            from natural_semantics import predict as predict_names, write_result
            overlay, labels, objects = predict_names(
                orig, base, native_classes, classes, names, sensor, trajectory
            )
            write_result(dest, native, base, classes, overlay, labels, objects)
        if display_policy == "observed":
            from graph_observation_regions import publish_regions
            display_record["graph_observation_regions"] = publish_regions(dest, len(orig), sensor)
        record = {
            "status": "completed",
            "GT_used": False,
            "native_seal": digest(native / "PREDICTIONS_SEALED.json"),
            "refined_receipt": digest(refined / "result.json"),
            "policy_sha256": digest(
                Path(__file__).with_name("observed_color_guard.py")
            ),
            "inputs": refinement["inputs"],
            "surface_policy": refinement["surface_policy"],
            "primary_vertices": len(orig),
            "appended_measured_vertices": len(base) - len(orig),
            "changed_primary": int((idx < len(orig)).sum()),
            "changed_added": int((idx >= len(orig)).sum()),
            "objects": audit,
            "outputs": {p.relative_to(dest).as_posix(): digest(p) for p in dest.rglob("*") if p.is_file()},
        }
        if display_policy == "observed":
            record["display"] = display_record
            if "instance_separation" in display_record:
                record["instance_separation"] = display_record["instance_separation"]
            record["discovery"] = discovery
            record["display_policies"] = {name: digest(Path(__file__).with_name(name)) for name in
                ("observed_semantic_surface.py", "multiview_surface_labels.py", "observed_map_product.py",
                 "bind_grounded_names.py", "graph_observation_regions.py")}
            if public_gap_policy == "fill-unnamed":
                record["display_policies"]["complete_public_gaps.py"] = digest(Path(__file__).with_name("complete_public_gaps.py"))
            if observed_gap_terms:
                for name in ("observed_fill_terms.py", "complete_public_gaps.py", "lift_scene_objects.py",
                             "render_observed_camera.py", "retain_witnessed_doors.py", "observed_semantic_surface.py"):
                    record["display_policies"][name] = digest(Path(__file__).with_name(name))
            if public_instance_policy in ("connected-mask-owners", "unassigned-mask-owners"):
                for name in ("link_registered_instances.py", "complete_public_gaps.py", "lift_scene_objects.py",
                             "render_observed_camera.py", "retain_witnessed_doors.py", "observed_semantic_surface.py"):
                    record["display_policies"][name] = digest(Path(__file__).with_name(name))
            if scene_objects is not None:
                for name in ("lift_scene_objects.py", "guard_scene_objects.py",
                             "recover_observed_objects.py", "overlapping_names.py"):
                    record["display_policies"][name] = digest(Path(__file__).with_name(name))
                if interior_policy != "off":
                    name = "complete_observed_interiors.py"
                    record["display_policies"][name] = digest(Path(__file__).with_name(name))
        if door_protection:
            record["door_objects"] = door_audit
            record["door_protection"] = door_protection
            policies = ["retain_witnessed_doors.py", "door_spatial.py"]
            if door_protection in ("idguard", *ASSEMBLY_POLICIES):
                policies.append("door_identity.py")
            if door_protection in ASSEMBLY_POLICIES:
                policies.extend(["door_assemblies.py", "door_fragments.py"])
            if door_protection == "assembly_connected":
                policies.append("anchor_door_surface.py")
            record["door_policies"] = {
                name: digest(Path(__file__).with_name(name)) for name in policies
            }
        if natural_semantics:
            record["natural_policy_sha256"] = digest(Path(__file__).with_name("natural_semantics.py"))
            record["natural_source_trajectory"] = digest(trajectory)
        (dest / "result.json").write_text(json.dumps(record, indent=2))
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        (
            "native",
            "Native main results directory with A.ply, names and estimated trajectory",
        ),
        ("refined", "Output directory from guard_added_instances.py"),
        ("sensor", "Registered v4 RGB-D .sens recording used in refinement"),
        (
            "output",
            "New output directory for the labeled PLY, panoptic arrays and receipt",
        ),
    ):
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    parser.add_argument(
        "--protect-doors",
        choices=(*DOOR_POLICIES, "none"),
        nargs="?",
        const="spatial",
        default="assembly_connected",
        help="Restore witnessed door panels. Assembly modes also reconcile split panel IDs.",
    )
    parser.add_argument("--natural-semantics", action="store_true",
                        help="Export witnessed object names on the refined geometry and archive native crop evidence.")
    parser.add_argument("--display-policy", choices=("observed","closed"), default="observed",
                        help="Write the visible observed labels, or reproduce the older closed class output.")
    parser.add_argument("--semantic-masks",type=Path,help="Native SAM3 semantic directory with FRAMES.json and frames/")
    parser.add_argument("--primary-trajectory",type=Path,help="Estimated trajectory matching the primary refinement receipt")
    parser.add_argument("--secondary-trajectory",type=Path,help="Estimated trajectory matching the secondary refinement receipt")
    parser.add_argument("--grounded-names",type=Path,help="Verified per-scene free-text re-grounding results")
    parser.add_argument("--name-source-masks",type=Path,help="Original masks used for the free-text prompts, if different")
    parser.add_argument("--scene-objects",type=Path,help="Recorded full-frame object nominations and independent SAM3 masks")
    parser.add_argument("--supporting-scene-objects",type=Path,help="Recorded multi-prompt observations for the second pass")
    parser.add_argument("--discovery-runtime",type=Path,help="Native runtime.json with vlm_python, sam3_python and model paths")
    parser.add_argument("--discovery-capture-root",type=Path,help="Original RGB or capture directory when images moved")
    parser.add_argument("--interior-policy", choices=("off", "observed", "empty-only"), default="off",
                        help="Complete existing object interiors from shared masks in separated camera views. "
                             "Empty-only requires unnamed, uninstanced native and published vertices.")
    parser.add_argument("--public-gap-policy", choices=("fill-unnamed","off"), default="fill-unnamed",
                        help="Assign existing measured object or structural names only to explicitly unnamed public vertices.")
    parser.add_argument("--public-instance-policy", choices=("off", "unassigned-mask-owners", "connected-mask-owners"), default="off",
                        help="Fill missing IDs from the same measured object across separated views. The connected mode requires one contiguous target surface.")
    parser.add_argument("--complete-boundaries", action="store_true", help="Extend accepted child objects using multi-view RGB-D ownership evidence.")
    parser.add_argument("--observed-gap-terms", action="store_true",
                        help="Name previously unnamed measured surfaces from repeated, registered free-text masks.")
    args = parser.parse_args()
    run(args.native, args.refined, args.sensor, args.output,
        None if args.protect_doors=="none" else args.protect_doors, args.natural_semantics,
        args.display_policy, args.semantic_masks, args.primary_trajectory, args.secondary_trajectory,
        args.grounded_names, args.name_source_masks, args.scene_objects, args.supporting_scene_objects,
        args.discovery_runtime, args.discovery_capture_root, args.interior_policy, args.public_gap_policy,
        args.public_instance_policy, args.complete_boundaries, args.observed_gap_terms)

"""Public ReVeMap entry point with lazy GPU and camera dependencies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__


def main():
    if sys.argv[1:2] == ["split-observed-instances"]:
        from .split_cli import run
        raise SystemExit(run(sys.argv[2:]))
    if sys.argv[1:2] == ["export-scannet-evaluation"]:
        from pose_pipeline.evaluation_export import main as export_main
        return export_main(sys.argv[2:])
    if sys.argv[1:2] == ["clean-pointcloud"]:
        from pose_pipeline.pointcloud_cleanup import main as cleanup_main
        return cleanup_main(sys.argv[2:])
    if sys.argv[1:2] == ["evaluate-semantic"]:
        from pose_pipeline.evaluation import main as evaluate_main
        return evaluate_main(sys.argv[2:])
    if sys.argv[1:2] == ["review"]:
        from pose_pipeline.review_gui import main as review_main
        return review_main(sys.argv[2:])
    if sys.argv[1:2] == ["gui"]:
        from pose_pipeline.device_gui import main as gui_main
        sys.argv = [f"{sys.argv[0]} gui", *sys.argv[2:]]
        return gui_main()

    from pose_pipeline.semantic_runtime.__main__ import add_commands
    parser = argparse.ArgumentParser(
        prog="revemap",
        description="ReVeMap: multi-view verified instance recovery for RGB-D semantic mapping",
    )
    parser.add_argument("--version", action="version", version=f"ReVeMap {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    memory = commands.add_parser("query-memory", help="read object observations through a recorded instant")
    memory.add_argument("--memory", type=Path, required=True)
    memory.add_argument("--scene", required=True)
    memory.add_argument("--map-sha256", required=True, help="Expected published map_labeled.ply digest")
    memory.add_argument("--track-id", type=int, help="Follow one observation track through this instant")
    memory.add_argument("--recent-first", action="store_true", help="List tracks by most recent direct observation")
    instant = memory.add_mutually_exclusive_group(required=True)
    instant.add_argument("--frame", type=int)
    instant.add_argument("--timestamp-us", type=int)

    def run_memory(args):
        from .temporal_memory import load_memory, query_at
        timeline = load_memory(args.memory, scene=args.scene, observed_map_sha256=args.map_sha256)
        answer = query_at(timeline, frame_id=args.frame, timestamp_us=args.timestamp_us,
                          track_id=args.track_id, recent_first=args.recent_first)
        print(json.dumps(answer, indent=2))

    memory.set_defaults(handler=run_memory)
    add_commands(commands)
    from pose_pipeline.scene_graph import add_commands as add_scene_commands
    add_scene_commands(commands)
    from .demo import add_command as add_demo_command
    add_demo_command(commands)
    from reconstruction.surface_visibility import add_command as add_visibility_command
    add_visibility_command(commands)
    commands.add_parser("evaluate-semantic", help="evaluate a completed artifact; use evaluate-semantic --help")
    commands.add_parser("export-scannet-evaluation", help="export inputs for external CD/PQ scripts; use export-scannet-evaluation --help")
    commands.add_parser("split-observed-instances", help="separate and publish repeatedly observed objects on CPU")
    commands.add_parser("review", help="browse published open-vocabulary maps on CPU")
    commands.add_parser("gui", help="capture/replay GUI; use revemap gui --help for options")
    commands.add_parser("clean-pointcloud", help="explicit radius cleanup; use clean-pointcloud --help")
    mapping = commands.add_parser("run-rgbd", help="build geometry and estimated poses from raw RGB-D")
    for name in ("manifest", "output", "provider-root", "gpu-python", "cpu-python"):
        mapping.add_argument(f"--{name}", type=Path, required=True)
    mapping.add_argument("--threads", type=int, default=2)
    mapping.add_argument("--graph-threads", type=int, default=2,
                         help="CPU graph native thread limit (independent of --threads)")
    mapping.add_argument("--refill-depth-gate", action="store_true",
                         help="check large visual-refill corrections with two depth witnesses")
    mapping.add_argument("--stage-timeout", type=float, default=7200)
    mapping.add_argument("--device", default="0")

    def run_mapping(args):
        from pose_pipeline.rgbd_mapping import run_rgbd_mapping
        result = run_rgbd_mapping(
            manifest_path=args.manifest, output_dir=args.output,
            provider_root=args.provider_root, gpu_python=args.gpu_python,
            cpu_python=args.cpu_python, threads=args.threads, graph_threads=args.graph_threads,
            stage_timeout_s=args.stage_timeout, device=args.device, refill_depth_gate=args.refill_depth_gate,
        )
        print(json.dumps(result, indent=2))

    mapping.set_defaults(handler=run_mapping)
    args = parser.parse_args()
    return args.handler(args)

"""Public ReVeMap entry point with lazy GPU and camera dependencies."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

from . import __version__

# These modules own their parsers. Route their argv before loading the larger
# mapping stack, and use the same table for the top-level help listing.
_STANDALONE = {
    "evaluate-semantic": ("pose_pipeline.evaluation", "evaluate a completed artifact"),
    "export-scannet-evaluation": (
        "pose_pipeline.evaluation_export",
        "export inputs for external CD/PQ scripts",
    ),
    "split-observed-instances": (
        "revemap.split_cli",
        "separate and publish repeatedly observed objects on CPU",
    ),
    "review": (
        "pose_pipeline.review_gui",
        "browse published open-vocabulary maps on CPU",
    ),
    "gui": ("pose_pipeline.device_gui", "capture or replay an RGB-D session"),
    "clean-pointcloud": (
        "pose_pipeline.pointcloud_cleanup",
        "apply radius-based point cleanup",
    ),
}


def run_memory(args):
    from .temporal_memory import load_memory, query_at

    timeline = load_memory(
        args.memory, scene=args.scene, observed_map_sha256=args.map_sha256
    )
    answer = query_at(
        timeline,
        frame_id=args.frame,
        timestamp_us=args.timestamp_us,
        track_id=args.track_id,
        recent_first=args.recent_first,
    )
    print(json.dumps(answer, indent=2))


def run_mapping(args):
    from pose_pipeline.rgbd_mapping import run_rgbd_mapping

    result = run_rgbd_mapping(
        manifest_path=args.manifest,
        output_dir=args.output,
        provider_root=args.provider_root,
        gpu_python=args.gpu_python,
        cpu_python=args.cpu_python,
        threads=args.threads,
        graph_threads=args.graph_threads,
        stage_timeout_s=args.stage_timeout,
        device=args.device,
        refill_depth_gate=args.refill_depth_gate,
    )
    print(json.dumps(result, indent=2))


def _add_memory(commands):
    memory = commands.add_parser(
        "query-memory", help="read object observations through a recorded instant"
    )
    memory.add_argument("--memory", type=Path, required=True)
    memory.add_argument("--scene", required=True)
    memory.add_argument(
        "--map-sha256", required=True, help="Expected published map_labeled.ply digest"
    )
    memory.add_argument(
        "--track-id", type=int, help="Follow one observation track through this instant"
    )
    memory.add_argument(
        "--recent-first",
        action="store_true",
        help="List tracks by most recent direct observation",
    )
    instant = memory.add_mutually_exclusive_group(required=True)
    instant.add_argument("--frame", type=int)
    instant.add_argument("--timestamp-us", type=int)

    memory.set_defaults(handler=run_memory)


def _add_mapping(commands):
    mapping = commands.add_parser(
        "run-rgbd", help="build geometry and estimated poses from raw RGB-D"
    )
    for name in ("manifest", "output", "provider-root", "gpu-python", "cpu-python"):
        mapping.add_argument(f"--{name}", type=Path, required=True)
    mapping.add_argument("--threads", type=int, default=2)
    mapping.add_argument(
        "--graph-threads",
        type=int,
        default=2,
        help="CPU graph native thread limit (independent of --threads)",
    )
    mapping.add_argument(
        "--refill-depth-gate",
        action="store_true",
        help="check large visual-refill corrections with two depth witnesses",
    )
    mapping.add_argument("--stage-timeout", type=float, default=7200)
    mapping.add_argument("--device", default="0")
    mapping.set_defaults(handler=run_mapping)


def build_parser():
    """Register the pipeline commands and advertise independently parsed tools."""
    from pose_pipeline.scene_graph import add_commands as add_scene_commands
    from pose_pipeline.semantic_runtime.__main__ import (
        add_commands as add_semantic_commands,
    )
    from reconstruction.surface_visibility import add_command as add_visibility_command

    from .demo import add_command as add_demo_command

    parser = argparse.ArgumentParser(
        prog="revemap",
        description="ReVeMap: multi-view verified instance recovery for RGB-D semantic mapping",
    )
    parser.add_argument("--version", action="version", version=f"ReVeMap {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_memory(commands)
    add_semantic_commands(commands)
    add_scene_commands(commands)
    add_demo_command(commands)
    add_visibility_command(commands)
    for name, (_, help_text) in _STANDALONE.items():
        commands.add_parser(name, help=help_text)

    _add_mapping(commands)
    return parser


def main(argv=None):
    """Run a public command without mutating the caller's argument vector."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in _STANDALONE:
        module_name, _ = _STANDALONE[argv[0]]
        return import_module(module_name).main(argv[1:])
    args = build_parser().parse_args(argv)
    return args.handler(args)

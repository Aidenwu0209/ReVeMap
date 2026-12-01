"""Browse published open-vocabulary maps with the Scan viewer on a CPU-only host."""
import argparse
import hashlib
from functools import lru_cache
from http.server import ThreadingHTTPServer
import re
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

from . import scene_http
from .contracts import sha256_file
from .device_gui import handler, host_allowed
from .live_io import read_json
from .live_objects import object_bundle, preview_budget, export_vertices


@lru_cache(maxsize=256)
def _digest(path, size, mtime_ns, ctime_ns):
    return sha256_file(path)


def fingerprint(path):
    s = path.stat()
    return _digest(path, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


class PublishedScene:
    def __init__(self, root):
        self.session = root
        match = re.fullmatch(r"(\d{8})_(\d{6})_(.+)_[0-9a-f]{8}", root.name)
        self.display_name = (match[3].replace("_", " ").capitalize() + " · " +
                             ":".join([match[2][:2], match[2][2:4], match[2][4:]])) if match else root.name
        self.memories = {}
        self.graph_key = None
        self.graph = None
        self.lock = threading.RLock()
        self.state = {"status": "completed", "result": {"final_cloud": str(root / "map_labeled.ply")}}

    def scene_context(self):
        receipt = self.session / "result.json"
        stamp = fingerprint(receipt)
        record = read_json(receipt)
        if record.get("status") != "completed":
            raise ValueError("Publication is incomplete")
        for name in ("map_labeled.ply", "classes.json"):
            path = self.session / name
            if not path.resolve().is_relative_to(self.session) or fingerprint(path) != record.get("outputs", {}).get(name):
                raise ValueError("Published file differs from its receipt: " + name)
        if fingerprint(receipt) != stamp:
            raise ValueError("Publication changed while loading")
        return self.session.name + ":" + stamp

    def trajectory(self):
        name = "observations/primary_trajectory.json"
        source = self.session / name
        expected = read_json(self.session / "result.json").get("outputs", {}).get(name)
        if not source.is_file() or not expected:
            return None
        if not source.resolve().is_relative_to(self.session) or fingerprint(source) != expected:
            raise ValueError("Trajectory differs from the published receipt")
        return source

    def snapshot(self):
        return {"session_id": self.session.name, "status": "completed", "mode": "published",
                "display_name": self.display_name, "scene_context": self.scene_context(),
                "historical": True, "can_reprocess": False, "has_trajectory": self.trajectory() is not None,
                "memory_queries": sorted(self.memories)}

    def scene_graph(self, up):
        from .artifacts import load_artifacts
        from .scene_graph import build_from_artifacts
        with self.lock:
            context = self.scene_context()
            bundle = load_artifacts(self.session, require_provenance=False)
            paths = bundle["paths"]
            if paths["map"].resolve() != self.session / "map_labeled.ply" or paths["classes"].resolve() != self.session / "classes.json":
                raise ValueError("Graph source differs from the displayed map")
            sources = {**paths, "observed_names": self.session / "grounded_names.json",
                       "observed_poses": self.session / "observations/primary_trajectory.json",
                       "graph_regions": self.session / "observations/graph_regions.npz"}
            key = (context, None if up is None else tuple(up), bundle["input_sha256"],
                   {k: fingerprint(p) if p.is_file() else None for k, p in sources.items()})
            if key != self.graph_key:
                graph = build_from_artifacts(self.session, world_up=up)
                expected = read_json(self.session / "result.json")["outputs"]
                if (graph["provenance"]["map_sha256"] != expected["map_labeled.ply"] or
                        graph["provenance"]["classes_sha256"] != expected["classes.json"] or
                        context != self.scene_context()):
                    raise ValueError("Map changed during graph construction")
                self.graph = graph
                self.graph_key = key
            return self.graph

    def evidence_image(self, *args):
        raise FileNotFoundError("This review package does not serve capture images")

    def files(self):
        self.scene_context()
        final = self.session / "map_labeled.ply"
        receipt = self.session / "result.json"
        names = self.session / "grounded_names.json"
        if names.is_file():
            if not names.resolve().is_relative_to(self.session) or fingerprint(names) != read_json(receipt)["outputs"].get(names.name):
                raise ValueError("Grounded names differ from the published receipt")
        return (final, final, self.session / "classes.json", names if names.is_file() else None, receipt)


class Library:
    def __init__(self, root, memories=()):
        root = Path(root).resolve(strict=True)
        candidates = [root] if (root / "result.json").is_file() else sorted(root.iterdir())
        self.scenes = {}
        for path in candidates:
            if path != root and path.resolve().parent != root:
                continue
            if (path / "result.json").is_file() and (path / "map_labeled.ply").is_file():
                key = hashlib.sha256(path.name.encode()).hexdigest()[:24]
                self.scenes[key] = PublishedScene(path.resolve())
        if not self.scenes:
            raise ValueError("No published maps found. Select a scene or its parent directory.")

        for item in memories:
            if item.is_dir() and not (item / "memory.json").exists():
                paths = sorted(item.glob("*/memory.json"))
            else:
                paths = [item / "memory.json" if item.is_dir() else item]
            if not paths:
                raise ValueError(f"No sealed object memories found in {item}")
            for path in paths:
                self.attach_memory(path)

    def attach_memory(self, path):
        from revemap.temporal_memory import load_memory
        record = read_json(path.parent / "result.json")
        scene = next((s for s in self.scenes.values() if s.session.name == record.get("scene")), None)
        if scene is None:
            raise ValueError(f"No matching published scene for {path}")
        scene.scene_context()
        digest = fingerprint(scene.session / "map_labeled.ply")
        memory = load_memory(path, scene=scene.session.name, observed_map_sha256=digest)
        if memory["query"] in scene.memories:
            raise ValueError(f"Duplicate object timeline: {memory['query']}")
        images = {row["frame_id"]: row["sha256"] for row in record.get("memory_images", [])}
        scene.memories[memory["query"]] = (digest, memory, path, images)

    def session_view(self, key):
        if key not in self.scenes:
            raise ValueError("Unknown map")
        return self.scenes[key]


def review_handler(library, token):
    class Handler(handler(library, token, 0)):
        def do_GET(self):
            if not host_allowed(self.headers.get("Host", "")):
                return self.respond(403, {"error": "Invalid host"})
            url = urlsplit(self.path)
            path, query = url.path, parse_qs(url.query)
            try:
                if path == "/":
                    html = Path(__file__).with_name("device_gui.html").read_text(encoding="utf-8")
                    html = html.replace("__TOKEN__", token).replace('data-mode="capture"', 'data-mode="review"')
                    return self.respond(200, html.encode(), "text/html; charset=utf-8")
                if path == "/api/sessions":
                    rows = []
                    for key, scene in library.scenes.items():
                        try:
                            record = read_json(scene.session / "result.json")
                            points = int(record.get("primary_vertices", 0)) + int(record.get("appended_measured_vertices", 0))
                        except (OSError, ValueError, TypeError, AttributeError):
                            rows.append({"id": key, "display_name": scene.display_name, "status": "invalid",
                                         "mode": "published", "unavailable": True})
                            continue
                        rows.append({"id": key, "display_name": scene.display_name, "source_name": scene.session.name, "points": points or None,
                                     "status": record.get("status", "incomplete"), "mode": "published"})
                    return self.respond(200, {"current": "", "sessions": rows})
                if path == "/api/status":
                    return self.respond(200, {"mode": "published", "status": "idle"})
                if path in {"/scene_query_ui.js", "/surface_viewer.js"}:
                    scene_http.get(self, library, path)
                    return
                match = re.fullmatch(r"/s/([0-9a-f]{24})/(.+)", path)
                if match:
                    sid, action = match.groups()
                    scene = library.session_view(sid)
                    if action == "api/status":
                        return self.respond(200, {**scene.snapshot(), "session_id": sid})
                    if action == "api/surface":
                        return self.respond(200, {"available": False, "context": scene.scene_context()})
                    if action in {"api/graph", "scene_graph.json", "api/evidence"}:
                        scene_http.get(self, library, path)
                        return
                    if action in {"api/memory", "api/memory-image"}:
                        from revemap.temporal_memory import evidence_image, query_at
                        context = scene.scene_context()
                        if query.get("context", [""])[0] != context:
                            raise ValueError("Map changed. Reload object memory.")
                        digest, memory, path, images = scene.memories[query["query"][0]]
                        if digest != fingerprint(scene.session / "map_labeled.ply"):
                            raise ValueError("Timeline belongs to an earlier map")
                        if action == "api/memory-image":
                            frame = int(query["frame_id"][0])
                            source = evidence_image(path, frame, scene=scene.session.name, observed_map_sha256=digest)
                            if source is None:
                                return self.respond(404, {"error": "Original RGB unavailable"})
                            data = source.read_bytes()
                            if hashlib.sha256(data).hexdigest() != images.get(frame):
                                raise ValueError("Original image changed")
                            return self.respond(200, data, "image/png" if data.startswith(b"\x89PNG") else "image/jpeg")
                        at = {k: int(query[k][0]) for k in ("frame_id", "timestamp_us") if k in query}
                        if "track_id" in query:
                            at["track_id"] = int(query["track_id"][0])
                        result = query_at(memory, **at, recent_first=True)
                        for obj in result["objects"]:
                            obj["rgb_available"] = obj["last_seen"]["frame_id"] in images
                        return self.respond(200, {**result, "context": context})
                    files = scene.files()
                    if action == "object.ply":
                        data = export_vertices(files[0], query.get("kind", [""])[0], query.get("id", [""])[0])
                        return self.respond(200, data, "application/octet-stream")
                    if action in {"api/objects", "objects.bin", "term-ids.bin"}:
                        bundle = object_bundle(files, preview_budget(query))
                        catalog = bundle["catalog"]
                        if action == "api/objects":
                            return self.respond(200, catalog)
                        if query.get("revision", [catalog["revision"]])[0] != catalog["revision"]:
                            raise ValueError("Map revision changed. Reload the catalog.")
                        if action == "term-ids.bin":
                            if bundle["term_ids"] is None:
                                return self.respond(404, {"error": "No observed terms"})
                            return self.respond(200, bundle["term_ids"].tobytes(), "application/octet-stream")
                        return self.respond(200, bundle["data"].tobytes(), "application/octet-stream")
                    if action == "trajectory.json":
                        source = scene.trajectory()
                        if source is None:
                            return self.respond(404, {"error": "Trajectory unavailable"})
                        return self.respond(200, source.read_bytes(), filename=sid+"-trajectory.json")
                    if action == "final.ply":
                        return self.respond(200, files[0].read_bytes(), "application/octet-stream", filename=sid+".ply")
                self.respond(404, {"error": "Unknown review resource"})
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                self.respond(409, {"error": str(error)})

        def do_POST(self):
            if not host_allowed(self.headers.get("Host", "")) or self.headers.get("X-Scan-Token") != token:
                return self.respond(403, {"error": "Invalid host or session token"})
            path = urlsplit(self.path).path
            if re.fullmatch(r"/s/[0-9a-f]{24}/api/query", path):
                scene_http.post(self, library, path)
                return
            self.respond(405, {"error": "This map library is read-only"})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(prog="revemap review", description=__doc__)
    parser.add_argument("maps", type=Path, help="published scene or directory of extracted scenes")
    parser.add_argument("--memory", action="append", type=Path, default=[],
                        help="sealed query timeline, its directory, or parent of query directories (repeatable)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    library = Library(args.maps, args.memory)
    with ThreadingHTTPServer((args.host, args.port), review_handler(library, secrets.token_hex(24))) as server:
        url = f"http://{server.server_address[0]}:{server.server_port}/?page=records"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

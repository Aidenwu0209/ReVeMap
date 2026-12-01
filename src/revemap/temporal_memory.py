"""Read past object observations without borrowing evidence from later frames."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


SCHEMA = "revemap.object_memory.v1"


def load_memory(path, *, scene, observed_map_sha256, memory_sha256=None):
    """Validate a sealed timeline before serving it in the supplied map context."""
    path = Path(path)
    data = path.read_bytes()
    receipt = json.loads((path.parent / "result.json").read_bytes())
    actual = hashlib.sha256(data).hexdigest()
    if actual != receipt.get("memory_sha256") or (
        memory_sha256 is not None and actual != memory_sha256
    ):
        raise ValueError("Memory digest does not match its seal")
    m = json.loads(data)
    context = m.get("context", {})
    if not isinstance(context, dict):
        raise ValueError("Missing memory context")
    if (
        m.get("schema") != SCHEMA
        or not isinstance(m.get("query"), str)
        or not m["query"]
        or m.get("scene") != scene
        or receipt.get("scene") != scene
        or receipt.get("query") != m["query"]
        or not isinstance(observed_map_sha256, str)
        or len(observed_map_sha256) != 64
        or context.get("observed_map_sha256") != observed_map_sha256
    ):
        raise ValueError("Object memory belongs to another scene, map or query")
    for key in ["observed_map_sha256", "sensor_sha256", "observation_sha256"]:
        h = context.get(key)
        if (
            not isinstance(h, str)
            or len(h) != 64
            or any(c not in "0123456789abcdef" for c in h)
            or h != receipt.get(key)
        ):
            raise ValueError(f"Object memory has a different {key}")
    last_frame, last_time = -1, -1
    seen = {}
    if not isinstance(m.get("frames"), list):
        raise ValueError("Malformed memory frames")
    for row in m["frames"]:
        frame, stamp = row["frame_id"], row["timestamp_us"]
        if type(frame) is not int or frame <= last_frame:
            raise ValueError("Nonmonotonic memory frame")
        if stamp is not None:
            if type(stamp) is not int or stamp <= last_time:
                raise ValueError("Nonmonotonic sensor timestamp")
            last_time = stamp
        last_frame = frame
        ids = set()
        for update in row["updates"]:
            i, last, loc = update["track_id"], update["last_seen"], update["location"]
            if type(i) is not int or i <= 0 or i in ids:
                raise ValueError("Invalid observation track ID")
            ids.add(i)
            b = last["bbox_xyxy"]
            if (
                len(b) != 4
                or any(type(v) is not int or v < 0 for v in b)
                or b[0] >= b[2]
                or b[1] >= b[3]
            ):
                raise ValueError("Invalid historical RGB bounding box")
            if update["visibility"] == "visible_now":
                if (
                    last["frame_id"] != frame
                    or last["timestamp_us"] != stamp
                    or not row["sampled"]
                ):
                    raise ValueError(
                        "A visible observation must come from this sampled frame"
                    )
                seen[i] = last
            elif update["visibility"] != "last_seen" or seen.get(i) != last:
                raise ValueError("Historical state has no matching earlier observation")
            pos = loc["xyz_m"]
            if pos is not None and (
                len(pos) != 3
                or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in pos
                )
            ):
                raise ValueError("Invalid historical position")
    return m


def query_at(memory, *, frame_id=None, timestamp_us=None, track_id=None, recent_first=False):
    """Return all same-name tracks observed through the requested camera instant."""
    if memory.get("schema") != SCHEMA:
        raise ValueError("Unsupported object-memory schema")
    if (frame_id is None) == (timestamp_us is None):
        raise ValueError("Supply exactly one of frame_id and timestamp_us")
    by = "frame_id" if frame_id is not None else "timestamp_us"
    requested = frame_id if frame_id is not None else timestamp_us
    if type(requested) is not int or requested < 0:
        raise ValueError("Time or frame must be a nonnegative integer")
    if track_id is not None and (type(track_id) is not int or track_id < 1):
        raise ValueError("Track ID must be a positive integer")
    state = {}
    history = {}
    frame = None
    for event in memory["frames"]:
        key = event[by]
        if key is None:
            if by == "timestamp_us":
                raise ValueError(
                    "Recording lacks an ordered sensor timestamp. Query by frame."
                )
        if key > requested:
            break
        frame = event
        for changed in event["updates"]:
            i = changed["track_id"]
            if track_id is not None and i != track_id:
                continue
            state[i] = changed
            if changed["visibility"] == "visible_now":
                history.setdefault(i, []).append(changed["last_seen"])
        if key == requested:
            break
    exact = frame is not None and frame[by] == requested
    objects = []
    for i in sorted(state):
        item = deepcopy(state[i])
        seen_this_frame = exact and frame["frame_id"] == item["last_seen"]["frame_id"]
        if not seen_this_frame:
            item["visibility"] = "last_seen"
            if not exact:
                item["reason"] = "no_observation_at_requested_time"
            elif item["reason"] == "observed":
                item["reason"] = "not_reobserved"
        item["history"] = deepcopy(history[i])
        objects.append(item)
    if recent_first:
        objects.sort(key=lambda item: (-item["last_seen"]["frame_id"], item["track_id"]))
    return {
        "schema": SCHEMA,
        "scene": memory["scene"],
        "query": memory["query"],
        "as_of": {by: requested},
        "latest_processed": None
        if frame is None
        else {
            "frame_id": frame["frame_id"],
            "timestamp_us": frame["timestamp_us"],
        },
        "objects": objects,
    }


def evidence_image(memory_path, frame_id, *, scene, observed_map_sha256):
    """Return the verified original camera image for a visible or tracked past observation."""
    root = Path(memory_path).resolve().parent
    receipt = json.loads((root / "result.json").read_bytes())
    if (
        receipt.get("scene") != scene
        or receipt.get("observed_map_sha256") != observed_map_sha256
    ):
        raise ValueError("Image request does not match the selected recording")
    for item in receipt.get("memory_images", []):
        if item["frame_id"] == frame_id:
            path = (root / item["path"]).resolve()
            if (
                not path.is_relative_to(root / "observations")
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
            ):
                raise ValueError("Memory image does not match its seal")
            return path
    return None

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
    observed_frames = {}
    active_links = set()
    confirmations = {}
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
                observed_frames.setdefault(i, set()).add(frame)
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
        for edge in row.get("same_tier_left_of", []):
            left, right = edge["left"], edge["right"]
            depth = edge["depth_difference_m"]
            if (left == right or frame not in observed_frames.get(left, ())
                    or frame not in observed_frames.get(right, ())
                    or not isinstance(depth, (int, float)) or not 0 <= depth <= 8):
                raise ValueError("Same-tier relations require two visible objects and metric depth")
        for change in row.get("revisits", []):
            a, b = pair = change["earlier_track"], change["later_track"]
            if a == b or a not in seen or b not in seen:
                raise ValueError("Invalid revisit endpoints")
            if change["status"] == "withdrawn" and pair in active_links:
                active_links.remove(pair)
                continue
            if change["status"] != "confirmed" or pair in active_links:
                raise ValueError("Invalid revisit state transition")
            witnesses = change["witnesses"]
            if observed_frames[a] & observed_frames[b]:
                raise ValueError("A revisit cannot join coexisting tracks")
            if change.get("method") == "reciprocal_layout":
                if len(witnesses) != 1:
                    raise ValueError("A layout revisit requires one registered pair")
                w = witnesses[0]
                src, dst = w["earlier_frame"], w["later_frame"]
                past, current = w["earlier_anchor"], w["later_anchor"]
                if (dst != frame or dst - src < 30 or src not in observed_frames[a]
                        or dst not in observed_frames[b] or past == a or current == b
                        or src not in observed_frames.get(past, ())
                        or dst not in observed_frames.get(current, ())
                        or not ({(past, current), (current, past)} & active_links or past == current)
                        or (min(w["forward"], w["reverse"]) < 2 / 3 and "support_frame" not in w)
                        or ("support_frame" in w and (
                            w["support_frame"] >= dst or w["support_frame"] == src
                            or w["support_frame"] not in observed_frames.get(past, ())
                        ))
                        or w["pose_inliers"] < 12
                        or not all(0.5 <= w[k] <= 1 for k in ("forward", "reverse"))
                        or max(w["forward"], w["reverse"]) < 0.78
                        or w["forward"] * w["reverse"] < 0.4799):
                    raise ValueError("A layout revisit lacks registered object and neighbor evidence")
                active_links.add(pair)
                continue
            if change.get("method") in ("registered_neighborhood", "registered_surface_features"):
                if len(witnesses) != 1:
                    raise ValueError("A neighborhood revisit needs a registered frame pair")
                witness = witnesses[0]
                if witness.get("method") != change["method"]:
                    raise ValueError("Revisit witness differs from its evidence type")
                source, current = witness["earlier_frame"], witness["later_frame"]
                if (source not in observed_frames[a] or current not in observed_frames[b]
                        or source >= current or current != frame or witness.get("pose_inliers", 0) < 20):
                    raise ValueError("Neighborhood revisit refers to unobserved camera evidence")
                if change["method"] == "registered_surface_features":
                    if witness.get("object_matches", 0) < 6 or witness.get("context_matches", 0) < 10:
                        raise ValueError("Revisit lacks measured object or context features")
                    active_links.add(pair)
                    continue
                anchors = witness["neighbors"]
                left = [w["earlier_track"] for w in anchors]
                right = [w["later_track"] for w in anchors]
                if (len(anchors) != 2 or len(set([a] + left)) != 3 or len(set([b] + right)) != 3
                        or any(source not in observed_frames.get(i, set()) for i in left)
                        or any(current not in observed_frames.get(i, set()) for i in right)):
                    raise ValueError("Neighborhood revisit needs two independent observed neighbors")
                active_links.add(pair)
                continue
            if len(witnesses) != 2:
                raise ValueError("Revisit requires independent non-coincident track histories")
            earlier = [w["earlier_frame"] for w in witnesses]
            later = [w["later_frame"] for w in witnesses]
            if (abs(earlier[1] - earlier[0]) < 5 or later[1] - later[0] < 5
                    or later[1] != frame or any(x >= y for x, y in zip(earlier, later))
                    or not set(earlier) <= observed_frames[a] or not set(later) <= observed_frames[b]):
                raise ValueError("Revisit witnesses must be recorded by this frame")
            active_links.add(pair)
        recalls = row.get("surface_recall", [])
        recovered = {v["track_id"] for v in recalls}
        if len(recovered) != len(recalls):
            raise ValueError("Duplicate recalled track")
        for v in recalls:
            i = v["track_id"]
            f = v["source_frames"]
            anchors = set(v["neighbor_tracks"])
            h, w = v["shape"]
            cells = v["cells"]
            if (
                v["frame_id"] != frame or i not in seen or frame - max(observed_frames[i]) < 30
                or len(f) != 2 or abs(f[0] - f[1]) < 5 or not set(f) <= observed_frames[i]
                or len(anchors) < 2 or any(frame not in observed_frames.get(t, ()) for t in anchors)
                or not anchors <= {t for pair in active_links for t in pair}
                or len(v["pose_inliers"]) != 2 or min(v["pose_inliers"]) < 18
                or not 0.55 <= v["agreement"] <= 1
                or v["stride"] != 4 or min(h, w) < 1 or not cells
                or cells != sorted(set(cells)) or cells[0] < 0 or cells[-1] >= h * w
                or not set(v["left_of"]) <= recovered - {i}
            ):
                raise ValueError("Invalid current-frame surface recall")
        for change in row.get("revisits", []):
            pair = change["earlier_track"], change["later_track"]
            if change["status"] == "confirmed":
                confirmations[pair] = frame
            else:
                confirmations.pop(pair, None)
        _check_parts(row, observed_frames, confirmations, recovered)
    return m


def _check_parts(row, history, confirmed, recalled):
    """A group detection can contain a recalled object without becoming its new ID."""
    from itertools import combinations

    parts = row.get("part_recall", [])
    if not parts:
        return
    now = row["frame_id"]
    live = {i for i, frames in history.items() if now in frames}
    used, occupied = set(), set()
    for part in parts:
        group, witnesses = part["group_track"], part["witnesses"]
        h, w = part["shape"]
        cells = part["cells"]
        if (
            group not in live or group in used or any(group in p for p in confirmed)
            or now != part["frame_id"] or len(witnesses) < 2
            or part["stride"] != 4 or min(h, w) < 1 or len(cells) < 32
            or cells != sorted(set(cells)) or cells[0] < 0 or cells[-1] >= h * w
            or occupied.intersection(cells)
            or not set(part["left_of"] + part["right_of"]) <= live - {group}
            or set(part["left_of"]) & set(part["right_of"])
        ):
            raise ValueError("Invalid partial recall region")
        occupied.update(cells)
        used.add(group)
        neighbors = []
        for ev in witnesses:
            src, mid = ev["track_id"], ev["prior_return_track"]
            at, prior = ev["source_frame"], ev["confirmed_frame"]
            anchors = ev["anchors"]
            targets = {b for a, b in anchors}
            if (
                {src, mid} & (used | live | recalled)
                or confirmed.get((src, mid)) != prior
                or not at < prior <= now - 5 or at not in history.get(src, ())
                or max(history[src]) > now - 30 or prior not in history.get(mid, ())
                or ev["pose_inliers"] < 12 or not 65 <= ev["contrast"] <= 442
                or len({a for a, b in anchors}) < 2 or len(targets) < 2
                or not targets <= live - {group}
                or any(a in (src, mid) or at not in history.get(a, ()) or
                       ((a, b) not in confirmed and (b, a) not in confirmed)
                       for a, b in anchors)
            ):
                raise ValueError("Partial recall lacks observed anchors or a prior return")
            neighbors.append(targets)
            used.update((src, mid))
        if not set.intersection(*neighbors) or any(
            abs(a["source_frame"] - b["source_frame"]) < 5
            or abs(a["confirmed_frame"] - b["confirmed_frame"]) < 5
            or history[a["track_id"]] & history[b["track_id"]]
            or history[a["prior_return_track"]] & history[b["prior_return_track"]]
            for a, b in combinations(witnesses, 2)
        ):
            raise ValueError("Incompatible partial recall witnesses")


def query_at(memory, *, frame_id=None, timestamp_us=None, track_id=None, recent_first=False,
             evidence_limit=0):
    """Return same-name tracks through this instant and optional historical RGB-D views.

    Historical inferences are evidence for their own frame only. They do not
    update last_seen, return a new live location, or extend an expired link.
    """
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
    if type(evidence_limit) is not int or evidence_limit < 0:
        raise ValueError("evidence_limit must be a nonnegative integer")
    state = {}
    history = {}
    observed = {}
    links = {}
    frame = None
    latest_edges = {}
    views = {}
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
            if changed["visibility"] == "visible_now":
                observed[i] = changed["last_seen"]
            if track_id is not None and i != track_id:
                continue
            state[i] = changed
            if changed["visibility"] == "visible_now":
                history.setdefault(i, []).append(changed["last_seen"])
        for edge in event.get("same_tier_left_of", []):
            for side, other, relation in (("left", "right", "left_of"), ("right", "left", "right_of")):
                i = edge[side]
                if track_id is not None and i != track_id:
                    continue
                if i not in latest_edges or latest_edges[i][0] != event["frame_id"]:
                    latest_edges[i] = (event["frame_id"], [])
                latest_edges[i][1].append(dict(
                    relation=relation, other_track_id=edge[other],
                    depth_difference_m=edge["depth_difference_m"],
                ))
        for change in event.get("revisits", []):
            pair = change["earlier_track"], change["later_track"]
            if change["status"] == "confirmed":
                links[pair] = (event["frame_id"], change["witnesses"])
            else:
                links.pop(pair, None)
        if evidence_limit:
            def remember(i, kind, detail, source=event):
                if track_id is not None and track_id != i:
                    return
                views.setdefault(i, []).append({
                    "frame_id": source["frame_id"], "timestamp_us": source["timestamp_us"],
                    "kind": kind, "evidence": detail,
                })

            for update in event["updates"]:
                if update["visibility"] != "visible_now":
                    continue
                i = update["track_id"]
                at, edges = latest_edges.get(i, (None, []))
                remember(i, "observation", {
                    "observation": update["last_seen"],
                    "camera_relative_edges": edges if at == event["frame_id"] else [],
                })
            for item in event.get("surface_recall", []):
                remember(item["track_id"], "surface_recall", item)
            for item in event.get("part_recall", []):
                for witness in item["witnesses"]:
                    remember(witness["track_id"], "part_recall", item)
        if key == requested:
            break
    exact = frame is not None and frame[by] == requested
    recalls = {v["track_id"]: v for v in frame.get("surface_recall", [])} if exact else {}
    parts = {
        witness["track_id"]: part
        for part in frame.get("part_recall", [])
        for witness in part["witnesses"]
    } if exact else {}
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
        if i in recalls:
            item["surface_recall"] = deepcopy(recalls[i])
        if i in parts:
            item["part_recall"] = deepcopy(parts[i])
        if evidence_limit:
            item["memory_views"] = _select_views(views.get(i, []), evidence_limit)
        if i in latest_edges:
            at, edges = latest_edges[i]
            item["last_same_tier_relations"] = dict(
                observed_frame=at, camera_relative=True,
                current=bool(exact and frame["frame_id"] == at), edges=edges,
            )
        for (prior, later), (confirmed, witnesses) in links.items():
            if i == prior or i == later:
                linked = prior if i == later else later
                item.setdefault("revisit_evidence", []).append(dict(
                    linked_track_id=linked, confirmed_frame=confirmed,
                    linked_last_seen=deepcopy(observed[linked]), witnesses=deepcopy(witnesses),
                ))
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


def _select_views(rows, limit):
    """Retain recent evidence and complementary views of the same object."""
    if not rows:
        return []
    choices = [rows[-1]]
    pool = rows[:-1]
    neighbors = set()
    epochs = set()
    while pool and len(choices) < limit:
        last = choices[-1]["evidence"]
        neighbors.update(e["other_track_id"] for e in last.get("camera_relative_edges", ()))
        epochs.add(last.get("observation", {}).get("coordinate_frame"))

        def rank(r):
            info = r["evidence"]
            obs = info.get("observation", {})
            support = {e["other_track_id"] for e in info.get("camera_relative_edges", ())}
            return (
                bool(obs), len(support - neighbors),
                obs.get("coordinate_frame") not in epochs,
                obs.get("depth_coverage") or 0, obs.get("score") or 0, r["frame_id"],
            )

        best = max(pool, key=rank)
        choices.append(best)
        pool.remove(best)
    return deepcopy(choices)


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

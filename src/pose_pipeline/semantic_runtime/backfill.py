"""Associate observed crop names with measured instances without relabeling points."""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import event, read, write

MIN_PROJECTED_POINTS = 30
MIN_INSTANCE_SHARE = 0.65
MIN_SUPPORT_FRAMES = 2
ASSIGNMENT_SCOPE = (
    "multiview naming metadata; original semantic_id retained, "
    "no new SAM3 text grounding or geometry change"
)


def _crop_evidence(arm, instances):
    """Match each crop to its most frequent positive instance in projection order."""
    import numpy as np

    evidence = defaultdict(list)
    rejected = []
    for path in sorted((arm / "semantic/vlm").glob("response_*.json")):
        response = read(path)
        for crop in response["crops"]:
            projection = arm / "fused" / f"projection_{crop['frame_id']:06}.npz"
            with np.load(projection) as frame:
                points = frame["point_ids"][frame["mask_ids"] == crop["mask_id"]]

            # Background contributes to the denominator but cannot own a crop.
            counts = Counter(int(i) for i in instances[points] if i > 0)
            if not counts:
                continue
            owner, count = counts.most_common(1)[0]
            share = count / len(points)
            record = {
                **crop,
                "candidate_instance_id": owner,
                "projected_instance_share": share,
                "visible_points": len(points),
                "model_completed_at": response["completed_at"],
            }
            if (
                count >= MIN_PROJECTED_POINTS
                and share >= MIN_INSTANCE_SHARE
                and crop["label"] != "unknown"
            ):
                evidence[owner].append(record)
            else:
                rejected.append(record)
    return evidence, rejected


def _vote_name(evidence):
    """Count a label once per frame and abstain if the leaders tie."""
    frames = defaultdict(set)
    for crop in evidence:
        frames[crop["label"]].add(crop["frame_id"])
    ranked = sorted(frames, key=lambda label: (-len(frames[label]), label))
    if not ranked:
        return "unknown", []
    winner = ranked[0]
    support = len(frames[winner])
    if support < MIN_SUPPORT_FRAMES or (
        len(ranked) > 1 and support == len(frames[ranked[1]])
    ):
        return "unknown", []
    return winner, sorted(frames[winner])


def _instance_names(instances, semantic, evidence):
    """Retain every positive instance and its point-majority semantic class."""
    import numpy as np

    objects = []
    for owner in sorted(int(i) for i in np.unique(instances) if i > 0):
        crops = evidence.get(owner, [])
        name, support = _vote_name(crops)
        selected = instances == owner
        classes, counts = np.unique(semantic[selected], return_counts=True)
        objects.append(
            {
                "instance_id": owner,
                "semantic_id": int(classes[counts.argmax()]),
                "point_count": int(np.sum(selected)),
                "vlm_name": name,
                "support_frames": support,
                "evidence": crops,
                "assignment_scope": ASSIGNMENT_SCOPE,
            }
        )
    return objects


def main(args):
    import numpy as np

    arm = Path(args.arm_root)
    start = time.monotonic()
    event(arm, "name_backfill_start")
    fused = arm / "fused"
    with np.load(fused / "map_labels.npz") as labels:
        instances = labels["instance"]
        semantic = labels["semantic"]
    evidence, rejected = _crop_evidence(arm, instances)
    objects = _instance_names(instances, semantic, evidence)

    write(fused / "instance_names.json", objects)
    write(fused / "NAME_REJECTIONS.json", rejected)
    named = sum(obj["vlm_name"] != "unknown" for obj in objects)
    write(
        fused / "NAME_COMPLETE.json",
        {
            "seconds": time.monotonic() - start,
            "completed_at": time.monotonic(),
            "named_instances": named,
            "total_instances": len(objects),
        },
    )
    event(arm, "name_backfill_complete", named=named)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-root", required=True)
    main(parser.parse_args())

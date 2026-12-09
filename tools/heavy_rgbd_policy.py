"""Review open words and extend existing object IDs on observed, connected RGB-D surfaces."""

import numpy as np
from heavy_rgbd_anchors import anchored_model, class_properties, original_words
from heavy_rgbd_association import compatible_owner, extend
from heavy_rgbd_camera import WEAK


def preserve_last_occurrence(old, proposed, vocabulary_size):
    edited = old != proposed
    original_count = np.bincount(old, minlength=vocabulary_size)
    displaced = np.bincount(old[edited], minlength=vocabulary_size)
    remove = displaced[old] >= original_count[old]
    proposed[remove] = old[remove]
    return proposed


def reviewed_labels(
    vertices, classes, native, general, indoor, anchors, indoor_classes
):
    original = vertices["semantic_id"]
    owners = vertices["instance_id"]
    cell = general["inverse"]
    size = max(map(int, classes)) + 1
    words = [classes.get(str(i), "").casefold().strip() for i in range(size)]
    properties = class_properties(classes, native.values())

    def normalize(word):
        return (
            word.casefold()
            .strip()
            .replace("shower curtain", "showercurtain")
            .replace("refridgerator", "refrigerator")
        )

    core = {normalize(word) for word in indoor_classes.values()} | WEAK
    protected = np.array([normalize(s) not in core for s in words])[original]
    protected |= vertices["grounded_name_id"] > 0
    source = original_words(vertices, classes, native)
    original_source = (source >= 0) & (source == original)

    local, tree = anchors["local"], anchors["tree"]
    local_ok = (anchors["neighbors"] >= 4) & (anchors["purity"] >= 0.79)
    tree_ok = (anchors["strength"] >= 0.65) & (anchors["margin"] >= 0.32)
    indoor_ok = (
        (indoor["votes"] >= 1) & (indoor["share"] >= 0.70) & (indoor["prob"] >= 0.58)
    )
    general_ok = (
        (general["votes"] >= 1) & (general["share"] >= 0.73) & (general["prob"] >= 0.61)
    )
    strong_indoor = (
        (indoor["votes"] >= 2) & (indoor["share"] >= 0.84) & (indoor["prob"] >= 0.73)
    )
    first = np.where(indoor_ok, indoor["term"], np.where(local_ok, local, tree))
    generic = np.array([s in ("otherfurniture", "other furniture") for s in words])
    opening = np.array(
        [
            s in ("door", "window", "curtain", "showercurtain", "shower curtain")
            for s in words
        ]
    )
    floor = np.array([s == "floor" for s in words])
    wall = np.array([s == "wall" for s in words])
    foreground = (
        (owners > 0) & ~properties["struct"][original] & ~properties["weak"][original]
    )
    best = np.zeros(len(vertices), "f4")
    result = original.copy()
    for candidate in (first, local, tree):
        domain_view = (candidate == indoor["term"]) & indoor_ok
        general_view = (candidate == general["term"]) & general_ok
        local_agrees = (candidate == local) & local_ok
        forest_agrees = (candidate == tree) & tree_ok
        evidence = domain_view.astype("f4") * 1.4 + general_view.astype("f4") * 0.8
        evidence += local_agrees.astype("f4") * 1.25 + forest_agrees.astype("f4") * 0.9
        new = candidate[cell]
        native_matches = (source >= 0) & (source == new)
        score = evidence[cell] + native_matches * 1.35
        visual = (domain_view | general_view)[cell]
        geometry = (local_agrees | forest_agrees)[cell]
        strong_local = (
            (candidate == local)
            & (anchors["neighbors"] >= 5)
            & (anchors["purity"] >= 0.87)
        )
        strong_forest = (
            (candidate == tree)
            & (anchors["strength"] >= 0.77)
            & (anchors["margin"] >= 0.48)
        )
        accept = (local_agrees & forest_agrees)[cell] & (visual | native_matches)
        accept |= (strong_local & strong_forest)[cell] & ~original_source
        accept |= native_matches & (domain_view & general_view)[cell]
        accept |= properties["weak"][original] & (visual | geometry) & (score >= 2.05)
        accept &= (new != original) & ~protected
        accept &= ~(generic[original] & properties["struct"][new]) | (
            native_matches
            & (domain_view & general_view & (local_agrees | forest_agrees))[cell]
        )
        accept &= ~opening[original] | (
            opening[new]
            & native_matches
            & (strong_indoor & general_view & local_agrees)[cell]
        )
        accept &= ~opening[new] | (
            (strong_indoor & local_agrees)[cell]
            | (native_matches & (domain_view | general_view)[cell])
        )
        accept &= ~(foreground & properties["struct"][new]) | (
            native_matches & local_agrees[cell] & (domain_view & forest_agrees)[cell]
        )
        cross_plane = (floor[original] & wall[new]) | (wall[original] & floor[new])
        plane = np.where(
            floor[new], anchors["floor_plane"][cell], anchors["wall_plane"][cell]
        )
        accept &= ~cross_plane | native_matches | plane
        take = accept & (score > best)
        result[take] = new[take]
        best[take] = score[take]
    result = preserve_last_occurrence(original, result, size)
    return preserve_last_occurrence(
        original, compatible_owner(vertices, classes, result), size
    )


def review(
    vertices, classes, native, general, indoor, indoor_classes, cut, anchors=None
):
    """Return display labels and physical owners, with all existing open words and positive IDs protected."""
    if anchors is None:
        anchors = anchored_model(vertices, classes, native, general)
    words = reviewed_labels(
        vertices, classes, native, general, indoor, anchors, indoor_classes
    )
    owners = extend(vertices, words, classes, general, cut)
    native_names = {word.strip().casefold() for word in native.values()}
    open_word = np.array(
        [
            classes.get(str(k), "").strip().casefold() not in native_names | WEAK
            for k in range(max(map(int, classes)) + 1)
        ]
    )
    original = vertices["semantic_id"]
    keep = open_word[original] & (words != original)
    words[keep] = original[keep]
    owners[keep] = vertices["instance_id"][keep]
    return words, owners

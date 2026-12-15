"""Fuse independent proposals on the same authenticated RGB-D map."""

import numpy as np
from consensus_instance_review import PROTECTED
from owner_mask_core import off_plane


def compose(
    vertices, classes, measured, positions, links, mask, interior, *, other_mask=None
):
    """Accept disjoint edits only. Resolve attached points against final physical IDs."""
    names = vertices["semantic_id"]
    ids = vertices["instance_id"]
    mv, mi = mask
    labels = names.copy()
    owners = ids.copy()
    if not all(a.shape == ids.shape for a in [links, mv, mi, interior]):
        raise ValueError("Incompatible maps")
    if not 0 < measured <= len(names):
        raise ValueError("Invalid measurement boundary")
    writable = vertices["grounded_name_id"] <= 0
    devices = np.isin(
        names,
        [
            int(k)
            for k, v in classes.items()
            if v.casefold().strip() in PROTECTED | {"mouse", "display"}
        ],
    )
    locked = np.unique(ids[devices | ~writable])
    locked = locked[locked > 0]
    link = (ids != links) & writable & ~np.isin(ids, locked) & ~np.isin(links, locked)
    if np.any(link & ((ids <= 0) | (links <= 0))):
        raise ValueError("Invalid change of owner")
    agreed = (ids <= 0) & (mi > 0) & writable & ~devices & ~np.isin(mi, locked)
    if other_mask is not None:
        agreed &= (other_mask[0] == mv) & (other_mask[1] == mi)
    agreed[measured:] = False
    agrees = agreed[:measured]
    test = np.where(agrees & (mv[:measured] != names[:measured]), mv[:measured], 0)
    outside = off_plane(
        vertices[:measured], positions, test, classes, proposed_ids=mi[:measured]
    )
    agrees &= outside | (mv[:measured] == names[:measured])
    repair = (
        (ids > 0)
        & (interior != names)
        & writable
        & ~devices
        & ~np.isin(ids, locked)
        & ~link
    )
    repair[measured:] = False
    labels[repair] = interior[repair]
    labels[agreed] = mv[agreed]
    owners[agreed] = mi[agreed]
    labels_changed = labels != names
    eligible = np.unique(np.column_stack((names[link], ids[link], links[link])), axis=0)
    for word, old, new in eligible:
        original = (names == word) & (ids == old)
        if not np.all(links[original] == new) or not np.any(
            (ids == new) & (names == word) & ~link
        ):
            raise ValueError("Incomplete or cyclic fragment")
        owners[(labels == word) & (owners == old)] = new
    if np.any((~writable | devices) & (labels_changed | (owners != ids))):
        raise ValueError("Protected vertex changed")
    if not np.isin(labels[labels_changed], np.unique(names)).all():
        raise ValueError("Proposals must use words in the map")
    return (
        labels,
        owners,
        {
            "links": int(link.sum()),
            "attached": int(agreed.sum()),
            "filled": int((agreed & labels_changed).sum()),
            "repaired": int(repair.sum()),
        },
    )

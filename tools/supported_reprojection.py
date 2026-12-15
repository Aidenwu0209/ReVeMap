"""Use a second, verified RGB-D pose to query measured gaps without changing the map."""

import numpy as np


def complete_view(base, candidate, distance, z, depth, rgb, colors, *, eligible=None):
    """Return vertex indices, preserving every previously visible pixel."""
    if any(
        x.shape != base.shape for x in (candidate, distance, z, depth)
    ) or rgb.shape != base.shape + (3,):
        raise ValueError("All reprojections must refer to the same camera raster")
    result = base.copy()
    usable = (
        (base < 0)
        & (candidate >= 0)
        & (distance <= 1.5)
        & (depth > 0.18)
        & (depth < 6)
        & (np.abs(z - depth) <= 0.018 + 0.002 * depth)
    )
    if eligible is not None:
        usable &= eligible
    rows, cols = np.where(usable)
    index = candidate[rows, cols]
    agree = (
        np.abs(rgb[rows, cols].astype("i2") - colors[index].astype("i2")).sum(1) <= 78
    )
    result[rows[agree], cols[agree]] = index[agree]
    return result

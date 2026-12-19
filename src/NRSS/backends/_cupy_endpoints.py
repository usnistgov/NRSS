"""Collect a signed-safe Fourier endpoint union from bounded geometry tiles."""

import numpy as np


def collect_endpoints(xp, sentinel, blocks, *, maximum_visits):
    """Return sorted unique IDs. Blocks can contain the reserved sentinel ID."""
    # Eight-byte IDs plus local sort, merged input, unique output and masks.
    # Compare a conservative bound against the Boolean map alone.
    if maximum_visits * 48 >= sentinel:
        selected = xp.zeros(sentinel + 1, dtype=xp.bool_)
        for block in blocks:
            selected[block] = True
        return xp.flatnonzero(selected[:-1])

    levels = []
    for block in blocks:
        ids = xp.unique(block[block < sentinel])
        if not ids.size:
            continue
        level = 0
        while level < len(levels) and levels[level] is not None:
            previous = levels[level]
            levels[level] = None
            ids = xp.unique(xp.concatenate((previous, ids)))
            level += 1
        if level == len(levels):
            levels.append(ids)
        else:
            levels[level] = ids
    result = xp.empty(0, dtype=np.int64)
    for level, ids in enumerate(levels):
        if ids is not None:
            levels[level] = None
            result = xp.unique(xp.concatenate((result, ids))) if result.size else ids
    return result

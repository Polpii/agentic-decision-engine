"""Named, independent random streams derived from one seed."""

from __future__ import annotations

import zlib

import numpy as np


def stream(seed: int, *labels: str | int) -> np.random.Generator:
    """Return a generator that depends only on ``seed`` and ``labels``.

    Components never share a generator, so adding a draw in one cannot change another.
    """
    parts = [zlib.crc32(x.encode()) if isinstance(x, str) else int(x) for x in labels]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *parts])))

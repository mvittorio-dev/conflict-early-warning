"""Synthetic PRIO-GRID-like conflict panel with contagion, persistence and structural risk."""
import numpy as np
import pandas as pd
from scipy import ndimage


def make_conflict_panel(n=30, months=96, seed=0):
    rng = np.random.default_rng(seed)
    pop = ndimage.gaussian_filter(rng.normal(size=(n, n)), 3); pop = (pop - pop.mean()) / pop.std()
    border = np.minimum.reduce([np.arange(n)[:, None] + 0 * np.arange(n), n - 1 - np.arange(n)[:, None] + 0 * np.arange(n)])
    mountains = ndimage.gaussian_filter(rng.normal(size=(n, n)), 4) > 0.3
    base = -4.0 + 0.6 * pop + 0.8 * mountains - 0.04 * border
    ev = np.zeros((months, n, n))
    hist = np.zeros((n, n))
    kern = np.ones((3, 3)); kern[1, 1] = 0
    for t in range(months):
        prev = ev[t - 1] if t else np.zeros((n, n))
        nb = ndimage.convolve((prev > 0).astype(float), kern, mode="constant")
        lam = np.exp(base + 1.6 * np.log1p(prev) + 0.55 * nb + 0.15 * np.log1p(hist))
        ev[t] = rng.poisson(np.minimum(lam, 50))
        hist = 0.9 * hist + ev[t]
    rr, cc = np.indices((n, n))
    rows = []
    for t in range(months):
        rows.append(pd.DataFrame({"cell": (rr * n + cc).ravel(), "row": rr.ravel(), "col": cc.ravel(),
                                  "month": t, "events": ev[t].ravel(), "pop_z": pop.ravel(),
                                  "mountains": mountains.ravel().astype(int),
                                  "dist_border": border.ravel()}))
    return pd.concat(rows, ignore_index=True)

"""Feature engineering on a (cell, month) event panel.

Input: DataFrame with columns ``cell, row, col, month`` (int index) and ``events``
(e.g. ACLED event counts or UCDP-GED fatalities aggregated to PRIO-GRID 0.5° cells),
plus any static covariates. All features at month t use information up to t only.
"""
import numpy as np
import pandas as pd


def _spatial_lag(panel, col, radius=1):
    """Sum of ``col`` in the queen neighbourhood (excluding the cell itself)."""
    grid = panel.pivot_table(index=["month", "row"], columns="col", values=col, fill_value=0)
    months = panel["month"].unique()
    out = []
    for m in months:
        g = grid.loc[m]
        a = g.to_numpy()
        pad = np.pad(a, radius)
        s = sum(np.roll(np.roll(pad, dr, 0), dc, 1)[radius:-radius, radius:-radius]
                for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)) - a
        df = pd.DataFrame(s, index=g.index, columns=g.columns).stack().rename("v").reset_index()
        df["month"] = m
        out.append(df)
    lag = pd.concat(out)
    return panel.merge(lag, on=["month", "row", "col"], how="left")["v"].fillna(0).to_numpy()


def build_panel_features(panel, horizon=1, threshold=1, static_cols=()):
    """Return (features DataFrame, target Series). Target: events ≥ ``threshold`` at t + horizon."""
    p = panel.sort_values(["cell", "month"]).reset_index(drop=True).copy()
    g = p.groupby("cell")["events"]
    p["ev_t"] = p["events"]
    p["ev_3m"] = g.transform(lambda s: s.rolling(3, min_periods=1).sum())
    p["ev_12m"] = g.transform(lambda s: s.rolling(12, min_periods=1).sum())
    p["any_12m"] = (p["ev_12m"] > 0).astype(int)
    # months since last event, capped, then exponential decay (Hegre et al., ViEWS)
    last = p["month"].where(p["events"] > 0).groupby(p["cell"]).ffill()
    p["months_since"] = (p["month"] - last).fillna(120).clip(upper=120)
    p["decay_since"] = 0.5 ** (p["months_since"] / 6)
    p["nb_ev_t"] = _spatial_lag(p, "events")
    p["nb_ev_3m"] = p.groupby("cell")["nb_ev_t"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    p["trend_3v12"] = p["ev_3m"] / 3 - p["ev_12m"] / 12
    p["target"] = (p.groupby("cell")["events"].shift(-horizon) >= threshold).astype(float)
    p.loc[p.groupby("cell")["events"].shift(-horizon).isna(), "target"] = np.nan
    feats = ["ev_t", "ev_3m", "ev_12m", "any_12m", "months_since", "decay_since",
             "nb_ev_t", "nb_ev_3m", "trend_3v12", *static_cols]
    return p[["cell", "row", "col", "month"] + feats], p["target"]

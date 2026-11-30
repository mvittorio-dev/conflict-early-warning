import numpy as np
from cew import build_panel_features, make_conflict_panel, rolling_origin_evaluate

PANEL = make_conflict_panel(15, 48, seed=1)


def test_features_use_only_past():
    X, y = build_panel_features(PANEL)
    c = X[X.cell == X.cell.iloc[0]].sort_values("month")
    ev = PANEL[PANEL.cell == X.cell.iloc[0]].sort_values("month")["events"].to_numpy()
    assert np.allclose(c["ev_3m"].to_numpy()[5], ev[3:6].sum())
    assert y.isna().sum() == PANEL.cell.nunique()  # last month has no target


def test_neighbour_lag():
    p = PANEL[PANEL.month < 2].copy(); p["events"] = 0
    p.loc[(p.month == 1) & (p.row == 5) & (p.col == 5), "events"] = 3
    X, _ = build_panel_features(p)
    nb = X[(X.month == 1)].set_index(["row", "col"])["nb_ev_t"]
    assert nb[(4, 4)] == 3 and nb[(5, 5)] == 0 and nb[(7, 7)] == 0


def test_model_beats_persistence_on_onsets():
    X, y = build_panel_features(PANEL, static_cols=["pop_z", "mountains", "dist_border"])
    feats = [c for c in X.columns if c not in ("cell", "row", "col", "month")]
    s, P = rolling_origin_evaluate(X, y, feats, first_test_month=30, step=6)
    assert s.loc[("all cells", "model"), "auc"] > s.loc[("all cells", "persist"), "auc"]
    assert s.loc[("all cells", "model"), "brier"] < 0.25
    assert P.month.min() >= 30

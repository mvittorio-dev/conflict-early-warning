"""End-to-end run on the Horn of Africa example: data, features, rolling-origin forecasts."""
from __future__ import annotations

from .datasets import STATIC_COLS, load_horn_of_africa
from .features import build_panel_features
from .validation import rolling_origin_evaluate

ID_COLS = ("cell", "row", "col", "month")


def horn_forecasts(quick=False, data_dir=None, horizon=1):
    """Forecast UCDP GED events one month ahead for every cell and test month.

    Full run: train from January 2008, forecast every month from January 2014 to December
    2019 (refitting every 6 months). ``quick=True`` forecasts only 2019 and refits once (CI).
    Returns a dict with the loaded data plus ``X`` (features), ``summary`` (metrics) and
    ``P`` (out-of-sample predictions).
    """
    d = load_horn_of_africa(data_dir)
    X, y = build_panel_features(d["panel"], horizon=horizon, static_cols=STATIC_COLS)
    feats = [c for c in X.columns if c not in ID_COLS]
    # Forecasts made at month 71 (December 2013) are the first test forecasts: for January 2014.
    first, step = (131, 12) if quick else (71, 6)
    summary, P = rolling_origin_evaluate(X, y, feats, first_test_month=first, step=step,
                                         horizon=horizon)
    d.update(X=X, y=y, features=feats, summary=summary, P=P)
    return d

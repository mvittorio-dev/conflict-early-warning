"""Rolling-origin (expanding-window) evaluation with calibration and onset metrics.

Two things make conflict forecasting evaluations misleading:
1. Random splits leak the future. We only ever train on months < test month.
2. Persistence ("it will happen where it happened last month") is a strong
   baseline. We report skill separately for *onsets*: cells with no events in
   the previous 12 months, which is where early warning adds value.

Two baselines are scored next to the model:

* ``persist``: 1 if the cell had an event this month, else 0.
* ``hist12``: share of the last 12 months with at least one event (0, 1/12, ..., 1).
  A ranked version of persistence; it needs no model and is hard to beat.
"""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _metrics(y, p):
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "ap": np.nan, "brier": np.nan, "n_pos": int(y.sum())}
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "n_pos": int(y.sum())}


def rolling_origin_evaluate(X, y, feature_cols, first_test_month, step=6, horizon=1, model=None,
                            calibrate=True):
    """Train on all months < m, predict months [m, m+step). Returns (summary DataFrame,
    out-of-sample predictions DataFrame with the baselines).

    In the predictions, ``month`` is the month the forecast is made with (data up to and
    including it) and ``target_month`` the month it is about; ``y`` is the outcome there.
    """
    model = model or HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                     l2_regularization=1.0, random_state=0)
    ok = y.notna()
    X, y = X[ok], y[ok].astype(int)
    preds = []
    last = X["month"].max()
    for m in range(first_test_month, last + 1, step):
        # A row at month t has a target at t+h. At forecast time m only targets up to
        # month m are observed, so training rows must satisfy t + h <= m.
        tr = X["month"] <= m - horizon
        te = X["month"].between(m, m + step - 1)
        if te.sum() == 0:
            continue
        # Shuffled folds: the panel is sorted by cell, so unshuffled folds would hold out
        # whole blocks of cells and leave the calibrator with a poorly fitted model.
        # Folds only ever split the training months, so this does not leak the future.
        folds = StratifiedKFold(3, shuffle=True, random_state=0)
        mdl = CalibratedClassifierCV(model, method="isotonic", cv=folds) if calibrate else model
        mdl.fit(X.loc[tr, feature_cols], y[tr])
        p = mdl.predict_proba(X.loc[te, feature_cols])[:, 1]
        preds.append(pd.DataFrame({"cell": X.loc[te, "cell"], "month": X.loc[te, "month"],
                                   "target_month": X.loc[te, "month"] + horizon, "y": y[te], "p_model": p,
                                   "p_persist": (X.loc[te, "ev_t"] > 0).astype(float),
                                   "p_hist12": (X.loc[te, "active_months_12m"] / 12
                                                if "active_months_12m" in X else np.nan),
                                   "onset": X.loc[te, "any_12m"] == 0}))
    P = pd.concat(preds)
    rows = []
    for subset, mask in [("all cells", np.ones(len(P), bool)), ("onsets only", P["onset"].to_numpy())]:
        for name in ("p_model", "p_persist", "p_hist12"):
            if P[name].isna().all():
                continue
            r = _metrics(P.loc[mask, "y"].to_numpy(), P.loc[mask, name].to_numpy())
            r.update(subset=subset, model=name.replace("p_", "")); rows.append(r)
    return pd.DataFrame(rows).set_index(["subset", "model"]), P

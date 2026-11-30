"""Demo: conflict early warning on a synthetic PRIO-GRID-style panel.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

from cew import build_panel_features, make_conflict_panel, rolling_origin_evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

n, months = (18, 60) if args.quick else (30, 96)
panel = make_conflict_panel(n, months, seed=4)
static = ["pop_z", "mountains", "dist_border"]
X, y = build_panel_features(panel, horizon=1, static_cols=static)
feats = [c for c in X.columns if c not in ("cell", "row", "col", "month")]
summary, P = rolling_origin_evaluate(X, y, feats, first_test_month=months // 2, step=6)
print(summary.round(3).to_string())

last = P[P.month == P.month.max()]
risk = np.full((n, n), np.nan); risk.flat[last.cell.to_numpy()] = last.p_model.to_numpy()
obs = np.zeros((n, n)); obs.flat[last.cell.to_numpy()] = last.y.to_numpy()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
h = ax[0].imshow(risk, cmap="Reds", vmin=0, vmax=1); fig.colorbar(h, ax=ax[0]); ax[0].set_title("Forecast P(event next month)")
ax[1].imshow(obs, cmap="Greys"); ax[1].set_title("Observed next month")
for a in ax[:2]: a.axis("off")
fy, fx = calibration_curve(P.y, P.p_model, n_bins=10, strategy="quantile")
ax[2].plot(fx, fy, "o-", label="model (isotonic-calibrated)"); ax[2].plot([0, 1], [0, 1], "k:")
ax[2].set_xlabel("forecast probability"); ax[2].set_ylabel("observed frequency"); ax[2].legend(); ax[2].set_title("Reliability")
fig.tight_layout(); fig.savefig(out / "conflict_early_warning.png", dpi=120)
print("saved", out / "conflict_early_warning.png")

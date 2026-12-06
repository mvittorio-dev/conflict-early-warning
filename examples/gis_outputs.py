"""Write the forecasts as PRIO-GRID-style GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic panel on 0.5° cells, placed at made-up coordinates, EPSG:4326):
  forecast.tif        bands: p_event_next_month, observed, events_last_12m
  forecast_cells.gpkg one polygon per cell with the forecast, the outcome and the static covariates
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

from cew import build_panel_features, make_conflict_panel, rolling_origin_evaluate
from cew.geoout import cells, grid_transform, write_geotiff, write_vector

LON0, LAT1, RES = 30.0, 15.0, 0.5
n, months = (18, 60) if args.quick else (30, 96)
panel = make_conflict_panel(n, months, seed=4)
X, y = build_panel_features(panel, horizon=1, static_cols=["pop_z", "mountains", "dist_border"])
feats = [c for c in X.columns if c not in ("cell", "row", "col", "month")]
_, P = rolling_origin_evaluate(X, y, feats, first_test_month=months // 2, step=6)
last = P[P.month == P.month.max()]
risk = np.full((n, n), np.nan); risk.flat[last.cell.to_numpy()] = last.p_model.to_numpy()
obs = np.zeros((n, n)); obs.flat[last.cell.to_numpy()] = last.y.to_numpy()
recent = panel[panel.month > panel.month.max() - 12].groupby("cell").events.sum()
hist = np.zeros((n, n)); hist.flat[recent.index.to_numpy()] = recent.to_numpy()

T = grid_transform(LON0, LAT1, RES)
write_geotiff(OUT / "forecast.tif", np.stack([risk, obs, hist]).astype("float32"), T, "EPSG:4326",
              band_names=["p_event_next_month", "observed", "events_last_12m"], nodata=np.nan, tags=TAGS)
static = panel[panel.month == 0][["cell", "pop_z", "mountains", "dist_border"]]
tab = last[["cell", "p_model", "y"]].merge(static, on="cell").assign(row=lambda d: d.cell // n, col=lambda d: d.cell % n)
gdf = cells(tab.rename(columns={"p_model": "p_event", "y": "observed"}), T, "EPSG:4326")
write_vector(gdf, OUT / "forecast_cells.gpkg", "forecast")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
gdf.plot(column="p_event", ax=ax[0], cmap="Reds", vmin=0, vmax=1, legend=True, edgecolor="0.85", lw=0.2,
         legend_kwds={"label": "P(event next month)", "shrink": 0.75})
gdf[gdf.observed == 1].boundary.plot(ax=ax[0], color="black", lw=0.8)
ax[0].set_title("Forecast for the last test month (black outline: violence observed)", fontsize=10)
ext = (LON0, LON0 + n * RES, LAT1 - n * RES, LAT1)
h = ax[1].imshow(np.log1p(hist), extent=ext, cmap="Greys"); plt.colorbar(h, ax=ax[1], shrink=0.75, label="log(1+events)")
ax[1].set_title("Events in the previous 12 months", fontsize=10)
for a in ax:
    a.set_xlabel("longitude"); a.set_ylabel("latitude")
fig.suptitle("Synthetic panel on PRIO-GRID-style 0.5° cells (coordinates are made up)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "forecast_map.png", dpi=120)
print("wrote", sorted(p.name for p in OUT.iterdir()))

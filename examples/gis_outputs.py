"""Write the Horn of Africa forecasts as standard GIS files.

    python examples/gis_outputs.py            # files into docs/sample_outputs
    python examples/gis_outputs.py --quick    # 2019 only, into a temp folder (CI)

Outputs (real UCDP GED 20.1 events on 0.5 degree PRIO-GRID cells, EPSG:4326):
  forecast.tif           GeoTIFF over 33-51.5 E, 5 S-18 N; bands p_event_next_month,
                         observed_next_month, events_last_12m, onset_candidate, pop_2010
                         (NaN outside Ethiopia, Somalia, Kenya, Djibouti and Eritrea)
  forecast_cells.gpkg    layers: forecast (one polygon per cell with forecast, outcome,
                         baselines and covariates), events (UCDP events in the forecast
                         month), countries (Natural Earth outlines)
  forecasts_oos.parquet  every out-of-sample forecast (cell x month), joinable on gid
"""
import argparse
import pathlib
import tempfile

import numpy as np

from cew.datasets import load_basemap
from cew.geoout import grid_transform, write_geotiff, write_vector
from cew.grid import RES, cells_gdf, gid_bounds, month_label
from cew.pipeline import horn_forecasts

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="2019 only, into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
OUT.mkdir(parents=True, exist_ok=True)
LON0, LAT0, LON1, LAT1 = 33.0, -5.0, 51.5, 18.0

r = horn_forecasts(quick=args.quick)
P, cells, events, X, y0 = r["P"], r["cells"], r["events"], r["X"], r["start_year"]
tm = int(P.target_month.max())
label = month_label(tm, y0)
TAGS = {"source": "UCDP GED 20.1 (CC BY 4.0), WorldPop 2010 (CC BY 4.0), Natural Earth",
        "grid": "PRIO-GRID 0.5 degree", "forecast_month": label,
        "made_with_data_to": month_label(tm - 1, y0), "repository": ROOT.name}

last = P[P.target_month == tm][["cell", "p_model", "y", "p_persist", "p_hist12", "onset"]]
feat = X[X.month == tm - 1][["cell", "ev_12m"]]
tab = (cells.merge(last, left_on="gid", right_on="cell").merge(feat, on="cell")
       .drop(columns=["cell", "log_pop"])
       .rename(columns={"p_model": "p_event", "y": "observed", "p_persist": "p_persistence",
                        "p_hist12": "p_history12", "onset": "onset_candidate",
                        "ev_12m": "events_last_12m"}))
tab["onset_candidate"] = tab["onset_candidate"].astype(int)
tab["forecast_month"] = label

# Raster: one pixel per PRIO-GRID cell, north-up.
nrow, ncol = round((LAT1 - LAT0) / RES), round((LON1 - LON0) / RES)
x0, _, _, y1 = gid_bounds(tab["gid"].to_numpy())
ri = np.round((LAT1 - y1) / RES).astype(int)
ci = np.round((x0 - LON0) / RES).astype(int)
bands = ["p_event", "observed", "events_last_12m", "onset_candidate", "pop_2010"]
stack = np.full((len(bands), nrow, ncol), np.nan, dtype="float32")
for b, name in enumerate(bands):
    stack[b, ri, ci] = tab[name].to_numpy()
write_geotiff(OUT / "forecast.tif", stack, grid_transform(LON0, LAT1, RES), "EPSG:4326",
              band_names=["p_event_next_month", "observed_next_month", "events_last_12m",
                          "onset_candidate", "pop_2010"], nodata=np.nan, tags=TAGS)

# Vector: cells, the month's events, country outlines.
gpkg = OUT / "forecast_cells.gpkg"
gpkg.unlink(missing_ok=True)
write_vector(cells_gdf(tab), gpkg, "forecast")
ev = events[(events.date_start.dt.year == y0 + tm // 12) & (events.date_start.dt.month == tm % 12 + 1)]
ev = ev.assign(date_start=ev.date_start.dt.strftime("%Y-%m-%d"), date_end=ev.date_end.dt.strftime("%Y-%m-%d"))
import geopandas as gpd  # noqa: E402
write_vector(gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev.longitude, ev.latitude),
                              crs="EPSG:4326"), gpkg, "events")
countries, _, _ = load_basemap()
write_vector(countries, gpkg, "countries")

oos = P.assign(forecast_month=[month_label(m, y0) for m in P.target_month]).rename(
    columns={"cell": "gid", "y": "observed", "onset": "onset_candidate"})
oos[["gid", "forecast_month", "observed", "p_model", "p_persist", "p_hist12",
     "onset_candidate"]].round(5).to_parquet(OUT / "forecasts_oos.parquet", index=False)
print("wrote", sorted(p.name for p in OUT.iterdir() if p.suffix in (".tif", ".gpkg", ".parquet")))

"""Tests for the PRIO-GRID helpers, the Horn of Africa data and the plotting helpers."""
import numpy as np
import pandas as pd
import pytest

from cew import build_panel_features
from cew.grid import (events_to_panel, gid_bounds, gid_centroid, gid_to_rowcol, grid_in_bounds,
                      month_label, priogrid_gid)
from cew.plotting import capture_curve, reliability_table

gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, Point, box  # noqa: E402


def test_priogrid_ids_match_ucdp():
    # PRIO-GRID cell 1 is the south-west corner of the globe; UCDP ships these ids.
    assert priogrid_gid(-89.9, -179.9) == 1
    assert priogrid_gid(-89.9, 179.9) == 720
    assert priogrid_gid(2.07, 45.36) == 132931          # Mogadishu, as coded in UCDP GED
    gid = np.array([1, 720, 132931, 259200])
    r, c = gid_to_rowcol(gid)
    lon, lat = gid_centroid(gid)
    assert np.array_equal(priogrid_gid(lat, lon), gid)
    assert (r.min(), c.max()) == (1, 720)
    x0, y0, x1, y1 = gid_bounds([132931])
    assert (x0[0], y0[0], x1[0], y1[0]) == (45.0, 2.0, 45.5, 2.5)


def test_grid_in_bounds_and_month_label():
    g = grid_in_bounds(40, 0, 41, 1.5)
    assert len(g) == 2 * 3
    assert month_label(0, 2008) == "2008-01" and month_label(143, 2008) == "2019-12"


def test_events_to_panel_counts_and_fills_zeros():
    cells = pd.DataFrame({"gid": [132931, 132932], "row": [185, 185], "col": [451, 452], "x": [1, 2]})
    ev = pd.DataFrame({"priogrid_gid": [132931, 132931, 132932, 999],
                       "date_start": pd.to_datetime(["2010-01-05", "2010-01-20", "2010-03-01",
                                                     "2010-01-01"]),
                       "best": [3, 0, 1, 5]})
    p = events_to_panel(ev, cells, 2010, 2010, static_cols=["x"])
    assert len(p) == 2 * 12
    a = p.set_index(["cell", "month"])
    assert a.loc[(132931, 0), "events"] == 2 and a.loc[(132931, 0), "fatalities"] == 3
    assert a.loc[(132932, 2), "events"] == 1 and a["events"].sum() == 3   # gid 999 ignored
    assert (a.xs(132932)["x"] == 2).all()


def test_spatial_lag_with_missing_columns():
    # Columns 1 and 3 exist, column 2 does not (sea): they must not count as neighbours.
    p = pd.DataFrame({"cell": [1, 3], "row": [1, 1], "col": [1, 3], "month": [0, 0], "events": [5, 0]})
    X, _ = build_panel_features(p)
    assert X.set_index("cell").loc[3, "nb_ev_t"] == 0


def test_clip_borders_and_distances():
    from cew.grid import clip_grid_to_countries, distance_km, international_borders
    # Two countries side by side, sea to the east of B.
    c = gpd.GeoDataFrame({"name": ["A", "B"]},
                         geometry=[box(40, 0, 41, 2), box(41, 0, 42.2, 2)], crs="EPSG:4326")
    cells = clip_grid_to_countries(grid_in_bounds(40, 0, 43, 2), c, keep=["A", "B"], name_col="name")
    assert set(cells.country) == {"A", "B"}
    assert len(cells) == 4 * 5                      # 4 rows; A: 2 cols, B: 2 cols + a 0.2 deg strip
    strip = cells[cells.gid.isin(priogrid_gid(np.array([0.25]), np.array([42.25])))]
    assert strip.land_frac.iloc[0] == pytest.approx(0.4, abs=0.02)
    b = international_borders(c, name_col="name")
    assert b.length == pytest.approx(2.0, abs=1e-3)  # only the shared edge at lon 41
    d = distance_km(([40.5], [1.0]), b)
    assert d[0] == pytest.approx(55.6, rel=0.02)    # half a degree of longitude near the equator
    assert distance_km(([41.0], [1.0]), LineString([(41, 0), (41, 2)]))[0] < 0.1
    assert distance_km(([45.0], [7.0]), Point(45, 8))[0] == pytest.approx(110.6, rel=0.01)


def test_raster_sum_by_cell(tmp_path):
    from cew.geoout import grid_transform, write_geotiff
    from cew.grid import raster_sum_by_cell
    a = np.ones((120, 120), "float32")              # 30 arc-second pixels over 1 x 1 degree
    a[0, 0] = 3.4e38                                # nodata-like value is ignored
    write_geotiff(tmp_path / "pop.tif", a, grid_transform(40, 1, 1 / 120), "EPSG:4326")
    gids = grid_in_bounds(40, 0, 41, 1)
    s = raster_sum_by_cell(tmp_path / "pop.tif", gids)
    assert sorted(s) == [3599, 3600, 3600, 3600]


def test_capture_curve_and_reliability():
    df = pd.DataFrame({"target_month": [0] * 4 + [1] * 4, "y": [1, 0, 0, 0, 0, 1, 0, 0],
                       "good": [0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1]})
    k, share = capture_curve(df, "good", k_max=4)
    assert share[0] == 1.0 and np.all(np.diff(share) >= 0)
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    t = reliability_table(rng.uniform(size=p.size) < p, p, n_bins=10, extra_edges=[0.95])
    assert len(t) == 11
    assert np.allclose(t.p_mean, t.obs, atol=0.03)
    assert (t.lo <= t.obs).all() and (t.obs <= t.hi).all()


def test_horn_data_loads_and_is_consistent():
    from cew.datasets import STATIC_COLS, default_data_dir, load_horn_of_africa
    if not (default_data_dir() / "cells.csv").exists():
        pytest.skip("example data not present (non-editable install)")
    d = load_horn_of_africa()
    cells, ev, panel = d["cells"], d["events"], d["panel"]
    assert cells.gid.is_unique and set(cells.country) == {"Ethiopia", "Somalia", "Kenya",
                                                          "Djibouti", "Eritrea"}
    assert ev.id.is_unique and ev.priogrid_gid.isin(cells.gid).all()
    assert np.array_equal(priogrid_gid(ev.latitude, ev.longitude), ev.priogrid_gid)
    assert ev.date_start.dt.year.between(2008, 2019).all() and (ev.where_prec <= 5).all()
    assert len(panel) == len(cells) * 144 and panel.events.sum() == len(ev)
    assert panel[STATIC_COLS].notna().all().all()
    assert 100e6 < cells.pop_2010.sum() < 200e6

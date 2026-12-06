"""PRIO-GRID 0.5 degree cells: ids, polygons, clipping to countries, distances and panels.

PRIO-GRID (Tollefsen, Strand & Buhaug 2012) numbers 0.5 x 0.5 degree cells from the
south-west corner of the globe: ``gid = (row - 1) * 720 + col`` with ``row`` counted from
-90 latitude and ``col`` from -180 longitude, both starting at 1. UCDP GED ships this id
with every event (column ``priogrid_gid``), so events can be joined to cells without a
spatial join.

The geometry helpers need geopandas and shapely (``pip install ".[gis]"``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RES = 0.5
NCOL = 720

# Lambert azimuthal equal-area centred on the Horn of Africa. Used for areas and
# distances; at this scale distance errors stay within about one per cent.
HORN_LAEA = "+proj=laea +lat_0=7 +lon_0=42 +datum=WGS84 +units=m +no_defs"


def priogrid_gid(lat, lon):
    """PRIO-GRID cell id for points (vectorised)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    row = np.floor((lat + 90) / RES).astype(int) + 1
    col = np.floor((lon + 180) / RES).astype(int) + 1
    return (row - 1) * NCOL + col


def gid_to_rowcol(gid):
    """(row, col), both 1-based, for PRIO-GRID ids."""
    gid = np.asarray(gid, int)
    return (gid - 1) // NCOL + 1, (gid - 1) % NCOL + 1


def gid_bounds(gid):
    """(lon_min, lat_min, lon_max, lat_max) arrays for PRIO-GRID ids."""
    row, col = gid_to_rowcol(gid)
    lon0 = -180 + (col - 1) * RES
    lat0 = -90 + (row - 1) * RES
    return lon0, lat0, lon0 + RES, lat0 + RES


def gid_centroid(gid):
    """(lon, lat) of cell centres."""
    lon0, lat0, _, _ = gid_bounds(gid)
    return lon0 + RES / 2, lat0 + RES / 2


def cells_gdf(df, gid="gid", crs="EPSG:4326"):
    """GeoDataFrame of square cell polygons for a table with a PRIO-GRID id column."""
    import geopandas as gpd
    from shapely.geometry import box
    x0, y0, x1, y1 = gid_bounds(df[gid].to_numpy())
    geoms = [box(a, b, c, d) for a, b, c, d in zip(x0, y0, x1, y1)]
    return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)


def grid_in_bounds(lon_min, lat_min, lon_max, lat_max):
    """All PRIO-GRID ids whose cells lie inside a bounding box aligned to 0.5 degrees."""
    lons = np.arange(lon_min, lon_max - 1e-9, RES) + RES / 2
    lats = np.arange(lat_min, lat_max - 1e-9, RES) + RES / 2
    LON, LAT = np.meshgrid(lons, lats)
    return np.sort(priogrid_gid(LAT.ravel(), LON.ravel()))


def clip_grid_to_countries(gids, countries, keep, name_col="name", min_land=0.05,
                           area_crs=HORN_LAEA):
    """Keep the cells whose largest land share belongs to one of ``keep``.

    Returns a GeoDataFrame with ``gid, row, col, country, land_frac`` where ``country`` is
    the country covering the largest part of the cell and ``land_frac`` the share of the
    cell that is land (any country). Cells with less than ``min_land`` land are dropped.
    """
    import geopandas as gpd
    cells = cells_gdf(pd.DataFrame({"gid": gids}))
    cells_eq = cells.to_crs(area_crs)
    cells_eq["cell_area"] = cells_eq.area
    ctry = countries[[name_col, "geometry"]].to_crs(area_crs)
    inter = gpd.overlay(cells_eq[["gid", "cell_area", "geometry"]], ctry, how="intersection",
                        keep_geom_type=True)
    inter["a"] = inter.area
    land = inter.groupby("gid")["a"].sum()
    top = inter.sort_values("a").groupby("gid").tail(1).set_index("gid")[name_col]
    out = cells.set_index("gid")
    out["country"] = top
    out["land_frac"] = (land / cells_eq.set_index("gid")["cell_area"]).clip(upper=1)
    out = out[out["country"].isin(keep) & (out["land_frac"] >= min_land)].reset_index()
    out["row"], out["col"] = gid_to_rowcol(out["gid"].to_numpy())
    return out[["gid", "row", "col", "country", "land_frac", "geometry"]]


def international_borders(countries, name_col="name", tol=1e-6):
    """Land borders shared by two countries, as one (multi)line geometry.

    Coastlines are not borders: a segment counts only if it lies on the boundary of two
    different countries. Works in the countries' own CRS.
    """
    from shapely.ops import unary_union
    geoms = list(countries.geometry)
    parts = []
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            if not geoms[i].buffer(tol).intersects(geoms[j]):
                continue
            seg = geoms[i].boundary.intersection(geoms[j].buffer(tol))
            if not seg.is_empty:
                parts.append(seg)
    return unary_union(parts) if parts else None


def distance_km(points_lonlat, geometry, crs="EPSG:4326", dist_crs=HORN_LAEA):
    """Distance in km from (lon, lat) points to a shapely geometry given in ``crs``."""
    import geopandas as gpd
    lon, lat = np.asarray(points_lonlat[0]), np.asarray(points_lonlat[1])
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(dist_crs)
    target = gpd.GeoSeries([geometry], crs=crs).to_crs(dist_crs).iloc[0]
    return pts.distance(target).to_numpy() / 1000


def raster_sum_by_cell(path, gids, nodata_above=1e30):
    """Sum a count raster (e.g. population per pixel) over 0.5 degree cells.

    The raster must be in EPSG:4326 with pixels nested in the 0.5 degree grid (e.g. the
    30 arc-second WorldPop or GPW grids). Pixels are assigned to the cell holding their
    centre.
    """
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        t = src.transform
    a[~np.isfinite(a) | (a > nodata_above) | (a < 0)] = 0
    rows, cols = np.indices(a.shape)
    lon = t.c + (cols + 0.5) * t.a
    lat = t.f + (rows + 0.5) * t.e
    pix_gid = priogrid_gid(lat.ravel(), lon.ravel())
    s = pd.Series(a.ravel()).groupby(pix_gid).sum()
    return s.reindex(np.asarray(gids)).fillna(0).to_numpy()


def month_index(dates, start_year):
    """Months since January of ``start_year`` (0-based) for datetime-like values."""
    d = pd.to_datetime(dates)
    return (d.dt.year - start_year) * 12 + d.dt.month - 1


def events_to_panel(events, cells, start_year, end_year, date_col="date_start",
                    gid_col="priogrid_gid", fatalities_col="best", static_cols=()):
    """Aggregate point events to a complete cell-month panel.

    Returns columns ``cell, row, col, month, events, fatalities`` (``cell`` is the PRIO-GRID
    id, ``month`` counts from January of ``start_year``) plus ``static_cols`` from ``cells``.
    Every cell appears in every month; months without events get zeros. Events outside
    ``cells`` or outside the years are ignored.
    """
    n_months = (end_year - start_year + 1) * 12
    ev = events.copy()
    ev["month"] = month_index(ev[date_col], start_year)
    ev = ev[ev["month"].between(0, n_months - 1) & ev[gid_col].isin(cells["gid"])]
    agg = ev.groupby([gid_col, "month"]).agg(events=(gid_col, "size"),
                                             fatalities=(fatalities_col, "sum"))
    idx = pd.MultiIndex.from_product([np.sort(cells["gid"].to_numpy()), np.arange(n_months)],
                                     names=[gid_col, "month"])
    agg = agg.reindex(idx, fill_value=0).reset_index().rename(columns={gid_col: "cell"})
    meta = pd.DataFrame(cells[["gid", "row", "col", *static_cols]]).rename(columns={"gid": "cell"})
    panel = agg.merge(meta, on="cell", how="left")
    return panel[["cell", "row", "col", "month", "events", "fatalities", *static_cols]]


def month_label(month, start_year):
    """'YYYY-MM' for a month index."""
    m = int(month)
    return f"{start_year + m // 12}-{m % 12 + 1:02d}"

"""Rebuild the Horn of Africa example data in data/horn_of_africa/ from the original sources.

    python scripts/fetch_horn_data.py

Needs network access and ``pip install ".[gis]"``. The extracts it writes are already in the
repository, so you only need this to check them or to change the region or years. Sources,
licences and processing steps are described in data/horn_of_africa/README.md.
"""
import json
import pathlib
import tempfile
import urllib.parse
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd

from cew.grid import (clip_grid_to_countries, distance_km, gid_centroid, grid_in_bounds,
                      international_borders, raster_sum_by_cell)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "horn_of_africa"
BBOX = (33.0, -5.0, 51.5, 18.0)                # lon_min, lat_min, lon_max, lat_max (0.5 deg aligned)
MAP_BBOX = (30.0, -7.0, 54.0, 20.0)            # wider frame for country outlines on maps
KEEP = ["Ethiopia", "Somalia", "Kenya", "Djibouti", "Eritrea"]
YEARS = (2008, 2019)
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
GED = ("https://services6.arcgis.com/qnuLPzqZhawWzvJ1/arcgis/rest/services/ged201/"
       "FeatureServer/0/query")
WORLDPOP = ("https://worldpop.arcgis.com/arcgis/rest/services/"
            "WorldPop_Total_Population_1km/ImageServer/exportImage")
GED_FIELDS = ["id", "relid", "year", "type_of_violence", "conflict_new_id", "conflict_name",
              "side_a", "side_b", "country", "adm_1", "where_prec", "date_prec", "event_clarity",
              "date_start", "date_end", "latitude", "longitude", "priogrid_gid", "best", "low",
              "high"]


def get(url, path):
    with urllib.request.urlopen(url, timeout=300) as r:
        pathlib.Path(path).write_bytes(r.read())
    return path


def fetch_ged():
    where = (f"latitude>{BBOX[1]} AND latitude<{BBOX[3]} AND longitude>{BBOX[0]} AND "
             f"longitude<{BBOX[2]} AND year>={YEARS[0]} AND year<={YEARS[1]}")
    rows, off = [], 0
    while True:
        q = urllib.parse.urlencode(dict(where=where, outFields=",".join(GED_FIELDS),
                                        returnGeometry="false", orderByFields="id",
                                        resultOffset=off, resultRecordCount=2000, f="json"))
        d = json.load(urllib.request.urlopen(GED + "?" + q, timeout=300))
        rows += [f["attributes"] for f in d["features"]]
        if len(d["features"]) < 2000 and not d.get("exceededTransferLimit"):
            break
        off += len(d["features"])
    ev = pd.DataFrame(rows)[GED_FIELDS]
    for c in ("date_start", "date_end"):
        ev[c] = pd.to_datetime(ev[c], unit="ms").dt.strftime("%Y-%m-%d")
    return ev.sort_values(["date_start", "id"]).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp())

    # Countries (Natural Earth 1:10m, public domain). Natural Earth draws Somaliland as its own
    # unit; UCDP codes events there as Somalia, so `ucdp_country` maps it back for analysis.
    ne = gpd.read_file(get(NE + "ne_10m_admin_0_countries.geojson", tmp / "ne10.geojson"))
    ne = ne.cx[MAP_BBOX[0]:MAP_BBOX[2], MAP_BBOX[1]:MAP_BBOX[3]]
    ne = ne[["ADMIN", "ADM0_A3", "geometry"]].rename(columns={"ADMIN": "name", "ADM0_A3": "adm0_a3"})
    ne["name"] = ne["name"].replace({"United Republic of Tanzania": "Tanzania"})
    ne["ucdp_country"] = ne["name"].replace({"Somaliland": "Somalia"})
    ne["geometry"] = ne.geometry.simplify(0.01, preserve_topology=True)
    ne = ne.clip(MAP_BBOX).reset_index(drop=True)
    ne.to_file(OUT / "countries_ne10m.geojson", driver="GeoJSON")
    dissolved = ne.dissolve("ucdp_country").reset_index()

    lakes = gpd.read_file(get(NE + "ne_50m_lakes.geojson", tmp / "lakes.geojson"))
    lakes = lakes.cx[MAP_BBOX[0]:MAP_BBOX[2], MAP_BBOX[1]:MAP_BBOX[3]][["name", "geometry"]]
    lakes.clip(MAP_BBOX).to_file(OUT / "lakes_ne50m.geojson", driver="GeoJSON")

    pp = gpd.read_file(get(NE + "ne_50m_populated_places_simple.geojson", tmp / "pp.geojson"))
    pp = pp.cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    pp = pd.DataFrame({"name": pp["name"], "country": pp["adm0name"], "featurecla": pp["featurecla"],
                       "pop_max": pp["pop_max"], "lon": pp.geometry.x.round(4),
                       "lat": pp.geometry.y.round(4)})
    pp.sort_values("pop_max", ascending=False).to_csv(OUT / "places_ne50m.csv", index=False)

    # Grid: 0.5 degree PRIO-GRID cells, kept if most of their land is in one of KEEP.
    cells = clip_grid_to_countries(grid_in_bounds(*BBOX), dissolved, KEEP, name_col="ucdp_country")
    lon, lat = gid_centroid(cells["gid"].to_numpy())
    borders = international_borders(dissolved, name_col="ucdp_country")
    cells["dist_border_km"] = distance_km((lon, lat), borders).round(1)
    caps = pp[pp.featurecla.str.startswith("Admin-0 capital") & pp.country.isin(KEEP + ["Somaliland"])]
    caps = caps[caps.name != "Hargeysa"]           # national capitals as UCDP's states see them
    cap_geom = gpd.GeoSeries(gpd.points_from_xy(caps.lon, caps.lat)).union_all()
    cells["dist_capital_km"] = distance_km((lon, lat), cap_geom).round(1)

    # Population 2010 (WorldPop 1 km unconstrained, CC BY 4.0), summed to cells.
    q = urllib.parse.urlencode(dict(bbox=",".join(map(str, BBOX)), bboxSR=4326, imageSR=4326,
                                    size=f"{round((BBOX[2]-BBOX[0])*120)},{round((BBOX[3]-BBOX[1])*120)}",
                                    format="tiff", pixelType="F32", interpolation="RSP_NearestNeighbor",
                                    time=1262304000000, f="image"))  # 2010-01-01
    wp = get(WORLDPOP + "?" + q, tmp / "worldpop2010.tif")
    cells["pop_2010"] = raster_sum_by_cell(wp, cells["gid"]).round(0).astype(int)
    cells["land_frac"] = cells["land_frac"].round(3)
    cells.drop(columns="geometry").to_csv(OUT / "cells.csv", index=False)

    # UCDP GED 20.1 events, 2008-2019, inside the kept cells. Events located only to the
    # country (where_prec 6) or to international waters/airspace (7) cannot be placed in a
    # cell and are dropped, as ViEWS and PRIO-GRID do.
    ev = fetch_ged()
    assert (ev["priogrid_gid"] == (np.floor((ev.latitude + 90) / 0.5) * 720
                                   + np.floor((ev.longitude + 180) / 0.5) + 1)).all()
    ev = ev[ev.priogrid_gid.isin(cells.gid) & (ev.where_prec <= 5)]
    ev.to_csv(OUT / "events_ucdp_ged201.csv", index=False)
    print(f"{len(cells)} cells, {len(ev)} events, population {cells.pop_2010.sum()/1e6:.1f} M")


if __name__ == "__main__":
    main()

"""Loader for the real Horn of Africa example shipped in ``data/horn_of_africa``.

The data are small, openly licensed extracts (see ``data/horn_of_africa/README.md``):

* events: UCDP Georeferenced Event Dataset (GED) version 20.1, CC BY 4.0, 2008-2019
* cells: 0.5 degree PRIO-GRID cells over Ethiopia, Somalia, Kenya, Djibouti and Eritrea,
  clipped to Natural Earth borders (public domain), with WorldPop 2010 population
  (CC BY 4.0) and distances to the nearest international border and national capital
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .grid import events_to_panel

START_YEAR, END_YEAR = 2008, 2019
STATIC_COLS = ["log_pop", "dist_border_km", "dist_capital_km"]


def default_data_dir() -> pathlib.Path:
    """``data/horn_of_africa`` in a source checkout (``pip install -e .``)."""
    return pathlib.Path(__file__).resolve().parents[2] / "data" / "horn_of_africa"


def load_horn_of_africa(data_dir=None, start_year=START_YEAR, end_year=END_YEAR):
    """Return a dict with the cell-month ``panel``, the ``cells`` table and the ``events``.

    ``panel`` has ``cell`` (PRIO-GRID id), ``row``, ``col``, ``month`` (0 = January of
    ``start_year``), ``events`` (UCDP GED events in the cell-month), ``fatalities`` (sum of
    GED best estimates) and the static covariates in ``STATIC_COLS``. Population is fixed at
    2010, the start of the forecasting period, so no covariate uses later information.
    """
    d = pathlib.Path(data_dir) if data_dir else default_data_dir()
    cells = pd.read_csv(d / "cells.csv")
    cells["log_pop"] = np.log1p(cells["pop_2010"])
    events = pd.read_csv(d / "events_ucdp_ged201.csv", parse_dates=["date_start", "date_end"])
    panel = events_to_panel(events, cells, start_year, end_year, static_cols=STATIC_COLS)
    return {"panel": panel, "cells": cells, "events": events, "data_dir": d,
            "start_year": start_year}


def load_basemap(data_dir=None):
    """Natural Earth countries, lakes (GeoDataFrames) and places (DataFrame) for maps."""
    import geopandas as gpd
    d = pathlib.Path(data_dir) if data_dir else default_data_dir()
    return (gpd.read_file(d / "countries_ne10m.geojson"), gpd.read_file(d / "lakes_ne50m.geojson"),
            pd.read_csv(d / "places_ne50m.csv"))

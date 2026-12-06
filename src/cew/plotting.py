"""Map and evaluation plots for grid-cell forecasts (matplotlib, geopandas).

Maps are drawn in longitude/latitude (EPSG:4326) with the aspect ratio corrected for the
map's mid-latitude, a scale bar in km and a north arrow. Colours: one-hue sequential ramps
for probabilities and counts; model in blue, baselines in orange and aqua throughout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_C, PERSIST_C, HIST_C = "#257de0", "#f47230", "#00b894"
OCEAN, LAND_OUT, LAND_IN, BORDER = "#e8eef4", "#efefef", "#ffffff", "#4d4d4d"
TEXT, GRID = "#333333", "#e7e7e7"
PROB_BINS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0001]


def prob_cmap_norm(bins=PROB_BINS, cmap="Reds"):
    """Discrete colour map and norm for forecast probabilities (unequal, readable bins)."""
    import matplotlib as mpl
    base = mpl.colormaps[cmap]
    colors = base(np.linspace(0.08, 0.95, len(bins) - 1))
    cm = mpl.colors.ListedColormap(colors)
    return cm, mpl.colors.BoundaryNorm(bins, cm.N)


def km_per_degree_lon(lat):
    return 111.32 * np.cos(np.radians(lat))


def setup_map(ax, extent, countries, lakes=None, region=None, name_col="ucdp_country",
              dashed_name="Somaliland"):
    """Ocean, land, lakes and borders. ``region``: names drawn in white, others grey.

    Natural Earth draws Somaliland as its own unit. UCDP counts it as part of Somalia, so
    the Somalia/Somaliland line is drawn dashed and thinner than international borders.
    """
    x0, x1, y0, y1 = extent
    ax.set_facecolor(OCEAN)
    region = set(region or [])
    dis = countries.dissolve(name_col).reset_index()
    inside = dis[name_col].isin(region)
    dis[~inside].plot(ax=ax, color=LAND_OUT, edgecolor="none", zorder=0)
    dis[inside].plot(ax=ax, color=LAND_IN, edgecolor="none", zorder=0)
    if lakes is not None and len(lakes):
        lakes.plot(ax=ax, color=OCEAN, edgecolor="#9fb3c8", lw=0.3, zorder=3)
    if dashed_name in set(countries.get("name", [])):
        countries[countries["name"] == dashed_name].boundary.plot(ax=ax, color=BORDER, lw=0.5,
                                                                  ls=(0, (3, 2)), zorder=4)
    dis.boundary.plot(ax=ax, color=BORDER, lw=0.7, zorder=4)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax.set_xlabel("longitude (°E)", color=TEXT, fontsize=8)
    ax.set_ylabel("latitude (°N)", color=TEXT, fontsize=8)
    ax.tick_params(labelsize=7, colors=TEXT, length=2)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
    return ax


def scale_bar(ax, length_km=500, loc=(0.05, 0.05), lat=None):
    """Horizontal scale bar in km, drawn at ``loc`` (axes fraction)."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    lat = (y0 + y1) / 2 if lat is None else lat
    dx = length_km / km_per_degree_lon(lat)
    xs = x0 + loc[0] * (x1 - x0); ys = y0 + loc[1] * (y1 - y0)
    ax.plot([xs, xs + dx], [ys, ys], color="black", lw=2.5, solid_capstyle="butt", zorder=10)
    ax.plot([xs, xs + dx / 2], [ys, ys], color="white", lw=1.2, solid_capstyle="butt", zorder=11)
    ax.text(xs + dx / 2, ys + 0.015 * (y1 - y0), f"{length_km} km", ha="center", va="bottom",
            fontsize=7, color=TEXT, zorder=11)


def north_arrow(ax, loc=(0.94, 0.88)):
    ax.annotate("N", xy=(loc[0], loc[1] + 0.08), xytext=loc, xycoords="axes fraction",
                ha="center", va="center", fontsize=8, color=TEXT,
                arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1))


def label_places(ax, places, names, dx=0.25, fontsize=7):
    """Dot and label for selected places (DataFrame with name, lon, lat)."""
    import matplotlib.patheffects as pe
    sel = places[places["name"].isin(names)]
    ax.scatter(sel["lon"], sel["lat"], s=10, c="black", marker="s", zorder=12, linewidths=0)
    for _, r in sel.iterrows():
        ax.text(r["lon"] + dx, r["lat"] + dx / 2, r["name"], fontsize=fontsize, color="black",
                zorder=12, path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def cbar_axes(ax, size="4%", pad=0.1):
    """An axes for a colour bar beside ``ax`` (same height). Call it on every panel of a row
    and hide the unused ones so that all maps get the same size."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    return make_axes_locatable(ax).append_axes("right", size=size, pad=pad)


def prob_colorbar(fig, ax, mappable, label="forecast probability", bins=PROB_BINS, cax=None):
    """Colour bar for binned probabilities, beside ``ax`` or in ``cax``."""
    if cax is not None:
        cb = fig.colorbar(mappable, cax=cax, ticks=bins[:-1] + [1.0])
    else:
        cb = fig.colorbar(mappable, ax=ax, shrink=0.7, pad=0.02, ticks=bins[:-1] + [1.0])
    cb.ax.set_yticklabels([f"{b:.0%}" for b in bins[:-1]] + ["100%"], fontsize=7)
    cb.set_label(label, fontsize=8, color=TEXT)
    cb.outline.set_edgecolor("#c2c2c2")
    return cb


def reliability_table(y, p, n_bins=10, extra_edges=(), min_count=30):
    """Binned reliability: mean forecast, observed frequency, count and 90% interval.

    Bins are forecast deciles (``n_bins`` quantiles); ``extra_edges`` adds fixed cut points,
    e.g. to split the top decile where the high-risk cells sit. Bins with fewer than
    ``min_count`` forecasts are dropped.
    """
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    q = np.quantile(df["p"], np.linspace(0, 1, n_bins + 1))
    extra = [e for e in extra_edges if q[0] < e < q[-1]]
    q = np.unique(np.concatenate([q, extra]))
    df["bin"] = np.clip(np.searchsorted(q, df["p"], side="right") - 1, 0, len(q) - 2)
    t = df.groupby("bin").agg(p_mean=("p", "mean"), obs=("y", "mean"), n=("y", "size"),
                              k=("y", "sum")).reset_index(drop=True)
    t = t[t["n"] >= min_count].reset_index(drop=True)
    # Wilson interval for the observed frequency
    z = 1.645
    n, ph = t["n"], t["obs"]
    centre = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    t["lo"], t["hi"] = (centre - half).clip(lower=0), (centre + half).clip(upper=1)
    return t


def capture_curve(df, score, k_max=None, seed=0, group="target_month", y="y"):
    """Share of all violent cell-months caught if, each month, the top-k cells are flagged.

    Ties (e.g. the 0/1 persistence forecast) are broken at random, which is what a user of
    that forecast would face. Returns arrays (k, share captured).
    """
    rng = np.random.default_rng(seed)
    d = df[[group, y, score]].copy()
    d["_r"] = rng.random(len(d))
    d = d.sort_values([group, score, "_r"], ascending=[True, False, True])
    d["rank"] = d.groupby(group).cumcount() + 1
    k_max = k_max or int(d["rank"].max())
    hits = d.loc[d["rank"] <= k_max].groupby("rank")[y].sum().reindex(range(1, k_max + 1), fill_value=0)
    total = d[y].sum()
    return np.arange(1, k_max + 1), (hits.cumsum() / max(total, 1)).to_numpy()


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(labelsize=8, colors=TEXT)

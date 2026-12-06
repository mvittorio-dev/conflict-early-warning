"""Real-data example: one-month-ahead forecasts of organised violence in the Horn of Africa.

    python examples/horn_of_africa.py            # full run (2014-2019), figures into docs/figures
    python examples/horn_of_africa.py --quick    # 2019 only, figures into a temp folder (CI)

Data (all real, shipped in data/horn_of_africa, see the README there): UCDP GED 20.1 events
(CC BY 4.0) on 0.5 degree PRIO-GRID cells over Ethiopia, Somalia, Kenya, Djibouti and
Eritrea, clipped to Natural Earth borders, with WorldPop 2010 population and distances to the
nearest international border and capital.

Figures:
  horn_forecast_map.png          forecast for the last test month
  horn_observed_vs_forecast.png  forecast, what happened, and a 30-cell watch list scored
  horn_onset_map.png             onset forecasts: cells quiet for 12 months
  horn_reliability.png           are the probabilities honest?
  horn_cell_timeseries.png       four cells over the test period
  horn_vs_baselines.png          violent cell-months caught by a top-k watch list
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from cew.datasets import load_basemap
from cew.grid import cells_gdf, gid_centroid, month_label, priogrid_gid
from cew.pipeline import horn_forecasts
from cew.plotting import (HIST_C, cbar_axes, MODEL_C, PERSIST_C, TEXT, capture_curve, label_places,
                          north_arrow, prob_cmap_norm, prob_colorbar, reliability_table,
                          scale_bar, setup_map, style_axes)

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="2019 only, into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

REGION = ["Ethiopia", "Somalia", "Kenya", "Djibouti", "Eritrea"]
EXTENT = (32.5, 52.0, -5.5, 18.5)
CITIES = ["Addis Ababa", "Nairobi", "Mogadishu", "Djibouti", "Asmara", "Mombasa", "Hargeisa",
          "Dire Dawa", "Mekele", "Gondar"]
WATCH_K = 30
SOURCE = "Data: UCDP GED 20.1 (CC BY 4.0); WorldPop 2010; Natural Earth. 0.5° PRIO-GRID cells."

r = horn_forecasts(quick=args.quick)
P, cells, events, X, y0 = r["P"], r["cells"], r["events"], r["X"], r["start_year"]
print(r["summary"].round(3).to_string())
countries, lakes, places = load_basemap()
grid = cells_gdf(cells)
lab = lambda m: month_label(m, y0)
first_tm, last_tm = int(P.target_month.min()), int(P.target_month.max())
period = f"{lab(first_tm)} to {lab(last_tm)}"


def base(ax, title):
    setup_map(ax, EXTENT, countries, lakes, REGION)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    return ax


def finish(fig, name, note=SOURCE):
    fig.text(0.01, 0.005, note, fontsize=6.5, color="#666666", ha="left", va="bottom")
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / name)


# ---------------------------------------------------------------- 1. forecast map
cm, norm = prob_cmap_norm()
last = grid.merge(P[P.target_month == last_tm][["cell", "p_model", "y", "onset"]],
                  left_on="gid", right_on="cell")
fig, ax = plt.subplots(figsize=(7.2, 7.6))
base(ax, f"Forecast probability of at least one UCDP event, {lab(last_tm)}\n"
         f"(made with data up to {lab(last_tm - 1)})")
last.plot(column="p_model", ax=ax, cmap=cm, norm=norm, edgecolor="white", lw=0.15, zorder=2)
prob_colorbar(fig, ax, plt.cm.ScalarMappable(norm=norm, cmap=cm))
label_places(ax, places, CITIES)
scale_bar(ax, 500); north_arrow(ax)
finish(fig, "horn_forecast_map.png")

# ---------------------------------------------------------------- 2. observed vs forecast
ev_m = events[(events.date_start.dt.year == y0 + last_tm // 12)
              & (events.date_start.dt.month == last_tm % 12 + 1)]
last = last.sort_values("p_model", ascending=False).reset_index(drop=True)
last["flag"] = last.index < WATCH_K
cls = np.select([last.flag & (last.y == 1), last.flag & (last.y == 0), ~last.flag & (last.y == 1)],
                ["hit", "false alarm", "miss"], "quiet")
last["outcome"] = cls
col = {"hit": MODEL_C, "false alarm": PERSIST_C, "miss": "#111111"}
fig, axs = plt.subplots(1, 3, figsize=(16, 6.4))
fig.subplots_adjust(wspace=0.32)
base(axs[0], f"A. Forecast for {lab(last_tm)}")
last.plot(column="p_model", ax=axs[0], cmap=cm, norm=norm, edgecolor="white", lw=0.15, zorder=2)
caxs = [cbar_axes(a) for a in axs]
for c in caxs[1:]:
    c.set_visible(False)
prob_colorbar(fig, axs[0], plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=caxs[0])
base(axs[1], f"B. What happened: {len(ev_m)} UCDP events in {lab(last_tm)}")
last[last.y == 1].plot(ax=axs[1], color="#fcbba1", edgecolor="#cb181d", lw=0.5, zorder=2)
axs[1].scatter(ev_m.longitude, ev_m.latitude, s=8 + 3 * np.sqrt(ev_m.best), c="#67000d",
               alpha=0.8, linewidths=0, zorder=5)
axs[1].legend(handles=[Patch(fc="#fcbba1", ec="#cb181d", label="cell with ≥1 event"),
                       Line2D([], [], marker="o", ls="", color="#67000d", ms=4,
                              label="event (size: deaths)")], fontsize=7, loc="upper right")
base(axs[2], f"C. A watch list of the {WATCH_K} highest-risk cells, scored")
for k, c in col.items():
    sub = last[last.outcome == k]
    if len(sub):
        sub.plot(ax=axs[2], color=c, edgecolor="white", lw=0.2, zorder=2)
n = last.outcome.value_counts()
axs[2].legend(handles=[Patch(color=col[k], label=f"{k}: {n.get(k, 0)}") for k in col],
              fontsize=7, loc="upper right")
for a in axs:
    scale_bar(a, 500); label_places(a, places, ["Addis Ababa", "Nairobi", "Mogadishu"])
for a in axs[1:]:
    a.set_ylabel("")
finish(fig, "horn_observed_vs_forecast.png",
       SOURCE + f" Hit: flagged and violent. False alarm: flagged, quiet. Miss: violent, not flagged.")

# ---------------------------------------------------------------- 3. onset map
on = P[P.onset & (P.target_month > last_tm - 12)]       # the last 12 forecast months
yr = f"{lab(last_tm - 11)} to {lab(last_tm)}"
agg = on.groupby("cell").agg(p_mean=("p_model", "mean"), onsets=("y", "sum"),
                             months=("y", "size")).reset_index()
og = grid.merge(agg, left_on="gid", right_on="cell", how="left")
never = og[og.p_mean.isna()]                       # violent every month: never an onset candidate
og = og[og.p_mean.notna()]
ONSET_BINS = [0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 1.0001]
cm2, norm2 = prob_cmap_norm(ONSET_BINS, cmap="Reds")
fig, ax = plt.subplots(figsize=(7.4, 7.6))
base(ax, f"Onset forecasts and onsets, {yr}\n(onset: violence in a cell quiet for the previous 12 months)")
og.plot(column="p_mean", ax=ax, cmap=cm2, norm=norm2, edgecolor="white", lw=0.15, zorder=2)
if len(never):
    never.plot(ax=ax, facecolor="#bdbdbd", edgecolor="white", hatch="////", lw=0.15, zorder=2)
hit = og[og.onsets > 0]
cx, cy = gid_centroid(hit.gid.to_numpy())
ax.scatter(cx, cy, s=10 + 12 * hit.onsets, facecolors="none", edgecolors="black", lw=0.8, zorder=6)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm2, cmap=cm2), ax=ax, shrink=0.7, pad=0.02,
                  ticks=ONSET_BINS[:-1] + [1.0])
cb.ax.set_yticklabels(["0", "0.25%", "0.5%", "1%", "2%", "4%", "8%", "100%"], fontsize=7)
cb.set_label("mean onset forecast while the cell was quiet", fontsize=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="black", ms=6,
                          label=f"onset occurred ({int(og.onsets.sum())} in {hit.shape[0]} cells)"),
                   Patch(fc="#bdbdbd", hatch="////", ec="white", label="violent throughout: never an onset candidate")],
          fontsize=7, loc="upper right")
label_places(ax, places, CITIES)
scale_bar(ax, 500); north_arrow(ax, loc=(0.05, 0.86))
finish(fig, "horn_onset_map.png")

# ---------------------------------------------------------------- 4. reliability
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
for a, (name, d) in zip(axs, [("All cells", P), ("Onset candidates only", P[P.onset])]):
    t = reliability_table(d.y, d.p_model, n_bins=10, extra_edges=[0.1, 0.25, 0.5, 0.75, 0.95])
    lo = max(1e-4, min(t.p_mean.min(), t.obs[t.obs > 0].min()) / 2)
    a.plot([lo, 1], [lo, 1], color="#999999", ls=":", lw=1, label="perfectly calibrated")
    a.errorbar(t.p_mean, t.obs.clip(lower=lo), yerr=[(t.obs - t.lo).clip(lower=0), t.hi - t.obs],
               fmt="o-", color=MODEL_C, ms=5, lw=1.5, capsize=2, label="model (90% interval)")
    if name == "All cells":
        pz = d[d.p_persist == 1].y.mean()
        a.scatter([1], [pz], marker="D", s=40, color=PERSIST_C, zorder=5,
                  label=f"persistence says 100%; it happened {pz:.0%} of the time")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo, 1.3); a.set_ylim(lo, 1.3)
    a.set_xlabel("forecast probability (bin average, log scale)", fontsize=8)
    a.set_ylabel("observed share of cell-months with violence", fontsize=8)
    a.set_title(f"{name}: {len(d):,} cell-month forecasts, {int(d.y.sum())} violent",
                fontsize=9.5, loc="left", color=TEXT)
    style_axes(a); a.legend(fontsize=7, loc="upper left")
    a.text(0.98, 0.03, f"points: deciles of about {int(t.n.median()):,} forecasts;\n"
           f"forecasts above 10% split further ({int(t.n.min())} in the smallest bin)",
           transform=a.transAxes, ha="right", fontsize=7, color="#666666")
fig.suptitle(f"Reliability of the forecasts, {period}",
             fontsize=10, x=0.01, ha="left", color=TEXT)
fig.tight_layout()
finish(fig, "horn_reliability.png")

# ---------------------------------------------------------------- 5. time series
picks = [("Mogadishu, Somalia", 2.07, 45.36), ("Beledweyne, Somalia", 4.74, 45.2),
         ("Lamu county, Kenya", -2.27, 40.9), ("Nekemte area, Ethiopia", 9.08, 36.55)]
fig, axs = plt.subplots(len(picks), 1, figsize=(10, 8.2), sharex=True)
for a, (name, la, lo) in zip(axs, picks):
    g = int(priogrid_gid(la, lo))
    d = P[P.cell == g].sort_values("target_month")
    a.bar(d.target_month[d.y == 1], 1.0, width=0.9, color="#fcbba1", label="violence observed")
    a.step(d.target_month, d.p_model, where="mid", color=MODEL_C, lw=1.6, label="model forecast")
    a.step(d.target_month, d.p_hist12, where="mid", color=HIST_C, lw=1.0, ls="--",
           label="share of last 12 months violent")
    a.set_ylim(0, 1.02); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "50%", "100%"])
    a.set_title(f"{name} (cell {g}): {int(d.y.sum())} of {len(d)} months violent",
                fontsize=8.5, loc="left", color=TEXT)
    style_axes(a)
ticks = [m for m in range(first_tm, last_tm + 1) if m % 12 == 0] or [first_tm]
axs[-1].set_xticks(ticks); axs[-1].set_xticklabels([str(y0 + m // 12) for m in ticks])
axs[0].legend(fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.42), frameon=False)
fig.suptitle("Forecast probability and what happened, month by month", fontsize=10, x=0.01,
             ha="left", y=1.0, color=TEXT)
fig.tight_layout()
finish(fig, "horn_cell_timeseries.png")

# ---------------------------------------------------------------- 6. vs baselines
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for a, (name, d, kmax) in zip(axs, [("All cells", P, 120),
                                     ("Onsets: cells quiet for 12 months", P[P.onset], 120)]):
    for score, c, label in [("p_model", MODEL_C, "model"), ("p_hist12", HIST_C, "12-month history"),
                            ("p_persist", PERSIST_C, "persistence (last month)")]:
        if name.startswith("Onsets") and score != "p_model":
            continue
        k, share = capture_curve(d, score, k_max=kmax)
        a.plot(k, share, color=c, lw=2, label=label)
    k, share = capture_curve(d.assign(rand=0.0), "rand", k_max=kmax)
    a.plot(k, share, color="#999999", lw=1, ls=":", label="random cells")
    if name.startswith("Onsets"):
        a.text(0.98, 0.04, "Both baselines give every quiet cell\nthe same score here: "
                           "they equal random.", transform=a.transAxes, ha="right", fontsize=7,
               color="#666666")
    a.axvline(WATCH_K, color="#c2c2c2", lw=0.8)
    per_month = int(round(d.groupby("target_month").size().mean()))
    a.set_xlabel(f"{'quiet ' if d is not P else ''}cells flagged each month "
                 f"(of {'about ' if d is not P else ''}{per_month})", fontsize=8)
    a.set_ylabel("share of violent cell-months caught", fontsize=8)
    a.set_ylim(0, 1); a.set_xlim(0, kmax)
    a.set_title(f"{name}: {int(d.y.sum())} violent cell-months", fontsize=9.5, loc="left", color=TEXT)
    style_axes(a); a.legend(fontsize=7, loc="upper left")
fig.suptitle(f"How much violence a top-k watch list catches, {period}", fontsize=10, x=0.01,
             ha="left", color=TEXT)
fig.tight_layout()
finish(fig, "horn_vs_baselines.png", SOURCE + " Grey line: a 30-cell watch list.")

SAMPLE = FIG if args.quick else ROOT / "docs" / "sample_outputs"
r["summary"].round(4).to_csv(SAMPLE / "horn_metrics.csv")
print("saved", SAMPLE / "horn_metrics.csv")

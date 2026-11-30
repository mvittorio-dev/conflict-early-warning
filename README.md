# conflict-early-warning

**Grid-cell political-violence forecasting from open event data (ACLED, UCDP-GED, GDELT): leakage-free feature engineering, rolling-origin validation, calibrated probabilities and an honest comparison against the persistence baseline.**

![CI](https://github.com/micvittorio-unh/conflict-early-warning/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/conflict_early_warning.png)

## Why this matters

Early-warning systems such as ViEWS (Uppsala/PRIO), the US Political Instability Task Force and the EU Conflict Early Warning System help governments, NATO planners and humanitarian agencies decide where to pre-position attention and resources. Many published "conflict prediction" models look impressive only because they:

1. **leak the future** through random train/test splits, and
2. **don't beat persistence**. Predicting violence where violence already is gives AUC > 0.9 for free.

This repo is a **clean, reusable template** that avoids both traps.

```
                       auc     ap  brier
all cells   model    0.959  0.936  0.023
            persist  0.937  0.815  0.031
onsets only model    0.574  0.036  0.014   ← where early warning actually matters
            persist  0.500  0.014  0.014
```

The model beats persistence overall. Forecasting **onsets**, meaning violence in cells that were quiet for the past 12 months, stays hard. Reporting this openly is the point.

## Features

| Module | Contents |
|---|---|
| `features.build_panel_features` | Temporal lags (1, 3, 12 months), months-since-last-event with exponential decay, **queen-neighbour spatial lags** (contagion), trend, static covariates. Every feature uses only data ≤ t. |
| `validation.rolling_origin_evaluate` | Expanding-window training with a horizon-aware gap, **isotonic calibration**, AUC / average precision / Brier, and a separate **onset-only evaluation** against persistence |
| `synthetic.make_conflict_panel` | Self-exciting, spatially contagious event process for testing and teaching |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
```

To use real data, aggregate ACLED or UCDP-GED events to **PRIO-GRID** 0.5° cells by month. You need columns `cell,row,col,month,events` plus any static covariates (population, terrain, distance to border, ethnic exclusion from GeoEPR, night lights).

## Data sources

ACLED (free for non-commercial use, registration required) · UCDP Georeferenced Event Dataset · PRIO-GRID covariates · GDELT · VIEWS forecasts for benchmarking

## Responsible use

Forecasts are probabilities for **aggregate areas**, not predictions about individuals or groups. They should inform prevention, humanitarian preparedness and analytic attention. They must not be used to target people or communities. Event data carries reporting bias: media coverage is uneven across regions and over time.

## References

- Hegre, H., et al. (2019). ViEWS: A political violence early-warning system. *Journal of Peace Research*, 56(2), 155–174. https://doi.org/10.1177/0022343319823860 — *Why here:* The ViEWS system, whose grid-month forecasting and out-of-sample evaluation design this repo mirrors.
- Tollefsen, A. F., Strand, H., & Buhaug, H. (2012). PRIO-GRID: A unified spatial data structure. *Journal of Peace Research*, 49(2), 363–374. https://doi.org/10.1177/0022343311431287 — *Why here:* PRIO-GRID, the 0.5° cell structure used as the spatial unit in `features.py`.
- Raleigh, C., Linke, A., Hegre, H., & Karlsen, J. (2010). Introducing ACLED: An armed conflict location and event dataset. *Journal of Peace Research*, 47(5), 651–660. https://doi.org/10.1177/0022343310378914 — *Why here:* ACLED, the event data recommended as the outcome variable.
- Mueller, H., & Rauh, C. (2022). The hard problem of prediction for conflict prevention. *Journal of the European Economic Association*, 20(6), 2440–2467. https://doi.org/10.1093/jeea/jvac025 — *Why here:* Shows why predicting conflict onset is much harder than persistence; the reason the validation reports onset skill separately.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.

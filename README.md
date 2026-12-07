# conflict-early-warning

Monthly grid-cell forecasts of political violence from open event data (UCDP GED, ACLED). Training never sees the future, probabilities are calibrated, and every result is compared with the simple baselines of "violence stays where it already is".

![CI](https://github.com/mvittorio-dev/conflict-early-warning/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

The worked example uses real data: UCDP Georeferenced Event Dataset (GED) events from 2008 to 2019 on 0.5° PRIO-GRID cells over Ethiopia, Somalia, Kenya, Djibouti and Eritrea, with population and distance covariates. The data ship with the repository (about 1 MB, see [`data/horn_of_africa/`](data/horn_of_africa/README.md)).

![Forecast map for December 2019](docs/figures/horn_forecast_map.png)

## Background

Early-warning systems such as ViEWS (Uppsala/PRIO), the US Political Instability Task Force and the EU Conflict Early Warning System help governments, NATO planners and humanitarian agencies decide where to pre-position attention and resources. Many published "conflict prediction" models look impressive only because they:

1. leak the future through random train/test splits, and
2. don't beat persistence. Predicting violence where violence already is gives a high AUC for free.

This repo is a template that avoids both. It reports skill separately for onsets, meaning violence in cells that were quiet for the previous 12 months, because that is where early warning would add something a desk officer does not already know.

## Worked example: Horn of Africa, 2014 to 2019

```bash
pip install -e ".[dev]"
python examples/horn_of_africa.py     # about 1 minute; figures into docs/figures
python examples/gis_outputs.py        # GeoTIFF, GeoPackage and Parquet into docs/sample_outputs
```

Setup:

- Unit: 860 PRIO-GRID cells (0.5°, about 55 km across) whose land lies mostly in the five countries.
- Outcome: at least one UCDP GED event (organised violence with at least one death) in the cell in the next month.
- Features at month t, using data up to t only: event counts over 1, 3 and 12 months, number of violent months in the last year, months since the last event and its exponential decay, events in the eight neighbouring cells, a 3-versus-12-month trend, log population in 2010, distance to the nearest international border and to the nearest national capital.
- Model: gradient-boosted trees with isotonic calibration. Expanding window: train on everything before the forecast month, refit every 6 months, forecast every month from January 2014 to December 2019 (72 months, 61,920 cell-month forecasts).
- Baselines: persistence (violent this month, so 100% next month, else 0%) and 12-month history (share of the last 12 months that were violent).

Results ([`docs/sample_outputs/horn_metrics.csv`](docs/sample_outputs/horn_metrics.csv)):

```
                         AUC     AP   Brier  violent cell-months
all cells    model     0.905  0.384  0.0206   1683
             history   0.844  0.331  0.0213
             persist   0.644  0.113  0.0376
onsets only  model     0.779  0.034  0.0074    402
             baselines 0.500  0.008  0.0075        (base rate 0.75%)
```

AUC: how well the forecast ranks violent cells above quiet ones (0.5 is random). AP (average precision): the same for the top of the list, where it matters for a watch list; random scores equal the base rate. Brier: mean squared error of the probabilities, lower is better.

In plain terms: the model is clearly better than "last month's map", only somewhat better than a 12-month history of where violence happened, and on onsets it is better than chance but still weak. Of 402 onsets, a 30-cell watch list of quiet cells would have caught about one in four.

### What each figure shows

**Forecast map** (top of this page, `horn_forecast_map.png`). The probability of at least one UCDP event in each cell in December 2019, made with data up to November 2019. What a reader takes from it: risk is concentrated in south-central Somalia (the al-Shabaab insurgency along the Juba and Shabelle valleys and around Mogadishu), along the Kenya–Somalia border, and in scattered cells in Ethiopia; most of Ethiopia, Eritrea and Djibouti is below 2%. Implication: this is a prioritisation map for analytic attention and humanitarian preparedness, not a prediction about any town or group. The colour classes are unequal on purpose (0–1%, 1–2%, 2–5%, ...) because most cells sit near zero.

![Forecast, observed and watch list](docs/figures/horn_observed_vs_forecast.png)

**Observed vs forecast** (`horn_observed_vs_forecast.png`). A: the same forecast. B: the 47 UCDP events recorded in December 2019 (dots sized by deaths) and the cells they fall in. C: if analysts had watched the 30 highest-risk cells, 13 of them saw violence (hits), 17 stayed quiet (false alarms), and 16 violent cells were outside the list (misses). Implication: in a typical month a 30-cell watch list covers a bit under half of the violent cells (46% over the whole test period). Most misses are cells next to or near the flagged area in Somalia, plus isolated events in Ethiopia and Kenya that nothing in recent history pointed to.

![Onset map](docs/figures/horn_onset_map.png)

**Onset map** (`horn_onset_map.png`). For 2019 only: the average forecast for each cell over the months when it was quiet for the previous 12 months, with a circle where violence did break out (72 onsets). Hatched cells were violent all year, so they never count as onsets. Implication: onset risk is highest next to active areas (central and southern Somalia, Kenya's border counties) and lower in the Ethiopian highlands, yet many onsets happen in cells the model rated at 0.5–2%. That is the honest picture of onset forecasting from event history alone: useful for ranking, far from a warning that a specific place is about to see violence.

![Reliability](docs/figures/horn_reliability.png)

**Reliability diagram** (`horn_reliability.png`). Each point groups forecasts with similar probabilities (deciles, with the top decile split further) and shows how often violence followed. Points on the diagonal mean that "a 10% forecast" happened about 10% of the time. The model is close to the diagonal across three orders of magnitude, for all cells and for onset candidates; the onset panel's top bin (about 11% forecast, 6% observed) is based on few cases and is somewhat over-confident. The orange diamond shows why persistence is a poor probability: it says 100% for every violent cell, and violence followed only 31% of the time. Implication: the numbers can be read as probabilities, which matters if they feed a decision with costs (for example how many cells to monitor, or how to split a budget).

![Cell time series](docs/figures/horn_cell_timeseries.png)

**Four cells over time** (`horn_cell_timeseries.png`). Monthly forecast (blue), 12-month history (green dashed) and months with violence (shaded). Mogadishu is violent every month and both lines sit at 100%. Beledweyne switches on and off; forecasts hover around 30–70%, which is the right answer for a coin-flip cell. Lamu county (Kenya) had no events in the data before the al-Shabaab attacks on Mpeketoni in June 2014; the model gave it 0.6% for May and 1.6% for June, and raised the risk to 36% only after the attacks. The Nekemte area (western Ethiopia) shows the same pattern: before the violence against civilians during the Oromo protests began in December 2015, the forecast was about 3%; it rose to 30–70% in the following months. Implication: models built on event history react to violence quickly but do not anticipate it in quiet places. Anticipating onsets needs other information (political events, elections, displacement, prices, local reporting).

![Watch-list capture](docs/figures/horn_vs_baselines.png)

**Comparison with the baselines** (`horn_vs_baselines.png`). If each month you flag the top k cells, what share of violent cell-months do you catch? Left, all cells: at k = 30 the model catches 46%, the 12-month history 44%, persistence 31%, random cells 4%. Right, onsets only: the model catches 25% at k = 30 and 57% at k = 120; both baselines give every quiet cell the same score, so they are no better than random. Implication: for "where will violence continue" a simple history map does nearly as well as the model; the model's added value is mainly in ranking quiet cells.

### Limits

- Reporting bias. GED is built from news, NGO and UN reports. Places with little media access, few phones or internet shutdowns are under-reported, and coverage changes over time (Weidmann 2016). The model learns where violence gets reported, so it can under-rate risk exactly where information is poorest.
- Onsets are hard. Most violent cell-months are continuations; true onsets are rare (0.75% of quiet cell-months) and largely unpredictable from event history (Mueller & Rauh 2022). Treat the onset scores as a ranking, not a warning.
- Threshold. "At least one event" counts a single deadly clash and a month of heavy fighting the same. Forecasting fatalities or escalation needs a different target.
- Coverage. GED 20.1 ends in December 2019, so the 2020–2022 Tigray war is not in the example. GED only covers lethal organised violence; protests, riots and non-lethal repression are missing.
- Static covariates only. Population (2010), distance to borders and to capitals change slowly or not at all; there are no political, economic or climate variables.
- One region, one period. The numbers above describe this setup and should not be quoted as the skill of conflict forecasting in general.

## Synthetic test panel

`python examples/demo.py` runs the same pipeline on a synthetic self-exciting, spatially contagious event process (`cew.synthetic.make_conflict_panel`). It is used in tests and teaching; nothing in it is real.

```
                       auc     ap  brier
all cells   model    0.970  0.949  0.018
            persist  0.937  0.815  0.031
            hist12   0.957  0.922  0.022
onsets only model    0.656  0.041  0.014
            persist  0.500  0.014  0.014
```

![Synthetic demo](docs/figures/conflict_early_warning.png)

## Package contents

| Module | Contents |
|---|---|
| `features.build_panel_features` | Temporal lags (1, 3, 12 months), violent months in the last year, months-since-last-event with exponential decay, queen-neighbour spatial lags (contagion; cells missing from the panel, such as sea, count as zero), trend, static covariates. Every feature uses only data up to t. |
| `validation.rolling_origin_evaluate` | Expanding-window training with a horizon-aware gap, isotonic calibration, AUC / average precision / Brier, and a separate onset-only evaluation against persistence and 12-month history |
| `grid` | PRIO-GRID ids and cell polygons, clipping a grid to country borders, international land borders, distances in km, summing a population raster to cells, aggregating point events to a complete cell-month panel |
| `datasets.load_horn_of_africa` | Loads the shipped UCDP GED / WorldPop / Natural Earth example as a cell-month panel |
| `plotting` | Map helpers (basemap, scale bar, north arrow, binned probability colour bar), reliability table with intervals, watch-list capture curve |
| `pipeline.horn_forecasts` | The full Horn of Africa run in one call |
| `synthetic.make_conflict_panel` | Self-exciting, spatially contagious event process for testing and teaching |
| `geoout` | GeoTIFF and GeoPackage/GeoParquet writers |

## Using your own data

Aggregate events to PRIO-GRID 0.5° cells by month. You need columns `cell,row,col,month,events` plus any static covariates (population, terrain, distance to border, ethnic exclusion from GeoEPR, night lights). `cew.grid.events_to_panel` does this from a GED-style event table, and `scripts/fetch_horn_data.py` shows the whole chain from raw sources: clipping cells to borders, distances, population, events.

## Data sources

- UCDP Georeferenced Event Dataset: CC BY 4.0, may be redistributed with attribution. Used in the example.
- ACLED: free for non-commercial use after registration, but its terms do not allow redistributing the data, so it is not shipped here. The code works the same with ACLED events.
- PRIO-GRID covariates, WorldPop and GPW population, GDELT, and VIEWS forecasts for benchmarking.

## Responsible use

Forecasts are probabilities for aggregate areas, not predictions about individuals or groups. They should inform prevention, humanitarian preparedness and analytic attention. They must not be used to target people or communities. Event data carries reporting bias: media coverage is uneven across regions and over time.

## Maps and GIS files

`python examples/gis_outputs.py` writes the December 2019 forecast as standard GIS files (EPSG:4326, one pixel or polygon per PRIO-GRID cell). Copies are in [`docs/sample_outputs/`](docs/sample_outputs/).

| File | Contents |
|---|---|
| [`forecast.tif`](docs/sample_outputs/forecast.tif) | GeoTIFF, 33°–51.5° E, 5° S–18° N. Bands: `p_event_next_month`, `observed_next_month`, `events_last_12m`, `onset_candidate`, `pop_2010`. NaN outside the five countries. |
| [`forecast_cells.gpkg`](docs/sample_outputs/forecast_cells.gpkg) | GeoPackage with three layers: `forecast` (one polygon per cell with the forecast, the outcome, both baselines and the covariates), `events` (the 47 UCDP events of December 2019 with UCDP's fields), `countries` (Natural Earth outlines) |
| [`forecasts_oos.parquet`](docs/sample_outputs/forecasts_oos.parquet) | Every out-of-sample forecast, January 2014 to December 2019 (cell id, month, outcome, model, baselines, onset flag); join to the cells on `gid` |

The GeoTIFFs are tiled and compressed, with named bands. Both formats open directly in ArcGIS Pro (Add Data, or drag into the map), QGIS (Layer > Add Layer, or drag and drop) and GeoLibre, and in Python:

```python
import rasterio
with rasterio.open("docs/sample_outputs/forecast.tif") as src:
    print(src.crs, src.descriptions)
    band1 = src.read(1)

import geopandas as gpd
print(gpd.list_layers("docs/sample_outputs/forecast_cells.gpkg"))
gdf = gpd.read_file("docs/sample_outputs/forecast_cells.gpkg", layer="forecast")
```

The writers are in `cew.geoout` (`write_geotiff`, `write_vector`, `polygons_from_labels`), so you can produce the same outputs from your own data. They need `pip install ".[gis]"` (rasterio, geopandas, pyarrow).

## Learning with this repo

If you are studying forecasting, this repo doubles as a course module: framing conflict as a prediction problem, rolling-origin validation and leakage, baselines and calibration. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Hegre, H., et al. (2019). ViEWS: A political violence early-warning system. *Journal of Peace Research*, 56(2), 155–174. https://doi.org/10.1177/0022343319823860
  The ViEWS system, whose grid-month forecasting and out-of-sample evaluation design this repo mirrors.
- Hegre, H., et al. (2021). ViEWS2020: Revising and evaluating the ViEWS political Violence Early-Warning System. *Journal of Peace Research*, 58(3), 599–611. https://doi.org/10.1177/0022343320962157
  The current ViEWS model suite and its evaluation, including how it scores against simple baselines; the more recent reference for the design this repo follows.
- Tollefsen, A. F., Strand, H., & Buhaug, H. (2012). PRIO-GRID: A unified spatial data structure. *Journal of Peace Research*, 49(2), 363–374. https://doi.org/10.1177/0022343311431287
  PRIO-GRID, the 0.5° cell structure and numbering used in `grid.py` and the example.
- Sundberg, R., & Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research*, 50(4), 523–532. https://doi.org/10.1177/0022343313484347
  The UCDP GED, the source of the events in the worked example.
- Pettersson, T., & Öberg, M. (2020). Organized violence, 1989–2019. *Journal of Peace Research*, 57(4), 597–613. https://doi.org/10.1177/0022343320934986
  The article released with GED version 20.1, the version used in the example.
- Raleigh, C., Linke, A., Hegre, H., & Karlsen, J. (2010). Introducing ACLED: An armed conflict location and event dataset. *Journal of Peace Research*, 47(5), 651–660. https://doi.org/10.1177/0022343310378914
  ACLED, the main alternative event source; the code works with it unchanged.
- Tatem, A. J. (2017). WorldPop, open data for spatial demography. *Scientific Data*, 4, 170004. https://doi.org/10.1038/sdata.2017.4
  WorldPop, the source of the 2010 population covariate (dataset DOI 10.5258/SOTON/WP00647).
- Weidmann, N. B. (2016). A closer look at reporting bias in conflict event data. *American Journal of Political Science*, 60(1), 206–218. https://doi.org/10.1111/ajps.12196
  Shows that media-based event data miss more violence where communication coverage is poor; the basis of the reporting-bias limit above.
- Mueller, H., & Rauh, C. (2022). The hard problem of prediction for conflict prevention. *Journal of the European Economic Association*, 20(6), 2440–2467. https://doi.org/10.1093/jeea/jvac025
  Shows why predicting conflict onset is much harder than persistence; the reason the validation reports onset skill separately.

Data: UCDP GED 20.1 (Uppsala Conflict Data Program, CC BY 4.0); WorldPop (CC BY 4.0); Natural Earth (public domain). Details in [`data/horn_of_africa/README.md`](data/horn_of_africa/README.md).

## Citation and license

See [`CITATION.cff`](CITATION.cff). Code MIT-licensed; the shipped data keep their own licences (above).

---
Maintained by Michele Vittorio.

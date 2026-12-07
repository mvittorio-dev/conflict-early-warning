# Learning with conflict-early-warning

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning forecasting for political violence or other rare events is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py` (synthetic panel) and `python examples/horn_of_africa.py` (real UCDP data, about a minute). The exercises use the synthetic panel `cew.synthetic.make_conflict_panel()`, a self-exciting, spatially contagious event process, so they run in seconds.

**A note on responsibility:** these forecasts concern real places and people. Please read the "Responsible use" and "Limits" sections of the README before presenting results to anyone.

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. Predictive modelling

### 1.1 ● How would you formulate conflict forecasting as a machine-learning problem?

Explain feature engineering, target variables, prediction horizons and class imbalance.

*Look at:* `build_panel_features()` in [`src/cew/features.py`](src/cew/features.py), and the setup of the worked example in the README.

<details><summary>Answer sketch</summary>

- **Unit of analysis.** A cell-month: a 0.5° PRIO-GRID cell (about 55 km) in a calendar month. Country-months are the alternative, coarser unit.
- **Target.** A precise, observable definition: here, "at least one UCDP GED event in the cell at t + h". The threshold matters. One death and a month of heavy fighting count the same, so for escalation you would forecast fatality bands or counts instead.
- **Horizon h.** How far ahead the forecast looks. Every feature must use data available at time t *only*. Longer horizons are more useful for planning and less accurate.
- **Features:**
  - *History:* events this month, over 3 and 12 months; months since the last event and its exponential decay (as in ViEWS).
  - *Space:* events in neighbouring cells (`nb_ev_t`) capture contagion.
  - *Trend:* `trend_3v12`, recent activity against the yearly average.
  - *Structure:* population, distance to a border or capital, terrain.
  - What is missing: politics, elections, prices, displacement, climate. These are where onset signal would have to come from.
- **Class imbalance.** In the Horn of Africa example, violent cell-months are a small minority, and onsets are 0.75% of quiet cell-months. So:
  - use AP (average precision) and Brier score, not accuracy;
  - report onsets separately;
  - leave the training data unbalanced if you need probabilities, or re-calibrate after balancing.
</details>

### 1.2 ●● Read the features as a forecaster

For one cell in the synthetic panel, plot `ev_t`, `months_since`, `decay_since` and `nb_ev_t` over time. Which feature would you expect to dominate for continuing violence, and which could ever help with an onset? Check your guess with permutation importance on a model trained on months 0-47.

---

## 2. Temporal validation

### 2.1 ● Why can a random train/test split mislead in conflict forecasting? Explain rolling-window validation and temporal leakage.

*Look at:* `rolling_origin_evaluate()` in [`src/cew/validation.py`](src/cew/validation.py).

<details><summary>Answer sketch</summary>

- **Random splits put the future in the training set.** A model trained on 2018 and tested on 2016 knows things nobody knew in 2016: which insurgency grew, which ceasefire held. Conflict processes also drift (new actors, new regions), so random splits overstate how well a model will do next month.
- **Rolling-origin (expanding window) validation.** For each forecast month m, train only on rows whose target was observed by m (`month <= m − horizon` in the code), then forecast m, m+1 and so on. Refit periodically (every 6 months here). It mimics exactly what an analyst could have done in real time.
- **Temporal leakage.** This is any information from after the forecast time getting into the features or the training data. Common forms:
  - centred moving averages;
  - features computed on the full series (normalising with the full-period mean);
  - targets aligned at t instead of t + h;
  - data revisions (event datasets are revised after release);
  - using the outcome month's covariates.
- **Spatial dependence** is a second leak. Neighbouring cells share information, so for some questions you also need spatial blocking.
</details>

### 2.2 ●● Leak on purpose, and watch the score explode

```python
from cew.synthetic import make_conflict_panel
from cew.features import build_panel_features
from cew.validation import rolling_origin_evaluate

panel = make_conflict_panel(n=25, months=72, seed=1)
X, y = build_panel_features(panel, static_cols=("pop_z", "mountains", "dist_border"))
cols = [c for c in X.columns if c not in ("cell", "row", "col", "month")]
honest, _ = rolling_origin_evaluate(X, y, cols, first_test_month=48, calibrate=False)

X = X.copy()   # a "harmless" smoothing that uses a centred window: it includes next month
X["ev_3m_centred"] = X.groupby("cell")["ev_t"].transform(lambda s: s.rolling(3, center=True, min_periods=1).sum())
leaky, _ = rolling_origin_evaluate(X, y, cols + ["ev_3m_centred"], first_test_month=48, calibrate=False)
print(honest.round(3)); print(leaky.round(3))
```

With the centred window, AUC and AP jump to 1.0, even for onsets. Explain exactly which value leaks, and why the rolling-origin split does *not* protect you from a leaky *feature*.

### 2.3 ●● Random split versus rolling origin

Score the same model with a shuffled `KFold` over all rows and compare it with the rolling-origin result. On this synthetic panel the gap is small. Why? (Hint: the synthetic process is *stationary*, so its rules never change.) Then run both on the Horn of Africa data, where the processes do change, and compare again.

---

## 3. Comparing with baselines and calibrating

### 3.1 ● How would you compare a sophisticated model with a persistence baseline? Which metrics would you use, and how would you calibrate probabilities?

*Look at:* the `persist` and `hist12` baselines in `validation.py`, `reliability_table()` and `capture_curve()` in [`plotting.py`](src/cew/plotting.py).

<details><summary>Answer sketch</summary>

- **Baselines.** Persistence ("violent next month if violent this month") and the 12-month history are hard to beat for *continuing* violence. Always report them next to the model. In the Horn example the model beats persistence clearly and history only modestly.
- **Metrics:**
  - *AUC* for ranking.
  - *AP* for the top of the list. Random scoring gets AP equal to the base rate, so compare with that.
  - *Brier score* for probability accuracy. Use a Brier *skill score* relative to a baseline.
  - *Capture curves* answer the decision question directly: "if we watch k cells, what share of violence do we catch?"
- **Report onsets separately.** Persistence scores zero there by construction, so that is where a model can add value.
- **Calibration.** Isotonic regression (`CalibratedClassifierCV(method="isotonic")`), fitted on *training* folds only, so that a forecast of 10% comes true about 10% of the time. Check with a reliability diagram. Persistence is badly calibrated: it says 100%, and violence followed 31% of the time in the example.
- **Significance.** Compare models month by month with a paired test or a block bootstrap over months. A single summary number hides month-to-month variation.
</details>

### 3.2 ●●● Decide k with costs

Suppose monitoring a cell costs 1 unit, and a missed onset costs 50. Using the calibrated probabilities from the Horn example, choose the number of cells to watch each month that minimises expected cost. How does the answer change if the probabilities are *not* calibrated?

---

## 4. Going further and responsibility

- ●●● **ACLED instead of UCDP.** The loaders accept any event table with dates and coordinates. What changes in the target definition when the data include non-lethal events?
- ●●● **Reporting bias.** Weidmann (2016) shows that events are under-reported where communication coverage is poor. Design a check on whether the model rates poorly covered cells lower.
- ●●● **Ethics.** Who should see a watch list? What could go wrong if forecasts are used for targeting rather than prevention or preparedness? How would you communicate a 3% probability to a non-specialist so that it is neither ignored nor over-read?

## Further reading

The references in the [README](README.md#references): Hegre et al. (2019, 2021) on ViEWS, Tollefsen et al. (2012) for PRIO-GRID, Sundberg & Melander (2013) for UCDP GED, Weidmann (2016) on reporting bias, and Mueller & Rauh (2022) on why onsets are hard to predict.

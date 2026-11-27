# Day-ahead wind power forecasting for wind farm nomination

*Data Science Bootcamp 2026 · capstone project*

Can machine learning make a wind farm's day-ahead production forecast more accurate, and does that reduce the cost of imbalances? This project corrects the ECMWF weather forecast for one real wind farm, Hill of Towie in Scotland (21 turbines, 48.3 MW), with two years of measured turbine data, and tests the result on an unseen winter with real British market prices.

## Key results

Test period: December 2025 – April 2026, day-ahead hours (lead 25–48 h) of the 00 UTC forecast, 3,051 hours with prices.

| | Raw forecast | ML forecast | Change |
|---|---|---|---|
| Energy error, NMAE (% of capacity) | 11.40 % | 10.48 % | −0.92 points (−8.1 %), 95 % interval −1.27 to −0.58 points |
| Imbalance energy | 16,800 MWh | 15,441 MWh | −1,359 MWh (−8.1 %) |
| Settled imbalance cost, GB single price | £17,177 | £15,616 | £1,561 saved, 95 % interval −£7.3k to +£9.8k |

- **The gain is consistent:** the ML wind error is lower at 47 of 49 lead times, the ML energy error at all 24 day-ahead lead times, and the imbalance falls by 6.9–9.0 % in every test month.
- **Inputs matter more than the algorithm:** a statistical power curve without machine learning already reaches 10.54 %. ML and the curve are equally accurate (difference −0.38 to +0.24 points), but at GB prices the ML model's errors were £5.8k cheaper to settle (a borderline result).
- **Accuracy is not the same as savings:** under Britain's single imbalance price an error sometimes costs money and sometimes earns it. The £1,561 saving is positive in every month but too small, next to hourly price swings, to rule out zero.

## Why this matters

The power grid must be balanced at every moment. Every power plant tells the market one day ahead how much it will produce in each hour; this plan is the **nomination**. A gas plant can decide how much to produce. A wind farm cannot: its nomination is only as good as tomorrow's weather forecast.

When real production differs from the nomination, the difference, the **imbalance**, is settled at the imbalance price and covered by other plants at short notice. Better forecasts can mean lower costs for the wind farm, less backup power for the grid and easier integration of wind energy. How much money they save depends on the market's settlement rules, which is one of the findings of this project.

## Problem

Day-ahead wind forecasts come from numerical weather prediction (NWP) models. ECMWF's model works with grid cells about 9 km wide, so it cannot see hills, forests or the wind farm itself, and fronts may arrive a few hours early or late. These errors grow when wind is turned into power: on the steep part of the power curve, 9 m/s instead of a forecast 8 m/s (+12.5 % wind) means about 39 % more energy.

## Data

| Source | Content | Period | In this repository |
|---|---|---|---|
| [Hill of Towie open dataset v2.1.0](https://doi.org/10.5281/zenodo.22662930) (CC BY 4.0) | 10-min SCADA, 21 Siemens SWT-2.3-VS-82 turbines (48.3 MW, hub 59 m) | Apr 2024 – Apr 2026 | `data/SCADA/*.parquet` (notebook 1) |
| [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api) (CC BY 4.0) | ECMWF IFS HRES 9 km, runs 00 and 12 UTC, lead 0–48 h, one grid point (57.505° N, 3.077° W) | Apr 2024 – Apr 2026 | `data/nwp/open_meteo_single_runs.csv` (notebook 2) |
| [Elexon BMRS API](https://data.elexon.co.uk/bmrs/api/v1) (Elexon Public Data Licence) | Market index price (MID) and system imbalance price (SIP), half-hourly | Dec 2025 – Apr 2026 | `figs/gb_prices_half_hourly.csv` (notebook 5) |

Raw SCADA files are not stored here. To rerun notebook 1, download `2024.zip`, `2025.zip`, `2026.zip` and `Hill_of_Towie_turbine_metadata.csv` from [Zenodo](https://zenodo.org/records/22662930) and unzip each year into `data/2024/`, `data/2025/` and `data/2026/`. The processed Parquet files are included, so notebooks 3–5 run without the raw data.

### Study location and the NWP grid

![Wind turbines and the ECMWF IFS HRES 9 km grid](data/ifs_grid_map_57.506N_3.068W.png)

*Hill of Towie wind turbines (blue triangles), the ECMWF IFS HRES grid points (O1280, ~9 km) and the area in which each grid point is the nearest one. The orange star is the study location (57.505° N, 3.077° W) and the shaded cell is the grid point used for the NWP forecasts. Map data © OpenStreetMap contributors.*

## Method

```mermaid
flowchart LR
    A["ECMWF IFS forecast<br/>00 and 12 UTC runs"] --> F["32 features per hour<br/>from the same run"]
    S["SCADA, 10 min<br/>21 turbines"] --> T["Cleaning and<br/>hourly targets"]
    F --> W["Wind correction<br/>Ridge, Random Forest, XGBoost"]
    F --> E["Energy model<br/>XGBoost, absolute-error loss"]
    T -. train and check .-> W
    T -. train and check .-> E
    E --> N["Hourly energy forecast<br/>= nomination"]
    N --> M["Imbalance and settlement<br/>Elexon MID and SIP"]
```

**Targets.** The hour label is the end of the hour. The energy target is the hourly energy per turbine (farm mean over clean turbines). The wind target is the measured hourly mean wind at hub height; the forecast wind for hour H is the mean of the NWP values at H−1 and H, extrapolated from 10 and 80 m to 59 m with a power law.

**Cleaning.** A 10-minute interval is clean if all stop, curtailment, icing and missing-data checks pass (90.6 %). A turbine-hour counts only if all six intervals are clean, and a farm hour only if at least 15 of the 21 turbines are clean.

**Features (32).** Hub-height wind and its neighbours in time (±1 h), 7- and 13-hour centred means, minimum, maximum and spread, the wind trend, wind shear and its 7-hour mean, wind veer, wind components and direction at 10 and 80 m, pressure and temperature tendencies, time of day and lead time. All come from the same forecast run, so nothing from the future is used.

**Validation.** Chronological split by forecast run: training April 2024 – November 2025 (1,181 runs), test December 2025 – April 2026 (297 runs), with a 48-hour gap. Settings were chosen by 5-fold cross-validation on whole runs in time order (20 random combinations per model).

**Models and benchmarks.**

| Forecast | What it does |
|---|---|
| Raw forecast + measured curve | ECMWF wind through the turbines' measured power curve |
| Statistical power curve (MOS, no ML) | Median measured energy for each 0.5 m/s bin of the 7-hour mean forecast wind |
| ML: wind correction + curve | XGBoost predicts the wind error; corrected wind through the measured curve |
| ML: hourly energy (final) | XGBoost predicts hourly energy directly, absolute-error loss, 401 trees (early stopping) |

**Metrics.** Energy: NMAE, the average hourly error as % of rated power (2.3 MW per turbine). Wind: RMSE in m/s. Money: for each hour, cost = (MID − SIP) × (actual − nominated), Britain's single imbalance price, with half-hourly prices averaged to hours. Uncertainty: 95 % intervals from resampling whole test days.

## Results

### Wind correction (test, all lead times)

| Model | CV RMSE (m/s) | Test RMSE (m/s) |
|---|---|---|
| Raw NWP | 1.533 | 1.632 |
| Mean correction | 1.529 | 1.607 |
| Ridge (linear) | 1.451 | 1.642 |
| Random Forest | 1.445 | 1.555 |
| **XGBoost** | **1.443** | **1.547** |

The three ML models are equal within the fold-to-fold spread in cross-validation (±0.15 m/s). On the unseen winter the linear model fell back to the raw level; the tree models kept their gain. The most useful inputs were the 13-hour mean wind, wind shear and the wind trend.

### Day-ahead energy (00 UTC run, lead 25–48 h)

| Forecast | NMAE | Change vs raw (95 % interval) |
|---|---|---|
| Raw forecast + measured curve | 11.40 % | — |
| Statistical power curve (no ML) | 10.54 % | −1.15 to −0.57 points |
| ML: wind correction + curve | 10.62 % | −1.13 to −0.42 points |
| **ML: hourly energy (final)** | **10.48 %** | **−1.27 to −0.58 points** |

For reference, a perfect wind forecast through the measured curve would give 1.36 %: the remaining error comes from the wind forecast, not from the conversion to energy.

![Day-ahead energy error by forecast](figs/modelling_farm_energy_model_comparison.png)

### Imbalance and money (GB single imbalance price)

| Forecast | Imbalance (MWh) | Settled cost | Saving vs raw |
|---|---|---|---|
| Raw forecast | 16,800 | £17,177 | — |
| Statistical power curve | 15,534 | £21,444 | −£4,267 |
| ML: wind correction + curve | 15,648 | £15,835 | +£1,342 |
| **ML: hourly energy** | **15,441** | **£15,616** | **+£1,561** |

- The ML saving is positive in each month (£122–£518) but its 95 % interval, −£7.3k to +£9.8k, contains zero. The imbalance reduction itself is solid: 8.1 %, interval 5.1–11.1 %.
- Imbalance was cheap to begin with: £17,177 in five months is £0.29 per MWh produced, because the gap between SIP and MID averaged almost zero (−£0.45/MWh) and changed sign from hour to hour.
- What-if, not measured: if every MWh of imbalance always cost the hourly price gap, as under dual pricing, the ML saving would have been about £20,000.
- “Naive” figures such as |imbalance| × market price are not costs under single pricing and are not used.

The intervals for the imbalance reduction, the settled saving and the ML-vs-curve comparisons, the energy error by lead time and the what-if were computed from `figs/day_ahead_energy_farm.csv` and the price file, with the same day-block bootstrap as in the notebook.

![Imbalance and savings by month](figs/modelling_farm_imbalance_and_savings.png)

### Single turbines

| Run | Raw NMAE | ML NMAE | Imbalance change | Settled saving |
|---|---|---|---|---|
| Farm (main result) | 11.40 % | 10.48 % | −8.1 % | +£1,561 |
| Every turbine separately | 13.76 % | 11.67 % | −10.4 % | −£346 |
| Turbine with the largest raw error (2304522) | 19.22 % | 12.56 % | −34.6 % | −£749 |

Single turbines gain more because they have larger local biases, but the farm is what is nominated and settled. The “worst” turbine was chosen for having the largest error, so its gain is not representative.

## Limitations

- One wind farm, one winter (five months), one weather model at one grid point.
- Only clean operating hours: storm hours are under-represented and outages are excluded, so the result covers the weather part of the error.
- Hourly settlement instead of half-hourly; all turbines are assumed available in the energy totals.
- The test winter was looked at during development; a fresh hold-out (for example May 2026 onwards) would remove that optimism.
- A Dynamic Yaw control campaign ran on 14 turbines inside the test period and was not filtered.
- The financial figures are a simulation with public prices, not the owner's actual imbalance bills or trading results.

## How to run

```bash
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` in order; each one reads the output of the previous one.

1. `1_analysis_SCADA.ipynb` selects about 30 SCADA columns and saves turbine- and farm-level Parquet files to `data/SCADA/` (needs the raw Zenodo files).
2. `2_download_meteo.ipynb` downloads every ECMWF run from Open-Meteo and saves `data/nwp/open_meteo_single_runs.csv`.
3. `3_df4ml.ipynb` cleans the SCADA data, builds hourly targets and NWP features, and saves `data/ds4ml/df4ml.parquet`.
4. `4_EDA_of_df4mlparquet.ipynb` produces the EDA figures and `figs/summary_eda.txt`.
5. `5_modelling.ipynb` trains and evaluates the models and computes imbalance and settlement. Set `DATA_LEVEL` to `"farm"` (main result), `"turbines"` or `"worst"`. Outputs go to `figs/`: `modelling_<level>_*.png`, `summary_modelling_<level>.txt`, `imbalance_savings_<level>.txt` and `day_ahead_energy_<level>.csv`. Elexon prices are downloaded once and cached in `figs/gb_prices_half_hourly.csv`.

The grid map is made with `python notebooks/ifs_grid_map.py --turbines data/SCADA/Hill_of_Towie_turbine_metadata.csv`.

## Repository structure

```
├── notebooks/
│   ├── 1_analysis_SCADA.ipynb
│   ├── 2_download_meteo.ipynb
│   ├── 3_df4ml.ipynb
│   ├── 4_EDA_of_df4mlparquet.ipynb
│   ├── 5_modelling.ipynb
│   └── ifs_grid_map.py
├── data/
│   ├── SCADA/          processed SCADA (Parquet) and turbine metadata
│   ├── nwp/            ECMWF forecasts from Open-Meteo (CSV)
│   ├── ds4ml/          modelling table df4ml.parquet
│   └── ifs_grid_map_57.506N_3.068W.png
├── figs/               figures, summaries, day-ahead energy and price CSVs
├── presentation/       final slides (PDF)
├── requirements.txt
├── LICENSE
└── README.md
```

## Key terms

| Term | Meaning |
|---|---|
| Nomination | The hourly production plan a power plant submits one day ahead |
| Imbalance | The difference between the nomination and real production |
| Day-ahead | A forecast for tomorrow, made today before the market deadline |
| NWP | Numerical weather prediction: a computer model of the atmosphere |
| SCADA | The wind farm's monitoring system; it records power, wind and turbine status every 10 minutes |
| Power curve | How much power a turbine produces at each wind speed |
| NMAE | Average size of the hourly energy error, as % of rated power |
| MOS | Model output statistics: a statistical correction of the forecast without machine learning |
| MID / SIP | Market index price / system imbalance price in Great Britain |

## Licence and attribution

- Code: MIT licence (see `LICENSE`).
- Hill of Towie SCADA data: released by RES on behalf of TRIG under CC BY 4.0 (citation below). The processed SCADA files in `data/` are derived from it under the same licence.
- Weather data: ECMWF IFS forecasts via Open-Meteo.com, CC BY 4.0.
- Contains BSC information that is available from Elexon at no charge and which is licensed under the [Elexon Public Data Licence](https://elexon.co.uk/?p=181902).
- RES, TRIG, ECMWF, Open-Meteo and Elexon have not reviewed or endorsed this work.

## Citation

- Clerc, A., & Lingkan, E. (2026). *Hill of Towie wind farm open dataset* (v2.1.0). Zenodo. https://doi.org/10.5281/zenodo.22662930
- Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/ZENODO.7970649
- Elexon BMRS: market index data and system prices. https://data.elexon.co.uk/bmrs/api/v1

## Author

Aleksandar Zecevic – [@A3eko](https://github.com/A3eko)

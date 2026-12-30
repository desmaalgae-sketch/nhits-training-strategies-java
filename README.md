# Global, Grouped, and Local Training Strategies for N-HiTS in Daily Food Price Forecasting

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![NeuralForecast 3.3.0](https://img.shields.io/badge/NeuralForecast-3.3.0-0A7BBB.svg)](https://github.com/Nixtla/neuralforecast)
[![StatsForecast 2.1.1](https://img.shields.io/badge/StatsForecast-2.1.1-0A7BBB.svg)](https://github.com/Nixtla/statsforecast)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducibility package for the manuscript:

> **Global, grouped, and local training strategies for N-HiTS in daily food price forecasting: a designed experiment in Java, Indonesia**
> Algae Desma Fridasary, Ratna Nur Mustika Sanusi
> Mathematics Study Program, Department of Mathematics, Faculty of Mathematics and Natural Sciences, Universitas Negeri Semarang, Indonesia
> *JUTI: Jurnal Ilmiah Teknologi Informasi* (manuscript 2081, under review)

---

## Contents

1. [Overview](#1-overview)
2. [Key findings](#2-key-findings)
3. [Experimental design](#3-experimental-design)
4. [Repository structure](#4-repository-structure)
5. [Installation](#5-installation)
6. [Reproducing the results](#6-reproducing-the-results)
7. [Where each table and figure comes from](#7-where-each-table-and-figure-comes-from)
8. [Reproducibility notes](#8-reproducibility-notes)
9. [Data availability](#9-data-availability)
10. [Citation](#citation)
11. [License](#license)

---

## 1. Overview

Anyone who forecasts many related price series has to decide how much data each model learns from: **one model
for all series, one model per group, or one model per series**. This repository holds the code, the saved
forecasts, and the analysis notebooks of a designed experiment that answers this question for the
[N-HiTS](https://arxiv.org/abs/2201.12886) model on 24 daily retail food price series from Java, Indonesia
(6 provinces × 4 commodities, Bank Indonesia PIHPS data, 2018–2026).

The architecture of N-HiTS is held fixed. Only the way its training data are pooled changes:

| Strategy | Models trained | Series that share one model |
|---|:---:|---|
| **Global** | 1 | all 24 series |
| **Per commodity** | 4 | the 6 provinces of one commodity |
| **Per region** | 6 | the 4 commodities of one province |
| **Local** | 24 | each series on its own |

<p align="center">
  <img src="docs/figures/training_strategies.png" alt="The four training-data strategies on the 24 series; cells with the same pattern are trained together" width="900">
</p>

Every strategy is trained with five fixed random seeds under three configuration conditions. Each strategy is
also crossed with every tuned configuration, so that the effect of *pooling* can be separated from the effect
of the *hyperparameters*. The strategy is treated as a factor in a blocked factorial (repeated-measures) design,
with the 24 series as blocks nested within commodity and the seeds as replicates.

<p align="center">
  <img src="docs/figures/workflow.png" alt="Research workflow: data collection, preprocessing, data split, training strategies, configurations, rolling-origin forecasting, evaluation, statistical testing" width="900">
</p>

## 2. Key findings

All numbers below are produced by the notebooks in this repository (test period January–October 2026,
21 windows of 10 business days, MASE averaged over the 24 series and over five seeds).

| Result | Value | Notebook |
|---|---|---|
| Strategy effect under the original per-strategy tuning | significant (mixed-model LRT, p < 0.001) | 07 |
| Strategy effect after equal retuning | not significant (p = 0.17); MASE 0.867–0.896 | 05, 07 |
| Does the strategy effect depend on the tuning condition? | yes (direct interaction test, p < 0.001) | 07 |
| Variation explained in the crossed strategy × configuration design | configuration ≈ 8 × strategy | 07 |
| Retuned N-HiTS against the naive forecast (MASE 0.900) | 2–4% more accurate, not significant (Holm p ≥ 0.097) | 02, 07 |
| Retuned N-HiTS against ETS | on par | 02, 07 |
| Where pooling matters | rice only: the global model is 18% worse than per-commodity training | 07, 08 |

**In short:** in this setting, *how N-HiTS is configured matters more than how its training data are pooled*.
All conclusions are conditional on one test period.

<p align="center">
  <img src="results/figures/fig_mase_conditions.png" alt="Mean test MASE of the four strategies under the shared configuration, the original tuning and the equal retuning; dashed line marks the naive forecast" width="720">
</p>

## 3. Experimental design

| Item | Setting |
|---|---|
| Data | PIHPS business-day retail prices in traditional markets; Banten, DKI Jakarta, West Java, Central Java, DI Yogyakarta, East Java × bird's eye chili, curly red chili, shallots, medium-quality rice |
| Split | training 1 Jan 2018 – 31 Dec 2025; validation = 6 windows at the end of 2025 (tuning only); test = 21 non-overlapping windows in 2026 |
| Forecasting | rolling origin, horizon H = 10 business days, origins 10 business days apart; models trained once on data up to 31 Dec 2025 |
| Seeds | 42, 101, 202, 303, 404 (fixed before the experiments) |
| Main metric | MASE; the scale is the mean absolute price change over 5 business days (one working week) in the training data |
| Other metrics | RelMAE against the naive forecast, MAPE, MAE, RMSE, count of extreme forecasts (outside 0.5–2 × actual price) |
| Benchmarks | naive, drift, ARIMA (AutoARIMA; also refitted at every origin as a check), ETS (AutoETS), Theta (AutoTheta) |
| Statistical tests | linear mixed model with likelihood-ratio tests, within-series permutation tests (5,000), window-level quasi-F and permutation tests, window bootstrap of MASE ratios (5,000 samples), Holm correction |

**Configuration conditions.**

| Code | Configuration used by every strategy | Notebook |
|---|---|---|
| K1 | one shared configuration | 03 |
| K2 | the strategy's own configuration from the original tuning | 03 |
| K3 | the configuration tuned for the global strategy | 03 |
| K4 | the strategy's own configuration from an equal retuning (30 Optuna trials, wider regularised search space) | 05 |

Robustness checks: per-series standardisation and log transform (notebook 04), and retraining at every test
origin with an expanding window (notebook 06).

## 4. Repository structure

```
nhits-training-strategies-java/
├── data/
│   └── README.md               # data source, required schema, how to obtain the file
├── docs/figures/               # diagrams shown in this README
├── notebooks/                  # analysis notebooks 00–08, run in order
├── results/
│   ├── configs/                # configurations, tuning trials, run metadata
│   ├── predictions/            # saved test forecasts, one CSV per run
│   ├── tables/                 # tables written by the notebooks
│   ├── figures/                # figures written by the notebooks
│   └── README.md               # file naming and column conventions
├── src/nhits_java/
│   ├── core.py                 # data, calendar, windows, metrics, N-HiTS training
│   ├── baselines.py            # statistical benchmarks
│   ├── experiments.py          # cross design, scaling, equal retuning, expanding window
│   └── stats.py                # mixed models, permutation tests, window bootstrap
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

### notebooks/

| Notebook | Content |
|---|---|
| `00_workflow` | the research question, the protocol, and an inventory of the saved forecasts |
| `01_data_and_design` | price series, evaluation windows, share of days without a price change, MASE scale per series |
| `02_benchmarks` | naive, drift, ARIMA, ETS, and Theta on the same 21 test windows |
| `03_cross_design` | 4 strategies × 5 configurations × 5 seeds (conditions K1–K3) |
| `04_scaling` | per-series standardisation and log transform |
| `05_equal_retuning` | every strategy retuned with the same budget and search space (condition K4) |
| `06_expanding_window` | retraining at every test origin |
| `07_statistical_tests` | strategy effect, strategy × commodity and strategy × condition interactions, ratios against per-commodity training and against the benchmarks, per-commodity contrasts |
| `08_additional_analyses` | summary tables, RelMAE by horizon, usable horizon, extreme forecasts, stale prices, Ramadan/Eid windows, rice ceiling price, figures |

### src/nhits_java/

| Module | Contents |
|---|---|
| `core.py` | constants of the design (calendar, H, windows, seeds), data loading, rolling-origin windows, MASE scale, grouping of series per strategy, N-HiTS training and forecasting, metrics |
| `baselines.py` | StatsForecast benchmarks with the same windows and the same once-trained protocol as N-HiTS |
| `experiments.py` | resumable runners for the cross design, scaling, equal retuning (Optuna), and expanding-window experiments |
| `stats.py` | seed averaging, mixed-model LRT, permutation tests, window bootstrap ratios, quasi-F test, Holm correction, master tables |

## 5. Installation

**Requirements:** Python 3.11. A GPU is not required; the experiments were run on a 4-thread laptop CPU.

```bash
git clone https://github.com/desmaalgae-sketch/nhits-training-strategies-java.git
cd nhits-training-strategies-java
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used to produce the results.

## 6. Reproducing the results

1. Place `data_model.parquet` in `data/` (see [`data/README.md`](data/README.md)).
2. Open the notebooks from the `notebooks/` folder and run them in order, `00` → `08`.
   From the command line:
   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
   ```
3. Tables are written to `results/tables/` and figures to `results/figures/`.

Every notebook has a switch at the top:

| `RUN_EXPERIMENTS` | What happens | Time |
|---|---|---|
| `False` (default) | the notebooks read the saved forecasts in `results/predictions/` and recompute every metric, test, table, and figure | a few minutes; notebook 07 takes the longest (5,000 permutations and bootstrap samples per test) |
| `True` | runs whose forecast file is missing are trained first; existing files are never overwritten, so a run can be resumed | the full set took several days on a 4-thread laptop CPU |

## 7. Where each table and figure comes from

| Manuscript | Output | Notebook |
|---|---|---|
| Table 4 (configurations, training time) | `retuning_best_configs.csv`, `training_time.csv`, `results/configs/` | 05 |
| Table 5, Fig. 4 (accuracy under three conditions) | `summary.csv`, `fig_mase_conditions.png` | 08 |
| Table 6 (benchmarks) | `benchmarks.csv`, `vs_benchmarks.csv` | 02, 07 |
| Table 7 (MASE by commodity) | `per_commodity_mase.csv` | 08 |
| Table 8, Fig. 5 (RelMAE by horizon) | `per_horizon.csv`, `fig_relmae_horizon.png` | 08 |
| Fig. 6 (error by test window, Ramadan/Eid) | `per_window.csv`, `fig_mase_windows.png` | 08 |
| Table 9 (strategy effect and interactions) | `strategy_tests.csv` | 07 |
| Table 10 (ratios against per-commodity training) | `ratio_vs_per_commodity.csv` | 07 |
| Table 11 (strategy × condition) | `strategy_x_tuning.csv` | 07 |
| Fig. 7 (crossed strategy × configuration design) | `cross_design_mean_mase.csv`, `cross_design_anova.csv`, `fig_cross_heatmap.png` | 03, 07, 08 |
| Table 12 (within-commodity contrasts) | `per_commodity_tests.csv` | 07 |

## 8. Reproducibility notes

- **Seeds.** N-HiTS runs use the seeds 42, 101, 202, 303, and 404, chosen before any run. The five seeds are
  replicates of one experiment, not independent samples: errors are averaged over seeds before every test, and
  the 24 series (or the 21 test windows) are the units of analysis. The bootstrap uses seed 7 and the permutation
  tests use seeds 1 and 3, so re-running the notebooks gives identical tables.
- **No test-set leakage.** Hyperparameters, learning rates, and scaling choices were selected on the 2025
  validation windows only. The 2026 test windows were never used for any modelling decision.
- **Saved forecasts.** `results/predictions/` contains every test forecast used in the manuscript
  (196 files: 190 N-HiTS runs and 6 benchmarks, each 24 series × 21 windows × 10 steps), so all statistics can be checked without retraining.

> ⚠ **Retraining can differ slightly from the saved forecasts.** Neural network training on a different CPU,
> operating system, or library version can change the floating-point path and therefore the forecasts. The
> pinned versions in `requirements.txt` give the closest match. The tables in the manuscript are computed from
> the saved forecasts, which is what `RUN_EXPERIMENTS = False` reproduces exactly.

## 9. Data availability

The price data are public and come from Bank Indonesia's National Strategic Food Price Information Center
(PIHPS, <https://www.bi.go.id/hargapangan>). The prepared data file is not redistributed in this repository;
[`data/README.md`](data/README.md) describes its exact schema and preparation, and the file is available from the
corresponding author upon reasonable request.

## Citation

If you use this code or the saved results, please cite the article:

```bibtex
@article{fridasary_nhits_training_strategies,
  author  = {Fridasary, Algae Desma and Sanusi, Ratna Nur Mustika},
  title   = {Global, grouped, and local training strategies for {N-HiTS} in daily food price forecasting:
             a designed experiment in {Java}, {Indonesia}},
  journal = {JUTI: Jurnal Ilmiah Teknologi Informasi},
  note    = {Manuscript under review}
}
```

The citation will be updated with volume, pages, and DOI after publication. GitHub's *Cite this repository*
button reads [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE).

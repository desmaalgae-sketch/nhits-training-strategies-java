# Results

## predictions/

One CSV per run with the forecasts for the 21 test windows of 2026.

| Column | Meaning |
|---|---|
| `unique_id` | `"<Province>\|<Commodity>"` (names as in PIHPS) |
| `cutoff` | forecast origin (last observed business day) |
| `ds` | forecast target day |
| `h` | horizon in business days, 1–10 |
| `y_pred` | forecast price (IDR/kg) |

File names:

| Pattern | Experiment | Notebook |
|---|---|---|
| `baseline_<model>.csv` | naive, drift, ARIMA, ARIMA refitted at every origin, ETS, Theta | 02 |
| `nhits_<strategy>_cfg-<config>_s<seed>.csv` | cross design: strategy trained with a configuration (`shared` or the one tuned for `global`, `per_commodity`, `per_region`, `local`) | 03 |
| `scaler-<standard\|log>_<strategy>_<own\|reselected>-lr_s<seed>.csv` | input scaling, with the original or a re-selected learning rate | 04 |
| `retuned_<strategy>_s<seed>.csv` | equal retuning | 05 |
| `expanding_<strategy>_s<seed>.csv` | retraining at every test origin | 06 |

## configs/

| File | Content |
|---|---|
| `nhits_configs.json` | the shared configuration and the four configurations of the original tuning |
| `original_tuning_<strategy>.json` | full output of the original tuning per strategy |
| `retuning_<strategy>.json`, `retuning_<strategy>_trials.csv` | best configuration and all 30 Optuna trials of the equal retuning |
| `lr_<standard\|log>_<strategy>.json` | learning-rate re-selection for the scaling experiment |
| `nhits_*.json`, `scaler-*.json`, `retuned_*.json` | metadata of each run (configuration, seed, training time) |
| `expanding_run_log.csv` | test MASE and wall time of the expanding-window runs |
| `run_names.csv` | mapping from the internal run names used during the experiments to the file names used here |

### Glossary of metadata keys

The run metadata were written during the experiments with Indonesian keys and are kept unchanged, because the
code reads them as they are. Their meaning:

| Key or value | Meaning |
|---|---|
| `nama` | internal run name (see `run_names.csv`); `silang` = cross design, `ulang` = equal retuning |
| `strategi` | training strategy; `per_komoditas` = per commodity, `per_wilayah` = per region, `lokal` = local |
| `konfigurasi` | configuration used; `bersama` = shared, `cfg_<strategy>` = configuration tuned for that strategy |
| `varian` | learning rate in the scaling experiment: `sendiri` = the strategy's own (original) learning rate, `lr` = the re-selected learning rate |
| `hp`, `params` | hyperparameters passed to N-HiTS |
| `unit` | hidden units per layer |
| `henti_dini` | early stopping on or off |
| `detik_latih`, `detik_ramal` | training and forecasting time in seconds |
| `mase` | test MASE of the run (mean of 24 series) |
| `nilai` | validation MASE of the best retuning trial |
| `mase_validasi`, `mape_validasi` | validation MASE and MAPE |
| `mase_validasi_per_komoditas` | validation MASE per commodity |
| `konfigurasi_lama`, `mase_validasi_konfigurasi_lama` | the earlier (shared) configuration and its validation MASE |
| `trial_terbaik` | index of the best Optuna trial |
| `durasi_tuning_detik` | tuning time in seconds |
| `selesai`, `dicatat` | time stamp when the run finished or was recorded |
| `mase_val`, `lr` | validation MASE per candidate learning rate and the selected learning rate |

Commodity names follow PIHPS: Cabai Rawit Merah = bird's eye chili, Cabai Merah Keriting = curly red chili,
Bawang Merah Ukuran Sedang = shallots, Beras Kualitas Medium I = medium-quality rice. Province names: Jawa Barat =
West Java, Jawa Tengah = Central Java, Jawa Timur = East Java.

## tables/ and figures/

Written by the notebooks; see Section 7 of the main README for the link to each table and figure of the manuscript.

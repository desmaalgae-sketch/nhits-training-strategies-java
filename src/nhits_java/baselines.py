"""Benchmark models evaluated on exactly the same 21 test windows as N-HiTS.

Statistical benchmarks (StatsForecast): naive, drift, ARIMA (orders chosen by AutoARIMA), ETS (AutoETS)
and Theta (AutoTheta). Model form and parameters are selected once on the training data (refit=False) and
only the state is updated with new observations, the same protocol as N-HiTS, which is also trained once.
An ARIMA variant refitted at every origin is reported as a sensitivity check.
"""
from __future__ import annotations

import pandas as pd

from .core import FREQ, H, N_TEST, PRED, SEASON, STEP, TEST_START, load_data, read, tidy


def _save(pr: pd.DataFrame, name: str) -> None:
    tidy(pr[["unique_id", "cutoff", "ds", "y_pred"]]).to_csv(PRED / f"{name}.csv", index=False)


def statistical(names=("naive", "arima", "ets", "theta", "arima_refit")) -> None:
    """Fit the StatsForecast benchmarks. Existing forecast files are kept, so this can be resumed."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, Naive
    models = {"naive": (Naive(alias="y_pred"), False),
              "arima": (AutoARIMA(season_length=SEASON, alias="y_pred"), False),
              "ets": (AutoETS(season_length=SEASON, alias="y_pred"), False),
              "theta": (AutoTheta(season_length=SEASON, alias="y_pred"), False),
              "arima_refit": (AutoARIMA(season_length=SEASON, alias="y_pred"), True)}
    df = load_data()
    for n in names:
        if (PRED / f"baseline_{n}.csv").exists():
            continue
        m, refit = models[n]
        cv = StatsForecast(models=[m], freq=FREQ, n_jobs=1).cross_validation(
            df=df, h=H, step_size=STEP, n_windows=N_TEST, refit=refit)
        _save(cv.reset_index(), f"baseline_{n}")


def drift() -> None:
    """Naive forecast plus the average daily change over the training period."""
    p = PRED / "baseline_drift.csv"
    if p.exists():
        return
    df = load_data()
    tr = df[df["ds"] < TEST_START].groupby("unique_id")["y"]
    slope = (tr.last() - tr.first()) / (tr.size() - 1)
    n = read("baseline_naive")
    n["y_pred"] = n["y_pred"] + n["h"] * n["unique_id"].map(slope)
    _save(n, "baseline_drift")

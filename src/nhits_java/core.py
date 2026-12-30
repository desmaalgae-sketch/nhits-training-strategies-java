"""Shared definitions for the experiments: data, evaluation windows, metrics and N-HiTS training.

Every notebook imports this module, so the forecast origins, horizon and MASE scaling are
defined in exactly one place. Paths are relative to the repository root.
"""
from __future__ import annotations

import json
import logging
import time
import warnings
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "data_model.parquet"
RESULTS = ROOT / "results"
PRED, TABLES, FIGURES, CONFIGS = (RESULTS / x for x in ("predictions", "tables", "figures", "configs"))
for _p in (PRED, TABLES, FIGURES, CONFIGS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- study design
PROVINCES = ["Banten", "DKI Jakarta", "Jawa Barat", "Jawa Tengah", "DI Yogyakarta", "Jawa Timur"]
COMMODITIES = ["Cabai Rawit Merah", "Cabai Merah Keriting", "Bawang Merah Ukuran Sedang", "Beras Kualitas Medium I"]
COMMODITY_EN = dict(zip(COMMODITIES, ["Bird's eye chili", "Curly red chili", "Shallots", "Medium-quality rice"]))
PROVINCE_EN = {"Banten": "Banten", "DKI Jakarta": "DKI Jakarta", "Jawa Barat": "West Java",
               "Jawa Tengah": "Central Java", "DI Yogyakarta": "DI Yogyakarta", "Jawa Timur": "East Java"}

START, END, TEST_START = "2018-01-01", "2026-10-21", "2026-01-01"
FREQ = "B"          # business days
SEASON = 5          # one business week; also the lag of the MASE scale
H = 10              # forecast horizon (business days)
STEP = 10           # distance between forecast origins -> non-overlapping windows
N_VAL = 6           # validation windows at the end of 2025
N_TEST = (len(pd.bdate_range(TEST_START, END)) - H) // STEP + 1   # = 21 test windows
SEEDS = [42, 101, 202, 303, 404]   # fixed before the experiments were run
STRATEGIES = ["global", "per_commodity", "per_region", "local"]
STRATEGY_EN = {"global": "Global", "per_commodity": "Per commodity", "per_region": "Per region", "local": "Local"}
TRAINER = dict(enable_progress_bar=False, enable_model_summary=False, logger=False,
               enable_checkpointing=False, accelerator="cpu")


def configs() -> dict:
    """Shared configuration and the four strategy-specific tuned configurations."""
    return json.loads((CONFIGS / "nhits_configs.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data and windows
def load_data() -> pd.DataFrame:
    """Long format: unique_id = 'Province|Commodity', ds = business day, y = price (IDR/kg)."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. See data/README.md.")
    df = pd.read_parquet(DATA_FILE)[["unique_id", "ds", "y"]]
    df["ds"] = pd.to_datetime(df["ds"])
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def origins(last_day, n: int) -> list:
    """n forecast origins, STEP business days apart, the last one H days before `last_day`."""
    cal = pd.bdate_range(START, END)
    cal = cal[cal <= pd.Timestamp(last_day)]
    m = len(cal)
    return [cal[m - 1 - H - STEP * (n - 1 - i)] for i in range(n)]


def test_origins() -> list:
    return origins(END, N_TEST)


def val_origins() -> list:
    return origins(pd.bdate_range(START, "2025-12-31")[-1], N_VAL)


def mase_scale(df: pd.DataFrame, before, lag: int = SEASON) -> pd.Series:
    """MASE denominator: mean absolute change of the price over `lag` business days (default 5, one
    working week), computed per series using only data before `before`."""
    d = df[df["ds"] < pd.Timestamp(before)].sort_values(["unique_id", "ds"])
    e = (d["y"] - d.groupby("unique_id")["y"].shift(lag)).abs()
    return e.groupby(d["unique_id"]).mean().rename("scale")


def scale_test(df): return mase_scale(df, TEST_START)
def scale_val(df): return mase_scale(df, val_origins()[0] + pd.Timedelta(days=1))


def groups(strategy: str, uids) -> dict:
    """Which series are trained together under each strategy."""
    if strategy == "global":
        return {"all": list(uids)}
    if strategy == "local":
        return {u: [u] for u in uids}
    i = 1 if strategy == "per_commodity" else 0
    return {k: [u for u in uids if u.split("|")[i] == k] for k in sorted({u.split("|")[i] for u in uids})}


# ---------------------------------------------------------------- forecasts and metrics
def tidy(pr: pd.DataFrame) -> pd.DataFrame:
    """Sort, add horizon h and check that a forecast file is complete (24 series x 21 windows x 10 steps)."""
    pr = pr.sort_values(["unique_id", "cutoff", "ds"]).reset_index(drop=True)
    pr["h"] = pr.groupby(["unique_id", "cutoff"]).cumcount() + 1
    assert len(pr) == 24 * N_TEST * H and np.isfinite(pr["y_pred"]).all()
    assert not pr.duplicated(["unique_id", "cutoff", "ds"]).any() and pr["h"].between(1, H).all()
    assert sorted(pr["cutoff"].unique()) == test_origins() and (pr["ds"] > pr["cutoff"]).all()
    return pr[["unique_id", "cutoff", "ds", "h", "y_pred"]]


def read(name: str) -> pd.DataFrame:
    """Read results/predictions/<name>.csv."""
    p = Path(name) if str(name).endswith(".csv") else PRED / f"{name}.csv"
    return pd.read_csv(p, parse_dates=["cutoff", "ds"])


def errors(pr, df, sc=None) -> pd.DataFrame:
    """Add actual y, absolute error, scaled error (AE / MASE scale) and percentage error."""
    sc = scale_test(df) if sc is None else sc
    d = pr.merge(df, on=["unique_id", "ds"], how="left")
    assert d["y"].notna().all()
    d["ae"] = (d["y"] - d["y_pred"]).abs()
    d["ase"] = d["ae"] / d["unique_id"].map(sc)
    d["ape"] = 100 * d["ae"] / d["y"]
    return d


def series_metrics(pr, df, sc=None) -> pd.DataFrame:
    """MASE, MAPE, MAE, RMSE and number of extreme forecasts (ratio to actual < 0.5 or > 2) per series."""
    d = errors(pr, df, sc)
    g = d.groupby("unique_id")
    r = pd.DataFrame({"mase": g["ase"].mean(), "mape": g["ape"].mean(), "mae": g["ae"].mean(),
                      "rmse": g["ae"].apply(lambda x: float(np.sqrt((x ** 2).mean())))})
    q = d["y_pred"] / d["y"]
    r["n_extreme"] = ((q < .5) | (q > 2)).groupby(d["unique_id"]).sum()
    return r.reset_index()


# ---------------------------------------------------------------- N-HiTS
def _nf(hp: dict, seed: int, scaler: str | None = None):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS
    for n in ("lightning.pytorch", "pytorch_lightning", "lightning_fabric", "neuralforecast"):
        logging.getLogger(n).setLevel(logging.ERROR)
    torch.set_num_threads(4)
    return NeuralForecast(models=[NHITS(h=H, **hp, random_seed=seed, scaler_type="identity", **TRAINER)],
                          freq=FREQ, local_scaler_type="standard" if scaler == "standard" else None)


def _log(d, scaler):
    return d.assign(y=np.log(d["y"])) if scaler == "log" else d


def run_test(name: str, strategy: str, hp: dict, seed: int, scaler: str | None = None, val_size: int = 0) -> Path:
    """Train once on data before 2026 and forecast all 21 test windows without retraining.

    The forecast file is written to results/predictions/<name>.csv. If it already exists the
    run is skipped, so an interrupted batch can simply be started again.
    """
    p = PRED / f"{name}.csv"
    if p.exists():
        tidy(read(p))
        return p
    df = load_data()
    preds, t_fit = [], 0.0
    for _, u in groups(strategy, sorted(df["unique_id"].unique())).items():
        nf = _nf(hp, seed, scaler)
        d = _log(df[df["unique_id"].isin(u)].reset_index(drop=True), scaler)
        t = time.time()
        nf.fit(d[d["ds"] < TEST_START].reset_index(drop=True), val_size=val_size)
        t_fit += time.time() - t
        for c in test_origins():
            preds.append(nf.predict(df=d[d["ds"] <= c]).rename(columns={"NHITS": "y_pred"}).assign(cutoff=c))
    pr = pd.concat(preds, ignore_index=True)
    if scaler == "log":
        pr["y_pred"] = np.exp(pr["y_pred"].astype(float))
    pr = tidy(pr)
    pr.to_csv(p, index=False, encoding="utf-8")
    meta = dict(name=name, strategy=strategy, seed=seed, scaler=scaler or "identity", val_size=val_size,
                hp={k: v for k, v in hp.items() if k != "optimizer"}, fit_seconds=t_fit,
                mase=float(series_metrics(pr, df)["mase"].mean()), finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    (CONFIGS / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return p


def validate(strategy: str, hp: dict, seed: int = 42, scaler: str | None = None, val_size: int = 0) -> pd.Series:
    """Validation MASE per series (6 windows at the end of 2025; no test data are touched)."""
    df = load_data()
    df = df[df["ds"] < TEST_START].reset_index(drop=True)
    sc = scale_val(df)
    out = []
    for _, u in groups(strategy, sorted(df["unique_id"].unique())).items():
        d = _log(df[df["unique_id"].isin(u)].reset_index(drop=True), scaler)
        cv = _nf(hp, seed, scaler).cross_validation(d, n_windows=N_VAL, step_size=STEP, refit=False, val_size=val_size)
        assert sorted(pd.to_datetime(cv["cutoff"].unique())) == val_origins() and cv["ds"].max() < pd.Timestamp(TEST_START)
        if scaler == "log":
            cv["y"], cv["NHITS"] = np.exp(cv["y"].astype(float)), np.exp(cv["NHITS"].astype(float))
        out.append(((cv["y"] - cv["NHITS"]).abs() / cv["unique_id"].map(sc)).groupby(cv["unique_id"]).mean())
    r = pd.concat(out)
    assert len(r) == 24 and np.isfinite(r).all()
    return r.rename("mase_val")

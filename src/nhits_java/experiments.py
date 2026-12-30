"""N-HiTS experiments. Every function can be resumed: runs whose forecast file exists are skipped.

B  cross design   : 4 training strategies x 5 configurations x 5 seeds
C  scaling        : per-series standardisation or log transform instead of no scaling
D  equal retuning : every strategy retuned with the same budget and a wider search space
E  expanding      : retrain at every test origin on all data available up to that origin
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .core import (CONFIGS, PRED, SEEDS, STRATEGIES, _nf, configs, groups, load_data, run_test, test_origins,
                   tidy, validate)

CONFIG_NAMES = ["shared"] + STRATEGIES     # "shared" or the strategy whose tuned configuration is used


def hp_of(config: str) -> dict:
    k = configs()
    return k["shared"] if config == "shared" else k[f"tuned_{config}"]


# ---------------------------------------------------------------- B. cross design
def cross_runs() -> list:
    """Run order used in the study: shared and own configuration first, then the global configuration, then the rest."""
    o = []
    for s in SEEDS:
        for x in STRATEGIES:
            o += [(x, "shared", s), (x, x, s)]
    for s in SEEDS:
        o += [(x, "global", s) for x in STRATEGIES if x != "global"]
    for s in SEEDS:
        o += [(x, c, s) for c in STRATEGIES[1:] for x in STRATEGIES if c != x]
    return o


def cross_name(strategy, config, seed):
    return f"nhits_{strategy}_cfg-{config}_s{seed}"


def cross_design() -> None:
    for x, c, s in cross_runs():
        run_test(cross_name(x, c, s), x, hp_of(c), s)


# ---------------------------------------------------------------- C. scaling
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def reselect_lr(strategy: str, scaler: str) -> dict:
    """Changing the scale of the input changes the useful learning rate, so it is re-chosen on validation data."""
    p = CONFIGS / f"lr_{scaler}_{strategy}.json"
    if p.exists():
        return json.loads(p.read_text())
    hp = hp_of(strategy)
    res = {lr: float(validate(strategy, {**hp, "learning_rate": lr}, scaler=scaler).mean())
           for lr in sorted(LR_GRID + [hp["learning_rate"]])}
    r = dict(lr=min(res, key=res.get), mase_val=res)
    p.write_text(json.dumps(r, indent=1))
    return r


def scaler_name(scaler, strategy, variant, seed):
    return f"scaler-{scaler}_{strategy}_{variant}_s{seed}"


def scaling() -> None:
    for s in SEEDS:
        for sc in ("standard", "log"):
            for x in STRATEGIES[:3]:
                for v in ("own-lr", "reselected-lr"):
                    hp = dict(hp_of(x))
                    if v == "reselected-lr":
                        hp["learning_rate"] = reselect_lr(x, sc)["lr"]
                    run_test(scaler_name(sc, x, v, s), x, hp, s, scaler=sc)


# ---------------------------------------------------------------- D. equal retuning
N_TRIALS = 30
SPACE = dict(input_size=[5, 10, 20, 30, 60, 120], max_steps=[250, 500, 1000, 2000],
             units=[64, 128, 256, 512], early_stop=[False, True])


def hp_retuned(p: dict):
    """Turn a trial's parameters into N-HiTS arguments. Early stopping uses the last 60 training days,
    which all precede the validation windows."""
    import torch
    p = {("early_stop" if k == "henti_dini" else "units" if k == "unit" else k): v for k, v in p.items()}
    hp = dict(input_size=p["input_size"], learning_rate=p["learning_rate"], max_steps=p["max_steps"],
              mlp_units=[[p["units"]] * 2] * 3, dropout_prob_theta=p["dropout"],
              optimizer=torch.optim.AdamW, optimizer_kwargs=dict(weight_decay=p["weight_decay"]))
    if p["early_stop"]:
        hp |= dict(early_stop_patience_steps=5, val_check_steps=50)
    return hp, (60 if p["early_stop"] else 0)


def retune(strategy: str, n_trials: int = N_TRIALS) -> dict:
    """Optuna TPE (seed 42) with a median pruner. Objective: 10% trimmed mean of the 24 validation MASE
    values, so that one badly scaled series cannot decide the result. The first trial is the shared
    configuration."""
    import optuna
    from optuna.trial import TrialState as TS
    from scipy.stats import trim_mean
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name=f"retune_{strategy}", direction="minimize", load_if_exists=True,
                             storage=f"sqlite:///{(CONFIGS / 'retuning.db').as_posix()}",
                             sampler=optuna.samplers.TPESampler(seed=42),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    if not st.trials:
        st.enqueue_trial({**configs()["shared"], "units": 512, "early_stop": False, "dropout": 0.0, "weight_decay": 1e-6})
    tm = lambda r: float(trim_mean(r, .1))

    def objective(t):
        p = dict(input_size=t.suggest_categorical("input_size", SPACE["input_size"]),
                 learning_rate=t.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                 max_steps=t.suggest_categorical("max_steps", SPACE["max_steps"]),
                 units=t.suggest_categorical("units", SPACE["units"]),
                 early_stop=t.suggest_categorical("early_stop", SPACE["early_stop"]),
                 dropout=t.suggest_float("dropout", 0, .4),
                 weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-1, log=True))
        hp, vs = hp_retuned(p)
        r = validate(strategy, hp, 42, val_size=vs)
        for k, v in dict(mean=r.mean(), median=r.median(), max=r.max()).items():
            t.set_user_attr(k, float(v))
        return tm(r)

    done = lambda: sum(t.state in (TS.COMPLETE, TS.PRUNED) for t in st.trials)
    while done() < n_trials:
        st.optimize(objective, n_trials=1, catch=(Exception,))
    st.trials_dataframe().to_csv(CONFIGS / f"retuning_{strategy}_trials.csv", index=False)
    best = dict(params=st.best_params, value=st.best_value, n_trial=done())
    (CONFIGS / f"retuning_{strategy}.json").write_text(json.dumps(best, indent=1))
    return best


def retuning() -> None:
    for x in STRATEGIES:
        if not (CONFIGS / f"retuning_{x}.json").exists():
            retune(x)
    for s in SEEDS:
        for x in STRATEGIES:
            hp, vs = hp_retuned(json.loads((CONFIGS / f"retuning_{x}.json").read_text())["params"])
            run_test(f"retuned_{x}_s{s}", x, hp, s, val_size=vs)


# ---------------------------------------------------------------- E. expanding window
def expanding(strategies=("global", "per_commodity")) -> None:
    df = load_data()
    for s in SEEDS:
        for x in strategies:
            p = PRED / f"expanding_{x}_s{s}.csv"
            if p.exists():
                continue
            out = []
            for _, u in groups(x, sorted(df["unique_id"].unique())).items():
                d = df[df["unique_id"].isin(u)]
                for c in test_origins():
                    nf = _nf(hp_of(x), s)
                    nf.fit(d[d["ds"] <= c].reset_index(drop=True))
                    out.append(nf.predict().rename(columns={"NHITS": "y_pred"}).assign(cutoff=c))
            tidy(pd.concat(out, ignore_index=True)).to_csv(p, index=False)

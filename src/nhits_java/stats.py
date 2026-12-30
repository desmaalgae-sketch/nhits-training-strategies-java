"""Statistical analysis of the saved forecasts (notebooks 04-08).

Seeds are replications of the same experiment, not independent samples: before any test the
errors are averaged over seeds, and the 24 series (or the 21 test windows) are the units.

Main tools
* ase(name)            scaled absolute errors as an array [24 series, 21 windows, 10 horizons]
* lrt_strategy(Y)      likelihood-ratio tests in a linear mixed model on log series MASE (random series effect)
* perm_strategy(Y)     permutation test: strategy labels shuffled within each series
* ratio_arith(Wa, Wb)  ratio of mean MASE, 95% percentile CI and p from a bootstrap over test windows
* ratio_geo(Wa, Wb)    the same for the geometric-mean ratio (sensitivity analysis)
* quasi_f_windows(W)   window-level ANOVA with series and windows as crossed random factors (quasi-F)
* perm_windows(W)      window-level permutation test (labels shuffled jointly for all series in a window)
"""
from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from . import core as C

N_BOOT, N_PERM = 5000, 5000
WB_RICE = "Jawa Barat|Beras Kualitas Medium I"      # West Java rice: smallest MASE denominator

_df = C.load_data()
_sc = C.scale_test(_df)
UID = sorted(_df["unique_id"].unique())
COM = np.array([u.split("|")[1] for u in UID])
PROV = np.array([u.split("|")[0] for u in UID])
RICE = [u for u in UID if "Beras" in u]
_cache: dict = {}


# ---------------------------------------------------------------- error arrays
def ase(name: str) -> np.ndarray:
    """Scaled absolute errors of one forecast file as an array [24 series, 21 windows, 10 horizons]."""
    if name not in _cache:
        d = C.errors(C.read(name), _df, _sc).sort_values(["unique_id", "cutoff", "h"])
        _cache[name] = d["ase"].to_numpy().reshape(24, C.N_TEST, C.H)
    return _cache[name]


def exists(name): return (C.PRED / f"{name}.csv").exists()
def seeds_available(pattern): return [s for s in C.SEEDS if exists(pattern.format(s=s))]


def seed_stack(pattern: str) -> np.ndarray:
    """[seed, series, window]: window MASE (mean over the 10 horizons) for every available seed."""
    return np.stack([ase(pattern.format(s=s)).mean(2) for s in seeds_available(pattern)])


def log_mase(W: np.ndarray) -> np.ndarray:
    """[seed, series, window] -> log of the series MASE, averaged over seeds (vector of 24)."""
    return np.log(W.mean(2)).mean(0)


def holm(p): return multipletests(p, method="holm")[1]


# ---------------------------------------------------------------- tuning conditions
def cross(strategy, config): return f"nhits_{strategy}_cfg-{config}_s" + "{s}"


CONDITIONS = {                       # file pattern per strategy for each tuning condition
    "K1_shared": lambda x: cross(x, "shared"),
    "K2_original_tuning": lambda x: cross(x, x),
    "K3_global_config": lambda x: cross(x, "global"),
    "K4_equal_retuning": lambda x: f"retuned_{x}_s" + "{s}",
}
CONDITION_EN = {"K1_shared": "K1 shared configuration", "K2_original_tuning": "K2 original tuning (own config.)",
                "K3_global_config": "K3 global configuration", "K4_equal_retuning": "K4 equal retuning"}


def condition_arrays():
    """W[condition][strategy] = [seed, series, window];  Y[condition][strategy] = log series MASE (24)."""
    W = {k: {x: seed_stack(f(x)) for x in C.STRATEGIES} for k, f in CONDITIONS.items()}
    Y = {k: {x: log_mase(w) for x, w in v.items()} for k, v in W.items()}
    return W, Y


def rows_without(drop=()): return np.array([u not in drop for u in UID])


# ---------------------------------------------------------------- series-level mixed model
def _ml(formula, d, g="series", **k):
    # string columns are categorical for patsy; the C() wrapper is not used because C names the core module here
    for m in ("lbfgs", "powell", "cg"):
        try:
            with warnings.catch_warnings():   # convergence messages of the optimisers; the fallback handles failures
                warnings.simplefilter("ignore")
                r = smf.mixedlm(formula, d, groups=d[g], **k).fit(reml=False, method=m)
            if np.isfinite(r.llf):
                return r
        except Exception:
            pass
    raise RuntimeError("mixed model failed: " + formula)


def _lr(a, b, df):
    x = 2 * (a.llf - b.llf)
    return float(x), df, float(stats.chi2.sf(max(x, 0), df))


def long_format(Y: dict, drop=()):
    return (pd.concat([pd.DataFrame(dict(series=UID, commodity=COM, strategy=s, y=v)) for s, v in Y.items()])
            .query("series not in @drop").reset_index(drop=True))


def lrt_strategy(Y: dict, drop=()) -> dict:
    """ML likelihood-ratio tests with a random intercept per series.
    strategy   : y ~ strategy + commodity  vs  y ~ commodity
    interaction: y ~ strategy * commodity  vs  y ~ strategy + commodity"""
    d = long_format(Y, drop)
    full, add, null = _ml("y~strategy*commodity", d), _ml("y~strategy+commodity", d), _ml("y~commodity", d)
    k = d.strategy.nunique() - 1
    return dict(strategy=_lr(add, null, k), interaction=_lr(full, add, k * (d.commodity.nunique() - 1)),
                var_series=float(full.cov_re.iloc[0, 0]), var_resid=float(full.scale), resid=full.resid)


def perm_strategy(Y: dict, drop=(), n=N_PERM, seed=1):
    """Permutation tests on log MASE centred within each series.
    Strategy effect   : strategy labels shuffled within each series; statistic = sum of squared strategy means.
    Strategy x commodity: after removing the strategy means, whole series are shuffled between commodities."""
    i = [j for j, u in enumerate(UID) if u not in drop]
    M = np.stack([v[i] for v in Y.values()], 1)
    M = M - M.mean(1, keepdims=True)
    k = COM[i]
    r = np.random.default_rng(seed)
    js = lambda A: (A.mean(0) ** 2).sum()
    t0 = js(M)
    c = sum(js(r.permuted(M, axis=1)) >= t0 - 1e-12 for _ in range(n))
    R = M - M.mean(0)
    ji = lambda A, kk: sum((kk == q).sum() * (A[kk == q].mean(0) ** 2).sum() for q in C.COMMODITIES)
    u0 = ji(R, k)
    e = sum(ji(R, r.permutation(k)) >= u0 - 1e-12 for _ in range(n))
    return (c + 1) / (n + 1), (e + 1) / (n + 1)


def test_condition_change(Ya, Yb, drop=(), n=N_PERM, seed=1):
    """Does moving from tuning condition a to b change the strategies differently?
    D = log MASE(b) - log MASE(a) per series and strategy; LRT and permutation test of a strategy effect on D.
    In this balanced design this equals the strategy x condition interaction in a model with series,
    series x strategy and series x condition effects."""
    D = {s: Yb[s] - Ya[s] for s in Ya}
    r = lrt_strategy(D, drop)
    p = perm_strategy(D, drop, n, seed)
    keep = rows_without(drop)
    return dict(lrt=r["strategy"], p_perm=p[0], mean_dlog={s: float(v[keep].mean()) for s, v in D.items()})


# ---------------------------------------------------------------- window bootstrap
def boot_idx(n=N_BOOT, block=1, seed=7):
    """Resampled window indices [n, 21]; block > 1 resamples runs of adjacent windows (circular)."""
    r = np.random.default_rng(seed)
    k = int(np.ceil(C.N_TEST / block))
    a = r.integers(0, C.N_TEST, (n, k))
    return ((a[..., None] + np.arange(block)) % C.N_TEST).reshape(n, -1)[:, :C.N_TEST]


def boot_log(W, idx, rows=None):
    """[seed, series, window] -> per bootstrap sample: mean over series of log series MASE (seeds averaged)."""
    W = W if rows is None else W[:, rows]
    o = np.empty(len(idx))
    for a in range(0, len(idx), 500):
        o[a:a + 500] = np.log(np.maximum(W[:, :, idx[a:a + 500]].mean(3), 1e-9)).mean((0, 1))
    return o


def ratio_geo(Wa, Wb, rows=None, block=1, n=N_BOOT, seed=7):
    """Geometric-mean MASE ratio a:b. CI (percentile) and two-sided p come from the same bootstrap
    distribution, so p < 0.05 exactly when the 95% CI excludes 1."""
    ix = boot_idx(n=n, block=block, seed=seed)
    allw = np.arange(C.N_TEST)[None]
    t = (boot_log(Wa, allw, rows) - boot_log(Wb, allw, rows))[0]
    b = boot_log(Wa, ix, rows) - boot_log(Wb, ix, rows)
    p = min(1.0, 2 * min((np.sum(b <= 0) + 1) / (len(b) + 1), (np.sum(b >= 0) + 1) / (len(b) + 1)))
    return dict(ratio=float(np.exp(t)), lo=float(np.exp(np.quantile(b, .025))), hi=float(np.exp(np.quantile(b, .975))), p=float(p))


def ratio_arith(Wa, Wb, rows=None, block=1, seed=7):
    """Ratio of mean MASE a:b (seeds averaged). Main test: stable when a rice series has an error near zero.
    Windows are resampled with replacement; CI (percentile) and p from the same bootstrap."""
    A, B = Wa.mean(0), Wb.mean(0)
    if rows is not None:
        A, B = A[rows], B[rows]
    ix = boot_idx(block=block, seed=seed)
    a, b = A.mean(0), B.mean(0)                 # mean over series, per window
    t = a.mean() / b.mean()
    bb = a[ix].mean(1) / b[ix].mean(1)
    p = min(1.0, 2 * min((np.sum(bb <= 1) + 1) / (len(bb) + 1), (np.sum(bb >= 1) + 1) / (len(bb) + 1)))
    return dict(ratio=float(t), lo=float(np.quantile(bb, .025)), hi=float(np.quantile(bb, .975)), p=float(p))


# ---------------------------------------------------------------- window level
def perm_windows(W: dict, rows=None, n=N_PERM, seed=3):
    """In every window the strategy labels are shuffled jointly for all series (keeps the correlation
    between series). Statistic: sum of squared strategy means of log(1 + window MASE)."""
    X = np.stack([np.log1p(w.mean(0) if rows is None else w.mean(0)[rows]).mean(0) for w in W.values()], 1)
    X = X - X.mean(1, keepdims=True)
    r = np.random.default_rng(seed)
    t = (X.mean(0) ** 2).sum()
    return (sum((r.permuted(X, axis=1).mean(0) ** 2).sum() >= t - 1e-14 for _ in range(n)) + 1) / (n + 1)


def quasi_f_windows(W: dict, drop=()):
    """Balanced ANOVA on log(1 + window MASE) with series and windows as crossed random factors.
    The strategy effect is tested against strategy x series + strategy x window - residual
    (quasi-F, Satterthwaite df); strategy x commodity against strategy x series within commodity."""
    i = [j for j, u in enumerate(UID) if u not in drop]
    X = np.stack([np.log1p(w.mean(0)[i]) for w in W.values()])      # [strategy, series, window]
    a, s, t = X.shape
    k = COM[i]
    g = X.mean()
    A = X.mean((1, 2))
    M_a = s * t * ((A - g) ** 2).sum() / (a - 1)
    AS, AT, S, T = X.mean(2), X.mean(1), X.mean((0, 2)), X.mean((0, 1))
    q_ = np.unique(k)
    AK = np.stack([X[:, k == q].mean((1, 2)) for q in q_], 1)
    nk = np.array([(k == q).sum() for q in q_])
    Kk = np.array([X[:, k == q].mean() for q in q_])
    ik = np.searchsorted(q_, k)
    ss_ak = t * (nk * (AK - A[:, None] - Kk + g) ** 2).sum()
    df_ak = (a - 1) * (len(q_) - 1)
    ss_as = t * ((AS - AK[:, ik] - S + Kk[ik]) ** 2).sum()
    df_as = (a - 1) * (s - len(q_))
    ms_as = ss_as / df_as
    ms_at = s * ((AT - A[:, None] - T + g) ** 2).sum() / ((a - 1) * (t - 1))
    df_at = (a - 1) * (t - 1)
    E = X - AS[:, :, None] - AT[:, None, :] - X.mean(0) + A[:, None, None] + S[None, :, None] + T - g
    ms_e = (E ** 2).sum() / ((a - 1) * (s - 1) * (t - 1))
    den = max(ms_as + ms_at - ms_e, ms_as, ms_at)
    df2 = den ** 2 / (ms_as ** 2 / df_as + ms_at ** 2 / df_at)
    F = M_a / den
    Fk = ss_ak / df_ak / ms_as
    return dict(F=float(F), df1=a - 1, df2=float(df2), p=float(stats.f.sf(F, a - 1, df2)),
                F_com=float(Fk), df1_com=df_ak, df2_com=df_as, p_com=float(stats.f.sf(Fk, df_ak, df_as)))


# ---------------------------------------------------------------- master tables
def label(name: str):
    """Forecast file name -> (condition, strategy, config, seed)."""
    m = re.search(r"_s(\d+)$", name)
    seed = int(m.group(1)) if m else np.nan
    b = re.sub(r"_s\d+$", "", name)
    if b.startswith("baseline_"):
        return "benchmark", b[9:], "-", seed
    if m2 := re.fullmatch(r"nhits_(\w+?)_cfg-(\w+)", b):
        return "cross", m2[1], m2[2], seed
    if b.startswith("retuned_"):
        return "retuned", b[8:], "retuned", seed
    if b.startswith("expanding_"):
        return "expanding", b[10:], b[10:], seed
    if m2 := re.fullmatch(r"scaler-(standard|log)_(\w+)_(own-lr|reselected-lr)", b):
        return f"scaler-{m2[1]}-{m2[3]}", m2[2], m2[2], seed
    return "other", b, "-", seed


def master_tables():
    """Metrics of every forecast file.
    series table : one row per (file, series): MASE, MAPE, MAE, RMSE, RelMAE (MAE / naive MAE), extreme forecasts
    horizon table: one row per (file, horizon h)
    run table    : one row per file (means over the 24 series)"""
    nv = C.errors(C.read("baseline_naive"), _df, _sc)
    mae_nv_s, mae_nv_h = nv.groupby("unique_id")["ae"].mean(), nv.groupby("h")["ae"].mean()
    D, Hh = [], []
    for p in sorted(C.PRED.glob("*.csv")):
        k, x, c, s = label(p.stem)
        d = C.errors(C.read(p.stem), _df, _sc)
        q = d["y_pred"] / d["y"]
        d["extreme"] = (q < .5) | (q > 2)
        g = d.groupby("unique_id")
        r = pd.DataFrame({"mase": g["ase"].mean(), "mape": g["ape"].mean(), "mae": g["ae"].mean(),
                          "rmse": g["ae"].apply(lambda v: float(np.sqrt((v ** 2).mean()))), "n_extreme": g["extreme"].sum()})
        r["relmae"] = r["mae"] / mae_nv_s
        D.append(r.reset_index().assign(run=p.stem, condition=k, strategy=x, config=c, seed=s))
        g = d.groupby("h")
        h = pd.DataFrame({"mase": g["ase"].mean(), "mape": g["ape"].mean(), "mae": g["ae"].mean()})
        h["relmae"] = h["mae"] / mae_nv_h
        Hh.append(h.reset_index().assign(run=p.stem, condition=k, strategy=x, config=c, seed=s))
    D, Hh = pd.concat(D, ignore_index=True), pd.concat(Hh, ignore_index=True)
    D["province"] = D["unique_id"].str.split("|").str[0]
    D["commodity"] = D["unique_id"].str.split("|").str[1]
    R = D.groupby(["run", "condition", "strategy", "config", "seed"], dropna=False).agg(
        mase=("mase", "mean"), mase_median=("mase", "median"), mape=("mape", "mean"), mae=("mae", "mean"),
        rmse=("rmse", "mean"), relmae=("relmae", "mean"), relmae_geo=("relmae", lambda v: float(np.exp(np.log(v).mean()))),
        n_extreme=("n_extreme", "sum"), mase_max=("mase", "max")).reset_index()
    return D, Hh, R


def fit_seconds() -> pd.DataFrame:
    """Training time of every run that stored it (cross design, scaling, retuning)."""
    w = []
    for p in C.CONFIGS.glob("*.json"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(j, dict):
            continue
        sec = j.get("fit_seconds", j.get("detik_latih"))
        if sec is not None:
            w.append(dict(run=p.stem, fit_seconds=float(sec)))
    return pd.DataFrame(w)

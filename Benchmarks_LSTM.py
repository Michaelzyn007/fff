# ============================================================
# Benchmarks_LSTM.py -- final model comparison on the test set (2024-2025):
# Naive vs expert_redadv vs expert_mlp_advhyper vs the improved LSTM
# (lstm_improved.py), all 5 zones, with Diebold-Mariano tests.
#
# Implementation notes:
#   1. Only the requested splits are forecast (EVAL_SPLITS; default test-only).
#   2. The LSTM uses 14 daily steps, slices precomputed arrays and refits
#      every 7 days (see lstm_improved.py).
#   3. expert_redadv builds its full-length design matrix ONCE per hour; each
#      730-day window fit is then a plain numpy lstsq (same math as
#      LinearRegression(fit_intercept=False) on standardized columns).
#   4. Naive needs no fitting at all -> fully vectorized.
#   5. MLP: rolling-window PyTorch MLP; per-zone hyperparameters are loaded
#      from optuna_mlp_best_params.csv (tuned by 3_Optuna_Validation.py,
#      1h/zone on pre-2024 data) -- with an inline-tuning fallback if the
#      cache is missing.
#
# Interpolated price hours are excluded from scoring for ALL models.
#
# Needs: clean_2020_2023_HOURLY_train.csv / clean_2024_2025_HOURLY_test.csv
# (benchmarks) and preprocessed_lstm_daily.csv from 1_preprocessing.py
# (improved LSTM + interpolation masks).
# ============================================================
from __future__ import annotations

import json
import os
import time
from typing import Optional

import matplotlib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

matplotlib.use("Agg")   # save figures to file, no display needed
import matplotlib.pyplot as plt

from lstm_improved import (load_best_params, load_preprocessed, mae,
                           rmse, rolling_improved_lstm)
from my_functions import DST_trafo_int as DST_trafo
from my_functions import dm_test

optuna.logging.set_verbosity(optuna.logging.WARNING)

ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5"]
EVAL_SPLITS = ("test",)          # add "val" and/or "train" if the report needs them (much slower)
S, D = 24, 730                   # hours/day, rolling window
MLP_OPTUNA_TIMEOUT_SEC = 3600    # 1h/zone MLP tuning
MLP_VAL_LEN = 730
MLP_WIN_RANGE = (28, 730)
MLP_BEST_PARAMS_FILE = "optuna_mlp_best_params.csv"   # written by 3_Optuna_Validation.py
NUM_EPOCHS, BATCH_SIZE = 20, 128

TRAIN_CSV = "clean_2020_2023_HOURLY_train.csv"
TEST_CSV = "clean_2024_2025_HOURLY_test.csv"

RENAME = {"Load_DayAhead": "Load_DA", "Generation_WindOnshore_DayAhead": "RES_DA",
          "coal_fM_01_EUR": "Coal", "gas_fM_01": "NGas", "EUA_fM_01": "EUA", "oil_fM_01_EUR": "Oil"}
FEATS = ["Price", "Load_DA", "RES_DA", "Coal", "NGas", "Oil", "EUA", "Price_was_interpolated"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_t(a) -> torch.Tensor:
    """Convert an array-like to a float32 torch tensor."""
    return torch.tensor(np.asarray(a), dtype=torch.float32)


def get_lagged(Z: np.ndarray, lag: int) -> np.ndarray:
    """Copy of series Z shifted down by `lag` steps; the first `lag`
    entries become NaN."""
    if lag >= len(Z):
        return np.full(len(Z), np.nan)
    return np.concatenate((np.repeat(np.nan, lag), Z[:len(Z) - lag]))


# %%
# ---- 1) day-block panel (same DST_trafo day definition as the pkl) ------------
def build_panel(zone: str):
    """Day-block panel for one zone from the clean train+test CSVs: features
    plus daily price max/min, CET day labels and the interpolation mask."""
    df = pd.concat(pd.read_csv(f) for f in (TRAIN_CSV, TEST_CSV))
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df = df[df.zone == zone].sort_values("time_utc").reset_index(drop=True).rename(columns=RENAME)

    arr = DST_trafo(X=df[FEATS], Xtime=df["time_utc"], tz="CET")   # (n_days, 24, len(FEATS))

    # label day-blocks by CET dates (matches DST_trafo's day definition and
    # the pkl's dates, so the DM tests below can align errors by date)
    days = pd.Series(pd.to_datetime(
        df["time_utc"].dt.tz_convert("CET").dt.strftime("%Y-%m-%d").unique()))

    price = arr[:, :, FEATS.index("Price")]
    pmax = np.repeat(np.nanmax(price, axis=1, keepdims=True), 24, axis=1)[..., None]
    pmin = np.repeat(np.nanmin(price, axis=1, keepdims=True), 24, axis=1)[..., None]
    dat = np.concatenate([arr, pmax, pmin], axis=2)
    cols = FEATS + ["Price_max", "Price_min"]

    valid = ~np.isnan(dat[:, :, 0]).any(axis=1)
    dat, days = dat[valid], days[valid].reset_index(drop=True)
    interp = dat[:, :, FEATS.index("Price_was_interpolated")] > 0
    return dat, days, pd.Index(cols), interp


def split_mask(days: pd.Series, name: str) -> np.ndarray:
    """Boolean day mask for a named split: train (<2023), val (2023), test (>=2024)."""
    y = days.dt.year
    return {"train": (y < 2023), "val": (y == 2023), "test": (y >= 2024)}[name].values


# %%
# ---- 2) Naive: no fitting -> fully vectorized ---------------------------------
def naive_forecasts(price: np.ndarray, days: pd.Series, wd=(1, 6, 7)) -> np.ndarray:
    """pred[i] = price[i-7] on Mon/Sat/Sun, else price[i-1]."""
    weekday = (days.dt.weekday + 1).values
    lag = np.where(np.isin(weekday, wd), 7, 1)
    pred = np.full_like(price, np.nan)
    for i in range(7, len(price)):
        pred[i] = price[i - lag[i]]
    return pred


# %%
# ---- 3) expert_redadv: design matrix built once, numpy lstsq per window -------
def redadv_fast(dat, days, reg_names, eval_idx, window=D,
                wd=(1, 6, 7), price_s_lags=(1, 2, 7), fuel_lags=(2,), da_lag=(0,)):
    """Expert regression benchmark: one design matrix per hour (price lags
    1/2/7, day-ahead load and wind, weekday dummies, lagged fuels,
    yesterday's max/min/last price), refit per 730-day rolling window with
    numpy lstsq on standardized columns."""
    n = dat.shape[0]
    price = dat[:, :, reg_names == "Price"][..., 0]
    WD = np.column_stack([((days.dt.weekday + 1) == x).values.astype(float) for x in wd])
    fuels = dat[:, 0, reg_names.isin(["Coal", "NGas", "EUA"])]
    mat_fuels = np.concatenate(
        [np.apply_along_axis(get_lagged, 0, fuels, lag=l) for l in fuel_lags], axis=-1)
    price_last = get_lagged(price[:, S - 1], 1)
    p_max = get_lagged(dat[:, 0, reg_names == "Price_max"][..., 0], 1)
    p_min = get_lagged(dat[:, 0, reg_names == "Price_min"][..., 0], 1)

    regmat_by_s = []
    for s in range(S):
        acty = price[:, s]
        plags = np.column_stack([get_lagged(acty, l) for l in price_s_lags])
        da = dat[:, s, reg_names.isin(["Load_DA", "RES_DA"])]
        da_all = np.column_stack([get_lagged(da[:, i], l)
                                  for i in range(da.shape[1]) for l in da_lag])
        cols = [acty[:, None], plags, da_all, WD, mat_fuels, p_max[:, None], p_min[:, None]]
        if s != S - 1:
            cols.append(price_last[:, None])
        regmat_by_s.append(np.column_stack(cols))

    pred = np.full((n, S), np.nan)
    for i in eval_idx:
        lo = max(0, i - window + 1)
        for s in range(S):
            R = regmat_by_s[s][lo:i + 1]
            R0 = R[~np.isnan(R).any(axis=1)]
            if R0.shape[0] < 2:
                continue
            mean, sd = R0[:-1].mean(0), R0[:-1].std(0)
            sd[sd == 0] = 1
            Z = (R0 - mean) / sd
            coef, *_ = np.linalg.lstsq(Z[:-1, 1:], Z[:-1, 0], rcond=None)
            pred[i, s] = coef @ Z[-1, 1:] * sd[0] + mean[0]
    return pred


# %%
# ---- 4) expert_mlp_advhyper (rolling-window MLP benchmark) --------------------
class SimpleMLP(nn.Module):
    """Linear -> LeakyReLU -> Linear with 24 outputs (one per hour)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int):
        """Define the two linear layers and the activation."""
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.act = nn.LeakyReLU()
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x):
        """Hidden layer + activation, then the output layer."""
        return self.fc2(self.act(self.fc1(x)))


def expert_mlp_advhyper(Xtr, ytr, Xte, yte, num_feature, learning_rate,
                        number_neurons, std_y, mean_y, weight_decay):
    """Train the one-hidden-layer MLP on one rolling window and predict the
    next day's 24 prices; returns (squared errors, prediction, actual) in
    EUR/MWh."""
    model = SimpleMLP(num_feature, number_neurons, S).to(device)
    opt = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    crit = nn.MSELoss()
    n = Xtr.shape[0]
    for _ in range(NUM_EPOCHS):
        model.train()
        for i in range(0, n, BATCH_SIZE):
            Xb, yb = Xtr[i:i + BATCH_SIZE], ytr[i:i + BATCH_SIZE]
            loss = crit(model(Xb).squeeze(-1), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out = model(Xte).squeeze(-1) * std_y + mean_y
        y_true = yte * std_y + mean_y
        sq_err = (out - y_true) ** 2
    return sq_err, out, y_true


def build_regmat(dat, days, reg_names, wd=list(range(1, 8)), price_s_lags=(1, 2, 7),
                 da_lag=(0,), fuel_lags=(2,)):
    """Full-length MLP design matrix: per-hour price lags 1/2/7 and day-ahead
    load/wind, plus weekday dummies and lagged fuels; returns X (target
    columns zeroed), y and the kept-row mask."""
    WD = np.transpose([(days.dt.weekday.values + 1 == x) + 0 for x in wd])
    da_names, fuel_names = ["Load_DA", "RES_DA"], ["Coal", "NGas", "Oil", "EUA"]
    mat_fuels = np.concatenate([np.apply_along_axis(get_lagged, 0, dat[:, 0, reg_names.isin(fuel_names)], lag=l)
                                for l in fuel_lags], axis=-1)
    base_cols = [f"WD_{x}" for x in wd] + [f"{f}_lag_{l}" for l in fuel_lags for f in fuel_names]
    base = pd.DataFrame(np.column_stack([WD, mat_fuels]), columns=base_cols)

    blocks, dep_cols = [], []
    for s in range(S):
        acty = dat[:, s, reg_names == "Price"][..., 0]
        price_lags = np.transpose([get_lagged(acty, l) for l in price_s_lags])
        da = dat[:, s, reg_names.isin(da_names)]
        da_lagged = np.hstack([np.transpose([get_lagged(da[:, i], l) for l in da_lag]) for i in range(da.shape[1])])
        cols = [f"Price_s{s}"] + [f"Price_lag_{l}_s{s}" for l in price_s_lags] + \
               [f"{n}_lag_{l}_s{s}" for n in da_names for l in da_lag]
        blocks.append(pd.DataFrame(np.column_stack([acty, price_lags, da_lagged]), columns=cols))
        dep_cols.append(f"Price_s{s}")

    valid = pd.concat(blocks + [base], axis=1)
    keep = ~valid.isna().any(axis=1)
    valid = valid[keep]
    y = valid[dep_cols].to_numpy()
    X = valid.copy(); X[dep_cols] = 0
    return X.to_numpy(), y, keep.to_numpy()


def rolling_mlp_forecast(X, y, n_days, win_size, lr, neurons, wd_):
    """Walk-forward MLP forecast for the last `n_days`: refit each day on a
    `win_size` window, standardized with that window's statistics."""
    begin = X.shape[0] - n_days
    sq_all = np.full((n_days, S), np.nan)
    pred_all = np.full((n_days, S), np.nan)
    y_all = np.full((n_days, S), np.nan)
    for n in range(n_days):
        lo, hi = max(0, begin - win_size + n), begin + n
        if hi <= lo:
            continue
        Xtr, ytr, Xte, yte = X[lo:hi], y[lo:hi], X[hi:hi + 1], y[hi:hi + 1]
        mx, sx = Xtr.mean(0), Xtr.std(0); sx[sx == 0] = 1
        my, sy = ytr.mean(0), ytr.std(0); sy[sy == 0] = 1
        sq_err, out, y_true = expert_mlp_advhyper(to_t((Xtr - mx) / sx), to_t((ytr - my) / sy),
                                                  to_t((Xte - mx) / sx), to_t((yte - my) / sy),
                                                  X.shape[1], lr, neurons, to_t(sy), to_t(my), wd_)
        sq_all[n] = sq_err.detach().numpy()
        pred_all[n] = out.detach().numpy()
        y_all[n] = y_true.detach().numpy()
    return sq_all, pred_all, y_all


def tune_mlp(dat, days, reg_names) -> dict:
    """1h Optuna search for the MLP on pre-test data (tutor's procedure:
    walk-forward over the last MLP_VAL_LEN pre-2024 days); returns the best
    hyperparameters. Run once per zone by 3_Optuna_Validation.py and cached."""
    pre_test = ~split_mask(days, "test")
    X_eval, y_eval, _ = build_regmat(dat[pre_test], days.iloc[np.where(pre_test)[0]], reg_names)
    val_len = min(MLP_VAL_LEN, X_eval.shape[0] - max(MLP_WIN_RANGE))

    def objective(trial: optuna.Trial) -> float:
        """One trial: rolling forecast over the validation stretch with the
        sampled window size, learning rate, weight decay and neuron count;
        returns RMSE."""
        win = trial.suggest_int("win_size", *MLP_WIN_RANGE)
        lr = trial.suggest_float("learning_rate", 2 ** -16, 1e-2, log=True)
        wd_ = trial.suggest_float("weight_decay", 2 ** -16, 1e-2, log=True)
        neurons = trial.suggest_int("number_neurons", 1, 256)
        sq_all, _, _ = rolling_mlp_forecast(X_eval, y_eval, val_len, win, lr, neurons, wd_)
        return float(np.sqrt(np.nanmean(sq_all)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, timeout=MLP_OPTUNA_TIMEOUT_SEC, n_jobs=4 if device.type == "cpu" else 1)
    return study.best_params


def load_mlp_params(zone: Optional[str], path: str = MLP_BEST_PARAMS_FILE) -> Optional[dict]:
    """Cached per-zone MLP hyperparameters from 3_Optuna_Validation.py,
    or None if the file (or the zone's row) doesn't exist yet."""
    if zone is None or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    row = df[df["zone"] == zone]
    if row.empty:
        return None
    r = row.iloc[0]
    return {"win_size": int(r["win_size"]), "learning_rate": float(r["learning_rate"]),
            "weight_decay": float(r["weight_decay"]), "number_neurons": int(r["number_neurons"])}


def run_mlp(dat, days, reg_names, interp, masks, zone: Optional[str] = None):
    """Walk-forward MLP forecast of the requested splits, using the cached
    per-zone hyperparameters if available (falls back to tuning inline, the
    original behaviour, when no cache exists)."""
    b = load_mlp_params(zone)
    if b is None:
        b = tune_mlp(dat, days, reg_names)
    print(f"  MLP params ({zone}):", b)

    X_full, y_full, keep = build_regmat(dat, days, reg_names)
    days_full, interp_full = days[keep].reset_index(drop=True), interp[keep]
    eval_any = np.zeros(len(days_full), bool)
    for m in masks.values():
        eval_any |= m[keep]
    first = int(np.argmax(eval_any))           # forecast from the first requested day only
    n_days = len(days_full) - first

    _, pred_all, y_all = rolling_mlp_forecast(X_full, y_full, n_days, b["win_size"],
                                              b["learning_rate"], b["number_neurons"], b["weight_decay"])
    y_all = np.where(interp_full[first:], np.nan, y_all)

    out, errs = {}, {}
    for name, m in masks.items():
        mm = m[keep][first:]
        out[f"{name}_rmse"], out[f"{name}_mae"] = rmse(pred_all[mm], y_all[mm]), mae(pred_all[mm], y_all[mm])
        errs[name] = (days_full[first:][mm].reset_index(drop=True), pred_all[mm] - y_all[mm])
    return out, errs


# %%
# ---- 5) Diebold-Mariano: is the LSTM significantly better? --------------------
def dm_vs_lstm(lstm_dates, lstm_err, bench_dates, bench_err) -> dict:
    """Align by date, drop days with NaN (interp-masked) hours, run dm_test
    with error_a = LSTM: small p-value => LSTM significantly better."""
    A = pd.DataFrame(np.asarray(lstm_err), index=pd.to_datetime(pd.Series(lstm_dates).values))
    B = pd.DataFrame(np.asarray(bench_err), index=pd.to_datetime(pd.Series(bench_dates).values))
    common = A.index.intersection(B.index)
    a, b = A.loc[common].values, B.loc[common].values
    good = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
    if good.sum() < 30:
        return {"stat": np.nan, "p_val": np.nan}
    return dm_test(error_a=a[good], error_b=b[good])


# %%
# ---- 6) zone-wise comparison plot ----------------------------------------------
def plot_zone_comparison(r: dict, split: str = "test", title: str = "Test (2024-2025)") -> None:
    """Grouped RMSE/MAE bar chart for one zone -> comparison_<zone>.png."""
    model_names = ["Naive", "RedAdv", "MLP", "LSTM"]
    rmse_vals = [r[f"{m}_{split}_RMSE"] for m in model_names]
    mae_vals = [r[f"{m}_{split}_MAE"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars_rmse = ax.bar(x - width / 2, rmse_vals, width, label="RMSE")
    bars_mae = ax.bar(x + width / 2, mae_vals, width, label="MAE")
    ax.bar_label(bars_rmse, fmt="%.1f", fontsize=8)
    ax.bar_label(bars_mae, fmt="%.1f", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"{r['zone']} -- {title}, interpolated prices excluded")
    ax.legend()
    fig.tight_layout()
    out_png = f"comparison_{r['zone']}.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  saved plot: {out_png}")


# %%
# ---- 7) run everything ---------------------------------------------------------
def main() -> None:
    """Forecast all zones with Naive / RedAdv / MLP / LSTM on EVAL_SPLITS,
    run the Diebold-Mariano tests and write the JSON + markdown reports."""
    pkl = load_preprocessed()

    if load_best_params() is None:
        print("LSTM params: defaults (run 3_Optuna_Validation.py for per-zone tuning)")

    results, dm_rows = [], []
    for zone in ZONES:
        print(f"=== {zone} ===")
        t0 = time.time()
        dat, days, reg_names, interp = build_panel(zone)
        masks = {name: split_mask(days, name) for name in EVAL_SPLITS}
        eval_any = np.zeros(len(days), bool)
        for m in masks.values():
            eval_any |= m
        eval_idx = np.where(eval_any)[0]

        actual = dat[:, :, reg_names == "Price"][:, :, 0]
        actual = np.where(interp, np.nan, actual)

        price_raw = dat[:, :, reg_names == "Price"][:, :, 0]
        pred_naive = naive_forecasts(price_raw, days)
        print(f"  naive done          {time.time() - t0:6.0f}s")

        pred_redadv = redadv_fast(dat, days, reg_names, eval_idx)
        print(f"  expert_redadv done  {time.time() - t0:6.0f}s")

        mlp, mlp_errs = run_mlp(dat, days, reg_names, interp, masks, zone=zone)
        print(f"  MLP done            {time.time() - t0:6.0f}s")

        arr_z = pkl["zone_arrays"][zone]
        interp_z = pkl["interp_masks"][zone]
        lstm_params = load_best_params(zone)
        print(f"  LSTM params ({zone}):", lstm_params if lstm_params else "defaults")
        lstm, lstm_errs = {}, {}
        for name in EVAL_SPLITS:
            zmask = split_mask(pkl["dates"], name)
            pred, act, ddates, _ = rolling_improved_lstm(
                arr_z, pkl["dates"], pkl["feature_cols"], zmask, interp_z,
                verbose=False, params=lstm_params)
            lstm[f"{name}_rmse"], lstm[f"{name}_mae"] = rmse(pred, act), mae(pred, act)
            lstm_errs[name] = (ddates, pred - act)
        print(f"  LSTM done           {time.time() - t0:6.0f}s")

        r = {"zone": zone}
        for name, m in masks.items():
            r[f"Naive_{name}_RMSE"], r[f"Naive_{name}_MAE"] = rmse(pred_naive[m], actual[m]), mae(pred_naive[m], actual[m])
            r[f"RedAdv_{name}_RMSE"], r[f"RedAdv_{name}_MAE"] = rmse(pred_redadv[m], actual[m]), mae(pred_redadv[m], actual[m])
            r[f"MLP_{name}_RMSE"], r[f"MLP_{name}_MAE"] = mlp[f"{name}_rmse"], mlp[f"{name}_mae"]
            r[f"LSTM_{name}_RMSE"], r[f"LSTM_{name}_MAE"] = lstm[f"{name}_rmse"], lstm[f"{name}_mae"]
        results.append(r)
        print(r)

        if "test" in EVAL_SPLITS:
            plot_zone_comparison(r)

            tmask = masks["test"]
            ld, le = lstm_errs["test"]
            for bench, be in (("Naive", (pred_naive - actual)[tmask]),
                              ("RedAdv", (pred_redadv - actual)[tmask]),
                              ("MLP", mlp_errs["test"][1])):
                bd = mlp_errs["test"][0] if bench == "MLP" else days[tmask].reset_index(drop=True)
                dm = dm_vs_lstm(ld, le, bd, be)
                dm_rows.append({"zone": zone, "benchmark": bench,
                                "DM_stat": dm["stat"], "p_LSTM_better": dm["p_val"]})

    json.dump(results, open("results_fast_comparison.json", "w"), indent=2, default=float)
    write_report(results, dm_rows)
    print("\nWrote results_fast_comparison.json and README_fast_comparison.md")


def write_report(results: list[dict], dm_rows: list[dict]) -> None:
    """Render the per-split RMSE/MAE tables and DM-test table to
    README_fast_comparison.md."""
    models = ["Naive", "RedAdv", "MLP", "LSTM"]
    titles = {"train": "Train (2020-2022)", "val": "Validation (2023)", "test": "Test (2024-2025)"}
    lines = ["# Model comparison. Interpolated prices excluded from scoring.\n"]
    for name in EVAL_SPLITS:
        lines.append(f"## {titles[name]}\n")
        lines.append("| Zone | " + " | ".join(f"{m} RMSE | {m} MAE" for m in models) + " |")
        lines.append("|---" * (1 + len(models) * 2) + "|")
        for r in results:
            row = [r["zone"]] + [f"{r[f'{m}_{name}_{k}']:.2f}" for m in models for k in ("RMSE", "MAE")]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    if dm_rows:
        lines.append("## Diebold-Mariano tests (test set, H1: LSTM better)\n")
        lines.append("| Zone | Benchmark | DM stat | p-value |")
        lines.append("|---|---|---|---|")
        for d in dm_rows:
            lines.append(f"| {d['zone']} | {d['benchmark']} | {d['DM_stat']:.3f} | {d['p_LSTM_better']:.4f} |")
        lines.append("\np < 0.05 = the LSTM's forecast losses are significantly smaller than the benchmark's.")
    with open("README_fast_comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

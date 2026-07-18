"""
3_Optuna_Validation.py -- ALL hyperparameter tuning for the project, per zone:
the improved LSTM and the MLP benchmark. Both searches use the same recipe
(TPE sampler, seed 42, 1h wall-clock per zone, walk-forward RMSE on pre-test
data), so the evaluation run (Benchmarks_LSTM.py) only applies frozen
parameters and is fully reproducible.

LSTM (part 1): the search uses the SAME day-by-day rolling procedure as the
final test, on a contiguous slice of 2023 (TUNE_LAST_DAYS) to keep each trial
affordable. The winner is re-validated on the full year 2023. Writes one row
per zone to optuna_lstm_improved_best_params.csv.

MLP (part 2): the tutor's procedure, unchanged -- walk-forward over the last
MLP_VAL_LEN pre-2024 days (the search itself lives in Benchmarks_LSTM.tune_mlp
and is only CALLED from here). Writes one row per zone to
optuna_mlp_best_params.csv.

Both files are saved after every zone, so partial results survive an
interruption. Total budget: ~2h per zone (~10-11h for all five zones).
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd

from Benchmarks_LSTM import MLP_BEST_PARAMS_FILE, build_panel, tune_mlp
from lstm_improved import (BEST_PARAMS_FILE, DEFAULT_PARAMS, load_preprocessed,
                           mae, rmse, rolling_improved_lstm)

# %%
# =====================
# CONFIG
# =====================

ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5"]
OPTUNA_TIMEOUT_SEC = 3600   # 1h wall-clock search budget PER ZONE
TUNE_LAST_DAYS = 120        # contiguous 2023 days scored per trial

# seed the search with a configuration that already proved strong across
# zones, so per-zone tuning can only match or improve on it -- a short
# timeout can otherwise get stuck on undersized networks
SEED_TRIAL = {"units": 128, "dense_units": 64, "dropout": 0.25,
              "learning_rate": 0.0028434830647258, "batch_size": 32,
              "initial_epochs": 32, "update_epochs": 6}


# %%
# =====================
# OPTUNA OBJECTIVE
# =====================

def make_objective(arr, dates, feats, tune_mask, interp):
    """Bind one zone's data into an Optuna objective."""

    def objective(trial: optuna.Trial) -> float:
        """One trial: rolling day-by-day forecast over the tuning slice
        with the sampled hyperparameters; returns its RMSE (lower is better)."""
        params = {
            "units": trial.suggest_categorical("units", [32, 64, 128]),
            "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.05),
            "learning_rate": trial.suggest_float("learning_rate", 2e-4, 3e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            # fixed: retrain cadence dominates runtime, not accuracy -- tuning it
            # would just make Optuna trade speed for marginal RMSE
            "retrain_every": DEFAULT_PARAMS["retrain_every"],
            "initial_epochs": trial.suggest_int("initial_epochs", 15, 40),
            "update_epochs": trial.suggest_int("update_epochs", 2, 8),
        }
        pred, act, _, _ = rolling_improved_lstm(arr, dates, feats, tune_mask,
                                                interp, verbose=False, params=params)
        return rmse(pred, act)

    return objective


# %%
# =====================
# PART 1: LSTM -- PER-ZONE SEARCH + FULL-2023 VALIDATION WITH EACH WINNER
# =====================

def tune_lstm(data: dict) -> list[dict]:
    """Run the 1h-per-zone Optuna search for the improved LSTM, validate
    each zone's winner on the full 2023 year, and save results after every
    zone to `BEST_PARAMS_FILE`."""
    dates = data["dates"]
    feats = data["feature_cols"]

    val_mask_full = dates.dt.year.eq(2023).values
    val_idx = np.where(val_mask_full)[0]
    tune_mask = np.zeros(len(dates), bool)
    tune_mask[val_idx[-TUNE_LAST_DAYS:]] = True   # last TUNE_LAST_DAYS of 2023, day-by-day

    rows = []
    for zone in ZONES:
        arr = data["zone_arrays"][zone]
        interp = data["interp_masks"][zone]

        print(f"\n{'=' * 60}\n=== {zone}: 1h Optuna search ===\n{'=' * 60}")

        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.enqueue_trial(SEED_TRIAL)
        study.optimize(make_objective(arr, dates, feats, tune_mask, interp),
                       timeout=OPTUNA_TIMEOUT_SEC, show_progress_bar=True)

        best = {**DEFAULT_PARAMS, **study.best_params}
        print(f"\n{zone} best params:", best)
        print(f"{zone} tuning RMSE (last {TUNE_LAST_DAYS}d of 2023): "
              f"{study.best_value:.2f} EUR/MWh")

        pred, act, ddates, _ = rolling_improved_lstm(arr, dates, feats, val_mask_full,
                                                     interp, params=best)
        val_rmse, val_mae = rmse(pred, act), mae(pred, act)
        print(f"{zone} FULL VALIDATION 2023: RMSE {val_rmse:.2f}  MAE {val_mae:.2f} EUR/MWh")

        rows.append({"zone": zone, **best,
                     "validation_RMSE": val_rmse, "validation_MAE": val_mae})

        # save after every zone, so partial results survive an interruption
        pd.DataFrame(rows).to_csv(BEST_PARAMS_FILE, index=False)

        pred_rows = [{"date": d, "hour": h, "actual": act[i, h], "predicted": pred[i, h],
                      "error": pred[i, h] - act[i, h]}
                     for i, d in enumerate(ddates) for h in range(24)]
        pred_csv = f"optuna_lstm_improved_{zone}_validation_predictions.csv"
        pd.DataFrame(pred_rows).to_csv(pred_csv, index=False)
        print(f"saved: {pred_csv}")

    print("\n" + "=" * 60)
    print("LSTM: ALL ZONES TUNED")
    print("=" * 60)
    print(pd.DataFrame(rows)[["zone", "validation_RMSE", "validation_MAE"]])
    print(f"\nSaved: {BEST_PARAMS_FILE} "
          "(one row per zone; picked up automatically by lstm_improved.py / Benchmarks_LSTM.py)")

    return rows


# %%
# =====================
# PART 2: MLP BENCHMARK -- PER-ZONE SEARCH
# =====================

def tune_mlp_all_zones() -> list[dict]:
    """Run the 1h-per-zone Optuna search for the MLP benchmark and save
    results after every zone to `MLP_BEST_PARAMS_FILE`."""
    mlp_rows = []

    for zone in ZONES:
        print(f"\n{'=' * 60}\n=== {zone}: 1h MLP Optuna search ===\n{'=' * 60}")

        dat, days, reg_names, _ = build_panel(zone)
        best = tune_mlp(dat, days, reg_names)
        print(f"{zone} MLP best params:", best)

        mlp_rows.append({"zone": zone, **best})

        # save after every zone, so partial results survive an interruption
        pd.DataFrame(mlp_rows).to_csv(MLP_BEST_PARAMS_FILE, index=False)

    print("\n" + "=" * 60)
    print("MLP: ALL ZONES TUNED")
    print("=" * 60)
    print(pd.DataFrame(mlp_rows))
    print(f"\nSaved: {MLP_BEST_PARAMS_FILE} "
          "(one row per zone; picked up automatically by Benchmarks_LSTM.py)")

    return mlp_rows


if __name__ == "__main__":
    preprocessed = load_preprocessed()
    tune_lstm(preprocessed)
    tune_mlp_all_zones()

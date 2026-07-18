"""
lstm_improved.py -- day-ahead LSTM for the NO1-NO5 electricity prices.

Design choices:

1. TWO INPUT BRANCHES. The recurrent branch reads the past 14 days as daily
   vectors (24 hourly prices + 24 hourly load + 24 hourly wind + fuels +
   calendar). The dense branch receives the target day's covariates that are
   known at day-ahead bid time (load and wind forecasts, 48h-lagged fuel
   prices, calendar), so the LSTM has the same information set as the expert
   benchmarks.

2. DAILY-RESOLUTION SEQUENCE. 14 timesteps of day-vectors instead of 336
   hourly steps: same information, 24x fewer recurrent steps, better gradient
   flow over the lag-1..lag-14 structure and a large speed-up.

3. ROBUST PRICE SCALING. median/MAD standardization + arcsinh (standard in
   the EPF literature) instead of MinMax scaling, which a single price spike
   in the 730-day window would squash into a tiny sub-interval.

4. WARM-STARTED RETRAINING. The model is refit every `retrain_every` days
   (short update runs from the current weights) and predicts the days in
   between, instead of a full refit every single day.

5. SHUFFLED BATCHES. The model is stateless; each (14-day window -> next day)
   sample is independent, so only the batch ORDER is shuffled -- the
   train/validation split itself stays chronological.

6. CONTIGUITY GUARD. Preprocessing drops days (NaN days + cross-zone
   alignment), so array-adjacent is not always calendar-adjacent. Sequences
   are only formed where the 14-day lookback really is 14 consecutive
   calendar days.

7. SEED ENSEMBLE. Deep EPF models are seed-noisy; predictions are averaged
   over N_SEEDS independently initialized models.

8. PRICE-LAG SHORTCUT. Yesterday's and last week's 24 transformed prices are
   appended to the dense branch, so the two strongest autoregressive
   regressors reach the output head linearly instead of through the
   recurrent bottleneck.

Run standalone (loads the tuned hyperparameters, then forecasts the
2024-25 test set for all zones; 2023 validation lives in 3_Optuna_Validation.py):
    python lstm_improved.py
Or import from the comparison script:
    from lstm_improved import rolling_improved_lstm
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Concatenate, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# %%
# =====================
# CONFIG
# =====================

PREPROCESSED_FILE = "preprocessed_lstm_daily.csv"
ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5"]

SEQ_LEN_DAYS = 14
ROLLING_WINDOW_DAYS = 730
N_SEEDS = 3                # 3-seed ensemble, predictions averaged

# Tunable hyperparameters. 3_Optuna_Validation.py searches these on 2023 and
# writes BEST_PARAMS_FILE; load_best_params() picks that file up automatically
# (both the standalone run below and compare-fast.py use it if present).
DEFAULT_PARAMS = {
    "units": 64,           # one LSTM layer is enough for a 14-step sequence
    "dense_units": 64,
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "retrain_every": 7,    # refit cadence in days
    "initial_epochs": 30,
    "update_epochs": 5,
}
BEST_PARAMS_FILE = "optuna_lstm_improved_best_params.csv"
INT_PARAMS = ("units", "dense_units", "batch_size", "retrain_every",
              "initial_epochs", "update_epochs")

FUEL_COLS = ("gas_fM_01", "coal_fM_01_EUR", "oil_fM_01_EUR", "EUA_fM_01")


def load_best_params(zone: Optional[str] = None, path: str = BEST_PARAMS_FILE) -> Optional[dict]:
    """Tuned params from 3_Optuna_Validation.py, or None if not tuned yet.

    The tuning file has one row per zone; pass `zone` to get that zone's
    parameters. Falls back to the first row if the zone is missing or the
    file predates per-zone tuning (no 'zone' column).
    """
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if zone is not None and "zone" in df.columns and (df["zone"] == zone).any():
        row = df[df["zone"] == zone].iloc[0]
    else:
        row = df.iloc[0]
    return {k: (int(row[k]) if k in INT_PARAMS else float(row[k]))
            for k in DEFAULT_PARAMS if k in row}


def load_preprocessed(path: str = PREPROCESSED_FILE) -> dict:
    """Read the long-format CSV from 1_preprocessing.py back into per-zone
    (n_days, 24, n_features) arrays, the shared date index and the
    interpolation masks.
    """
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns
                    if c not in ("zone", "date", "Price_was_interpolated")]
    zone_arrays, interp_masks = {}, {}
    dates = None
    for zone, z in df.groupby("zone"):
        z = z.sort_values(["date", "hour"])
        n_days = z["date"].nunique()
        zone_arrays[zone] = z[feature_cols].to_numpy(float).reshape(n_days, 24, len(feature_cols))
        interp_masks[zone] = z["Price_was_interpolated"].to_numpy().reshape(n_days, 24) > 0
        if dates is None:
            dates = pd.Series(pd.to_datetime(z["date"].unique()))
    return {"zone_arrays": zone_arrays, "dates": dates,
            "feature_cols": feature_cols, "interp_masks": interp_masks}


# %%
# =====================
# FEATURE EXTRACTION (daily vectors from the (n_days, 24, n_feat) array)
# =====================

def build_zone_features(arr: np.ndarray, feature_cols: list[str]):
    """Slice one zone's array into daily vectors: prices P, load L, wind W
    (n, 24 each), fuels F (n, 4) and calendar dummies C (n, 9)."""
    price_col = feature_cols.index("Price")
    P = arr[:, :, price_col]                                          # (n, 24)
    L = arr[:, :, feature_cols.index("Load_DayAhead")]                # (n, 24)
    W = arr[:, :, feature_cols.index("Generation_WindOnshore_DayAhead")]
    F = arr[:, 0, [feature_cols.index(c) for c in FUEL_COLS]]         # (n, 4), constant within day
    cal_idx = [feature_cols.index(f"WD_{i}") for i in range(1, 8)] + \
              [feature_cols.index("holiday"), feature_cols.index("is_weekend")]
    C = arr[:, 0, cal_idx]                                            # (n, 9), 0/1 dummies
    return P, L, W, F, C


class RobustAsinh:
    """median/MAD standardization + arcsinh, invertible."""

    def fit(self, p: np.ndarray) -> "RobustAsinh":
        """Fit median and MAD (scaled to sigma) on the training prices."""
        self.med = float(np.median(p))
        self.mad = float(np.median(np.abs(p - self.med))) * 1.4826
        if self.mad == 0:
            self.mad = 1.0
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        """Map prices to arcsinh((p - median) / MAD)."""
        return np.arcsinh((p - self.med) / self.mad)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Undo transform(): back to EUR/MWh."""
        return np.sinh(z) * self.mad + self.med


def contiguous_ok(dates) -> np.ndarray:
    """ok[d] = the 14 days before d plus d itself are consecutive calendar days."""
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    ok = np.zeros(len(d), bool)
    for i in range(SEQ_LEN_DAYS, len(d)):
        ok[i] = (d.iloc[i] - d.iloc[i - SEQ_LEN_DAYS]).days == SEQ_LEN_DAYS
    return ok


def make_scaled(P, L, W, F, C, lo: int, hi: int):
    """Scale the FULL arrays with statistics of the [lo, hi) training window
    (cheap at daily resolution, and lets us predict days just past `hi`
    with the same scalers between retrains)."""
    ps = RobustAsinh().fit(P[lo:hi])
    Pz = ps.transform(P)

    def std1(A: np.ndarray) -> np.ndarray:
        """Standardize with one mean/std fitted on the training window."""
        m, s = A[lo:hi].mean(), A[lo:hi].std()
        return (A - m) / (s if s > 0 else 1.0)

    Fm, Fs = F[lo:hi].mean(0), F[lo:hi].std(0)
    Fs[Fs == 0] = 1.0
    Fz = (F - Fm) / Fs

    Lz, Wz = std1(L), std1(W)

    def lag_rows(A: np.ndarray, k: int) -> np.ndarray:
        """Day-lagged copy of A; the first k rows are NaN (never sampled,
        since samples need d >= 14)."""
        out = np.full_like(A, np.nan)
        out[k:] = A[:-k]
        return out

    DM = np.concatenate([Pz, Lz, Wz, Fz, C], axis=1).astype(np.float32)   # (n, 85) past day-vector
    # known-at-bid-time branch: target-day covariates plus a direct shortcut to
    # yesterday's and last week's 24 transformed prices (price lags 1 and 7)
    FUT = np.concatenate([Lz, Wz, Fz, C, lag_rows(Pz, 1), lag_rows(Pz, 7)],
                         axis=1).astype(np.float32)
    return DM, FUT, Pz.astype(np.float32), ps


def window_samples(DM, FUT, Pz, ok, lo: int, hi: int):
    """Training samples from window [lo, hi): 14-day past sequences
    (contiguous days only), target-day covariates and target prices."""
    ds = [d for d in range(lo + SEQ_LEN_DAYS, hi) if ok[d]]
    Xp = np.stack([DM[d - SEQ_LEN_DAYS:d] for d in ds])
    return Xp, FUT[ds], Pz[ds]


# %%
# =====================
# MODEL: past-sequence branch + target-day-covariates branch
# =====================

def build_model(n_past: int, n_fut: int, p: dict, seed: int = 0) -> Model:
    """Two-branch network: LSTM over the 14-day past sequence, concatenated
    with the known-at-bid-time covariates, Dense(24) head."""
    tf.keras.utils.set_random_seed(seed)
    past_in = Input((SEQ_LEN_DAYS, n_past))
    x = LSTM(p["units"])(past_in)
    x = Dropout(p["dropout"])(x)

    fut_in = Input((n_fut,))
    h = Concatenate()([x, fut_in])
    h = Dense(p["dense_units"], activation="relu")(h)
    h = Dropout(p["dropout"])(h)
    out = Dense(24)(h)

    model = Model([past_in, fut_in], out)
    model.compile(optimizer=Adam(p["learning_rate"]), loss="mse")
    return model


# %%
# =====================
# ROLLING FORECAST
# =====================

def rolling_improved_lstm(arr, dates, feature_cols, mask, interp=None,
                          n_seeds: int = N_SEEDS, verbose: bool = True,
                          params: Optional[dict] = None):
    """Walk-forward day-ahead forecast for all days where `mask` is True.

    Returns (pred (n,24), actual (n,24, interp hours = NaN), dates, idx).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    P, L, W, F, C = build_zone_features(arr, feature_cols)
    ok = contiguous_ok(dates)
    idx_list = [i for i in np.where(mask)[0] if i >= ROLLING_WINDOW_DAYS and ok[i]]

    models = []
    preds, actuals, out_dates = [], [], []

    for step, idx in enumerate(idx_list):
        if step % p["retrain_every"] == 0:
            lo, hi = idx - ROLLING_WINDOW_DAYS, idx
            DM, FUT, Pz, ps = make_scaled(P, L, W, F, C, lo, hi)
            Xp, Xf, y = window_samples(DM, FUT, Pz, ok, lo, hi)
            n_val = max(1, int(0.1 * len(Xp)))   # most recent 10% = early-stopping val

            if not models:
                models = [build_model(DM.shape[1], FUT.shape[1], p, seed=s)
                          for s in range(n_seeds)]
                epochs, patience = p["initial_epochs"], 4
            else:
                epochs, patience = p["update_epochs"], 2

            for m in models:
                m.fit([Xp[:-n_val], Xf[:-n_val]], y[:-n_val],
                      validation_data=([Xp[-n_val:], Xf[-n_val:]], y[-n_val:]),
                      epochs=epochs, batch_size=p["batch_size"], shuffle=True,
                      callbacks=[EarlyStopping("val_loss", patience=patience,
                                               restore_best_weights=True)],
                      verbose=0)

        xp = DM[idx - SEQ_LEN_DAYS:idx][None]
        xf = FUT[idx][None]
        # direct call, not model.predict(): avoids ~100ms of per-call overhead
        pz = np.mean([m([xp, xf], training=False).numpy()[0] for m in models], axis=0)

        preds.append(ps.inverse(pz))
        actuals.append(P[idx])
        out_dates.append(dates.iloc[idx])

        if verbose and step % 50 == 0:
            print(f"  LSTM+ {step + 1}/{len(idx_list)}: {dates.iloc[idx].date()}")

    pred_arr, actual_arr = np.array(preds), np.array(actuals)
    if interp is not None and len(idx_list):
        actual_arr = np.where(interp[np.array(idx_list)], np.nan, actual_arr)
    return pred_arr, actual_arr, pd.Series(out_dates), np.array(idx_list)


def rmse(p: np.ndarray, y: np.ndarray) -> float:
    """Root-mean-squared error, ignoring NaNs (interpolated/masked hours)."""
    return float(np.sqrt(np.nanmean((p - y) ** 2)))


def mae(p: np.ndarray, y: np.ndarray) -> float:
    """Mean absolute error, ignoring NaNs (interpolated/masked hours)."""
    return float(np.nanmean(np.abs(p - y)))


# %%
# =====================
# STANDALONE RUN: tuned params -> test 2024-25 for all zones
# =====================

if __name__ == "__main__":
    data = load_preprocessed()

    dates = data["dates"]
    feats = data["feature_cols"]

    test_mask = dates.dt.year.ge(2024).values

    for zone in ZONES:
        arr = data["zone_arrays"][zone]
        interp = data["interp_masks"][zone]

        tuned = load_best_params(zone)
        print(f"\n{zone} params:",
              tuned if tuned else f"defaults (no {BEST_PARAMS_FILE} yet) {DEFAULT_PARAMS}")

        pred, act, ddates, _ = rolling_improved_lstm(arr, dates, feats, test_mask,
                                                     interp, params=tuned)
        print(f"\n{zone} test_2024_2025:  RMSE {rmse(pred, act):.2f}  MAE {mae(pred, act):.2f}  EUR/MWh")

        rows = [{"date": d, "hour": h, "actual": act[i, h], "predicted": pred[i, h],
                 "error": pred[i, h] - act[i, h]}
                for i, d in enumerate(ddates) for h in range(24)]
        out_csv = f"lstm_improved_{zone}_test_2024_2025_predictions.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print("saved:", out_csv)

"""
═══════════════════════════════════════════════════════════════════════════════
COMPLETE PREPROCESSING SCRIPT (raw data -> clean CSVs -> model-ready arrays)
═══════════════════════════════════════════════════════════════════════════════

PART 1 -- cleaning (hourly CSVs for the benchmark models):
1.  Convert UTC → CET (handles daylight saving automatically)
2.  Drop non-hourly rows (15/30/45 min)
3.  Analyze NaNs BEFORE any imputation
4.  Track original price NaNs
5.  Linear interpolate PRICE first (limit 24h)
6.  Forward-fill OTHER variables second (per zone)
7.  Multiply commodities by USD_EUR rate
8.  Analyze NaNs AFTER imputation (BEFORE dropping)
9.  Drop remaining NaNs
10. Split train/test by year
11. Add calendar features (hour, weekday/month dummies,
    Norwegian holidays, weekend)
12. Final quality check + save clean data

PART 2 -- model-ready daily arrays (for the LSTM):
13. 48h information lag on fuel prices (known at day-ahead bid time)
14. DST_trafo: builds proper 23/24/25-hour DST day blocks per zone
15. Day-level calendar features + cross-zone date alignment
16. Save preprocessed_lstm_daily.csv (one row per zone/date/hour,
    incl. the Price_was_interpolated flag used to exclude interpolated
    prices from scoring)

Outputs: clean_2020_2023_HOURLY_train.csv, clean_2024_2025_HOURLY_test.csv,
         preprocessed_lstm_daily.csv
═══════════════════════════════════════════════════════════════════════════════
"""
# %%
import sys
import warnings
from datetime import date, timedelta
from typing import Iterable

import numpy as np
import pandas as pd

from my_functions import DST_trafo

warnings.filterwarnings("ignore")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

INPUT_FILE = "NO1_NO5_2020_2025_raw_data.csv"
OUTPUT_TRAIN = "clean_2020_2023_HOURLY_train.csv"
OUTPUT_TEST = "clean_2024_2025_HOURLY_test.csv"
OUTPUT_DAILY = "preprocessed_lstm_daily.csv"

TIME_COL = "time_utc"
ZONE_COL = "zone"

ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5"]
TZ = "CET"

TRAIN_YEARS = [2020, 2021, 2022, 2023]
TEST_YEARS = [2024, 2025]

PRICE_INTERP_LIMIT_HOURS = 24
FUEL_INFO_LAG_HOURS = 48    # commodity settlements are known 48h before day-ahead bid time

# columns dropped up front: not used by any model in this project
DROP_COLUMNS = [
    "Generation_Solar_Actual",
    "Generation_Solar_DayAhead",
    "Generation_WindOffshore_Actual",
    "Generation_WindOffshore_DayAhead",
]

# USD-quoted commodities that need conversion to EUR; gas (TTF) is already
# EUR-quoted and is intentionally excluded (kept as gas_fM_01, unconverted)
USD_COMMODITY_COLUMNS = ["coal_fM_01", "oil_fM_01"]

# features that go into the daily model arrays (PART 2)
CORE_FEATURES = [
    "Price",
    "Load_DayAhead",
    "Generation_WindOnshore_DayAhead",
    "gas_fM_01",        # TTF gas is already EUR-quoted -> no USD conversion
    "coal_fM_01_EUR",
    "oil_fM_01_EUR",
    "EUA_fM_01",
]

FUEL_LAG_COLUMNS = ["gas_fM_01", "coal_fM_01_EUR", "oil_fM_01_EUR", "EUA_fM_01"]

WD_FEATURES = [f"WD_{i}" for i in range(1, 8)]
MONTH_FEATURES = [f"M_{i}" for i in range(1, 13)]

FINAL_FEATURES = (
    CORE_FEATURES
    + ["hour"]
    + WD_FEATURES
    + MONTH_FEATURES
    + ["holiday", "is_weekend"]
)


def easter_sunday(year: int) -> date:
    """Easter Sunday of `year` (anonymous Gregorian / Gauss algorithm)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def get_norwegian_holidays(years: Iterable[int]) -> set[date]:
    """Fixed Norwegian public holidays plus the Easter-based ones."""
    holidays: set[date] = set()

    for year in years:
        e = easter_sunday(year)
        holidays.update([
            date(year, 1, 1),           # New Year
            e - timedelta(days=3),      # Maundy Thursday
            e - timedelta(days=2),      # Good Friday
            e,                          # Easter Sunday
            e + timedelta(days=1),      # Easter Monday
            date(year, 5, 1),           # Labour Day
            date(year, 5, 17),          # Constitution Day
            e + timedelta(days=39),     # Ascension Day
            e + timedelta(days=49),     # Whit Sunday
            e + timedelta(days=50),     # Whit Monday
            date(year, 12, 25),         # Christmas Day
            date(year, 12, 26),         # Boxing Day
        ])

    return holidays


# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD RAW DATA
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 100)
print("PREPROCESSING - COMPLETE WORKFLOW")
print("=" * 100)

print("\n[STEP 1] LOAD RAW DATA")
print("-" * 100)

try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print(f"❌ ERROR: {INPUT_FILE} not found!")
    print("   Make sure the file is in your current directory")
    sys.exit(1)

df.columns = df.columns.str.strip()
df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce", utc=True)

print(f"✓ Loaded: {df.shape}")
print(f"  Rows: {len(df):,}")
print(f"  Columns: {len(df.columns)}")
print(f"  Date range: {df[TIME_COL].min()} to {df[TIME_COL].max()}")
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: CONVERT UTC → CET (handles daylight saving automatically)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 2] CONVERT UTC → CET (Central European Time)")
print("-" * 100)

df[TIME_COL] = df[TIME_COL].dt.tz_convert(TZ)
print("✓ Converted UTC → CET")
print(f"  Timezone: {df[TIME_COL].dt.tz}")
print("  Daylight saving handled automatically ✓")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: DROP NON-HOURLY ROWS (15/30/45 min)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 3] DROP NON-HOURLY ROWS (15/30/45 min)")
print("-" * 100)

hourly_mask = df[TIME_COL].dt.minute == 0

hourly_count = hourly_mask.sum()
non_hourly_count = (~hourly_mask).sum()

print("Before filtering:")
print(f"  Total rows: {len(df):,}")
print(f"  Hourly rows (:00): {hourly_count:,}")
print(f"  Non-hourly rows (15/30/45): {non_hourly_count:,}")

# Keep only hourly rows
df = df[hourly_mask].copy()

print("\nAfter filtering:")
print(f"  Remaining rows: {len(df):,}")
print(f"  Removed non-hourly: {non_hourly_count:,}")
print("✓ Now all data is hourly (:00)")

# Guard: nothing sub-hourly should survive
assert (df[TIME_COL].dt.minute == 0).all(), "non-hourly rows survived Step 3!"
assert not df.duplicated(subset=[TIME_COL, ZONE_COL]).any(), "duplicate (time, zone) rows!"
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3.5: DROP SOLAR AND WIND OFFSHORE COLUMNS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 3.5] DROP SOLAR AND WIND OFFSHORE COLUMNS")
print("-" * 100)

existing = [c for c in DROP_COLUMNS if c in df.columns]
missing = [c for c in DROP_COLUMNS if c not in df.columns]

if missing:
    print(f"⚠ Not found (skipped): {missing}")

df = df.drop(columns=existing)

print(f"✓ Dropped {len(existing)} columns: {existing}")
print(f"  Remaining columns: {len(df.columns)}")
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: ANALYZE NaNs BEFORE IMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 4] ANALYZE NaNs BEFORE IMPUTATION")
print("-" * 100)

print("\n📊 NaNs by Column (BEFORE any processing):")
print("-" * 100)

nan_summary = df.isna().sum().sort_values(ascending=False)
nan_summary = nan_summary[nan_summary > 0]

if len(nan_summary) > 0:
    for col, count in nan_summary.items():
        pct = 100 * count / len(df)
        print(f"  {col:35s}: {count:>10,} ({pct:>6.2f}%)")
else:
    print("  ✅ No NaNs found (unlikely)")

# Price analysis
price_nans_before = df["Price"].isna().sum()
print(f"\nPrice NaNs: {price_nans_before:,}")

if price_nans_before > 0:
    print("\nPrice NaNs by zone:")
    for zone in sorted(df[ZONE_COL].unique()):
        zone_price_nans = df.loc[df[ZONE_COL] == zone, "Price"].isna().sum()
        print(f"  {zone}: {zone_price_nans:,}")


# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: TRACK ORIGINAL NaNs IN PRICE (BEFORE IMPUTATION)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 5] TRACK ORIGINAL PRICE NaNs")
print("-" * 100)

df["Price_was_nan"] = df["Price"].isna().astype(int)
original_nans = df["Price_was_nan"].sum()
print(f"Original Price NaNs marked: {original_nans}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: LINEAR INTERPOLATE PRICE FIRST (for target variable)
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n[STEP 6] LINEAR INTERPOLATE PRICE (limit={PRICE_INTERP_LIMIT_HOURS}h)")
print("-" * 100)

df["Price_was_interpolated"] = 0

for zone in df[ZONE_COL].unique():
    zone_mask = df[ZONE_COL] == zone

    price = df.loc[zone_mask, "Price"].copy()
    nans_before = price.isna()
    price_interp = price.interpolate(method="linear", limit=PRICE_INTERP_LIMIT_HOURS)
    newly_filled = nans_before & ~price_interp.isna()

    df.loc[zone_mask & newly_filled, "Price_was_interpolated"] = 1
    df.loc[zone_mask, "Price"] = price_interp

interpolated_count = df["Price_was_interpolated"].sum()
price_nans_after = df["Price"].isna().sum()

print("Price interpolation:")
print(f"  Before: {original_nans:,} NaNs")
print(f"  Interpolated: {interpolated_count:,}")
print(f"  Remaining: {price_nans_after:,}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: FORWARD-FILL OTHER VARIABLES (per zone, no backward-fill)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 7] FORWARD-FILL OTHER VARIABLES PER ZONE")
print("-" * 100)

NON_FFILL_COLUMNS = {TIME_COL, ZONE_COL, "Price", "Price_was_nan", "Price_was_interpolated"}
ffill_cols = [c for c in df.columns if c not in NON_FFILL_COLUMNS]

print(f"Forward-filling {len(ffill_cols)} columns per zone...")

for col in ffill_cols:
    before = df[col].isna().sum()
    df[col] = df.groupby(ZONE_COL)[col].ffill()
    after = df[col].isna().sum()
    if before > 0:
        print(f"  {col:35s}: {before:>8,} → {after:>8,}")

print("✓ Forward-fill complete")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: MULTIPLY COMMODITIES BY USD_EUR RATE
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 8] CURRENCY CONVERSION (USD → EUR for commodities)")
print("-" * 100)

available_cols = [col for col in USD_COMMODITY_COLUMNS if col in df.columns]

print(f"Converting columns: {available_cols} (gas_fM_01 kept unconverted)")

for col in available_cols:
    before_nans = df[col].isna().sum()
    df[f"{col}_EUR"] = df[col] * df["USD_EUR"]
    df = df.drop(columns=[col])
    after_nans = df[f"{col}_EUR"].isna().sum()

    print(f"  {col:35s} → {col}_EUR")
    print(f"    NaNs: {before_nans:>6,} → {after_nans:>6,}")

print("✓ Currency conversion complete")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: ANALYZE NaNs AFTER IMPUTATION (BEFORE DROPPING)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 9] ANALYZE NaNs AFTER IMPUTATION (BEFORE DROPPING)")
print("-" * 100)

final_nans = df.isna().sum()
final_nans = final_nans[final_nans > 0].sort_values(ascending=False)

if len(final_nans) == 0:
    print("✅ ZERO NaNs - No rows to drop!")
else:
    print("Columns with remaining NaNs:")
    for col, count in final_nans.items():
        pct = 100 * count / len(df)
        print(f"  {col:35s}: {count:>8,} ({pct:>6.2f}%)")

    rows_to_drop = df.isna().any(axis=1).sum()
    print(f"\nRows with at least one NaN: {rows_to_drop}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: DROP ROWS WITH REMAINING NaNs
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 10] DROP ROWS WITH REMAINING NaNs")
print("-" * 100)

before = len(df)
df = df.dropna()
after = len(df)

print(f"Rows dropped: {before - after:,}")
print(f"Remaining: {after:,}")

if before - after == 0:
    print("✅ No rows dropped - data was complete!")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11: SPLIT TRAIN/TEST BY YEAR
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 11] SPLIT TRAIN/TEST BY YEAR")
print("-" * 100)

df["year"] = df[TIME_COL].dt.year
df_train = df[df["year"].isin(TRAIN_YEARS)].copy()
df_test = df[df["year"].isin(TEST_YEARS)].copy()

print(f"TRAIN ({min(TRAIN_YEARS)}-{max(TRAIN_YEARS)}): {len(df_train):,} rows")
print(f"TEST ({min(TEST_YEARS)}-{max(TEST_YEARS)}):  {len(df_test):,} rows")

# Verify no NaNs in split data
print("\nData quality check:")
print(f"  TRAIN NaNs: {df_train.isna().sum().sum()}")
print(f"  TEST NaNs:  {df_test.isna().sum().sum()}")
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 12: ADD CALENDAR FEATURES
# (hour, weekday dummies, month dummies, Norwegian holidays, weekend)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 12] ADD CALENDAR FEATURES")
print("-" * 100)

all_years = range(df[TIME_COL].dt.year.min(), df[TIME_COL].dt.year.max() + 1)
holiday_set = get_norwegian_holidays(all_years)

for df_set in (df_train, df_test):
    local_time = df_set[TIME_COL]           # already CET

    df_set["hour"] = local_time.dt.hour

    weekday = local_time.dt.dayofweek + 1   # 1 = Monday .. 7 = Sunday
    for i in range(1, 8):
        df_set[f"WD_{i}"] = (weekday == i).astype(int)

    month = local_time.dt.month
    for i in range(1, 13):
        df_set[f"M_{i}"] = (month == i).astype(int)

    df_set["holiday"] = local_time.dt.date.isin(holiday_set).astype(int)
    df_set["is_weekend"] = (weekday >= 6).astype(int)

print("✓ Added calendar features:")
print("  hour (0-23), WD_1..WD_7 weekday dummies, M_1..M_12 month dummies,")
print("  holiday (Norwegian public holidays), is_weekend (0-1)")
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 13: REMOVE TEMPORARY COLUMNS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 13] REMOVE TEMPORARY COLUMNS")
print("-" * 100)

TEMP_COLUMNS = ["year"]
df_train = df_train.drop(columns=TEMP_COLUMNS)
df_test = df_test.drop(columns=TEMP_COLUMNS)

print(f"Removed: {TEMP_COLUMNS}")
# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 14: SAVE CLEAN DATA
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 14] SAVE CLEAN DATA")
print("-" * 100)

try:
    df_train.to_csv(OUTPUT_TRAIN, index=False)
    df_test.to_csv(OUTPUT_TEST, index=False)

    print(f"✓ {OUTPUT_TRAIN}")
    print(f"  Rows: {len(df_train):,}")
    print(f"  Columns: {len(df_train.columns)}")

    print(f"\n✓ {OUTPUT_TEST}")
    print(f"  Rows: {len(df_test):,}")
    print(f"  Columns: {len(df_test.columns)}")

except OSError as e:
    print(f"❌ ERROR saving: {e}")
    sys.exit(1)

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 15: QUALITY CHECK (clean data)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 15] QUALITY CHECK (clean data)")
print("-" * 100)


def report_quality(label: str, frame: pd.DataFrame) -> None:
    """Print a ✅/❌ NaN-count summary for one split."""
    print(f"\n{label} data quality:")
    n_nans = frame.isna().sum().sum()
    if n_nans == 0:
        print("  ✅ ZERO NaNs")
        print(f"  ✅ Rows: {len(frame):,}")
        print("  ✅ All hourly (:00)")
    else:
        print(f"  ❌ {n_nans} NaNs found!")


report_quality("TRAIN", df_train)
report_quality("TEST", df_test)

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 -- MODEL-READY DAILY ARRAYS
# (48h fuel lag + DST_trafo day blocks + day-level calendar features)
# ═══════════════════════════════════════════════════════════════════════════════

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 16: 48H INFORMATION LAG FOR COMMODITIES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 16] 48H INFORMATION LAG FOR COMMODITIES")
print("-" * 100)

# full 2020-2025 period, sorted per zone (the clean CSVs stay untouched;
# this works on an in-memory copy)
dfm = df.drop(columns=["year"]).copy()
dfm = dfm.sort_values([ZONE_COL, TIME_COL]).reset_index(drop=True)

# At day-ahead auction time only commodity settlements from two days
# before are known, so shift the fuel prices by 48 hours.
dfm[FUEL_LAG_COLUMNS] = dfm.groupby(ZONE_COL)[FUEL_LAG_COLUMNS].shift(FUEL_INFO_LAG_HOURS)

required_cols = [ZONE_COL, TIME_COL] + CORE_FEATURES
dfm = dfm.dropna(subset=required_cols).copy()
dfm = dfm.sort_values([ZONE_COL, TIME_COL]).reset_index(drop=True)

print(f"✓ Shifted {FUEL_LAG_COLUMNS} by {FUEL_INFO_LAG_HOURS} hours per zone")
print(f"  Rows after dropping the lag warm-up: {len(dfm):,}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 17: DST TRANSFORMATION AND DAY-LEVEL CALENDAR FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 17] DST TRANSFORMATION AND DAY-LEVEL CALENDAR FEATURES")
print("-" * 100)

zone_arrays = {}
zone_dates = {}
zone_interp = {}

for zone in ZONES:
    z = dfm[dfm[ZONE_COL] == zone].copy()
    z = z.sort_values(TIME_COL).reset_index(drop=True)

    X_dst = DST_trafo(
        X=z[CORE_FEATURES + ["Price_was_interpolated"]],
        Xtime=z[TIME_COL].dt.tz_convert("UTC"),
        tz=TZ,
    )

    # last column is the interpolation flag; >0 (not ==1) because DST_trafo can
    # blend a clean hour with an interpolated neighbour on DST days
    interp_flag = X_dst[:, :, -1] > 0
    X_dst = X_dst[:, :, :-1]

    local_dates = pd.Series(
        pd.to_datetime(z[TIME_COL].dt.tz_convert(TZ).dt.date.unique())
    )
    local_dates = local_dates.iloc[:X_dst.shape[0]].reset_index(drop=True)

    good_days = ~np.isnan(X_dst).any(axis=(1, 2))
    X_dst = X_dst[good_days]
    interp_flag = interp_flag[good_days]
    local_dates = local_dates[good_days].reset_index(drop=True)

    n_days = X_dst.shape[0]
    n_hours = 24

    hour = np.tile(np.arange(24), (n_days, 1))[:, :, None]

    weekdays = local_dates.dt.dayofweek.values + 1
    months = local_dates.dt.month.values

    wd_dummies = np.zeros((n_days, 7))
    for i, wd in enumerate(weekdays):
        wd_dummies[i, int(wd) - 1] = 1.0

    month_dummies = np.zeros((n_days, 12))
    for i, m in enumerate(months):
        month_dummies[i, int(m) - 1] = 1.0

    holiday = np.array([
        1.0 if d.date() in holiday_set else 0.0
        for d in local_dates
    ])

    is_weekend = (weekdays >= 6).astype(float)

    wd_exp = np.repeat(wd_dummies[:, None, :], n_hours, axis=1)
    month_exp = np.repeat(month_dummies[:, None, :], n_hours, axis=1)
    holiday_exp = np.repeat(holiday[:, None, None], n_hours, axis=1)
    weekend_exp = np.repeat(is_weekend[:, None, None], n_hours, axis=1)

    X_final = np.concatenate(
        [X_dst, hour, wd_exp, month_exp, holiday_exp, weekend_exp],
        axis=2,
    ).astype(float)

    zone_arrays[zone] = X_final
    zone_dates[zone] = local_dates.reset_index(drop=True)
    zone_interp[zone] = interp_flag

    print(f"  {zone}: {X_final.shape}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 18: ALIGN ALL ZONES TO COMMON DATES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 18] ALIGN ALL ZONES TO COMMON DATES")
print("-" * 100)

common_dates = set(zone_dates[ZONES[0]])
for zone in ZONES[1:]:
    common_dates = common_dates.intersection(set(zone_dates[zone]))

common_dates = pd.Series(sorted(common_dates)).reset_index(drop=True)

aligned_zone_arrays = {}
aligned_zone_interp = {}

for zone in ZONES:
    keep_idx = zone_dates[zone].isin(common_dates).values
    aligned_zone_arrays[zone] = zone_arrays[zone][keep_idx]
    aligned_zone_interp[zone] = zone_interp[zone][keep_idx]

    print(f"  {zone} aligned: {aligned_zone_arrays[zone].shape}")

zone_arrays = aligned_zone_arrays
zone_interp = aligned_zone_interp
dates_ref = common_dates

print(f"\n✓ Common aligned dates: {len(dates_ref)}")
print(f"  Aligned date range: {dates_ref.min()} to {dates_ref.max()}")

# %%
# ═══════════════════════════════════════════════════════════════════════════════
# STEP 19: SAVE MODEL-READY DAILY DATA
# (long format: one row per zone / date / hour)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[STEP 19] SAVE MODEL-READY DAILY DATA")
print("-" * 100)

out = []
for zone in ZONES:
    arr = zone_arrays[zone]
    n_days = arr.shape[0]
    z = pd.DataFrame(arr.reshape(n_days * 24, len(FINAL_FEATURES)), columns=FINAL_FEATURES)
    z.insert(0, "zone", zone)
    z.insert(1, "date", np.repeat(dates_ref.dt.strftime("%Y-%m-%d").values, 24))
    # 1 = this hour's price was interpolated -> excluded from scoring
    z["Price_was_interpolated"] = zone_interp[zone].reshape(-1).astype(int)
    out.append(z)

pd.concat(out, ignore_index=True).to_csv(OUTPUT_DAILY, index=False)

print(f"✓ {OUTPUT_DAILY}")
print(f"  Date range: {dates_ref.min()} to {dates_ref.max()}")
print(f"  Number of features: {len(FINAL_FEATURES)}")
print(f"  Features: {FINAL_FEATURES}")

print("\n" + "=" * 100)
print("✅ PREPROCESSING COMPLETE - DATA READY FOR MODELING")
print("=" * 100)
print(f"""
Files ready:
  ✅ {OUTPUT_TRAIN}  (benchmarks: Naive / RedAdv / MLP)
  ✅ {OUTPUT_TEST}   (benchmarks: Naive / RedAdv / MLP)
  ✅ {OUTPUT_DAILY}  (LSTM day-blocks incl. interpolation masks)

Next steps:
  1. python 3_Optuna_Validation.py   (1h LSTM tuning, optional)
  2. python compare-fast.py          (final comparison, all benchmarks)
""")
# %%

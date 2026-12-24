# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Central configuration constants, paths, and dataset schemas for Klines Toolkit v2.
"""

from pathlib import Path

# === Paths ===
PROJECT_ROOT     = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# === Binance endpoints ===
BINANCE_FAPI_URL   = "https://fapi.binance.com"
BINANCE_VISION_URL = "https://data.binance.vision"

# === Universe and history defaults ===
DEFAULT_TOP_N    = 40                          # number of liquid USDT perpetual symbols
MIN_ONBOARD_DAYS = 180                         # minimum listing age in days
DEFAULT_YEARS    = 2                           # years of history to download
REQUIRED_SYMBOLS = ("BTCUSDT", "ETHUSDT")      # always included in the universe
MS_PER_DAY       = 86_400_000                  # milliseconds in one UTC day
END_BUFFER_DAYS  = 2                           # lag behind UTC now so daily archives exist

# === HTTP / Storage tuning ===
DEFAULT_CONCURRENCY = 24                       # parallel HTTP requests
HTTP_TIMEOUT_SEC    = 30.0                     # per-request timeout in seconds
HTTP_MAX_RETRIES    = 4                        # retries on 429 / 5xx / network errors
RETRY_BACKOFF_SEC   = 1.5                      # exponential backoff base in seconds
PARQUET_COMPRESSION = "zstd"                   # Parquet compression codec

# === Supported datasets and intervals ===
ALLOWED_DATASETS = ("klines_5m", "klines_1m", "funding", "metrics")
INTERVAL_MS      = {
    "1m" : 60_000,                             # 1 minute in ms
    "5m" : 300_000,                            # 5 minutes in ms
}
ZERO_VOL_STREAK_HOURS = 4                      # flag zero-volume streaks of this length or longer
MIN_VALID_EPOCH_MS    = 1_500_000_000_000      # 2017-07-14 UTC sanity lower bound
MAX_VALID_EPOCH_MS    = 2_200_000_000_000      # 2039-09-18 UTC sanity upper bound

# === Raw CSV and kept Parquet column definitions ===
KLINE_CSV_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

KLINE_KEEP_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]

FUNDING_CSV_COLUMNS = [
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
]

FUNDING_KEEP_COLUMNS = [
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
]

METRICS_CSV_COLUMNS = [
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]

METRICS_KEEP_COLUMNS = [
    "open_time",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]

# === Phase 1: Causal Level Detection ===
ATR_PERIOD           = 14                      # 5m bars for causal ATR
SWING_WINDOW         = 12                      # 5m bars each side (1h) to confirm swing extremum
VOL_FRAME_BARS       = 288                     # 5m bars (24h) for causal median volume
AREA_LOOKBACK_BARS   = 144                     # 5m bars (12h) max lookback for area factor
TOL_ATR_MULT         = 0.35                    # extremum tolerance as fraction of ATR
GROUP_TOL_ATR        = 0.75                    # max distance (ATR) to merge extremum into level
APPROACH_BELOW_ATR   = 0.75                    # watch-zone distance (ATR) approaching level
APPROACH_ABOVE_ATR   = 0.25                    # watch-zone overshoot (ATR) past level
BREAK_INVALIDATE_ATR = 0.50                    # close beyond tol + mult*ATR invalidates level
MAX_LEVEL_AGE_BARS   = 576                     # 5m bars (48h) max active lifetime of a level
EVENT_COOLDOWN_BARS  = 12                      # 5m bars (1h) cooldown per level between events
LEGACY_MIN_RANK      = 1.5                     # matches legacy _MIN_MONITOR_RANK in kt_params.py

# === Phase 1: Triple-Barrier Labeling & Costs ===
SL_ATR_MULT          = 1.0                     # stop-loss distance in ATR units
TP_ATR_MULT          = 1.5                     # take-profit distance in ATR units
HORIZON_MINUTES      = 120                     # time barrier in 1m bars (2h)
TAKER_FEE_BPS        = 5.0                     # Binance USDT-M taker fee per side (bps)
MAKER_FEE_BPS        = 2.0                     # Binance USDT-M maker fee per side (bps)
SLIPPAGE_BPS         = 2.0                     # conservative slippage per market leg (bps)
COST_TAKER_RT        = 2.0 * (TAKER_FEE_BPS + SLIPPAGE_BPS) / 10_000.0
COST_MAKER_ENTRY_RT  = (MAKER_FEE_BPS + TAKER_FEE_BPS + SLIPPAGE_BPS) / 10_000.0

LABEL_NO_TRADE       = 0
LABEL_BOUNCE         = 1
LABEL_BREAKOUT       = 2

# === Phase 1: Walk-Forward Evaluation ===
PURGE_GAP_MS         = MS_PER_DAY              # 1-day purge gap between split boundaries
RANDOM_SEED          = 42
BOOTSTRAP_DRAWS      = 1000                    # day-block bootstrap draws for 95% CI

# Expanding chronological folds: (name, train_start, train_end, val_start, val_end, test_start, test_end)
WALK_FORWARD_FOLDS = [
    ("fold_1", "2024-12-01", "2025-11-30", "2025-12-02", "2025-12-31", "2026-01-02", "2026-03-31"),
    ("fold_2", "2024-12-01", "2026-02-28", "2026-03-02", "2026-03-31", "2026-04-02", "2026-06-30"),
    ("fold_3", "2024-12-01", "2026-05-31", "2026-06-02", "2026-06-30", "2026-07-02", "2026-09-30"),
    ("fold_4", "2024-12-01", "2026-08-31", "2026-09-02", "2026-09-30", "2026-10-02", "2026-12-22"),
]

# === Phase 2: Fee-Viable Barriers, Features & LightGBM ===
SL_ATR_MULT_P2       = 2.0                     # stop-loss distance in 5m ATR units
TP_ATR_MULT_P2       = 3.0                     # take-profit distance in 5m ATR units (1.5 R:R)
HORIZON_MINUTES_P2   = 360                     # time barrier in 1m bars (6h)
MIN_RISK_PCT_P2      = 0.008                   # 80 bps stop floor so taker cost <= 0.175R
METRICS_ASOF_TOL_MS  = 900_000                 # max 15m lag for metrics backward asof join
LGBM_THREADS         = 16                      # CPU threads for LightGBM
LGBM_MAX_ROUNDS      = 1000                    # max boosting iterations
LGBM_EARLY_STOPPING  = 50                      # early stopping rounds on validation fold
LGBM_LEARNING_RATE   = 0.03
LGBM_NUM_LEAVES      = 31
LGBM_MIN_CHILD       = 200
LGBM_SUBSAMPLE       = 0.8
LGBM_COLSAMPLE       = 0.8
LGBM_REG_ALPHA       = 1.0
LGBM_REG_LAMBDA      = 5.0

# === Phase 2b: 15m Sharp Liquidity Events & Pure-Outcome LightGBM ===
INTERVAL_15M_MS       = 900_000                # 15 minutes in ms
ATR_PERIOD_15M        = 14                     # 15m bars (3.5h) for causal ATR
SWING_WINDOW_15M      = 16                     # 15m bars each side (4h) to confirm swing
MAX_LEVEL_AGE_15M     = 672                    # 15m bars (7 days) max active level age
GROUP_TOL_ATR_15M     = 0.50                   # merge extremums within 0.50 ATR
BREAK_CONFIRM_ATR_15M = 0.10                   # close beyond level + 0.10 ATR for clean break
COOLDOWN_15M_BARS     = 16                     # 15m bars (4h) cooldown per level / 24h extreme
DONCHIAN_WINDOW_15M   = 96                     # 15m bars (24h) rolling high/low window
SL_ATR_MULT_P2B       = 1.5                    # stop-loss in 15m ATR units
TP_ATR_MULT_P2B       = 2.25                   # take-profit in 15m ATR units (1.5 R:R)
MIN_RISK_PCT_P2B      = 0.010                  # 100 bps stop floor so taker fee <= 0.14R
HORIZON_MINUTES_P2B   = 720                    # time barrier in 1m bars (12h)
P2B_MAX_DEPTH         = 5
P2B_NUM_LEAVES        = 15
P2B_MIN_CHILD         = 150
P2B_LEARNING_RATE     = 0.02
P2B_COLSAMPLE         = 0.7
P2B_SUBSAMPLE         = 0.8
P2B_REG_ALPHA         = 2.0
P2B_REG_LAMBDA        = 10.0

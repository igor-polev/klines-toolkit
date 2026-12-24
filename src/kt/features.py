# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Strictly causal feature engineering pipeline for Phase 2 signal discovery.
Combines level geometry, kline order flow (taker buy volume, CVD, trade intensity),
approach dynamics, compression, open interest / positioning metrics, funding rate,
BTC/ETH market context, and cyclical time features.

CAUTION: Every rolling window is backward-looking (`<= open_time`) and every cross-table
join uses `pd.merge_asof(..., direction="backward")`. `verify_feature_causality` enforces
zero look-ahead empirically.
"""

import logging
import math

import numpy as np
import pandas as pd

from kt.config import ATR_PERIOD, METRICS_ASOF_TOL_MS, MS_PER_DAY
from kt.levels import compute_atr, detect_level_events
from kt.store import MarketStore

LOGGER = logging.getLogger(__name__)

MEDIAN_VOL_WINDOW    = 288                     # 5m bars (24h) for volume/count baseline
VOL_RANK_WINDOW      = 2016                    # 5m bars (7d) for causal ATR z-score/range
EPS                  = 1e-12                   # zero-division guard
EIGHT_HOURS_MS       = 8 * 3_600_000           # standard Binance funding interval (ms)

FEATURE_COLUMNS: list[str] = [
    # Level & geometry
    "side",
    "touch_count",
    "level_age_bars",
    "log_level_age",
    "level_width_atr",
    "dist_to_level_atr",
    "signed_dist_to_level",
    "v_factor",
    "a_factor",
    "r_factor",
    "legacy_rank",
    # Order flow & microstructure
    "taker_buy_ratio_1",
    "taker_buy_ratio_3",
    "taker_buy_ratio_12",
    "signed_taker_imb_1",
    "signed_taker_imb_3",
    "signed_taker_imb_12",
    "cvd_norm_12",
    "cvd_norm_36",
    "signed_cvd_12",
    "signed_cvd_36",
    "vol_ratio_1",
    "vol_ratio_3",
    "vol_ratio_12",
    "trade_intensity_1",
    "trade_intensity_3",
    "avg_trade_size_ratio",
    "body_atr",
    "signed_body_atr",
    "bar_range_atr",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "rejection_wick_ratio",
    # Approach dynamics, compression & trend
    "ret_3_atr",
    "ret_12_atr",
    "ret_36_atr",
    "signed_ret_3_atr",
    "signed_ret_12_atr",
    "signed_ret_36_atr",
    "compression_ratio",
    "atr_pct",
    "atr_ratio_1h_24h",
    "atr_pct_rank_7d",
    "ema_dist_1h",
    "ema_dist_4h",
    "ema_dist_24h",
    "signed_trend_4h",
    "signed_trend_24h",
    # Open interest, positioning & funding
    "oi_chg_1h",
    "oi_chg_4h",
    "oi_chg_24h",
    "oi_val_to_vol_24h",
    "top_ls_cnt_log",
    "top_ls_pos_log",
    "global_ls_log",
    "taker_ls_vol_log",
    "top_ls_chg_4h",
    "funding_rate",
    "signed_funding",
    "hours_to_funding",
    # Market context & cyclical time
    "btc_ret_15m",
    "btc_ret_1h",
    "btc_ret_4h",
    "btc_ret_24h",
    "signed_btc_ret_1h",
    "signed_btc_ret_4h",
    "btc_atr_pct",
    "btc_vol_ratio_1h",
    "rel_strength_btc_1h",
    "rel_strength_btc_4h",
    "signed_rel_strength_4h",
    "eth_btc_ret_4h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def _safe_div(num: np.ndarray | pd.Series, den: np.ndarray | pd.Series) -> np.ndarray:
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > EPS)
    out[mask] = a[mask] / b[mask]
    return out


def _safe_log(vals: np.ndarray | pd.Series) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & (a > EPS)
    out[mask] = np.log(a[mask])
    return out


def build_market_context(store: MarketStore) -> pd.DataFrame:
    """Build strictly causal BTCUSDT & ETHUSDT 5m market context table."""
    btc = store.load_klines("BTCUSDT", "5m")
    eth = store.load_klines("ETHUSDT", "5m")
    if btc.empty or eth.empty:
        LOGGER.error("build_market_context: BTCUSDT or ETHUSDT 5m klines missing")
        return pd.DataFrame()

    btc_c   = btc["close"].to_numpy(dtype=np.float64)
    btc_h   = btc["high"].to_numpy(dtype=np.float64)
    btc_l   = btc["low"].to_numpy(dtype=np.float64)
    btc_v   = btc["volume"].to_numpy(dtype=np.float64)
    btc_atr = compute_atr(btc_h, btc_l, btc_c, ATR_PERIOD)
    btc_s   = pd.Series(btc_c)
    btc_vs  = pd.Series(btc_v)

    ctx = pd.DataFrame(
        {
            "open_time"        : btc["open_time"].to_numpy(dtype=np.int64),
            "btc_ret_15m"      : btc_s.pct_change(3).to_numpy(dtype=np.float64),
            "btc_ret_1h"       : btc_s.pct_change(12).to_numpy(dtype=np.float64),
            "btc_ret_4h"       : btc_s.pct_change(48).to_numpy(dtype=np.float64),
            "btc_ret_24h"      : btc_s.pct_change(288).to_numpy(dtype=np.float64),
            "btc_atr_pct"      : _safe_div(btc_atr, btc_c),
            "btc_vol_ratio_1h" : _safe_div(
                btc_vs.rolling(12, min_periods=12).mean(),
                btc_vs.rolling(MEDIAN_VOL_WINDOW, min_periods=24).median(),
            ),
        }
    )

    eth_df = pd.DataFrame(
        {
            "open_time"  : eth["open_time"].to_numpy(dtype=np.int64),
            "eth_ret_4h" : eth["close"].pct_change(48).to_numpy(dtype=np.float64),
        }
    ).sort_values("open_time")

    ctx = pd.merge_asof(
        ctx.sort_values("open_time"),
        eth_df,
        on="open_time",
        direction="backward",
        tolerance=300_000,
    )
    ctx["eth_btc_ret_4h"] = ctx["eth_ret_4h"] - ctx["btc_ret_4h"]
    ctx.drop(columns=["eth_ret_4h"], inplace=True)
    return ctx.reset_index(drop=True)


def _compute_metrics_features(df_metrics: pd.DataFrame) -> pd.DataFrame:
    if df_metrics.empty:
        return pd.DataFrame(columns=["open_time"])
    m  = df_metrics.sort_values("open_time").reset_index(drop=True)
    oi = m["sum_open_interest"]
    tl = _safe_log(m["count_toptrader_long_short_ratio"])
    out = pd.DataFrame(
        {
            "open_time"               : m["open_time"].to_numpy(dtype=np.int64),
            "oi_chg_1h"               : oi.pct_change(12).to_numpy(dtype=np.float64),
            "oi_chg_4h"               : oi.pct_change(48).to_numpy(dtype=np.float64),
            "oi_chg_24h"              : oi.pct_change(288).to_numpy(dtype=np.float64),
            "sum_open_interest_value" : m["sum_open_interest_value"].to_numpy(dtype=np.float64),
            "top_ls_cnt_log"          : tl,
            "top_ls_pos_log"          : _safe_log(m["sum_toptrader_long_short_ratio"]),
            "global_ls_log"           : _safe_log(m["count_long_short_ratio"]),
            "taker_ls_vol_log"        : _safe_log(m["sum_taker_long_short_vol_ratio"]),
            "top_ls_chg_4h"           : pd.Series(tl).diff(48).to_numpy(dtype=np.float64),
        }
    )
    return out


def build_symbol_features(
    df_5m      : pd.DataFrame,
    df_metrics : pd.DataFrame,
    df_funding : pd.DataFrame,
    events_sym : pd.DataFrame,
    market_ctx : pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal features onto `events_sym` for a single symbol."""
    if df_5m.empty or events_sym.empty:
        return pd.DataFrame()

    ts    = df_5m["open_time"].to_numpy(dtype=np.int64)
    open_ = df_5m["open"].to_numpy(dtype=np.float64)
    high  = df_5m["high"].to_numpy(dtype=np.float64)
    low   = df_5m["low"].to_numpy(dtype=np.float64)
    close = df_5m["close"].to_numpy(dtype=np.float64)
    vol   = df_5m["volume"].to_numpy(dtype=np.float64)
    qvol  = df_5m["quote_volume"].to_numpy(dtype=np.float64)
    cnt   = df_5m["count"].to_numpy(dtype=np.float64)
    tbvol = df_5m["taker_buy_volume"].to_numpy(dtype=np.float64)

    atr_14   = compute_atr(high, low, close, ATR_PERIOD)
    atr_288  = compute_atr(high, low, close, 288)
    atr_pct  = _safe_div(atr_14, close)
    atr_ps   = pd.Series(atr_pct)
    atr_min  = atr_ps.rolling(VOL_RANK_WINDOW, min_periods=48).min().to_numpy(dtype=np.float64)
    atr_max  = atr_ps.rolling(VOL_RANK_WINDOW, min_periods=48).max().to_numpy(dtype=np.float64)

    close_s  = pd.Series(close)
    high_s   = pd.Series(high)
    low_s    = pd.Series(low)
    vol_s    = pd.Series(vol)
    qvol_s   = pd.Series(qvol)
    cnt_s    = pd.Series(cnt)
    tbvol_s  = pd.Series(tbvol)

    vol_med  = vol_s.rolling(MEDIAN_VOL_WINDOW, min_periods=24).median().to_numpy(dtype=np.float64)
    cnt_med  = cnt_s.rolling(MEDIAN_VOL_WINDOW, min_periods=24).median().to_numpy(dtype=np.float64)
    avg_ts   = _safe_div(qvol, np.maximum(cnt, 1.0))
    avg_tmed = pd.Series(avg_ts).rolling(MEDIAN_VOL_WINDOW, min_periods=24).median().to_numpy(dtype=np.float64)
    qvol_24h = qvol_s.rolling(288, min_periods=24).sum().to_numpy(dtype=np.float64)

    tb_r1    = _safe_div(tbvol, vol)
    tb_r3    = _safe_div(tbvol_s.rolling(3, min_periods=3).sum(), vol_s.rolling(3, min_periods=3).sum())
    tb_r12   = _safe_div(tbvol_s.rolling(12, min_periods=12).sum(), vol_s.rolling(12, min_periods=12).sum())
    delta    = 2.0 * tbvol - vol
    delta_s  = pd.Series(delta)
    cvd_12   = _safe_div(delta_s.rolling(12, min_periods=12).sum(), vol_s.rolling(12, min_periods=12).sum())
    cvd_36   = _safe_div(delta_s.rolling(36, min_periods=36).sum(), vol_s.rolling(36, min_periods=36).sum())

    bar_rng    = high - low
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low

    rng_6  = (high_s.rolling(6, min_periods=6).max() - low_s.rolling(6, min_periods=6).min()).to_numpy(dtype=np.float64)
    rng_36 = (high_s.rolling(36, min_periods=36).max() - low_s.rolling(36, min_periods=36).min()).to_numpy(dtype=np.float64)

    ema_12  = close_s.ewm(span=12,  adjust=False).mean().to_numpy(dtype=np.float64)
    ema_48  = close_s.ewm(span=48,  adjust=False).mean().to_numpy(dtype=np.float64)
    ema_288 = close_s.ewm(span=288, adjust=False).mean().to_numpy(dtype=np.float64)

    bar_feats = pd.DataFrame(
        {
            "event_time"           : ts,
            "taker_buy_ratio_1"    : tb_r1,
            "taker_buy_ratio_3"    : tb_r3,
            "taker_buy_ratio_12"   : tb_r12,
            "cvd_norm_12"          : cvd_12,
            "cvd_norm_36"          : cvd_36,
            "vol_ratio_1"          : _safe_div(vol, vol_med),
            "vol_ratio_3"          : _safe_div(vol_s.rolling(3, min_periods=3).mean(), vol_med),
            "vol_ratio_12"         : _safe_div(vol_s.rolling(12, min_periods=12).mean(), vol_med),
            "trade_intensity_1"    : _safe_div(cnt, cnt_med),
            "trade_intensity_3"    : _safe_div(cnt_s.rolling(3, min_periods=3).mean(), cnt_med),
            "avg_trade_size_ratio" : _safe_div(avg_ts, avg_tmed),
            "body_atr"             : _safe_div(close - open_, atr_14),
            "bar_range_atr"        : _safe_div(bar_rng, atr_14),
            "upper_wick_ratio"     : _safe_div(upper_wick, bar_rng),
            "lower_wick_ratio"     : _safe_div(lower_wick, bar_rng),
            "ret_3_atr"            : _safe_div(close_s.diff(3), atr_14),
            "ret_12_atr"           : _safe_div(close_s.diff(12), atr_14),
            "ret_36_atr"           : _safe_div(close_s.diff(36), atr_14),
            "ret_1h_pct"           : close_s.pct_change(12).to_numpy(dtype=np.float64),
            "ret_4h_pct"           : close_s.pct_change(48).to_numpy(dtype=np.float64),
            "compression_ratio"    : _safe_div(rng_6, rng_36),
            "atr_pct"              : atr_pct,
            "atr_ratio_1h_24h"     : _safe_div(atr_14, atr_288),
            "atr_pct_rank_7d"      : _safe_div(atr_pct - atr_min, atr_max - atr_min),
            "ema_dist_1h"          : _safe_div(close - ema_12, atr_14),
            "ema_dist_4h"          : _safe_div(close - ema_48, atr_14),
            "ema_dist_24h"         : _safe_div(close - ema_288, atr_14),
            "qvol_24h"             : qvol_24h,
        }
    )

    ev = events_sym.sort_values("event_time").reset_index(drop=True)
    ev = ev.merge(bar_feats, on="event_time", how="left")

    # Backward asof join for open interest & positioning metrics.
    met_feats = _compute_metrics_features(df_metrics)
    if not met_feats.empty:
        ev = pd.merge_asof(
            ev,
            met_feats,
            left_on="event_time",
            right_on="open_time",
            direction="backward",
            tolerance=METRICS_ASOF_TOL_MS,
        ).drop(columns=["open_time"], errors="ignore")
        ev["oi_val_to_vol_24h"] = _safe_div(ev["sum_open_interest_value"], ev["qvol_24h"])
        ev.drop(columns=["sum_open_interest_value"], inplace=True, errors="ignore")
    else:
        for col in (
            "oi_chg_1h", "oi_chg_4h", "oi_chg_24h", "oi_val_to_vol_24h",
            "top_ls_cnt_log", "top_ls_pos_log", "global_ls_log",
            "taker_ls_vol_log", "top_ls_chg_4h",
        ):
            ev[col] = np.nan

    # Backward asof join for funding rate.
    if not df_funding.empty:
        f_df = df_funding[["calc_time", "last_funding_rate"]].rename(
            columns={"last_funding_rate": "funding_rate"}
        ).sort_values("calc_time")
        ev = pd.merge_asof(
            ev,
            f_df,
            left_on="event_time",
            right_on="calc_time",
            direction="backward",
            tolerance=2 * EIGHT_HOURS_MS,
        )
        ev["hours_to_funding"] = (EIGHT_HOURS_MS - (ev["event_time"] % EIGHT_HOURS_MS)) / 3_600_000.0
        ev.drop(columns=["calc_time"], inplace=True, errors="ignore")
    else:
        ev["funding_rate"]     = np.nan
        ev["hours_to_funding"] = (EIGHT_HOURS_MS - (ev["event_time"] % EIGHT_HOURS_MS)) / 3_600_000.0

    # Backward asof join for BTC/ETH market context.
    if not market_ctx.empty:
        ev = pd.merge_asof(
            ev,
            market_ctx.sort_values("open_time"),
            left_on="event_time",
            right_on="open_time",
            direction="backward",
            tolerance=300_000,
        ).drop(columns=["open_time"], errors="ignore")
    else:
        for col in ("btc_ret_15m", "btc_ret_1h", "btc_ret_4h", "btc_ret_24h", "btc_atr_pct", "btc_vol_ratio_1h", "eth_btc_ret_4h"):
            ev[col] = np.nan

    # Derived signed & interaction features (all causal).
    side = ev["side"].to_numpy(dtype=np.float64)
    ev["log_level_age"]          = np.log1p(np.maximum(0.0, ev["level_age_bars"].to_numpy(dtype=np.float64)))
    ev["level_width_atr"]        = _safe_div(ev["high_tol"] - ev["low_tol"], ev["atr"])
    ev["signed_dist_to_level"]   = side * ev["dist_to_level_atr"]
    ev["signed_taker_imb_1"]     = side * (2.0 * ev["taker_buy_ratio_1"] - 1.0)
    ev["signed_taker_imb_3"]     = side * (2.0 * ev["taker_buy_ratio_3"] - 1.0)
    ev["signed_taker_imb_12"]    = side * (2.0 * ev["taker_buy_ratio_12"] - 1.0)
    ev["signed_cvd_12"]          = side * ev["cvd_norm_12"]
    ev["signed_cvd_36"]          = side * ev["cvd_norm_36"]
    ev["signed_body_atr"]        = side * ev["body_atr"]
    ev["rejection_wick_ratio"]   = np.where(side > 0.0, ev["upper_wick_ratio"], ev["lower_wick_ratio"])
    ev["signed_ret_3_atr"]       = side * ev["ret_3_atr"]
    ev["signed_ret_12_atr"]      = side * ev["ret_12_atr"]
    ev["signed_ret_36_atr"]      = side * ev["ret_36_atr"]
    ev["signed_trend_4h"]        = side * ev["ema_dist_4h"]
    ev["signed_trend_24h"]       = side * ev["ema_dist_24h"]
    ev["signed_funding"]         = side * ev["funding_rate"]
    ev["signed_btc_ret_1h"]      = side * ev["btc_ret_1h"]
    ev["signed_btc_ret_4h"]      = side * ev["btc_ret_4h"]
    ev["rel_strength_btc_1h"]    = ev["ret_1h_pct"] - ev["btc_ret_1h"]
    ev["rel_strength_btc_4h"]    = ev["ret_4h_pct"] - ev["btc_ret_4h"]
    ev["signed_rel_strength_4h"] = side * ev["rel_strength_btc_4h"]

    # Cyclical UTC time features.
    ev_sec   = ev["event_time"].to_numpy(dtype=np.float64) / 1000.0
    hour_ang = 2.0 * math.pi * ((ev_sec % 86_400.0) / 86_400.0)
    dow_idx  = ((ev["event_time"].to_numpy(dtype=np.int64) // MS_PER_DAY) + 3) % 7
    dow_ang  = 2.0 * math.pi * (dow_idx / 7.0)
    ev["hour_sin"] = np.sin(hour_ang)
    ev["hour_cos"] = np.cos(hour_ang)
    ev["dow_sin"]  = np.sin(dow_ang)
    ev["dow_cos"]  = np.cos(dow_ang)

    ev.drop(columns=["ret_1h_pct", "ret_4h_pct", "qvol_24h"], inplace=True, errors="ignore")
    for col in FEATURE_COLUMNS:
        vals = ev[col].to_numpy(dtype=np.float64, copy=True)
        vals[~np.isfinite(vals)] = np.nan
        ev[col] = vals.astype(np.float32)

    return ev


def verify_feature_causality(
    store      : MarketStore,
    symbol     : str,
    tick_size  : float,
    market_ctx : pd.DataFrame,
    split_idx  : int = 5000,
    extra_bars : int = 500,
) -> bool:
    """Verify zero look-ahead across ALL features by comparing truncated vs. extended runs."""
    df_5m = store.load_klines(symbol, "5m")
    if len(df_5m) < split_idx + extra_bars:
        LOGGER.error("verify_feature_causality: insufficient 5m bars for %s", symbol)
        return False

    cutoff_time = int(df_5m["open_time"].iloc[split_idx - 1])
    df_m        = store.load_metrics(symbol)
    df_f        = store.load_funding(symbol)

    ev_s = detect_level_events(df_5m.iloc[:split_idx].reset_index(drop=True), symbol, tick_size)
    fe_s = build_symbol_features(
        df_5m.iloc[:split_idx].reset_index(drop=True),
        df_m.loc[df_m["open_time"] <= cutoff_time].reset_index(drop=True) if not df_m.empty else df_m,
        df_f.loc[df_f["calc_time"] <= cutoff_time].reset_index(drop=True) if not df_f.empty else df_f,
        ev_s,
        market_ctx.loc[market_ctx["open_time"] <= cutoff_time].reset_index(drop=True),
    )

    ev_l = detect_level_events(df_5m.iloc[: split_idx + extra_bars].reset_index(drop=True), symbol, tick_size)
    ev_l = ev_l.loc[ev_l["event_time"] <= cutoff_time].reset_index(drop=True)
    fe_l = build_symbol_features(
        df_5m.iloc[: split_idx + extra_bars].reset_index(drop=True),
        df_m,
        df_f,
        ev_l,
        market_ctx,
    )

    try:
        pd.testing.assert_frame_equal(
            fe_s[FEATURE_COLUMNS].reset_index(drop=True),
            fe_l[FEATURE_COLUMNS].reset_index(drop=True),
            rtol=1e-5,
            atol=1e-6,
        )
    except AssertionError as exc:
        LOGGER.error("verify_feature_causality: FAILED for %s: %s", symbol, exc)
        return False

    LOGGER.info(
        "verify_feature_causality: PASS for %s (%d events x %d features matched)",
        symbol, len(fe_s), len(FEATURE_COLUMNS),
    )
    return True

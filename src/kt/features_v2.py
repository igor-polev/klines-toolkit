# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Strictly causal, direction-symmetric, shortcut-free feature pipeline for Phase 2b.
Deliberately excludes calendar features (hour/dow), raw `side`, raw `atr_pct`, and
unsigned directional returns so LightGBM cannot overfit clock time, fee-in-R scaling,
or training-year bear/bull drift.

Every directional feature is aligned with `side` (+1 resistance, -1 support):
positive values always mean pressure TOWARD a breakout; negative values mean bounce.
"""

import logging

import numpy as np
import pandas as pd

from kt.config import ATR_PERIOD_15M, INTERVAL_15M_MS, INTERVAL_MS, METRICS_ASOF_TOL_MS
from kt.levels import compute_atr
from kt.levels_v2 import detect_sharp_events_15m, resample_5m_to_15m
from kt.store import MarketStore

LOGGER = logging.getLogger(__name__)

ONE_MIN_MS       = INTERVAL_MS["1m"]
FIVE_MIN_MS      = INTERVAL_MS["5m"]
MED_WIN_15M      = 96                          # 24h baseline window on 15m grid
RANK_WIN_15M     = 672                         # 7d dimensionless ATR rank window
EPS              = 1e-12

FEATURE_COLUMNS_V2: list[str] = [
    # Event & level geometry
    "is_sweep",
    "is_swing_level",
    "is_24h_extreme",
    "touch_count",
    "log_level_age_h",
    "pierce_depth_atr",
    "close_vs_level_atr",
    # 15m trigger candle & order flow (aligned with side)
    "rejection_wick_ratio",
    "signed_body_atr",
    "bar_range_atr",
    "vol_surge_1",
    "vol_surge_4",
    "trade_surge_1",
    "avg_trade_size_ratio",
    "signed_taker_imb_1",
    "signed_taker_imb_4",
    "signed_taker_imb_16",
    "signed_cvd_4",
    "signed_cvd_16",
    # 1m intra-bar microstructure (inside trigger 15m candle ONLY)
    "m1_vol_peak_ratio",
    "m1_last3_taker_imb",
    "m1_climax_pos",
    "m1_reversal_from_extreme_atr",
    # Approach compression & trend (aligned with side)
    "compression_ratio_8_48",
    "signed_ret_4_atr",
    "signed_ret_16_atr",
    "signed_ret_48_atr",
    "signed_trend_16",
    "signed_trend_96",
    "atr_ratio_15m_24h",
    "atr_pct_rank_7d",
    # Open interest, liquidation flush & positioning (aligned with side)
    "oi_chg_15m",
    "oi_chg_1h",
    "oi_chg_4h",
    "oi_chg_24h",
    "oi_val_to_vol_24h",
    "signed_top_ls_log",
    "signed_global_ls_log",
    "signed_taker_ls_log",
    "signed_top_ls_chg_4h",
    "signed_funding",
    # Aligned BTC/ETH context
    "signed_btc_ret_15m",
    "signed_btc_ret_1h",
    "signed_btc_ret_4h",
    "btc_vol_ratio_1h",
    "signed_rel_strength_1h",
    "signed_rel_strength_4h",
]


def _safe_div(num: np.ndarray | pd.Series, den: np.ndarray | pd.Series) -> np.ndarray:
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    out  = np.full(a.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > EPS)
    out[mask] = a[mask] / b[mask]
    return out


def _safe_log(vals: np.ndarray | pd.Series) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    out  = np.full(a.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & (a > EPS)
    out[mask] = np.log(a[mask])
    return out


def build_market_context_15m(store: MarketStore) -> pd.DataFrame:
    """Build strictly causal BTCUSDT 15m context table."""
    btc_5m = store.load_klines("BTCUSDT", "5m")
    if btc_5m.empty:
        LOGGER.error("build_market_context_15m: BTCUSDT 5m klines missing")
        return pd.DataFrame()
    btc = resample_5m_to_15m(btc_5m)
    cs  = btc["close"]
    vs  = btc["volume"]
    return pd.DataFrame(
        {
            "open_time"        : btc["open_time"].to_numpy(dtype=np.int64),
            "btc_ret_15m"      : cs.pct_change(1).to_numpy(dtype=np.float64),
            "btc_ret_1h"       : cs.pct_change(4).to_numpy(dtype=np.float64),
            "btc_ret_4h"       : cs.pct_change(16).to_numpy(dtype=np.float64),
            "btc_vol_ratio_1h" : _safe_div(
                vs.rolling(4, min_periods=4).mean(),
                vs.rolling(MED_WIN_15M, min_periods=12).median(),
            ),
        }
    )


def _compute_m1_intrabar_features(events_df: pd.DataFrame, df_1m: pd.DataFrame) -> pd.DataFrame:
    """Compute intra-bar 1m climax/absorption features strictly inside [event_time, event_time + 14m]."""
    n_ev = len(events_df)
    peak_ratio = np.full(n_ev, np.nan, dtype=np.float64)
    last3_imb  = np.full(n_ev, np.nan, dtype=np.float64)
    climax_pos = np.full(n_ev, np.nan, dtype=np.float64)
    rev_atr    = np.full(n_ev, np.nan, dtype=np.float64)

    if df_1m.empty or n_ev == 0:
        return pd.DataFrame(
            {
                "m1_vol_peak_ratio"            : peak_ratio,
                "m1_last3_taker_imb"           : last3_imb,
                "m1_climax_pos"                : climax_pos,
                "m1_reversal_from_extreme_atr" : rev_atr,
            }
        )

    ts_1m    = df_1m["open_time"].to_numpy(dtype=np.int64)
    high_1m  = df_1m["high"].to_numpy(dtype=np.float64)
    low_1m   = df_1m["low"].to_numpy(dtype=np.float64)
    close_1m = df_1m["close"].to_numpy(dtype=np.float64)
    vol_1m   = df_1m["volume"].to_numpy(dtype=np.float64)
    tb_1m    = df_1m["taker_buy_volume"].to_numpy(dtype=np.float64)
    n_1m     = len(ts_1m)

    ev_times = events_df["event_time"].to_numpy(dtype=np.int64)
    sides    = events_df["side"].to_numpy(dtype=np.int64)
    atrs     = events_df["atr"].to_numpy(dtype=np.float64)
    starts   = np.searchsorted(ts_1m, ev_times)

    for k in range(n_ev):
        s_idx = int(starts[k])
        e_t   = int(ev_times[k])
        if s_idx + 15 > n_1m or ts_1m[s_idx] != e_t or ts_1m[s_idx + 14] != e_t + 14 * ONE_MIN_MS:
            continue

        vs = vol_1m[s_idx : s_idx + 15]
        vm = float(vs.mean())
        if vm > EPS:
            peak_ratio[k] = float(vs.max()) / vm

        l3_v  = float(vol_1m[s_idx + 12 : s_idx + 15].sum())
        l3_tb = float(tb_1m[s_idx + 12 : s_idx + 15].sum())
        side  = float(sides[k])
        if l3_v > EPS:
            last3_imb[k] = side * (2.0 * (l3_tb / l3_v) - 1.0)

        atr_v = float(atrs[k])
        if sides[k] == 1:
            hi_sl = high_1m[s_idx : s_idx + 15]
            c_idx = int(np.argmax(hi_sl))
            climax_pos[k] = c_idx / 14.0
            if atr_v > EPS:
                rev_atr[k] = float(hi_sl[c_idx] - close_1m[s_idx + 14]) / atr_v
        else:
            lo_sl = low_1m[s_idx : s_idx + 15]
            c_idx = int(np.argmin(lo_sl))
            climax_pos[k] = c_idx / 14.0
            if atr_v > EPS:
                rev_atr[k] = float(close_1m[s_idx + 14] - lo_sl[c_idx]) / atr_v

    return pd.DataFrame(
        {
            "m1_vol_peak_ratio"            : peak_ratio,
            "m1_last3_taker_imb"           : last3_imb,
            "m1_climax_pos"                : climax_pos,
            "m1_reversal_from_extreme_atr" : rev_atr,
        }
    )


def build_sharp_features(
    df_15m     : pd.DataFrame,
    df_1m      : pd.DataFrame,
    df_metrics : pd.DataFrame,
    df_funding : pd.DataFrame,
    events_sym : pd.DataFrame,
    market_ctx : pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal, direction-symmetric features onto sharp 15m events."""
    if df_15m.empty or events_sym.empty:
        return pd.DataFrame()

    ts    = df_15m["open_time"].to_numpy(dtype=np.int64)
    open_ = df_15m["open"].to_numpy(dtype=np.float64)
    high  = df_15m["high"].to_numpy(dtype=np.float64)
    low   = df_15m["low"].to_numpy(dtype=np.float64)
    close = df_15m["close"].to_numpy(dtype=np.float64)
    vol   = df_15m["volume"].to_numpy(dtype=np.float64)
    qvol  = df_15m["quote_volume"].to_numpy(dtype=np.float64)
    cnt   = df_15m["count"].to_numpy(dtype=np.float64)
    tbvol = df_15m["taker_buy_volume"].to_numpy(dtype=np.float64)

    atr_14  = compute_atr(high, low, close, ATR_PERIOD_15M)
    atr_96  = compute_atr(high, low, close, MED_WIN_15M)
    atr_pct = _safe_div(atr_14, close)
    atr_ps  = pd.Series(atr_pct)
    atr_min = atr_ps.rolling(RANK_WIN_15M, min_periods=24).min().to_numpy(dtype=np.float64)
    atr_max = atr_ps.rolling(RANK_WIN_15M, min_periods=24).max().to_numpy(dtype=np.float64)

    close_s = pd.Series(close)
    high_s  = pd.Series(high)
    low_s   = pd.Series(low)
    vol_s   = pd.Series(vol)
    qvol_s  = pd.Series(qvol)
    cnt_s   = pd.Series(cnt)
    tb_s    = pd.Series(tbvol)

    vol_med  = vol_s.rolling(MED_WIN_15M, min_periods=12).median().to_numpy(dtype=np.float64)
    cnt_med  = cnt_s.rolling(MED_WIN_15M, min_periods=12).median().to_numpy(dtype=np.float64)
    avg_ts   = _safe_div(qvol, np.maximum(cnt, 1.0))
    avg_tmed = pd.Series(avg_ts).rolling(MED_WIN_15M, min_periods=12).median().to_numpy(dtype=np.float64)
    qvol_24h = qvol_s.rolling(MED_WIN_15M, min_periods=12).sum().to_numpy(dtype=np.float64)

    delta_s = pd.Series(2.0 * tbvol - vol)
    rng_8   = (high_s.rolling(8,  min_periods=8).max()  - low_s.rolling(8,  min_periods=8).min()).to_numpy(dtype=np.float64)
    rng_48  = (high_s.rolling(48, min_periods=48).max() - low_s.rolling(48, min_periods=48).min()).to_numpy(dtype=np.float64)

    ema_16  = close_s.ewm(span=16, adjust=False).mean().to_numpy(dtype=np.float64)
    ema_96  = close_s.ewm(span=96, adjust=False).mean().to_numpy(dtype=np.float64)

    bar_rng = high - low
    up_wick = high - np.maximum(open_, close)
    lo_wick = np.minimum(open_, close) - low

    bar_feats = pd.DataFrame(
        {
            "event_time"             : ts,
            "body_atr"               : _safe_div(close - open_, atr_14),
            "bar_range_atr"          : _safe_div(bar_rng, atr_14),
            "upper_wick_ratio"       : _safe_div(up_wick, bar_rng),
            "lower_wick_ratio"       : _safe_div(lo_wick, bar_rng),
            "vol_surge_1"            : _safe_div(vol, vol_med),
            "vol_surge_4"            : _safe_div(vol_s.rolling(4, min_periods=4).mean(), vol_med),
            "trade_surge_1"          : _safe_div(cnt, cnt_med),
            "avg_trade_size_ratio"   : _safe_div(avg_ts, avg_tmed),
            "tb_r1"                  : _safe_div(tbvol, vol),
            "tb_r4"                  : _safe_div(tb_s.rolling(4,  min_periods=4).sum(),  vol_s.rolling(4,  min_periods=4).sum()),
            "tb_r16"                 : _safe_div(tb_s.rolling(16, min_periods=16).sum(), vol_s.rolling(16, min_periods=16).sum()),
            "cvd_4"                  : _safe_div(delta_s.rolling(4,  min_periods=4).sum(),  vol_s.rolling(4,  min_periods=4).sum()),
            "cvd_16"                 : _safe_div(delta_s.rolling(16, min_periods=16).sum(), vol_s.rolling(16, min_periods=16).sum()),
            "compression_ratio_8_48" : _safe_div(rng_8, rng_48),
            "ret_4_atr"              : _safe_div(close_s.diff(4),  atr_14),
            "ret_16_atr"             : _safe_div(close_s.diff(16), atr_14),
            "ret_48_atr"             : _safe_div(close_s.diff(48), atr_14),
            "ret_1h_pct"             : close_s.pct_change(4).to_numpy(dtype=np.float64),
            "ret_4h_pct"             : close_s.pct_change(16).to_numpy(dtype=np.float64),
            "ema_dist_16"            : _safe_div(close - ema_16, atr_14),
            "ema_dist_96"            : _safe_div(close - ema_96, atr_14),
            "atr_ratio_15m_24h"      : _safe_div(atr_14, atr_96),
            "atr_pct_rank_7d"        : _safe_div(atr_pct - atr_min, atr_max - atr_min),
            "qvol_24h"               : qvol_24h,
        }
    )

    ev = events_sym.sort_values("event_time").reset_index(drop=True)
    ev = ev.merge(bar_feats, on="event_time", how="left")

    m1_feats = _compute_m1_intrabar_features(ev, df_1m)
    for col in m1_feats.columns:
        ev[col] = m1_feats[col].to_numpy(dtype=np.float64)

    # Metrics join at last 5m timestamp strictly inside the 15m candle (event_time + 10m).
    ev["_close_5m_ts"] = ev["event_time"].to_numpy(dtype=np.int64) + 2 * FIVE_MIN_MS
    if not df_metrics.empty:
        m  = df_metrics.sort_values("open_time").reset_index(drop=True)
        oi = m["sum_open_interest"]
        tl = _safe_log(m["count_toptrader_long_short_ratio"])
        mf = pd.DataFrame(
            {
                "open_time"               : m["open_time"].to_numpy(dtype=np.int64),
                "oi_chg_15m"              : oi.pct_change(3).to_numpy(dtype=np.float64),
                "oi_chg_1h"               : oi.pct_change(12).to_numpy(dtype=np.float64),
                "oi_chg_4h"               : oi.pct_change(48).to_numpy(dtype=np.float64),
                "oi_chg_24h"              : oi.pct_change(288).to_numpy(dtype=np.float64),
                "sum_open_interest_value" : m["sum_open_interest_value"].to_numpy(dtype=np.float64),
                "top_ls_log"              : _safe_log(m["sum_toptrader_long_short_ratio"]),
                "global_ls_log"           : _safe_log(m["count_long_short_ratio"]),
                "taker_ls_log"            : _safe_log(m["sum_taker_long_short_vol_ratio"]),
                "top_ls_chg_4h"           : pd.Series(tl).diff(48).to_numpy(dtype=np.float64),
            }
        )
        ev = pd.merge_asof(
            ev, mf, left_on="_close_5m_ts", right_on="open_time",
            direction="backward", tolerance=METRICS_ASOF_TOL_MS,
        ).drop(columns=["open_time"], errors="ignore")
        ev["oi_val_to_vol_24h"] = _safe_div(ev["sum_open_interest_value"], ev["qvol_24h"])
        ev.drop(columns=["sum_open_interest_value"], inplace=True, errors="ignore")
    else:
        for col in (
            "oi_chg_15m", "oi_chg_1h", "oi_chg_4h", "oi_chg_24h", "oi_val_to_vol_24h",
            "top_ls_log", "global_ls_log", "taker_ls_log", "top_ls_chg_4h",
        ):
            ev[col] = np.nan

    if not df_funding.empty:
        ff = df_funding[["calc_time", "last_funding_rate"]].rename(
            columns={"last_funding_rate": "funding_rate"}
        ).sort_values("calc_time")
        ev = pd.merge_asof(
            ev, ff, left_on="event_time", right_on="calc_time",
            direction="backward", tolerance=2 * 8 * 3_600_000,
        ).drop(columns=["calc_time"], errors="ignore")
    else:
        ev["funding_rate"] = np.nan

    if not market_ctx.empty:
        ev = pd.merge_asof(
            ev, market_ctx.sort_values("open_time"), left_on="event_time", right_on="open_time",
            direction="backward", tolerance=INTERVAL_15M_MS,
        ).drop(columns=["open_time"], errors="ignore")
    else:
        for col in ("btc_ret_15m", "btc_ret_1h", "btc_ret_4h", "btc_vol_ratio_1h"):
            ev[col] = np.nan

    side = ev["side"].to_numpy(dtype=np.float64)
    ev["is_sweep"]               = ev["event_type"].str.endswith("SWEEP").astype(np.float64)
    ev["is_swing_level"]         = ev["event_type"].str.startswith("SWING").astype(np.float64)
    ev["log_level_age_h"]        = np.log1p(np.maximum(0.0, ev["level_age_bars"].to_numpy(dtype=np.float64) * 0.25))
    ev["rejection_wick_ratio"]   = np.where(side > 0.0, ev["upper_wick_ratio"], ev["lower_wick_ratio"])
    ev["signed_body_atr"]        = side * ev["body_atr"]
    ev["signed_taker_imb_1"]     = side * (2.0 * ev["tb_r1"]  - 1.0)
    ev["signed_taker_imb_4"]     = side * (2.0 * ev["tb_r4"]  - 1.0)
    ev["signed_taker_imb_16"]    = side * (2.0 * ev["tb_r16"] - 1.0)
    ev["signed_cvd_4"]           = side * ev["cvd_4"]
    ev["signed_cvd_16"]          = side * ev["cvd_16"]
    ev["signed_ret_4_atr"]       = side * ev["ret_4_atr"]
    ev["signed_ret_16_atr"]      = side * ev["ret_16_atr"]
    ev["signed_ret_48_atr"]      = side * ev["ret_48_atr"]
    ev["signed_trend_16"]        = side * ev["ema_dist_16"]
    ev["signed_trend_96"]        = side * ev["ema_dist_96"]
    ev["signed_top_ls_log"]      = side * ev["top_ls_log"]
    ev["signed_global_ls_log"]   = side * ev["global_ls_log"]
    ev["signed_taker_ls_log"]    = side * ev["taker_ls_log"]
    ev["signed_top_ls_chg_4h"]   = side * ev["top_ls_chg_4h"]
    ev["signed_funding"]         = side * ev["funding_rate"]
    ev["signed_btc_ret_15m"]     = side * ev["btc_ret_15m"]
    ev["signed_btc_ret_1h"]      = side * ev["btc_ret_1h"]
    ev["signed_btc_ret_4h"]      = side * ev["btc_ret_4h"]
    ev["signed_rel_strength_1h"] = side * (ev["ret_1h_pct"] - ev["btc_ret_1h"])
    ev["signed_rel_strength_4h"] = side * (ev["ret_4h_pct"] - ev["btc_ret_4h"])

    ev.drop(columns=["_close_5m_ts", "qvol_24h", "ret_1h_pct", "ret_4h_pct"], inplace=True, errors="ignore")
    for col in FEATURE_COLUMNS_V2:
        vals = ev[col].to_numpy(dtype=np.float64, copy=True)
        vals[~np.isfinite(vals)] = np.nan
        ev[col] = vals.astype(np.float32)

    return ev


def verify_sharp_feature_causality(
    store      : MarketStore,
    symbol     : str,
    market_ctx : pd.DataFrame,
    split_idx  : int = 2000,
    extra_bars : int = 200,
) -> bool:
    """Verify zero look-ahead across ALL Phase 2b features including 1m intra-bar flow."""
    df_15m = resample_5m_to_15m(store.load_klines(symbol, "5m"))
    if len(df_15m) < split_idx + extra_bars:
        LOGGER.error("verify_sharp_feature_causality: insufficient 15m bars for %s", symbol)
        return False

    cutoff    = int(df_15m["open_time"].iloc[split_idx - 1])
    end_entry = cutoff + INTERVAL_15M_MS - ONE_MIN_MS
    df_1m     = store.load_klines(symbol, "1m")
    df_m      = store.load_metrics(symbol)
    df_f      = store.load_funding(symbol)

    ev_s = detect_sharp_events_15m(df_15m.iloc[:split_idx].reset_index(drop=True), symbol)
    fe_s = build_sharp_features(
        df_15m.iloc[:split_idx].reset_index(drop=True),
        df_1m.loc[df_1m["open_time"] <= end_entry].reset_index(drop=True),
        df_m.loc[df_m["open_time"] <= end_entry].reset_index(drop=True) if not df_m.empty else df_m,
        df_f.loc[df_f["calc_time"] <= cutoff].reset_index(drop=True) if not df_f.empty else df_f,
        ev_s,
        market_ctx.loc[market_ctx["open_time"] <= cutoff].reset_index(drop=True),
    )

    ev_l = detect_sharp_events_15m(df_15m.iloc[: split_idx + extra_bars].reset_index(drop=True), symbol)
    ev_l = ev_l.loc[ev_l["event_time"] <= cutoff].reset_index(drop=True)
    fe_l = build_sharp_features(
        df_15m.iloc[: split_idx + extra_bars].reset_index(drop=True),
        df_1m,
        df_m,
        df_f,
        ev_l,
        market_ctx,
    )

    try:
        pd.testing.assert_frame_equal(
            fe_s[FEATURE_COLUMNS_V2].reset_index(drop=True),
            fe_l[FEATURE_COLUMNS_V2].reset_index(drop=True),
            rtol=1e-5,
            atol=1e-6,
        )
    except AssertionError as exc:
        LOGGER.error("verify_sharp_feature_causality: FAILED for %s: %s", symbol, exc)
        return False

    LOGGER.info(
        "verify_sharp_feature_causality: PASS for %s (%d events x %d features matched)",
        symbol, len(fe_s), len(FEATURE_COLUMNS_V2),
    )
    return True

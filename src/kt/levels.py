# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Strictly causal horizontal support/resistance level detector on 5m klines.

Design invariant (CAUTION):
An extremum occurring at bar `t` requires `SWING_WINDOW` subsequent bars to confirm, so it
becomes visible ONLY at the end of bar `i = t + SWING_WINDOW`. During the bar-by-bar pass,
step order at bar `i` is fixed:
    1. Emit approach events against active levels created strictly before bar `i`.
    2. Expire or invalidate levels using bar `i`'s close.
    3. Register any newly confirmed extremum from bar `t = i - SWING_WINDOW`.
`verify_prefix_invariance` enforces zero look-ahead bias empirically.
"""

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from kt.config import (
    APPROACH_ABOVE_ATR,
    APPROACH_BELOW_ATR,
    AREA_LOOKBACK_BARS,
    ATR_PERIOD,
    BREAK_INVALIDATE_ATR,
    EVENT_COOLDOWN_BARS,
    GROUP_TOL_ATR,
    INTERVAL_MS,
    MAX_LEVEL_AGE_BARS,
    SWING_WINDOW,
    TOL_ATR_MULT,
    VOL_FRAME_BARS,
)

LOGGER = logging.getLogger(__name__)

BAR_STEP_MS        = INTERVAL_MS["5m"]
DP_A               = 24.0                      # distance-penalty midpoint (bars), ported from KAnalizer
LOG_SCALE_GLUE_X   = 5.0                       # smooth glue point for log_scale
LOG_SCALE_GLUE_C   = 0.2571170303326           # coefficient at x < 5.0
LOG_SCALE_GLUE_EXP = 0.621379355908633         # exponent at x < 5.0

EVENT_COLUMNS = [
    "symbol",
    "event_time",
    "entry_time",
    "side",
    "level_price",
    "low_tol",
    "high_tol",
    "atr",
    "close_price",
    "touch_count",
    "level_age_bars",
    "v_factor",
    "a_factor",
    "r_factor",
    "dist_to_level_atr",
    "legacy_rank",
]


@dataclass
class _ActiveLevel:
    side           : int                       # +1 resistance (swing high), -1 support (swing low)
    level_price    : float
    low_tol        : float
    high_tol       : float
    tolerance      : float
    first_ex_idx   : int
    last_ex_idx    : int
    last_event_idx : int
    touch_count    : int
    v_factor       : float
    a_factor       : float
    r_factor       : float
    touch_prices   : list[float] = field(default_factory=list)
    touch_vfactors : list[float] = field(default_factory=list)
    touch_indices  : list[int]   = field(default_factory=list)


def compute_atr(
    high   : np.ndarray,
    low    : np.ndarray,
    close  : np.ndarray,
    period : int = ATR_PERIOD,
) -> np.ndarray:
    """Compute strictly causal rolling mean True Range ATR."""
    n = len(close)
    if n == 0 or period <= 0:
        LOGGER.error("compute_atr: invalid input n=%d period=%d", n, period)
        return np.empty(0, dtype=np.float64)

    tr    = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    if n > 1:
        prev_c = close[:-1]
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)),
        )

    atr = pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy(dtype=np.float64)
    return atr


def eval_roundness(price: float, low_tol: float, high_tol: float, mult: int = 4) -> float:
    """Port of KAnalizer.__eval_roundness: rewards levels near round price figures."""
    if not (math.isfinite(price) and price > 0.0 and low_tol <= high_tol):
        return 0.25

    m_num  = price * mult
    m_low  = low_tol * mult
    m_high = high_tol * mult

    order = math.floor(math.log10(m_num))
    level = 2
    while level > -2:
        appr = round(m_num, -order)
        if m_low <= appr <= m_high:
            break
        order -= 1
        level -= 1

    return float(2 ** level)


def _log_scale(x: float) -> float:
    if x >= LOG_SCALE_GLUE_X:
        return math.log10(x)
    if x <= 0.0:
        return 0.0
    return LOG_SCALE_GLUE_C * (x ** LOG_SCALE_GLUE_EXP)


def _compute_legacy_rank(lvl: _ActiveLevel) -> float:
    """Approximate KAnalizer rank for both touch_count <= 2 and touch_count >= 3."""
    width = max(lvl.high_tol - lvl.low_tol, 1e-12)
    if lvl.touch_count <= 2:
        return (
            3.0
            * _log_scale(lvl.v_factor)
            * _log_scale(lvl.a_factor)
            * lvl.r_factor
            / width
            * lvl.tolerance
        )

    # PIERCE_READY-style rank for 3+ touches.
    dp_k = math.log(100.0) / max(1.0, SWING_WINDOW * 4.0 - DP_A)
    vs   = [_log_scale(v) for v in lvl.touch_vfactors]
    ds   = [0.0]
    for k in range(1, len(lvl.touch_indices)):
        gap = float(lvl.touch_indices[k] - lvl.touch_indices[k - 1])
        ds.append(1.0 / (1.0 + math.exp(max(-50.0, min(50.0, dp_k * (gap - DP_A))))))

    vd_sum = vs[0]
    if len(vs) > 1:
        v_sorted = sorted(vs[1:])
        d_sorted = sorted(ds[1:])
        vd_sum  += sum(v * d for v, d in zip(v_sorted, d_sorted))

    p_sorted = sorted(lvl.touch_prices)
    p_avg    = max(1e-12, 0.5 * (p_sorted[0] + p_sorted[-1]))
    p_scale  = 1000.0 / p_avg
    p_var    = 1.0
    for k in range(1, len(p_sorted)):
        diff   = p_sorted[k - 1] - p_sorted[k]
        p_var *= 2.0 ** max(-50.0, min(50.0, diff * p_scale))

    return lvl.r_factor * max(1.0, _log_scale(lvl.a_factor)) * vd_sum * p_var


def _eval_area_factor(
    ex_idx : int,
    side   : int,
    price  : float,
    high   : np.ndarray,
    low    : np.ndarray,
    weights: np.ndarray,
) -> float:
    if ex_idx <= 0 or price <= 0.0:
        return 0.0

    start = max(0, ex_idx - AREA_LOOKBACK_BARS)
    arr   = high[start:ex_idx] if side == 1 else low[start:ex_idx]
    if side == 1:
        exceed = np.flatnonzero(arr > price)
    else:
        exceed = np.flatnonzero(arr < price)

    if len(exceed) > 0:
        arr = arr[exceed[-1] + 1 :]
    if len(arr) == 0:
        return 0.0

    k_len = len(arr)
    w     = weights[-k_len:]
    return float(np.sum(w * (side * (price - arr)) / price))


def detect_level_events(
    df_5m     : pd.DataFrame,
    symbol    : str,
    tick_size : float,
) -> pd.DataFrame:
    """Detect causal horizontal-level approach events from 5m OHLCV data."""
    n = len(df_5m)
    min_bars = SWING_WINDOW * 2 + ATR_PERIOD + 2
    if n < min_bars:
        LOGGER.warning("detect_level_events: insufficient bars for %s (n=%d)", symbol, n)
        return pd.DataFrame(columns=EVENT_COLUMNS)

    ts     = df_5m["open_time"].to_numpy(dtype=np.int64)
    open_  = df_5m["open"].to_numpy(dtype=np.float64)
    high   = df_5m["high"].to_numpy(dtype=np.float64)
    low    = df_5m["low"].to_numpy(dtype=np.float64)
    close  = df_5m["close"].to_numpy(dtype=np.float64)
    volume = df_5m["volume"].to_numpy(dtype=np.float64)

    atr = compute_atr(high, low, close, ATR_PERIOD)
    med_vol = (
        pd.Series(volume)
        .rolling(VOL_FRAME_BARS, min_periods=max(12, ATR_PERIOD))
        .median()
        .to_numpy(dtype=np.float64)
    )

    # Precompute rolling extrema flags; only index t = i - SWING_WINDOW is read at bar i.
    win_size = 2 * SWING_WINDOW + 1
    win_max  = maximum_filter1d(high, size=win_size, mode="nearest")
    win_min  = minimum_filter1d(low,  size=win_size, mode="nearest")
    is_sh    = (high == win_max)
    is_sl    = (low  == win_min)

    # Causal area weights matching KAnalizer shape (1.0 -> 100.0 towards the extremum).
    m_span  = max(1.0, float(AREA_LOOKBACK_BARS - 2 * SWING_WINDOW))
    k_exp   = math.log(99.0, max(1.01, (AREA_LOOKBACK_BARS - 1.0) / m_span))
    area_w  = np.array([(x / m_span) ** k_exp + 1.0 for x in range(AREA_LOOKBACK_BARS)], dtype=np.float64)

    active_levels: list[_ActiveLevel] = []
    events: list[dict]                = []

    first_i = SWING_WINDOW * 2
    for i in range(first_i, n):
        cur_atr = atr[i]
        cur_c   = close[i]
        cur_v   = volume[i]

        # 1. Check approach events against levels known strictly before bar i.
        if cur_v > 0.0 and math.isfinite(cur_atr) and cur_atr > 0.0 and active_levels:
            best_res: tuple[float, _ActiveLevel] | None = None
            best_sup: tuple[float, _ActiveLevel] | None = None

            for lvl in active_levels:
                if i - lvl.last_event_idx < EVENT_COOLDOWN_BARS:
                    continue
                if lvl.side == 1:
                    lo_z = lvl.level_price - APPROACH_BELOW_ATR * cur_atr
                    hi_z = lvl.level_price + APPROACH_ABOVE_ATR * cur_atr
                    if lo_z <= cur_c <= hi_z:
                        dist = abs(cur_c - lvl.level_price)
                        if best_res is None or dist < best_res[0]:
                            best_res = (dist, lvl)
                else:
                    lo_z = lvl.level_price - APPROACH_ABOVE_ATR * cur_atr
                    hi_z = lvl.level_price + APPROACH_BELOW_ATR * cur_atr
                    if lo_z <= cur_c <= hi_z:
                        dist = abs(cur_c - lvl.level_price)
                        if best_sup is None or dist < best_sup[0]:
                            best_sup = (dist, lvl)

            for match in (best_res, best_sup):
                if match is None:
                    continue
                _, lvl = match
                lvl.last_event_idx = i
                events.append(
                    {
                        "symbol"            : symbol,
                        "event_time"        : int(ts[i]),
                        "entry_time"        : int(ts[i] + BAR_STEP_MS),
                        "side"              : int(lvl.side),
                        "level_price"       : float(lvl.level_price),
                        "low_tol"           : float(lvl.low_tol),
                        "high_tol"          : float(lvl.high_tol),
                        "atr"               : float(cur_atr),
                        "close_price"       : float(cur_c),
                        "touch_count"       : int(lvl.touch_count),
                        "level_age_bars"    : int(i - lvl.first_ex_idx),
                        "v_factor"          : float(lvl.v_factor),
                        "a_factor"          : float(lvl.a_factor),
                        "r_factor"          : float(lvl.r_factor),
                        "dist_to_level_atr" : float((cur_c - lvl.level_price) / cur_atr),
                        "legacy_rank"       : float(_compute_legacy_rank(lvl)),
                    }
                )

        # 2. Expire old levels or invalidate decisively broken levels using bar i.
        if active_levels and math.isfinite(cur_atr) and cur_atr > 0.0:
            kept: list[_ActiveLevel] = []
            for lvl in active_levels:
                if i - lvl.first_ex_idx > MAX_LEVEL_AGE_BARS:
                    continue
                if lvl.side == 1 and cur_c > lvl.high_tol + BREAK_INVALIDATE_ATR * cur_atr:
                    continue
                if lvl.side == -1 and cur_c < lvl.low_tol - BREAK_INVALIDATE_ATR * cur_atr:
                    continue
                kept.append(lvl)
            active_levels = kept

        # 3. Register newly confirmed extremum at t = i - SWING_WINDOW.
        t     = i - SWING_WINDOW
        atr_t = atr[t]
        if not (math.isfinite(atr_t) and atr_t > 0.0):
            continue

        for side, flag, arr in ((1, is_sh[t], high), (-1, is_sl[t], low)):
            if not flag:
                continue
            price = float(arr[t])
            if price <= 0.0:
                continue

            # Strict tie-break: ignore duplicate equal extreme within preceding SWING_WINDOW.
            if np.any(arr[t - SWING_WINDOW : t] == price):
                continue

            mv = med_vol[t]
            if not (math.isfinite(mv) and mv > 0.0):
                v_fac = 0.0
            else:
                v_sum = float(volume[t] + volume[t + 1])
                oc_ex = max(open_[t], close[t]) if side == 1 else min(open_[t], close[t])
                if side * arr[t - 1] > side * oc_ex:
                    v_sum += float(volume[t - 1])
                v_fac = v_sum / float(mv)

            tol      = max(tick_size if tick_size > 0.0 else 0.0, TOL_ATR_MULT * float(atr_t))
            low_tol  = price - tol
            high_tol = price + tol
            a_fac    = _eval_area_factor(t, side, price, high, low, area_w)
            r_fac    = eval_roundness(price, low_tol, high_tol)

            # Merge into closest compatible active level of the same side.
            best_lvl: tuple[float, _ActiveLevel] | None = None
            max_dist = GROUP_TOL_ATR * float(atr_t)
            for lvl in active_levels:
                if lvl.side != side:
                    continue
                d = abs(price - lvl.level_price)
                if d <= max_dist and (best_lvl is None or d < best_lvl[0]):
                    best_lvl = (d, lvl)

            if best_lvl is not None:
                _, lvl = best_lvl
                lvl.touch_count += 1
                lvl.touch_prices.append(price)
                lvl.touch_vfactors.append(v_fac)
                lvl.touch_indices.append(t)
                lvl.level_price = float(np.mean(lvl.touch_prices))
                lvl.low_tol     = min(lvl.low_tol, low_tol)
                lvl.high_tol    = max(lvl.high_tol, high_tol)
                lvl.tolerance   = max(lvl.tolerance, tol)
                lvl.last_ex_idx = t
                lvl.v_factor    = max(lvl.v_factor, v_fac)
                lvl.r_factor    = eval_roundness(lvl.level_price, lvl.low_tol, lvl.high_tol)
            else:
                active_levels.append(
                    _ActiveLevel(
                        side           = side,
                        level_price    = price,
                        low_tol        = low_tol,
                        high_tol       = high_tol,
                        tolerance      = tol,
                        first_ex_idx   = t,
                        last_ex_idx    = t,
                        last_event_idx = -EVENT_COOLDOWN_BARS,
                        touch_count    = 1,
                        v_factor       = v_fac,
                        a_factor       = a_fac,
                        r_factor       = r_fac,
                        touch_prices   = [price],
                        touch_vfactors = [v_fac],
                        touch_indices  = [t],
                    )
                )

    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.DataFrame(events, columns=EVENT_COLUMNS)


def verify_prefix_invariance(
    df_5m      : pd.DataFrame,
    symbol     : str,
    tick_size  : float,
    split_idx  : int = 5000,
    extra_bars : int = 500,
) -> bool:
    """Verify zero look-ahead: events up to split_idx must match with or without future bars."""
    if len(df_5m) < split_idx + extra_bars:
        LOGGER.error("verify_prefix_invariance: insufficient bars (%d < %d)", len(df_5m), split_idx + extra_bars)
        return False

    cutoff_time = int(df_5m["open_time"].iloc[split_idx - 1])
    ev_short    = detect_level_events(df_5m.iloc[:split_idx].reset_index(drop=True), symbol, tick_size)
    ev_long     = detect_level_events(df_5m.iloc[: split_idx + extra_bars].reset_index(drop=True), symbol, tick_size)
    ev_long     = ev_long.loc[ev_long["event_time"] <= cutoff_time].reset_index(drop=True)

    if len(ev_short) != len(ev_long):
        LOGGER.error(
            "verify_prefix_invariance: count mismatch for %s (short=%d long=%d)",
            symbol, len(ev_short), len(ev_long),
        )
        return False

    try:
        pd.testing.assert_frame_equal(ev_short, ev_long, rtol=1e-10, atol=1e-12)
    except AssertionError as exc:
        LOGGER.error("verify_prefix_invariance: value mismatch for %s: %s", symbol, exc)
        return False

    LOGGER.info("verify_prefix_invariance: PASS for %s (%d events matched exactly)", symbol, len(ev_short))
    return True

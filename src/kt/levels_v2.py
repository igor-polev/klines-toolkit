# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

15m resampling and strictly causal sharp liquidity-interaction detector.
Emits events ONLY when price actively sweeps (pierce + close back inside) or breaks
(decisive close beyond) either a major confirmed 4h-swing level or the prior 24h extreme.

CAUTION: For Track A (swing levels), bar `i` processes:
    1. Detect sweep/break against levels confirmed strictly before bar `i`.
    2. Expire old levels or remove levels broken by bar `i`'s close.
    3. Register any newly confirmed extremum from bar `t = i - SWING_WINDOW_15M`.
When a candle triggers both a SWING and a 24H event on the same side, the SWING event is
kept and `is_24h_extreme` is set to 1 to avoid double-counting the same bar.
"""

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from kt.config import (
    ATR_PERIOD_15M,
    BREAK_CONFIRM_ATR_15M,
    COOLDOWN_15M_BARS,
    DONCHIAN_WINDOW_15M,
    GROUP_TOL_ATR_15M,
    INTERVAL_15M_MS,
    MAX_LEVEL_AGE_15M,
    SWING_WINDOW_15M,
)
from kt.levels import compute_atr

LOGGER = logging.getLogger(__name__)

SHARP_EVENT_COLUMNS = [
    "symbol",
    "event_time",
    "entry_time",
    "side",
    "event_type",
    "is_24h_extreme",
    "level_price",
    "atr",
    "close_price",
    "touch_count",
    "level_age_bars",
    "pierce_depth_atr",
    "close_vs_level_atr",
]


@dataclass
class _SwingLevel:
    side           : int                       # +1 resistance, -1 support
    level_price    : float                     # outer liquidity edge
    first_ex_idx   : int
    last_event_idx : int
    touch_count    : int


def resample_5m_to_15m(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Resample 5m klines to complete 3-bar 15m klines."""
    if df_5m.empty:
        return pd.DataFrame()

    df = df_5m.sort_values("open_time").copy()
    df["bucket"] = (df["open_time"].to_numpy(dtype=np.int64) // INTERVAL_15M_MS) * INTERVAL_15M_MS

    grouped = df.groupby("bucket", sort=True).agg(
        bar_cnt                = ("open_time", "count"),
        open                   = ("open", "first"),
        high                   = ("high", "max"),
        low                    = ("low", "min"),
        close                  = ("close", "last"),
        volume                 = ("volume", "sum"),
        quote_volume           = ("quote_volume", "sum"),
        count                  = ("count", "sum"),
        taker_buy_volume       = ("taker_buy_volume", "sum"),
        taker_buy_quote_volume = ("taker_buy_quote_volume", "sum"),
    )
    grouped = grouped.loc[grouped["bar_cnt"] == 3].drop(columns=["bar_cnt"]).reset_index()
    grouped.rename(columns={"bucket": "open_time"}, inplace=True)
    grouped["open_time"] = grouped["open_time"].astype("int64")
    return grouped


def detect_sharp_events_15m(df_15m: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Detect causal 15m SWING_SWEEP, SWING_BREAK, 24H_SWEEP, and 24H_BREAK events."""
    n = len(df_15m)
    min_bars = max(DONCHIAN_WINDOW_15M, SWING_WINDOW_15M * 2 + ATR_PERIOD_15M) + 2
    if n < min_bars:
        LOGGER.warning("detect_sharp_events_15m: insufficient bars for %s (n=%d)", symbol, n)
        return pd.DataFrame(columns=SHARP_EVENT_COLUMNS)

    ts    = df_15m["open_time"].to_numpy(dtype=np.int64)
    high  = df_15m["high"].to_numpy(dtype=np.float64)
    low   = df_15m["low"].to_numpy(dtype=np.float64)
    close = df_15m["close"].to_numpy(dtype=np.float64)
    vol   = df_15m["volume"].to_numpy(dtype=np.float64)

    atr = compute_atr(high, low, close, ATR_PERIOD_15M)

    # Strictly shifted prior 24h high/low (bars [i - DONCHIAN_WINDOW_15M, i - 1]).
    prev_24h_hi = pd.Series(high).shift(1).rolling(DONCHIAN_WINDOW_15M, min_periods=DONCHIAN_WINDOW_15M).max().to_numpy(dtype=np.float64)
    prev_24h_lo = pd.Series(low).shift(1).rolling(DONCHIAN_WINDOW_15M, min_periods=DONCHIAN_WINDOW_15M).min().to_numpy(dtype=np.float64)

    win_size = 2 * SWING_WINDOW_15M + 1
    win_max  = maximum_filter1d(high, size=win_size, mode="nearest")
    win_min  = minimum_filter1d(low,  size=win_size, mode="nearest")
    is_sh    = (high == win_max)
    is_sl    = (low  == win_min)

    active_levels: list[_SwingLevel] = []
    last_24h_ev = {1: -COOLDOWN_15M_BARS, -1: -COOLDOWN_15M_BARS}
    events: list[dict] = []

    first_i = SWING_WINDOW_15M * 2
    for i in range(first_i, n):
        cur_atr = atr[i]
        cur_h   = high[i]
        cur_l   = low[i]
        cur_c   = close[i]
        prev_c  = close[i - 1]
        cur_v   = vol[i]

        emitted_swing_sides: set[int] = set()
        broken_level_ids: set[int]    = set()

        # Track A step 1: check sharp sweep/break against known active swing levels.
        if cur_v > 0.0 and math.isfinite(cur_atr) and cur_atr > 0.0 and active_levels:
            best_by_side: dict[int, tuple[tuple[int, float], _SwingLevel, str, float, float]] = {}

            for lvl in active_levels:
                ev_type = None
                pierce  = 0.0
                if lvl.side == 1:
                    if prev_c <= lvl.level_price and cur_c > lvl.level_price + BREAK_CONFIRM_ATR_15M * cur_atr:
                        ev_type = "SWING_BREAK"
                        pierce  = (cur_h - lvl.level_price) / cur_atr
                        broken_level_ids.add(id(lvl))
                    elif prev_c <= lvl.level_price and cur_h > lvl.level_price and cur_c <= lvl.level_price:
                        ev_type = "SWING_SWEEP"
                        pierce  = (cur_h - lvl.level_price) / cur_atr
                else:
                    if prev_c >= lvl.level_price and cur_c < lvl.level_price - BREAK_CONFIRM_ATR_15M * cur_atr:
                        ev_type = "SWING_BREAK"
                        pierce  = (lvl.level_price - cur_l) / cur_atr
                        broken_level_ids.add(id(lvl))
                    elif prev_c >= lvl.level_price and cur_l < lvl.level_price and cur_c >= lvl.level_price:
                        ev_type = "SWING_SWEEP"
                        pierce  = (lvl.level_price - cur_l) / cur_atr

                if ev_type is None or (i - lvl.last_event_idx < COOLDOWN_15M_BARS):
                    continue

                close_vs = lvl.side * (cur_c - lvl.level_price) / cur_atr
                rank_key = (-lvl.touch_count, abs(cur_c - lvl.level_price))
                prev_b   = best_by_side.get(lvl.side)
                if prev_b is None or rank_key < prev_b[0]:
                    best_by_side[lvl.side] = (rank_key, lvl, ev_type, pierce, close_vs)

            for side, (_, lvl, ev_type, pierce, close_vs) in best_by_side.items():
                lvl.last_event_idx = i
                emitted_swing_sides.add(side)

                if side == 1 and math.isfinite(prev_24h_hi[i]):
                    is_24h = int(cur_h > prev_24h_hi[i])
                    if is_24h:
                        last_24h_ev[1] = i
                elif side == -1 and math.isfinite(prev_24h_lo[i]):
                    is_24h = int(cur_l < prev_24h_lo[i])
                    if is_24h:
                        last_24h_ev[-1] = i
                else:
                    is_24h = 0

                events.append(
                    {
                        "symbol"             : symbol,
                        "event_time"         : int(ts[i]),
                        "entry_time"         : int(ts[i] + INTERVAL_15M_MS),
                        "side"               : int(side),
                        "event_type"         : ev_type,
                        "is_24h_extreme"     : is_24h,
                        "level_price"        : float(lvl.level_price),
                        "atr"                : float(cur_atr),
                        "close_price"        : float(cur_c),
                        "touch_count"        : int(lvl.touch_count),
                        "level_age_bars"     : int(i - lvl.first_ex_idx),
                        "pierce_depth_atr"   : float(pierce),
                        "close_vs_level_atr" : float(close_vs),
                    }
                )

        # Track B: zero-lag 24h rolling high/low sweep/break (if no swing event on same side).
        if cur_v > 0.0 and math.isfinite(cur_atr) and cur_atr > 0.0:
            for side, ref_lvl in ((1, prev_24h_hi[i]), (-1, prev_24h_lo[i])):
                if side in emitted_swing_sides or not math.isfinite(ref_lvl):
                    continue
                if i - last_24h_ev[side] < COOLDOWN_15M_BARS:
                    continue

                ev_type = None
                pierce  = 0.0
                if side == 1:
                    if cur_c > ref_lvl + BREAK_CONFIRM_ATR_15M * cur_atr:
                        ev_type = "24H_BREAK"
                        pierce  = (cur_h - ref_lvl) / cur_atr
                    elif cur_h > ref_lvl and cur_c <= ref_lvl:
                        ev_type = "24H_SWEEP"
                        pierce  = (cur_h - ref_lvl) / cur_atr
                else:
                    if cur_c < ref_lvl - BREAK_CONFIRM_ATR_15M * cur_atr:
                        ev_type = "24H_BREAK"
                        pierce  = (ref_lvl - cur_l) / cur_atr
                    elif cur_l < ref_lvl and cur_c >= ref_lvl:
                        ev_type = "24H_SWEEP"
                        pierce  = (ref_lvl - cur_l) / cur_atr

                if ev_type is None:
                    continue

                last_24h_ev[side] = i
                events.append(
                    {
                        "symbol"             : symbol,
                        "event_time"         : int(ts[i]),
                        "entry_time"         : int(ts[i] + INTERVAL_15M_MS),
                        "side"               : int(side),
                        "event_type"         : ev_type,
                        "is_24h_extreme"     : 1,
                        "level_price"        : float(ref_lvl),
                        "atr"                : float(cur_atr),
                        "close_price"        : float(cur_c),
                        "touch_count"        : 1,
                        "level_age_bars"     : DONCHIAN_WINDOW_15M,
                        "pierce_depth_atr"   : float(pierce),
                        "close_vs_level_atr" : float(side * (cur_c - ref_lvl) / cur_atr),
                    }
                )

        # Track A step 2: expire old or broken levels using bar i.
        if active_levels:
            kept: list[_SwingLevel] = []
            for lvl in active_levels:
                if id(lvl) in broken_level_ids:
                    continue
                if i - lvl.first_ex_idx > MAX_LEVEL_AGE_15M:
                    continue
                if math.isfinite(cur_atr) and cur_atr > 0.0:
                    if lvl.side == 1 and cur_c > lvl.level_price + BREAK_CONFIRM_ATR_15M * cur_atr:
                        continue
                    if lvl.side == -1 and cur_c < lvl.level_price - BREAK_CONFIRM_ATR_15M * cur_atr:
                        continue
                kept.append(lvl)
            active_levels = kept

        # Track A step 3: register newly confirmed extremum at t = i - SWING_WINDOW_15M.
        t     = i - SWING_WINDOW_15M
        atr_t = atr[t]
        if not (math.isfinite(atr_t) and atr_t > 0.0):
            continue

        for side, flag, arr in ((1, is_sh[t], high), (-1, is_sl[t], low)):
            if not flag:
                continue
            price = float(arr[t])
            if price <= 0.0 or np.any(arr[t - SWING_WINDOW_15M : t] == price):
                continue

            max_dist = GROUP_TOL_ATR_15M * float(atr_t)
            best_lvl: tuple[float, _SwingLevel] | None = None
            for lvl in active_levels:
                if lvl.side != side:
                    continue
                d = abs(price - lvl.level_price)
                if d <= max_dist and (best_lvl is None or d < best_lvl[0]):
                    best_lvl = (d, lvl)

            if best_lvl is not None:
                _, lvl = best_lvl
                lvl.touch_count += 1
                lvl.level_price  = max(lvl.level_price, price) if side == 1 else min(lvl.level_price, price)
            else:
                active_levels.append(
                    _SwingLevel(
                        side           = side,
                        level_price    = price,
                        first_ex_idx   = t,
                        last_event_idx = -COOLDOWN_15M_BARS,
                        touch_count    = 1,
                    )
                )

    if not events:
        return pd.DataFrame(columns=SHARP_EVENT_COLUMNS)
    return pd.DataFrame(events, columns=SHARP_EVENT_COLUMNS)


def verify_sharp_causality(
    df_15m     : pd.DataFrame,
    symbol     : str,
    split_idx  : int = 2000,
    extra_bars : int = 200,
) -> bool:
    """Verify zero look-ahead for sharp 15m event detection."""
    if len(df_15m) < split_idx + extra_bars:
        LOGGER.error("verify_sharp_causality: insufficient bars (%d < %d)", len(df_15m), split_idx + extra_bars)
        return False

    cutoff = int(df_15m["open_time"].iloc[split_idx - 1])
    ev_s   = detect_sharp_events_15m(df_15m.iloc[:split_idx].reset_index(drop=True), symbol)
    ev_l   = detect_sharp_events_15m(df_15m.iloc[: split_idx + extra_bars].reset_index(drop=True), symbol)
    ev_l   = ev_l.loc[ev_l["event_time"] <= cutoff].reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(ev_s, ev_l, rtol=1e-10, atol=1e-12)
    except AssertionError as exc:
        LOGGER.error("verify_sharp_causality: FAILED for %s: %s", symbol, exc)
        return False

    LOGGER.info("verify_sharp_causality: PASS for %s (%d events matched exactly)", symbol, len(ev_s))
    return True

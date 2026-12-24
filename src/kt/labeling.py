# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

1m-resolution triple-barrier labeling for unified bounce + breakout evaluation, plus
matched random-timestamp baseline generation.

CAUTION: On any 1m bar where both stop-loss and take-profit prices are touched, the
conservative tie-break ALWAYS assigns the stop-loss.
"""

import logging

import numpy as np
import pandas as pd

from kt.config import (
    ATR_PERIOD,
    COST_MAKER_ENTRY_RT,
    COST_TAKER_RT,
    HORIZON_MINUTES,
    INTERVAL_MS,
    LABEL_BOUNCE,
    LABEL_BREAKOUT,
    LABEL_NO_TRADE,
    RANDOM_SEED,
    SL_ATR_MULT,
    TP_ATR_MULT,
)
from kt.levels import compute_atr

LOGGER = logging.getLogger(__name__)

ONE_MIN_MS  = INTERVAL_MS["1m"]
FIVE_MIN_MS = INTERVAL_MS["5m"]


def _simulate_direction(
    entry_price : float,
    risk_dist   : float,
    reward_dist : float,
    risk_pct    : float,
    direction   : int,
    high_sl     : np.ndarray,
    low_sl      : np.ndarray,
    close_sl    : np.ndarray,
    horizon_min : int,
) -> tuple[str, int, float, float, float, float, float]:
    """Simulate one trade direction over a contiguous 1m slice.

    Returns (outcome, exit_min, gross_r, net_r_taker, net_r_maker, mfe_r, mae_r).
    """
    tp_price = entry_price + direction * reward_dist
    sl_price = entry_price - direction * risk_dist

    if direction == 1:
        sl_hits = np.flatnonzero(low_sl <= sl_price)
        tp_hits = np.flatnonzero(high_sl >= tp_price)
    else:
        sl_hits = np.flatnonzero(high_sl >= sl_price)
        tp_hits = np.flatnonzero(low_sl <= tp_price)

    i_sl = int(sl_hits[0]) if len(sl_hits) > 0 else horizon_min
    i_tp = int(tp_hits[0]) if len(tp_hits) > 0 else horizon_min

    # Conservative tie-break: same-bar SL & TP counts as SL.
    if i_sl < horizon_min and i_sl <= i_tp:
        outcome    = "SL"
        exit_bar   = i_sl
        exit_price = sl_price
    elif i_tp < horizon_min:
        outcome    = "TP"
        exit_bar   = i_tp
        exit_price = tp_price
    else:
        outcome    = "TIME"
        exit_bar   = horizon_min - 1
        exit_price = float(close_sl[-1])

    gross_r     = direction * (exit_price - entry_price) / risk_dist
    net_r_taker = gross_r - COST_TAKER_RT / risk_pct
    net_r_maker = gross_r - COST_MAKER_ENTRY_RT / risk_pct

    if direction == 1:
        mfe_r = float(np.max(high_sl[: exit_bar + 1]) - entry_price) / risk_dist
        mae_r = float(entry_price - np.min(low_sl[: exit_bar + 1])) / risk_dist
    else:
        mfe_r = float(entry_price - np.min(low_sl[: exit_bar + 1])) / risk_dist
        mae_r = float(np.max(high_sl[: exit_bar + 1]) - entry_price) / risk_dist

    return outcome, exit_bar + 1, gross_r, net_r_taker, net_r_maker, mfe_r, mae_r


def label_events_1m(
    events_df    : pd.DataFrame,
    df_1m        : pd.DataFrame,
    sl_atr       : float = SL_ATR_MULT,
    tp_atr       : float = TP_ATR_MULT,
    horizon_min  : int   = HORIZON_MINUTES,
    min_risk_pct : float = 0.0,
) -> pd.DataFrame:
    """Label each causal event for BOTH bounce (-side) and breakout (+side) on 1m bars."""
    if events_df.empty or df_1m.empty:
        return pd.DataFrame()

    ts_1m    = df_1m["open_time"].to_numpy(dtype=np.int64)
    open_1m  = df_1m["open"].to_numpy(dtype=np.float64)
    high_1m  = df_1m["high"].to_numpy(dtype=np.float64)
    low_1m   = df_1m["low"].to_numpy(dtype=np.float64)
    close_1m = df_1m["close"].to_numpy(dtype=np.float64)
    n_1m     = len(ts_1m)
    span_ms  = (horizon_min - 1) * ONE_MIN_MS

    entry_times = events_df["entry_time"].to_numpy(dtype=np.int64)
    sides       = events_df["side"].to_numpy(dtype=np.int64)
    atrs        = events_df["atr"].to_numpy(dtype=np.float64)
    positions   = np.searchsorted(ts_1m, entry_times)

    valid_rows: list[int] = []
    out_cols: dict[str, list] = {
        "entry_price"          : [],
        "risk_pct"             : [],
        "bounce_outcome"       : [],
        "bounce_exit_min"      : [],
        "bounce_gross_r"       : [],
        "bounce_net_r_taker"   : [],
        "bounce_net_r_maker"   : [],
        "bounce_mfe_r"         : [],
        "bounce_mae_r"         : [],
        "breakout_outcome"     : [],
        "breakout_exit_min"    : [],
        "breakout_gross_r"     : [],
        "breakout_net_r_taker" : [],
        "breakout_net_r_maker" : [],
        "breakout_mfe_r"       : [],
        "breakout_mae_r"       : [],
        "label"                : [],
    }

    for row_idx in range(len(events_df)):
        pos        = int(positions[row_idx])
        entry_time = int(entry_times[row_idx])
        atr_val    = float(atrs[row_idx])

        if pos + horizon_min > n_1m or ts_1m[pos] != entry_time:
            continue
        if ts_1m[pos + horizon_min - 1] != entry_time + span_ms:
            continue

        entry_price = float(open_1m[pos])
        risk_dist   = sl_atr * atr_val
        if min_risk_pct > 0.0 and entry_price > 0.0:
            risk_dist = max(risk_dist, min_risk_pct * entry_price)
        reward_dist = (tp_atr / sl_atr) * risk_dist if sl_atr > 0.0 else 0.0
        if entry_price <= 0.0 or risk_dist <= 0.0 or reward_dist <= 0.0:
            continue
        risk_pct = risk_dist / entry_price

        h_sl = high_1m[pos : pos + horizon_min]
        l_sl = low_1m[pos : pos + horizon_min]
        c_sl = close_1m[pos : pos + horizon_min]

        side         = int(sides[row_idx])
        bounce_res   = _simulate_direction(entry_price, risk_dist, reward_dist, risk_pct, -side, h_sl, l_sl, c_sl, horizon_min)
        breakout_res = _simulate_direction(entry_price, risk_dist, reward_dist, risk_pct,  side, h_sl, l_sl, c_sl, horizon_min)

        b_win  = (bounce_res[0] == "TP") and (bounce_res[3] > 0.0)
        br_win = (breakout_res[0] == "TP") and (breakout_res[3] > 0.0)
        if b_win and not br_win:
            label = LABEL_BOUNCE
        elif br_win and not b_win:
            label = LABEL_BREAKOUT
        elif b_win and br_win:
            label = LABEL_BOUNCE if bounce_res[1] <= breakout_res[1] else LABEL_BREAKOUT
        else:
            label = LABEL_NO_TRADE

        valid_rows.append(row_idx)
        out_cols["entry_price"].append(entry_price)
        out_cols["risk_pct"].append(risk_pct)

        out_cols["bounce_outcome"].append(bounce_res[0])
        out_cols["bounce_exit_min"].append(bounce_res[1])
        out_cols["bounce_gross_r"].append(bounce_res[2])
        out_cols["bounce_net_r_taker"].append(bounce_res[3])
        out_cols["bounce_net_r_maker"].append(bounce_res[4])
        out_cols["bounce_mfe_r"].append(bounce_res[5])
        out_cols["bounce_mae_r"].append(bounce_res[6])

        out_cols["breakout_outcome"].append(breakout_res[0])
        out_cols["breakout_exit_min"].append(breakout_res[1])
        out_cols["breakout_gross_r"].append(breakout_res[2])
        out_cols["breakout_net_r_taker"].append(breakout_res[3])
        out_cols["breakout_net_r_maker"].append(breakout_res[4])
        out_cols["breakout_mfe_r"].append(breakout_res[5])
        out_cols["breakout_mae_r"].append(breakout_res[6])

        out_cols["label"].append(label)

    if not valid_rows:
        return pd.DataFrame()

    result = events_df.iloc[valid_rows].reset_index(drop=True).copy()
    for col, vals in out_cols.items():
        result[col] = vals
    result["label"] = result["label"].astype("int8")
    return result


def sample_matched_random_events(
    df_5m     : pd.DataFrame,
    events_df : pd.DataFrame,
    symbol    : str,
    seed      : int = RANDOM_SEED,
) -> pd.DataFrame:
    """Sample random valid 5m bars matching the monthly event count of `events_df`."""
    if df_5m.empty or events_df.empty:
        return pd.DataFrame()

    ts     = df_5m["open_time"].to_numpy(dtype=np.int64)
    high   = df_5m["high"].to_numpy(dtype=np.float64)
    low    = df_5m["low"].to_numpy(dtype=np.float64)
    close  = df_5m["close"].to_numpy(dtype=np.float64)
    volume = df_5m["volume"].to_numpy(dtype=np.float64)
    atr    = compute_atr(high, low, close, ATR_PERIOD)

    valid_mask = (volume > 0.0) & np.isfinite(atr) & (atr > 0.0)
    bar_months = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    ev_months  = pd.to_datetime(events_df["event_time"], unit="ms", utc=True).dt.strftime("%Y-%m").value_counts()

    rng = np.random.default_rng(seed + (hash(symbol) % 100_000))
    rows: list[dict] = []

    for month_str, count in ev_months.items():
        pool = np.flatnonzero(valid_mask & (bar_months == month_str))
        if len(pool) == 0:
            continue
        chosen = rng.choice(pool, size=min(int(count), len(pool)), replace=False)
        sides  = rng.choice([-1, 1], size=len(chosen))
        for idx, s in zip(chosen, sides):
            rows.append(
                {
                    "symbol"     : symbol,
                    "event_time" : int(ts[idx]),
                    "entry_time" : int(ts[idx] + FIVE_MIN_MS),
                    "side"       : int(s),
                    "atr"        : float(atr[idx]),
                    "close_price": float(close[idx]),
                }
            )

    return pd.DataFrame(rows)

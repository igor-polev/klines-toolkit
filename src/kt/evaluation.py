# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Chronological walk-forward split utilities and daily-clustered baseline evaluation.
Aggregates returns by UTC day when computing t-statistics and bootstrap confidence
intervals so correlated altcoin moves do not inflate statistical significance.
"""

import math

import numpy as np
import pandas as pd

from kt.config import (
    BOOTSTRAP_DRAWS,
    LEGACY_MIN_RANK,
    MS_PER_DAY,
    RANDOM_SEED,
    WALK_FORWARD_FOLDS,
)


def _date_to_ms(date_str: str, end_of_day: bool = False) -> int:
    ts = pd.Timestamp(date_str, tz="UTC")
    if end_of_day:
        return int(ts.timestamp() * 1000) + MS_PER_DAY - 1
    return int(ts.timestamp() * 1000)


def get_fold_masks(df: pd.DataFrame, fold: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean (train_mask, val_mask, test_mask) for one walk-forward fold."""
    _, tr_s, tr_e, va_s, va_e, te_s, te_e = fold
    t = df["event_time"].to_numpy(dtype=np.int64)
    tr_mask = (t >= _date_to_ms(tr_s)) & (t <= _date_to_ms(tr_e, True))
    va_mask = (t >= _date_to_ms(va_s)) & (t <= _date_to_ms(va_e, True))
    te_mask = (t >= _date_to_ms(te_s)) & (t <= _date_to_ms(te_e, True))
    return tr_mask, va_mask, te_mask


def evaluate_returns(
    df      : pd.DataFrame,
    r_vals  : np.ndarray,
    tp_hits : np.ndarray,
    mfe_r   : np.ndarray,
    mae_r   : np.ndarray,
    name    : str,
) -> dict:
    """Compute trade-level metrics plus daily-clustered t-stat and 95% bootstrap CI."""
    n = len(r_vals)
    if n == 0:
        return {"name": name, "n_trades": 0, "n_days": 0}

    gains = float(r_vals[r_vals > 0.0].sum())
    losses = float(-r_vals[r_vals < 0.0].sum())
    pf = gains / losses if losses > 0.0 else float("inf")

    days = (df["event_time"].to_numpy(dtype=np.int64) // MS_PER_DAY)
    daily_df = pd.DataFrame({"day": days, "r": r_vals}).groupby("day", sort=True)["r"]
    daily_mean = daily_df.mean().to_numpy(dtype=np.float64)
    n_days     = len(daily_mean)

    if n_days > 1:
        d_mean = float(daily_mean.mean())
        d_std  = float(daily_mean.std(ddof=1))
        t_stat = d_mean / (d_std / math.sqrt(n_days)) if d_std > 0.0 else 0.0
        rng    = np.random.default_rng(RANDOM_SEED)
        boots  = np.array(
            [rng.choice(daily_mean, size=n_days, replace=True).mean() for _ in range(BOOTSTRAP_DRAWS)],
            dtype=np.float64,
        )
        ci_lo = float(np.percentile(boots, 2.5))
        ci_hi = float(np.percentile(boots, 97.5))
    else:
        t_stat, ci_lo, ci_hi = 0.0, float("nan"), float("nan")

    return {
        "name"          : name,
        "n_trades"      : int(n),
        "n_days"        : int(n_days),
        "win_rate"      : round(float((r_vals > 0.0).mean()), 4),
        "tp_rate"       : round(float(tp_hits.mean()), 4),
        "mean_r"        : round(float(r_vals.mean()), 4),
        "median_r"      : round(float(np.median(r_vals)), 4),
        "profit_factor" : round(pf, 4),
        "mean_mfe_r"    : round(float(mfe_r.mean()), 4),
        "mean_mae_r"    : round(float(mae_r.mean()), 4),
        "daily_t_stat"  : round(t_stat, 2),
        "daily_ci95_lo" : round(ci_lo, 4),
        "daily_ci95_hi" : round(ci_hi, 4),
    }


def _select_direction_arrays(
    df        : pd.DataFrame,
    is_bounce : np.ndarray,
    cost_mode : str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    suffix_map = {
        "gross" : "gross_r",
        "maker" : "net_r_maker",
        "taker" : "net_r_taker",
    }
    col_suf = suffix_map[cost_mode]
    r_b  = df[f"bounce_{col_suf}"].to_numpy(dtype=np.float64)
    r_br = df[f"breakout_{col_suf}"].to_numpy(dtype=np.float64)
    tp_b  = (df["bounce_outcome"].to_numpy() == "TP")
    tp_br = (df["breakout_outcome"].to_numpy() == "TP")
    mfe_b, mfe_br = df["bounce_mfe_r"].to_numpy(dtype=np.float64), df["breakout_mfe_r"].to_numpy(dtype=np.float64)
    mae_b, mae_br = df["bounce_mae_r"].to_numpy(dtype=np.float64), df["breakout_mae_r"].to_numpy(dtype=np.float64)

    r_out   = np.where(is_bounce, r_b,   r_br)
    tp_out  = np.where(is_bounce, tp_b,  tp_br)
    mfe_out = np.where(is_bounce, mfe_b, mfe_br)
    mae_out = np.where(is_bounce, mae_b, mae_br)
    return r_out, tp_out, mfe_out, mae_out


def run_baseline_comparison(events_df: pd.DataFrame, random_df: pd.DataFrame) -> dict:
    """Evaluate legacy KAnalizer rules vs. random and naive baselines across OOS folds."""
    oos_ev_parts: list[pd.DataFrame] = []
    oos_rd_parts: list[pd.DataFrame] = []
    per_fold_kanalizer: list[dict]   = []

    for fold in WALK_FORWARD_FOLDS:
        fold_name = fold[0]
        tr_mask, _, te_mask = get_fold_masks(events_df, fold)
        ev_tr = events_df.loc[tr_mask]
        ev_te = events_df.loc[te_mask].copy()
        if ev_te.empty:
            continue

        rank_p90 = float(np.nanpercentile(ev_tr["legacy_rank"].to_numpy(dtype=np.float64), 90.0)) if not ev_tr.empty else 0.0
        ev_te["fold"]     = fold_name
        ev_te["rank_p90"] = rank_p90
        oos_ev_parts.append(ev_te)

        _, _, rd_te_mask = get_fold_masks(random_df, fold)
        rd_te = random_df.loc[rd_te_mask].copy()
        if not rd_te.empty:
            rd_te["fold"] = fold_name
            oos_rd_parts.append(rd_te)

        is_bounce_k = ev_te["touch_count"].to_numpy() <= 2
        r_k, tp_k, mfe_k, mae_k = _select_direction_arrays(ev_te, is_bounce_k, "taker")
        per_fold_kanalizer.append(evaluate_returns(ev_te, r_k, tp_k, mfe_k, mae_k, f"{fold_name}_kanalizer_taker"))

    oos_ev = pd.concat(oos_ev_parts, ignore_index=True)
    oos_rd = pd.concat(oos_rd_parts, ignore_index=True)

    rng = np.random.default_rng(RANDOM_SEED)
    rd_coin = rng.random(len(oos_rd)) < 0.5
    ev_coin = rng.random(len(oos_ev)) < 0.5
    all_b   = np.ones(len(oos_ev), dtype=bool)
    all_br  = np.zeros(len(oos_ev), dtype=bool)
    kan_b   = oos_ev["touch_count"].to_numpy() <= 2

    mask_r15 = oos_ev["legacy_rank"].to_numpy(dtype=np.float64) >= LEGACY_MIN_RANK
    mask_p90 = oos_ev["legacy_rank"].to_numpy(dtype=np.float64) >= oos_ev["rank_p90"].to_numpy(dtype=np.float64)

    strategies_by_cost: dict[str, list[dict]] = {}
    for cost in ("gross", "maker", "taker"):
        rows: list[dict] = []
        r, tp, mfe, mae = _select_direction_arrays(oos_rd, rd_coin, cost)
        rows.append(evaluate_returns(oos_rd, r, tp, mfe, mae, "random_timestamp"))

        r, tp, mfe, mae = _select_direction_arrays(oos_ev, ev_coin, cost)
        rows.append(evaluate_returns(oos_ev, r, tp, mfe, mae, "level_random_dir"))

        r, tp, mfe, mae = _select_direction_arrays(oos_ev, all_b, cost)
        rows.append(evaluate_returns(oos_ev, r, tp, mfe, mae, "always_bounce"))

        r, tp, mfe, mae = _select_direction_arrays(oos_ev, all_br, cost)
        rows.append(evaluate_returns(oos_ev, r, tp, mfe, mae, "always_breakout"))

        r, tp, mfe, mae = _select_direction_arrays(oos_ev, kan_b, cost)
        rows.append(evaluate_returns(oos_ev, r, tp, mfe, mae, "kanalizer_all"))

        sub = oos_ev.loc[mask_r15]
        r, tp, mfe, mae = _select_direction_arrays(sub, sub["touch_count"].to_numpy() <= 2, cost)
        rows.append(evaluate_returns(sub, r, tp, mfe, mae, "kanalizer_rank>=1.5"))

        sub = oos_ev.loc[mask_p90]
        r, tp, mfe, mae = _select_direction_arrays(sub, sub["touch_count"].to_numpy() <= 2, cost)
        rows.append(evaluate_returns(sub, r, tp, mfe, mae, "kanalizer_top10pct"))

        strategies_by_cost[cost] = rows

    # Breakdown by touch count under taker costs.
    class_breakdown: list[dict] = []
    for label_name, mask in (
        ("FIRST_TOUCH_e1_bounce",  oos_ev["touch_count"] == 1),
        ("SECOND_TOUCH_e2_bounce", oos_ev["touch_count"] == 2),
        ("PIERCE_READY_e3+_break", oos_ev["touch_count"] >= 3),
    ):
        sub = oos_ev.loc[mask]
        if sub.empty:
            continue
        is_b = np.full(len(sub), label_name != "PIERCE_READY_e3+_break", dtype=bool)
        r, tp, mfe, mae = _select_direction_arrays(sub, is_b, "taker")
        class_breakdown.append(evaluate_returns(sub, r, tp, mfe, mae, label_name))

    label_counts = {
        "no_trade" : int((oos_ev["label"] == 0).sum()),
        "bounce"   : int((oos_ev["label"] == 1).sum()),
        "breakout" : int((oos_ev["label"] == 2).sum()),
    }

    return {
        "oos_events"         : int(len(oos_ev)),
        "oos_random_events"  : int(len(oos_rd)),
        "oos_label_counts"   : label_counts,
        "strategies_by_cost" : strategies_by_cost,
        "per_fold_kanalizer" : per_fold_kanalizer,
        "class_breakdown"    : class_breakdown,
    }

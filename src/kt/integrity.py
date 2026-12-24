# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Per-symbol integrity audit for the Parquet market data store.
Checks uniqueness, ordering, gaps (separating market-wide outages), OHLCV invariants,
zero-volume streaks, tick-size consistency, and funding/metrics coverage.
"""

import json
import logging
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from kt.config import (
    DEFAULT_DATA_DIR,
    INTERVAL_MS,
    MAX_VALID_EPOCH_MS,
    MIN_VALID_EPOCH_MS,
    ZERO_VOL_STREAK_HOURS,
)
from kt.store import MarketStore

LOGGER = logging.getLogger(__name__)

OUTAGE_SHARE_THRESHOLD = 0.50                  # fraction of symbols missing the same timestamp
TAKER_VOL_EPS          = 1e-6                  # float rounding tolerance for taker_buy_volume <= volume
TICK_MISMATCH_REL_TOL  = 1e-3                  # relative tolerance comparing observed vs nominal tick size


def _max_zero_volume_streak(volume: np.ndarray) -> int:
    is_zero = (volume == 0.0)
    if not is_zero.any():
        return 0
    padded   = np.concatenate(([False], is_zero, [False]))
    starts   = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends     = np.flatnonzero(~padded[1:] & padded[:-1])
    return int((ends - starts).max())


def _audit_klines_interval(
    store      : MarketStore,
    symbols_df : pd.DataFrame,
    interval   : str,
) -> dict:
    step_ms          = INTERVAL_MS[interval]
    streak_threshold = int(ZERO_VOL_STREAK_HOURS * 3_600_000 / step_ms)

    gap_events_by_symbol: dict[str, list[tuple[int, int]]] = {}
    gap_counter: Counter[int] = Counter()

    per_symbol: dict[str, dict] = {}
    totals = {
        "rows"              : 0,
        "duplicates"        : 0,
        "non_monotonic"     : 0,
        "bad_epoch"         : 0,
        "nan_or_inf"        : 0,
        "ohlc_violations"   : 0,
        "neg_volume"        : 0,
        "taker_gt_volume"   : 0,
        "zero_vol_streaks"  : 0,
        "tick_changes"      : 0,
        "total_gaps"        : 0,
    }

    for row in symbols_df.itertuples(index=False):
        sym          = str(row.symbol)
        nominal_tick = float(row.tick_size)
        df           = store.load_klines(sym, interval)
        if df.empty:
            per_symbol[sym] = {"rows": 0, "status": "EMPTY"}
            continue

        ts     = df["open_time"].to_numpy(dtype=np.int64)
        open_  = df["open"].to_numpy(dtype=np.float64)
        high   = df["high"].to_numpy(dtype=np.float64)
        low    = df["low"].to_numpy(dtype=np.float64)
        close  = df["close"].to_numpy(dtype=np.float64)
        vol    = df["volume"].to_numpy(dtype=np.float64)
        qvol   = df["quote_volume"].to_numpy(dtype=np.float64)
        tbvol  = df["taker_buy_volume"].to_numpy(dtype=np.float64)

        diffs         = np.diff(ts)
        dup_cnt       = int(len(ts) - len(np.unique(ts)))
        non_mono_cnt  = int((diffs <= 0).sum())
        bad_epoch_cnt = int(((ts < MIN_VALID_EPOCH_MS) | (ts > MAX_VALID_EPOCH_MS)).sum())

        numeric_cols = [open_, high, low, close, vol, qvol, tbvol]
        nan_inf_cnt  = int(sum((~np.isfinite(col)).sum() for col in numeric_cols))

        ohlc_bad = int((
            (low <= 0.0)
            | (low > open_)
            | (open_ > high)
            | (low > close)
            | (close > high)
        ).sum())
        neg_vol_cnt  = int(((vol < 0.0) | (qvol < 0.0) | (tbvol < 0.0)).sum())
        taker_gt_cnt = int((tbvol > vol * (1.0 + TAKER_VOL_EPS) + TAKER_VOL_EPS).sum())

        max_streak = _max_zero_volume_streak(vol)
        has_streak = int(max_streak >= streak_threshold)

        # Track gap start timestamps to separate market-wide exchange outages.
        gap_idx   = np.flatnonzero(diffs > step_ms)
        sym_gaps: list[tuple[int, int]] = []
        for gi in gap_idx:
            gap_start = int(ts[gi] + step_ms)
            n_missing = int(diffs[gi] // step_ms - 1)
            sym_gaps.append((gap_start, n_missing))
            gap_counter[gap_start] += 1
        gap_events_by_symbol[sym] = sym_gaps

        # Approximate observed tick size from candle prices (flags historical tick changes).
        tick_changed = False
        unique_lows  = np.unique(np.round(low[: min(len(low), 20_000)], 12))
        if len(unique_lows) > 10 and nominal_tick > 0.0:
            price_diffs = np.diff(unique_lows)
            pos_diffs   = price_diffs[price_diffs > nominal_tick * 1e-6]
            if len(pos_diffs) > 0:
                min_step = float(pos_diffs.min())
                if min_step < nominal_tick * (1.0 - TICK_MISMATCH_REL_TOL):
                    tick_changed = True

        totals["rows"]             += len(df)
        totals["duplicates"]       += dup_cnt
        totals["non_monotonic"]    += non_mono_cnt
        totals["bad_epoch"]        += bad_epoch_cnt
        totals["nan_or_inf"]       += nan_inf_cnt
        totals["ohlc_violations"]  += ohlc_bad
        totals["neg_volume"]       += neg_vol_cnt
        totals["taker_gt_volume"]  += taker_gt_cnt
        totals["zero_vol_streaks"] += has_streak
        totals["tick_changes"]     += int(tick_changed)
        totals["total_gaps"]       += len(sym_gaps)

        per_symbol[sym] = {
            "rows"             : int(len(df)),
            "duplicates"       : dup_cnt,
            "ohlc_violations"  : ohlc_bad,
            "taker_gt_volume"  : taker_gt_cnt,
            "max_zero_streak"  : max_streak,
            "gaps_total"       : len(sym_gaps),
            "tick_changed"     : tick_changed,
        }

    n_present = sum(1 for v in per_symbol.values() if v.get("rows", 0) > 0)
    outage_starts = {
        g_ts for g_ts, cnt in gap_counter.items()
        if n_present > 1 and cnt >= math.ceil(n_present * OUTAGE_SHARE_THRESHOLD)
    }

    symbol_specific_gaps = 0
    for sym, sym_gaps in gap_events_by_symbol.items():
        specific = [g for g in sym_gaps if g[0] not in outage_starts]
        per_symbol[sym]["gaps_symbol_specific"] = len(specific)
        symbol_specific_gaps += len(specific)

    return {
        "interval"               : interval,
        "symbols_present"        : n_present,
        "totals"                 : totals,
        "market_wide_outages"    : sorted(outage_starts),
        "symbol_specific_gaps"   : symbol_specific_gaps,
        "per_symbol"             : per_symbol,
    }


def _audit_aux_dataset(
    store      : MarketStore,
    symbols_df : pd.DataFrame,
    dataset    : str,
    ts_col     : str,
    kline_5m_spans: dict[str, tuple[int, int]],
) -> dict:
    totals = {
        "rows"          : 0,
        "duplicates"    : 0,
        "non_monotonic" : 0,
        "bad_epoch"     : 0,
        "nan_values"    : 0,
    }
    coverages: list[float] = []

    for row in symbols_df.itertuples(index=False):
        sym = str(row.symbol)
        df  = store.load_funding(sym) if dataset == "funding" else store.load_metrics(sym)
        if df.empty:
            coverages.append(0.0)
            continue

        ts    = df[ts_col].to_numpy(dtype=np.int64)
        diffs = np.diff(ts)
        totals["rows"]          += len(df)
        totals["duplicates"]    += int(len(ts) - len(np.unique(ts)))
        totals["non_monotonic"] += int((diffs <= 0).sum())
        totals["bad_epoch"]     += int(((ts < MIN_VALID_EPOCH_MS) | (ts > MAX_VALID_EPOCH_MS)).sum())
        totals["nan_values"]    += int(df.isna().sum().sum())

        if sym in kline_5m_spans:
            k_min, k_max = kline_5m_spans[sym]
            span = max(1, k_max - k_min)
            cov  = min(1.0, max(0.0, (int(ts[-1]) - int(ts[0])) / span))
            coverages.append(cov)

    return {
        "dataset"        : dataset,
        "totals"         : totals,
        "median_coverage": round(float(np.median(coverages)), 4) if coverages else 0.0,
        "min_coverage"   : round(float(np.min(coverages)), 4) if coverages else 0.0,
    }


def run_integrity_audit(
    data_dir : Path             = DEFAULT_DATA_DIR,
    datasets : list[str] | None = None,
) -> dict | None:
    """Audit downloaded Parquet datasets and write data_dir/integrity_report.json."""
    with MarketStore(data_dir) as store:
        symbols_df = store.load_symbols()
        if symbols_df is None or symbols_df.empty:
            LOGGER.error("run_integrity_audit: symbols.parquet missing or empty in %s", data_dir)
            return None

        target_datasets = list(datasets) if datasets else ["klines_5m", "klines_1m", "funding", "metrics"]
        report: dict    = {
            "data_dir"      : str(data_dir),
            "symbol_count"  : len(symbols_df),
            "datasets"      : {},
        }

        kline_5m_spans: dict[str, tuple[int, int]] = {}
        for row in symbols_df.itertuples(index=False):
            sym = str(row.symbol)
            df5 = store.load_klines(sym, "5m")
            if not df5.empty:
                kline_5m_spans[sym] = (int(df5["open_time"].iloc[0]), int(df5["open_time"].iloc[-1]))

        if "klines_5m" in target_datasets:
            report["datasets"]["klines_5m"] = _audit_klines_interval(store, symbols_df, "5m")
        if "klines_1m" in target_datasets:
            report["datasets"]["klines_1m"] = _audit_klines_interval(store, symbols_df, "1m")
        if "funding" in target_datasets:
            report["datasets"]["funding"] = _audit_aux_dataset(store, symbols_df, "funding", "calc_time", kline_5m_spans)
        if "metrics" in target_datasets:
            report["datasets"]["metrics"] = _audit_aux_dataset(store, symbols_df, "metrics", "open_time", kline_5m_spans)

    out_path = Path(data_dir) / "integrity_report.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_path, out_path)

    LOGGER.info("run_integrity_audit: report written to %s", out_path)
    return report

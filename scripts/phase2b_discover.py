#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

CLI entry point for Phase 2b: detect sharp 15m liquidity sweep/break events, verify
causality, compute direction-symmetric shortcut-free features (including 1m intra-bar
order flow and 15m OI change), train binary pure-outcome LightGBM, and evaluate OOS.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from kt.config import (
    ATR_PERIOD_15M,
    DEFAULT_DATA_DIR,
    HORIZON_MINUTES_P2B,
    INTERVAL_15M_MS,
    MIN_RISK_PCT_P2B,
    PARQUET_COMPRESSION,
    RANDOM_SEED,
    SL_ATR_MULT_P2B,
    TP_ATR_MULT_P2B,
)
from kt.features_v2 import (
    FEATURE_COLUMNS_V2,
    build_market_context_15m,
    build_sharp_features,
    verify_sharp_feature_causality,
)
from kt.labeling import label_events_1m
from kt.levels import compute_atr
from kt.levels_v2 import detect_sharp_events_15m, resample_5m_to_15m, verify_sharp_causality
from kt.model_phase2b import train_and_evaluate_phase2b
from kt.store import MarketStore

LOGGER = logging.getLogger("phase2b_discover")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2b sharp 15m event discovery.")
    parser.add_argument("--data-dir",             type=Path, default=DEFAULT_DATA_DIR, help="Parquet data directory")
    parser.add_argument("--workers",              type=int,  default=8,                help="Parallel workers")
    parser.add_argument("--skip-causality-check", action="store_true",                 help="Skip causality checks")
    parser.add_argument("--skip-build",           action="store_true",                 help="Reuse phase2b_dataset.parquet")
    return parser.parse_args()


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression=PARQUET_COMPRESSION)
    os.replace(tmp_path, path)


def _sample_random_15m(df_15m: pd.DataFrame, events_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df_15m.empty or events_df.empty:
        return pd.DataFrame()
    ts    = df_15m["open_time"].to_numpy(dtype=np.int64)
    high  = df_15m["high"].to_numpy(dtype=np.float64)
    low   = df_15m["low"].to_numpy(dtype=np.float64)
    close = df_15m["close"].to_numpy(dtype=np.float64)
    vol   = df_15m["volume"].to_numpy(dtype=np.float64)
    atr   = compute_atr(high, low, close, ATR_PERIOD_15M)

    valid_mask = (vol > 0.0) & np.isfinite(atr) & (atr > 0.0)
    bar_months = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    ev_months  = pd.to_datetime(events_df["event_time"], unit="ms", utc=True).dt.strftime("%Y-%m").value_counts()

    rng = np.random.default_rng(RANDOM_SEED + (hash(symbol) % 100_000))
    rows: list[dict] = []
    for m_str, cnt in ev_months.items():
        pool = np.flatnonzero(valid_mask & (bar_months == m_str))
        if len(pool) == 0:
            continue
        chosen = rng.choice(pool, size=min(int(cnt), len(pool)), replace=False)
        sides  = rng.choice([-1, 1], size=len(chosen))
        for idx, s in zip(chosen, sides):
            rows.append(
                {
                    "symbol"      : symbol,
                    "event_time"  : int(ts[idx]),
                    "entry_time"  : int(ts[idx] + INTERVAL_15M_MS),
                    "side"        : int(s),
                    "atr"         : float(atr[idx]),
                    "close_price" : float(close[idx]),
                }
            )
    return pd.DataFrame(rows)


def _process_symbol(item: tuple[str, str, pd.DataFrame]) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    data_dir_str, symbol, market_ctx = item
    with MarketStore(Path(data_dir_str)) as store:
        df_5m      = store.load_klines(symbol, "5m")
        df_1m      = store.load_klines(symbol, "1m")
        df_metrics = store.load_metrics(symbol)
        df_funding = store.load_funding(symbol)

    if df_5m.empty or df_1m.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    df_15m = resample_5m_to_15m(df_5m)
    events = detect_sharp_events_15m(df_15m, symbol)
    if events.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    ev_lab = label_events_1m(
        events, df_1m,
        sl_atr=SL_ATR_MULT_P2B,
        tp_atr=TP_ATR_MULT_P2B,
        horizon_min=HORIZON_MINUTES_P2B,
        min_risk_pct=MIN_RISK_PCT_P2B,
    )
    if ev_lab.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    ev_feat = build_sharp_features(df_15m, df_1m, df_metrics, df_funding, ev_lab, market_ctx)

    rd_raw = _sample_random_15m(df_15m, ev_lab, symbol)
    rd_lab = label_events_1m(
        rd_raw, df_1m,
        sl_atr=SL_ATR_MULT_P2B,
        tp_atr=TP_ATR_MULT_P2B,
        horizon_min=HORIZON_MINUTES_P2B,
        min_risk_pct=MIN_RISK_PCT_P2B,
    ) if not rd_raw.empty else pd.DataFrame()

    return symbol, ev_feat, rd_lab


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("(empty)")
        return
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt = "%H:%M:%S",
    )
    args     = _parse_args()
    data_dir = args.data_dir
    t_start  = time.monotonic()

    with MarketStore(data_dir) as store:
        symbols_df = store.load_symbols()
        if symbols_df is None or symbols_df.empty:
            LOGGER.error("main: symbols.parquet missing or empty")
            sys.exit(1)

        if not args.skip_build:
            market_ctx = build_market_context_15m(store)
            if market_ctx.empty:
                LOGGER.error("main: failed to build 15m market context")
                sys.exit(1)
            if not args.skip_causality_check:
                chk_sym = str(symbols_df.iloc[0]["symbol"])
                df_15m  = resample_5m_to_15m(store.load_klines(chk_sym, "5m"))
                if not verify_sharp_causality(df_15m, chk_sym):
                    sys.exit(1)
                if not verify_sharp_feature_causality(store, chk_sym, market_ctx):
                    sys.exit(1)

    ds_path = data_dir / "phase2b_dataset.parquet"
    rd_path = data_dir / "phase2b_random.parquet"

    if args.skip_build and ds_path.exists() and rd_path.exists():
        dataset_df = pd.read_parquet(ds_path)
        random_df  = pd.read_parquet(rd_path)
    else:
        work = [(str(data_dir), str(row.symbol), market_ctx) for row in symbols_df.itertuples(index=False)]
        ev_parts: list[pd.DataFrame] = []
        rd_parts: list[pd.DataFrame] = []
        done = 0
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(_process_symbol, item): item[1] for item in work}
            for fut in as_completed(futures):
                _, ev_df, rd_df = fut.result()
                done += 1
                if not ev_df.empty:
                    ev_parts.append(ev_df)
                if not rd_df.empty:
                    rd_parts.append(rd_df)
                if done % 10 == 0 or done == len(work):
                    LOGGER.info("Processed %d/%d symbols (%.1fs)", done, len(work), time.monotonic() - t_start)

        dataset_df = pd.concat(ev_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)
        random_df  = pd.concat(rd_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)
        _write_parquet_atomic(dataset_df, ds_path)
        _write_parquet_atomic(random_df, rd_path)
        LOGGER.info(
            "Saved %d sharp 15m events (%d features) -> %s | %d random -> %s",
            len(dataset_df), len(FEATURE_COLUMNS_V2), ds_path, len(random_df), rd_path,
        )

    b_time_pct  = (dataset_df["bounce_outcome"] == "TIME").mean()
    br_time_pct = (dataset_df["breakout_outcome"] == "TIME").mean()
    print(
        f"\n=== Phase 2b Dataset Summary (SL={SL_ATR_MULT_P2B} ATR, TP={TP_ATR_MULT_P2B} ATR, "
        f"min_risk={MIN_RISK_PCT_P2B*100:.2f}%, horizon={HORIZON_MINUTES_P2B}m) ==="
    )
    print(
        f"Events: {len(dataset_df)} | risk_pct median={dataset_df['risk_pct'].median()*10000:.1f} bps "
        f"| TIME rate: bounce={b_time_pct:.1%}, breakout={br_time_pct:.1%}"
    )
    print("Event types:", dataset_df["event_type"].value_counts().to_dict())

    report, oos_preds = train_and_evaluate_phase2b(dataset_df, random_df, FEATURE_COLUMNS_V2)

    rep_path  = data_dir / "phase2b_report.json"
    pred_path = data_dir / "phase2b_oos_predictions.parquet"
    tmp_rep   = rep_path.with_suffix(".json.tmp")
    with open(tmp_rep, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_rep, rep_path)
    _write_parquet_atomic(oos_preds, pred_path)

    print(
        f"\n=== OOS ROC-AUC (resolved trades only) ===\n"
        f"Bounce   mean AUC: {report['auc_bounce_mean']:.4f}  folds={report['auc_bounce_folds']}\n"
        f"Breakout mean AUC: {report['auc_breakout_mean']:.4f}  folds={report['auc_breakout_folds']}"
    )
    for cost in ("gross", "maker", "taker"):
        _print_table(f"Raw Sharp-Event Diagnostics ({cost})", report["raw_by_cost"][cost])
    for cost in ("gross", "maker", "taker"):
        _print_table(f"Pure-Outcome LightGBM Sweep ({cost})", report["ml_sweep_by_cost"][cost])
    _print_table("Per-Fold Top 10% (taker + gross + maker)", report["per_fold_top10"])
    _print_table("Breakdown Top 10% (bounce/breakout/dir/type)", report["breakdown_top10"])
    _print_table("Independent Balanced LONG/SHORT Top 10%", report["balanced_dir_top10"])
    _print_table("Top-20 TreeSHAP (Bounce TP-vs-SL)", report["shap_bounce_top20"])
    _print_table("Top-20 TreeSHAP (Breakout TP-vs-SL)", report["shap_breakout_top20"])

    LOGGER.info("Phase 2b complete in %.1fs | report -> %s", time.monotonic() - t_start, rep_path)


if __name__ == "__main__":
    main()

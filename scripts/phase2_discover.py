#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

CLI entry point for Phase 2: verify feature causality, build fee-viable labeled dataset
with causal features (order flow, OI/funding, compression, BTC/ETH context), train
walk-forward LightGBM models, and print anti-drift OOS evaluation tables.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from kt.config import (
    DEFAULT_DATA_DIR,
    HORIZON_MINUTES_P2,
    MIN_RISK_PCT_P2,
    PARQUET_COMPRESSION,
    SL_ATR_MULT_P2,
    TP_ATR_MULT_P2,
)
from kt.features import (
    FEATURE_COLUMNS,
    build_market_context,
    build_symbol_features,
    verify_feature_causality,
)
from kt.labeling import label_events_1m
from kt.model_gbdt import train_and_evaluate_walk_forward
from kt.store import MarketStore

LOGGER = logging.getLogger("phase2_discover")

P1_LABEL_COLS = [
    "entry_price", "risk_pct",
    "bounce_outcome", "bounce_exit_min", "bounce_gross_r",
    "bounce_net_r_taker", "bounce_net_r_maker", "bounce_mfe_r", "bounce_mae_r",
    "breakout_outcome", "breakout_exit_min", "breakout_gross_r",
    "breakout_net_r_taker", "breakout_net_r_maker", "breakout_mfe_r", "breakout_mae_r",
    "label",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 feature engineering & LightGBM discovery.")
    parser.add_argument("--data-dir",             type=Path, default=DEFAULT_DATA_DIR, help="Parquet data directory")
    parser.add_argument("--workers",              type=int,  default=8,                help="Parallel workers for build")
    parser.add_argument("--skip-causality-check", action="store_true",                 help="Skip feature causality check")
    parser.add_argument("--skip-build",           action="store_true",                 help="Reuse phase2_dataset.parquet")
    return parser.parse_args()


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression=PARQUET_COMPRESSION)
    os.replace(tmp_path, path)


def _process_symbol(item: tuple[str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    data_dir_str, symbol, ev_raw, rd_raw, market_ctx = item
    with MarketStore(Path(data_dir_str)) as store:
        df_5m      = store.load_klines(symbol, "5m")
        df_1m      = store.load_klines(symbol, "1m")
        df_metrics = store.load_metrics(symbol)
        df_funding = store.load_funding(symbol)

    if df_5m.empty or df_1m.empty or ev_raw.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    ev_lab = label_events_1m(
        ev_raw, df_1m,
        sl_atr=SL_ATR_MULT_P2,
        tp_atr=TP_ATR_MULT_P2,
        horizon_min=HORIZON_MINUTES_P2,
        min_risk_pct=MIN_RISK_PCT_P2,
    )
    if ev_lab.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    ev_feat = build_symbol_features(df_5m, df_metrics, df_funding, ev_lab, market_ctx)

    rd_lab = label_events_1m(
        rd_raw, df_1m,
        sl_atr=SL_ATR_MULT_P2,
        tp_atr=TP_ATR_MULT_P2,
        horizon_min=HORIZON_MINUTES_P2,
        min_risk_pct=MIN_RISK_PCT_P2,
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
            market_ctx = build_market_context(store)
            if market_ctx.empty:
                LOGGER.error("main: failed to build market context")
                sys.exit(1)
            if not args.skip_causality_check:
                chk_row = symbols_df.iloc[0]
                if not verify_feature_causality(store, str(chk_row["symbol"]), float(chk_row["tick_size"]), market_ctx):
                    LOGGER.error("main: feature causality check FAILED; aborting")
                    sys.exit(1)

    ds_path = data_dir / "phase2_dataset.parquet"
    rd_path = data_dir / "phase2_random.parquet"

    if args.skip_build and ds_path.exists() and rd_path.exists():
        LOGGER.info("Reusing %s and %s", ds_path, rd_path)
        dataset_df = pd.read_parquet(ds_path)
        random_df  = pd.read_parquet(rd_path)
    else:
        p1_ev = pd.read_parquet(data_dir / "phase1_events.parquet").drop(columns=P1_LABEL_COLS, errors="ignore")
        p1_rd = pd.read_parquet(data_dir / "phase1_random_baseline.parquet").drop(columns=P1_LABEL_COLS, errors="ignore")

        ev_by_sym = {str(s): g.reset_index(drop=True) for s, g in p1_ev.groupby("symbol")}
        rd_by_sym = {str(s): g.reset_index(drop=True) for s, g in p1_rd.groupby("symbol")}

        work = [
            (
                str(data_dir),
                str(row.symbol),
                ev_by_sym.get(str(row.symbol), pd.DataFrame()),
                rd_by_sym.get(str(row.symbol), pd.DataFrame()),
                market_ctx,
            )
            for row in symbols_df.itertuples(index=False)
        ]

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
                    LOGGER.info("Built features for %d/%d symbols (%.1fs)", done, len(work), time.monotonic() - t_start)

        dataset_df = pd.concat(ev_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)
        random_df  = pd.concat(rd_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)
        _write_parquet_atomic(dataset_df, ds_path)
        _write_parquet_atomic(random_df, rd_path)
        LOGGER.info(
            "Saved %d Phase 2 events (%d features) -> %s | %d random -> %s",
            len(dataset_df), len(FEATURE_COLUMNS), ds_path, len(random_df), rd_path,
        )

    print(
        f"\n=== Phase 2 Barrier Summary (SL={SL_ATR_MULT_P2} ATR, TP={TP_ATR_MULT_P2} ATR, "
        f"min_risk={MIN_RISK_PCT_P2*100:.2f}%, horizon={HORIZON_MINUTES_P2}m) ==="
    )
    print(
        f"Events: {len(dataset_df)} | risk_pct median={dataset_df['risk_pct'].median()*10000:.1f} bps "
        f"| p10={dataset_df['risk_pct'].quantile(0.1)*10000:.1f} bps | p90={dataset_df['risk_pct'].quantile(0.9)*10000:.1f} bps"
    )
    lc = dataset_df["label"].value_counts().to_dict()
    print(
        f"Labels: no_trade={lc.get(0,0)} ({lc.get(0,0)/len(dataset_df):.1%}) "
        f"| bounce={lc.get(1,0)} ({lc.get(1,0)/len(dataset_df):.1%}) "
        f"| breakout={lc.get(2,0)} ({lc.get(2,0)/len(dataset_df):.1%})"
    )

    report, oos_preds = train_and_evaluate_walk_forward(dataset_df, random_df, FEATURE_COLUMNS, symbols_df)

    rep_path  = data_dir / "phase2_report.json"
    pred_path = data_dir / "phase2_oos_predictions.parquet"
    tmp_rep   = rep_path.with_suffix(".json.tmp")
    with open(tmp_rep, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_rep, rep_path)
    _write_parquet_atomic(oos_preds, pred_path)

    for cost in ("gross", "maker", "taker"):
        _print_table(f"Phase 2 Baselines ({cost})", report["baselines_by_cost"][cost])
    for cost in ("gross", "maker", "taker"):
        _print_table(f"Dual-Head Net-R LightGBM Sweep ({cost})", report["reg_sweep_by_cost"][cost])
    _print_table("3-Class LightGBM Sweep (taker)", report["cls_sweep_by_cost"]["taker"])
    _print_table("Per-Fold Dual-Head Top 10% (taker + maker)", report["per_fold_top10"])
    _print_table("Bounce/Breakout & LONG/SHORT Top 10%", report["breakdown_top10"])
    _print_table("Independent Balanced LONG/SHORT Top 10%", report["balanced_dir_top10"])
    _print_table("Symbol Tier Breakdown Top 10%", report["tier_breakdown"])
    _print_table("Top-20 TreeSHAP Features (Bounce Net-R)", report["shap_bounce_top20"])
    _print_table("Top-20 TreeSHAP Features (Breakout Net-R)", report["shap_breakout_top20"])

    LOGGER.info("Phase 2 complete in %.1fs | report -> %s", time.monotonic() - t_start, rep_path)


if __name__ == "__main__":
    main()

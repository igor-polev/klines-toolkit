#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

CLI entry point for Phase 1: verify strict causality, generate causal level events
and 1m-resolution unified triple-barrier labels across all symbols, and evaluate the
legacy KAnalizer rules against matched random-entry baselines.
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

from kt.config import DEFAULT_DATA_DIR, PARQUET_COMPRESSION
from kt.evaluation import run_baseline_comparison
from kt.labeling import label_events_1m, sample_matched_random_events
from kt.levels import detect_level_events, verify_prefix_invariance
from kt.store import MarketStore

LOGGER = logging.getLogger("phase1_baseline")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 causal level detection and baseline evaluation.")
    parser.add_argument("--data-dir",             type=Path, default=DEFAULT_DATA_DIR, help="Parquet data directory")
    parser.add_argument("--workers",              type=int,  default=8,                help="Parallel worker processes")
    parser.add_argument("--symbols",              nargs="+", default=None,             help="Optional symbol subset")
    parser.add_argument("--skip-causality-check", action="store_true",                 help="Skip prefix invariance check")
    return parser.parse_args()


def _process_symbol(args_tuple: tuple[str, str, float]) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    data_dir_str, symbol, tick_size = args_tuple
    with MarketStore(Path(data_dir_str)) as store:
        df_5m = store.load_klines(symbol, "5m")
        df_1m = store.load_klines(symbol, "1m")

    if df_5m.empty or df_1m.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    events_df = detect_level_events(df_5m, symbol, tick_size)
    if events_df.empty:
        return symbol, pd.DataFrame(), pd.DataFrame()

    labeled_ev = label_events_1m(events_df, df_1m)
    random_raw = sample_matched_random_events(df_5m, labeled_ev, symbol)
    labeled_rd = label_events_1m(random_raw, df_1m)
    return symbol, labeled_ev, labeled_rd


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression=PARQUET_COMPRESSION)
    os.replace(tmp_path, path)


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("(empty)")
        return
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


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
            LOGGER.error("main: symbols.parquet missing or empty in %s", data_dir)
            sys.exit(1)

        if args.symbols:
            wanted     = {s.upper() for s in args.symbols}
            symbols_df = symbols_df.loc[symbols_df["symbol"].isin(wanted)].reset_index(drop=True)

        if not args.skip_causality_check:
            chk_row  = symbols_df.iloc[0]
            chk_sym  = str(chk_row["symbol"])
            chk_tick = float(chk_row["tick_size"])
            df_chk   = store.load_klines(chk_sym, "5m")
            if not verify_prefix_invariance(df_chk, chk_sym, chk_tick):
                LOGGER.error("main: causality check FAILED for %s; aborting", chk_sym)
                sys.exit(1)

    work = [
        (str(data_dir), str(row.symbol), float(row.tick_size))
        for row in symbols_df.itertuples(index=False)
    ]

    ev_parts: list[pd.DataFrame] = []
    rd_parts: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_process_symbol, item): item[1] for item in work}
        for fut in as_completed(futures):
            sym, ev_df, rd_df = fut.result()
            done += 1
            if not ev_df.empty:
                ev_parts.append(ev_df)
            if not rd_df.empty:
                rd_parts.append(rd_df)
            if done % 10 == 0 or done == len(work):
                LOGGER.info("Processed %d/%d symbols (%.1fs)", done, len(work), time.monotonic() - t_start)

    if not ev_parts or not rd_parts:
        LOGGER.error("main: no labeled events generated")
        sys.exit(1)

    events_all = pd.concat(ev_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)
    random_all = pd.concat(rd_parts, ignore_index=True).sort_values(["event_time", "symbol"]).reset_index(drop=True)

    ev_path = data_dir / "phase1_events.parquet"
    rd_path = data_dir / "phase1_random_baseline.parquet"
    _write_parquet_atomic(events_all, ev_path)
    _write_parquet_atomic(random_all, rd_path)
    LOGGER.info(
        "Saved %d labeled level events -> %s | %d random events -> %s",
        len(events_all), ev_path, len(random_all), rd_path,
    )

    # Full-dataset class balance.
    lc = events_all["label"].value_counts().to_dict()
    print(
        f"\n=== Full Dataset Class Balance (n={len(events_all)}) ===\n"
        f"no_trade (0): {lc.get(0, 0):7d} ({lc.get(0, 0) / len(events_all):.1%})\n"
        f"bounce   (1): {lc.get(1, 0):7d} ({lc.get(1, 0) / len(events_all):.1%})\n"
        f"breakout (2): {lc.get(2, 0):7d} ({lc.get(2, 0) / len(events_all):.1%})"
    )

    report = run_baseline_comparison(events_all, random_all)
    report_path = data_dir / "phase1_baseline_report.json"
    tmp_rep     = report_path.with_suffix(".json.tmp")
    with open(tmp_rep, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_rep, report_path)

    for cost in ("gross", "maker", "taker"):
        _print_table(f"OOS Comparison ({cost} costs, folds 1-4)", report["strategies_by_cost"][cost])
    _print_table("Per-Fold Legacy KAnalizer (taker costs)", report["per_fold_kanalizer"])
    _print_table("OOS Breakdown by Touch Count (taker costs)", report["class_breakdown"])

    LOGGER.info("Phase 1 finished in %.1fs | report -> %s", time.monotonic() - t_start, report_path)


if __name__ == "__main__":
    main()

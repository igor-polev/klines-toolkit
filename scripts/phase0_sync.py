#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

CLI entry point for Phase 0: select liquid Binance USDT perpetual symbols, download
historical Parquet datasets from data.binance.vision, print a DuckDB summary, and run
the integrity audit.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import aiohttp
import pandas as pd

from kt.config import (
    ALLOWED_DATASETS,
    DEFAULT_CONCURRENCY,
    DEFAULT_DATA_DIR,
    DEFAULT_TOP_N,
    DEFAULT_YEARS,
    HTTP_TIMEOUT_SEC,
)
from kt.download import download_datasets
from kt.integrity import run_integrity_audit
from kt.store import MarketStore
from kt.symbols import fetch_server_time_ms, select_top_symbols

LOGGER = logging.getLogger("phase0_sync")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 Binance Vision Parquet/DuckDB sync.")
    parser.add_argument("--data-dir",      type=Path, default=DEFAULT_DATA_DIR,     help="Target data directory")
    parser.add_argument("--top-n",         type=int,  default=DEFAULT_TOP_N,        help="Number of top liquid symbols")
    parser.add_argument("--years",         type=int,  default=DEFAULT_YEARS,        help="Years of history to fetch")
    parser.add_argument("--concurrency",   type=int,  default=DEFAULT_CONCURRENCY,  help="Max parallel HTTP requests")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=ALLOWED_DATASETS,
        default=list(ALLOWED_DATASETS),
        help="Datasets to download and audit",
    )
    parser.add_argument("--symbols",       nargs="+", default=None,                 help="Optional explicit symbol list")
    parser.add_argument("--skip-symbols",  action="store_true",                     help="Reuse existing symbols.parquet")
    parser.add_argument("--skip-download", action="store_true",                     help="Skip downloading")
    parser.add_argument("--skip-audit",    action="store_true",                     help="Skip integrity audit")
    return parser.parse_args()


def _print_audit_summary(report: dict) -> None:
    print("\n=== Integrity Audit Summary ===")
    for name, info in report.get("datasets", {}).items():
        if name.startswith("klines_"):
            t = info["totals"]
            print(
                f"{name:10s} | syms={info['symbols_present']:2d} rows={t['rows']:10d} "
                f"dup={t['duplicates']} ohlc_bad={t['ohlc_violations']} taker_gt={t['taker_gt_volume']} "
                f"nan={t['nan_or_inf']} outages={len(info['market_wide_outages'])} "
                f"sym_gaps={info['symbol_specific_gaps']} zero_streaks={t['zero_vol_streaks']} "
                f"tick_chg={t['tick_changes']}"
            )
        else:
            t = info["totals"]
            print(
                f"{name:10s} | rows={t['rows']:10d} dup={t['duplicates']} "
                f"non_mono={t['non_monotonic']} nan={t['nan_values']} "
                f"med_cov={info['median_coverage']:.3f} min_cov={info['min_coverage']:.3f}"
            )


async def _run(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    symbols_path = data_dir / "symbols.parquet"
    if args.skip_symbols and symbols_path.exists():
        symbols_df = pd.read_parquet(symbols_path)
        LOGGER.info("Loaded %d symbols from %s", len(symbols_df), symbols_path)
    else:
        fetch_n    = max(args.top_n, 200) if args.symbols else args.top_n
        symbols_df = await select_top_symbols(data_dir=data_dir, top_n=fetch_n)
        if symbols_df is None:
            LOGGER.error("_run: failed to select symbols")
            return 1

    if args.symbols:
        wanted     = {s.upper() for s in args.symbols}
        symbols_df = symbols_df.loc[symbols_df["symbol"].isin(wanted)].reset_index(drop=True)
        if symbols_df.empty:
            LOGGER.error("_run: requested symbols %s not found in metadata", sorted(wanted))
            return 1
        symbols_df.to_parquet(symbols_path, index=False, compression="zstd")
        LOGGER.info("Filtered universe to %d explicit symbols: %s", len(symbols_df), sorted(wanted))

    if not args.skip_download:
        timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SEC)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            server_time_ms = await fetch_server_time_ms(session)
        if server_time_ms is None:
            LOGGER.error("_run: could not fetch Binance server time")
            return 1

        stats_list = await download_datasets(
            symbols_df     = symbols_df,
            server_time_ms = server_time_ms,
            data_dir       = data_dir,
            datasets       = args.datasets,
            years          = args.years,
            concurrency    = args.concurrency,
        )
        print("\n=== Download Summary ===")
        for st in stats_list:
            print(
                f"{st.dataset:10s} | written={st.written_months:4d} skipped={st.skipped_months:4d} "
                f"404={st.missing_404:5d} err={st.failed_other:3d} rows={st.rows_written:10d} "
                f"time={st.elapsed_sec:.1f}s"
            )

    with MarketStore(data_dir) as store:
        summary = store.dataset_summary()
    if not summary.empty:
        print("\n=== DuckDB Dataset Summary ===")
        print(summary.to_string(index=False))

    if not args.skip_audit:
        report = run_integrity_audit(data_dir=data_dir, datasets=args.datasets)
        if report is None:
            return 1
        _print_audit_summary(report)

    return 0


def main() -> None:
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt = "%H:%M:%S",
    )
    args = _parse_args()
    sys.exit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()

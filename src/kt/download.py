# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Async, resumable Binance Vision historical archive downloader writing hive-partitioned
Parquet files (klines_5m, klines_1m, funding, metrics).

CAUTION: Binance Vision publishes `metrics` ONLY as daily ZIP archives, never monthly.
This module fetches daily metrics archives per symbol-month and merges them into one
monthly Parquet file so the disk does not fill up with tens of thousands of tiny files.
"""

import asyncio
import calendar
import io
import logging
import os
import time
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import pandas as pd

from kt.config import (
    ALLOWED_DATASETS,
    BINANCE_VISION_URL,
    DEFAULT_CONCURRENCY,
    DEFAULT_DATA_DIR,
    DEFAULT_YEARS,
    END_BUFFER_DAYS,
    FUNDING_CSV_COLUMNS,
    FUNDING_KEEP_COLUMNS,
    HTTP_MAX_RETRIES,
    HTTP_TIMEOUT_SEC,
    KLINE_CSV_COLUMNS,
    KLINE_KEEP_COLUMNS,
    MAX_VALID_EPOCH_MS,
    METRICS_CSV_COLUMNS,
    METRICS_KEEP_COLUMNS,
    MIN_VALID_EPOCH_MS,
    PARQUET_COMPRESSION,
    RETRY_BACKOFF_SEC,
)

LOGGER = logging.getLogger(__name__)

PROGRESS_LOG_EVERY_SYMBOLS = 5
RETRYABLE_HTTP_STATUSES    = (429, 500, 502, 503, 504)


@dataclass
class DownloadStats:
    """Summary counters for a single dataset download run."""

    dataset        : str
    written_months : int   = 0
    skipped_months : int   = 0
    missing_404    : int   = 0
    failed_other   : int   = 0
    rows_written   : int   = 0
    elapsed_sec    : float = 0.0


def _compute_month_plan(server_time_ms: int, years: int) -> tuple[list[tuple[int, int]], tuple[int, int, int]]:
    """Return (completed_months, (end_year, end_month, end_day)) from Binance server time."""
    end_dt   = datetime.fromtimestamp(server_time_ms / 1000.0, tz=timezone.utc) - timedelta(days=END_BUFFER_DAYS)
    end_date = end_dt.date()

    start_year = end_date.year - years
    start_date = date(start_year, end_date.month, 1)

    completed_months: list[tuple[int, int]] = []
    cur_y, cur_m = start_date.year, start_date.month
    while (cur_y, cur_m) < (end_date.year, end_date.month):
        completed_months.append((cur_y, cur_m))
        if cur_m == 12:
            cur_y += 1
            cur_m  = 1
        else:
            cur_m += 1

    return completed_months, (end_date.year, end_date.month, end_date.day)


def _month_end_ms(year: int, month: int) -> int:
    last_day = calendar.monthrange(year, month)[1]
    dt       = datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _write_parquet_atomic(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression=PARQUET_COMPRESSION)
    os.replace(tmp_path, target_path)


async def _fetch_zip_bytes(
    session : aiohttp.ClientSession,
    sem     : asyncio.Semaphore,
    url     : str,
) -> tuple[bytes | None, int]:
    """Download a ZIP archive with semaphore throttling and retry backoff.

    Returns (payload_bytes_or_none, status_code_or_0_on_network_error).
    """
    for attempt in range(HTTP_MAX_RETRIES + 1):
        try:
            async with sem:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        return await resp.read(), 200
                    if resp.status == 404:
                        return None, 404
                    if resp.status not in RETRYABLE_HTTP_STATUSES or attempt == HTTP_MAX_RETRIES:
                        LOGGER.warning("_fetch_zip_bytes: HTTP %s for %s", resp.status, url)
                        return None, resp.status
        except (aiohttp.ClientError, TimeoutError) as exc:
            if attempt == HTTP_MAX_RETRIES:
                LOGGER.warning("_fetch_zip_bytes: network error for %s: %s", url, exc)
                return None, 0

        await asyncio.sleep(RETRY_BACKOFF_SEC * (2 ** attempt))

    return None, 0


def _read_csv_from_zip(raw_bytes: bytes, default_columns: list[str], is_metrics: bool = False) -> pd.DataFrame | None:
    """Extract the CSV from an in-memory ZIP archive, auto-detecting header presence."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                LOGGER.error("_read_csv_from_zip: no CSV file inside archive")
                return None
            with zf.open(csv_names[0]) as fh:
                csv_bytes = fh.read()
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        LOGGER.error("_read_csv_from_zip: corrupt zip archive: %s", exc)
        return None

    if not csv_bytes:
        return None

    first_line  = csv_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    first_field = first_line.split(",", 1)[0].strip()

    if is_metrics:
        has_header = not (first_field[:4].isdigit() and "-" in first_field)
    else:
        has_header = not first_field.isdigit()

    buf = io.BytesIO(csv_bytes)
    try:
        if has_header:
            df = pd.read_csv(buf)
        else:
            df = pd.read_csv(buf, header=None, names=default_columns)
    except (pd.errors.ParserError, ValueError, UnicodeDecodeError) as exc:
        LOGGER.error("_read_csv_from_zip: CSV parse failed: %s", exc)
        return None

    if df.empty:
        return None
    return df


def _parse_kline_zip(raw_bytes: bytes) -> pd.DataFrame | None:
    df = _read_csv_from_zip(raw_bytes, KLINE_CSV_COLUMNS, is_metrics=False)
    if df is None:
        return None

    missing = [col for col in KLINE_KEEP_COLUMNS if col not in df.columns]
    if missing:
        LOGGER.error("_parse_kline_zip: missing columns %s", missing)
        return None

    df = df[KLINE_KEEP_COLUMNS].copy()
    for col in ("open_time", "count"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in KLINE_KEEP_COLUMNS:
        if col not in ("open_time", "count"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    df = df.dropna(subset=["open_time"])
    if df.empty:
        return None

    df["open_time"] = df["open_time"].astype("int64")
    df["count"]     = df["count"].fillna(0).astype("int64")
    return df


def _parse_funding_zip(raw_bytes: bytes) -> pd.DataFrame | None:
    df = _read_csv_from_zip(raw_bytes, FUNDING_CSV_COLUMNS, is_metrics=False)
    if df is None:
        return None

    if "calc_time" not in df.columns or "last_funding_rate" not in df.columns:
        LOGGER.error("_parse_funding_zip: unexpected columns %s", list(df.columns))
        return None

    if "funding_interval_hours" not in df.columns:
        df["funding_interval_hours"] = pd.NA

    df = df[FUNDING_KEEP_COLUMNS].copy()
    df["calc_time"]              = pd.to_numeric(df["calc_time"], errors="coerce")
    df["funding_interval_hours"] = pd.to_numeric(df["funding_interval_hours"], errors="coerce").astype("Int32")
    df["last_funding_rate"]      = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
    df = df.dropna(subset=["calc_time", "last_funding_rate"])
    if df.empty:
        return None

    df["calc_time"] = df["calc_time"].astype("int64")
    return df


def _parse_metrics_zip(raw_bytes: bytes) -> pd.DataFrame | None:
    df = _read_csv_from_zip(raw_bytes, METRICS_CSV_COLUMNS, is_metrics=True)
    if df is None:
        return None

    if "create_time" not in df.columns:
        LOGGER.error("_parse_metrics_zip: missing create_time in columns %s", list(df.columns))
        return None

    ts = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    if ts.isna().all():
        return None

    out = pd.DataFrame({"open_time": ts.dt.as_unit("ms").astype("int64")})
    for col in METRICS_KEEP_COLUMNS:
        if col == "open_time":
            continue
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        else:
            out[col] = float("nan")

    out = out.loc[(out["open_time"] >= MIN_VALID_EPOCH_MS) & (out["open_time"] <= MAX_VALID_EPOCH_MS)]
    if out.empty:
        return None
    return out


def _finalize_df(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    df = df.drop_duplicates(subset=[ts_col], keep="last").sort_values(ts_col).reset_index(drop=True)
    return df


async def _download_klines_dataset(
    session          : aiohttp.ClientSession,
    sem              : asyncio.Semaphore,
    data_dir         : Path,
    dataset          : str,
    interval         : str,
    symbols_df       : pd.DataFrame,
    completed_months : list[tuple[int, int]],
    partial_date     : tuple[int, int, int],
) -> DownloadStats:
    stats      = DownloadStats(dataset=dataset)
    t_start    = time.monotonic()
    py, pm, pd_day = partial_date
    n_symbols  = len(symbols_df)

    async def process_monthly(sym: str, year: int, month: int) -> None:
        out_path = data_dir / dataset / f"symbol={sym}" / f"{year:04d}-{month:02d}.parquet"
        if out_path.exists():
            stats.skipped_months += 1
            return

        url = f"{BINANCE_VISION_URL}/data/futures/um/monthly/klines/{sym}/{interval}/{sym}-{interval}-{year:04d}-{month:02d}.zip"
        raw, status = await _fetch_zip_bytes(session, sem, url)
        if raw is None:
            if status == 404:
                stats.missing_404 += 1
            else:
                stats.failed_other += 1
            return

        df = _parse_kline_zip(raw)
        if df is None:
            stats.failed_other += 1
            return

        df = _finalize_df(df, "open_time")
        _write_parquet_atomic(df, out_path)
        stats.written_months += 1
        stats.rows_written   += len(df)

    async def process_partial_month(sym: str) -> None:
        out_path = data_dir / dataset / f"symbol={sym}" / f"{py:04d}-{pm:02d}.parquet"
        urls = [
            f"{BINANCE_VISION_URL}/data/futures/um/daily/klines/{sym}/{interval}/{sym}-{interval}-{py:04d}-{pm:02d}-{day:02d}.zip"
            for day in range(1, pd_day + 1)
        ]
        results = await asyncio.gather(*(_fetch_zip_bytes(session, sem, u) for u in urls))
        frames: list[pd.DataFrame] = []
        for raw, status in results:
            if raw is None:
                if status == 404:
                    stats.missing_404 += 1
                else:
                    stats.failed_other += 1
                continue
            df = _parse_kline_zip(raw)
            if df is not None:
                frames.append(df)

        if not frames:
            return
        merged = _finalize_df(pd.concat(frames, ignore_index=True), "open_time")
        _write_parquet_atomic(merged, out_path)
        stats.written_months += 1
        stats.rows_written   += len(merged)

    for idx, row in enumerate(symbols_df.itertuples(index=False), start=1):
        sym          = str(row.symbol)
        onboard_date = int(row.onboard_date)
        tasks = [
            process_monthly(sym, y, m)
            for (y, m) in completed_months
            if _month_end_ms(y, m) >= onboard_date
        ]
        if _month_end_ms(py, pm) >= onboard_date:
            tasks.append(process_partial_month(sym))
        if tasks:
            await asyncio.gather(*tasks)

        if idx % PROGRESS_LOG_EVERY_SYMBOLS == 0 or idx == n_symbols:
            LOGGER.info(
                "[%s] %d/%d symbols | written=%d skipped=%d 404=%d err=%d rows=%d (%.1fs)",
                dataset, idx, n_symbols,
                stats.written_months, stats.skipped_months,
                stats.missing_404, stats.failed_other,
                stats.rows_written, time.monotonic() - t_start,
            )

    stats.elapsed_sec = time.monotonic() - t_start
    return stats


async def _download_funding_dataset(
    session          : aiohttp.ClientSession,
    sem              : asyncio.Semaphore,
    data_dir         : Path,
    symbols_df       : pd.DataFrame,
    completed_months : list[tuple[int, int]],
) -> DownloadStats:
    stats     = DownloadStats(dataset="funding")
    t_start   = time.monotonic()
    n_symbols = len(symbols_df)

    async def process_monthly(sym: str, year: int, month: int) -> None:
        out_path = data_dir / "funding" / f"symbol={sym}" / f"{year:04d}-{month:02d}.parquet"
        if out_path.exists():
            stats.skipped_months += 1
            return

        url = f"{BINANCE_VISION_URL}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{year:04d}-{month:02d}.zip"
        raw, status = await _fetch_zip_bytes(session, sem, url)
        if raw is None:
            if status == 404:
                stats.missing_404 += 1
            else:
                stats.failed_other += 1
            return

        df = _parse_funding_zip(raw)
        if df is None:
            stats.failed_other += 1
            return

        df = _finalize_df(df, "calc_time")
        _write_parquet_atomic(df, out_path)
        stats.written_months += 1
        stats.rows_written   += len(df)

    for idx, row in enumerate(symbols_df.itertuples(index=False), start=1):
        sym          = str(row.symbol)
        onboard_date = int(row.onboard_date)
        tasks = [
            process_monthly(sym, y, m)
            for (y, m) in completed_months
            if _month_end_ms(y, m) >= onboard_date
        ]
        if tasks:
            await asyncio.gather(*tasks)

        if idx % PROGRESS_LOG_EVERY_SYMBOLS == 0 or idx == n_symbols:
            LOGGER.info(
                "[funding] %d/%d symbols | written=%d skipped=%d 404=%d err=%d rows=%d (%.1fs)",
                idx, n_symbols,
                stats.written_months, stats.skipped_months,
                stats.missing_404, stats.failed_other,
                stats.rows_written, time.monotonic() - t_start,
            )

    stats.elapsed_sec = time.monotonic() - t_start
    return stats


async def _download_metrics_dataset(
    session          : aiohttp.ClientSession,
    sem              : asyncio.Semaphore,
    data_dir         : Path,
    symbols_df       : pd.DataFrame,
    completed_months : list[tuple[int, int]],
    partial_date     : tuple[int, int, int],
) -> DownloadStats:
    stats          = DownloadStats(dataset="metrics")
    t_start        = time.monotonic()
    py, pm, pd_day = partial_date
    n_symbols      = len(symbols_df)

    async def process_month(sym: str, year: int, month: int, max_day: int, is_partial: bool) -> None:
        out_path = data_dir / "metrics" / f"symbol={sym}" / f"{year:04d}-{month:02d}.parquet"
        if not is_partial and out_path.exists():
            stats.skipped_months += 1
            return

        urls = [
            f"{BINANCE_VISION_URL}/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{year:04d}-{month:02d}-{day:02d}.zip"
            for day in range(1, max_day + 1)
        ]
        results = await asyncio.gather(*(_fetch_zip_bytes(session, sem, u) for u in urls))
        frames: list[pd.DataFrame] = []
        for raw, status in results:
            if raw is None:
                if status == 404:
                    stats.missing_404 += 1
                else:
                    stats.failed_other += 1
                continue
            df = _parse_metrics_zip(raw)
            if df is not None:
                frames.append(df)

        if not frames:
            return
        merged = _finalize_df(pd.concat(frames, ignore_index=True), "open_time")
        _write_parquet_atomic(merged, out_path)
        stats.written_months += 1
        stats.rows_written   += len(merged)

    for idx, row in enumerate(symbols_df.itertuples(index=False), start=1):
        sym          = str(row.symbol)
        onboard_date = int(row.onboard_date)
        tasks = [
            process_month(sym, y, m, calendar.monthrange(y, m)[1], False)
            for (y, m) in completed_months
            if _month_end_ms(y, m) >= onboard_date
        ]
        if _month_end_ms(py, pm) >= onboard_date:
            tasks.append(process_month(sym, py, pm, pd_day, True))
        if tasks:
            await asyncio.gather(*tasks)

        if idx % PROGRESS_LOG_EVERY_SYMBOLS == 0 or idx == n_symbols:
            LOGGER.info(
                "[metrics] %d/%d symbols | written=%d skipped=%d 404=%d err=%d rows=%d (%.1fs)",
                idx, n_symbols,
                stats.written_months, stats.skipped_months,
                stats.missing_404, stats.failed_other,
                stats.rows_written, time.monotonic() - t_start,
            )

    stats.elapsed_sec = time.monotonic() - t_start
    return stats


async def download_datasets(
    symbols_df     : pd.DataFrame,
    server_time_ms : int,
    data_dir       : Path            = DEFAULT_DATA_DIR,
    datasets       : list[str] | None = None,
    years          : int             = DEFAULT_YEARS,
    concurrency    : int             = DEFAULT_CONCURRENCY,
) -> list[DownloadStats]:
    """Download all requested Binance Vision datasets into hive-partitioned Parquet."""
    requested = list(ALLOWED_DATASETS) if datasets is None else list(datasets)
    invalid   = [d for d in requested if d not in ALLOWED_DATASETS]
    if invalid:
        LOGGER.error("download_datasets: unsupported datasets %s", invalid)
        return []

    completed_months, partial_date = _compute_month_plan(server_time_ms, years)
    LOGGER.info(
        "download_datasets: %d symbols, %d completed months (%04d-%02d .. %04d-%02d) + partial %04d-%02d (days 1..%d)",
        len(symbols_df),
        len(completed_months),
        completed_months[0][0], completed_months[0][1],
        completed_months[-1][0], completed_months[-1][1],
        partial_date[0], partial_date[1], partial_date[2],
    )

    connector = aiohttp.TCPConnector(limit=concurrency)
    timeout   = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SEC)
    sem       = asyncio.Semaphore(concurrency)
    results: list[DownloadStats] = []

    async with aiohttp.ClientSession(connector=connector, timeout=timeout, trust_env=True) as session:
        for ds in requested:
            if ds == "klines_5m":
                results.append(await _download_klines_dataset(
                    session, sem, data_dir, "klines_5m", "5m", symbols_df, completed_months, partial_date
                ))
            elif ds == "klines_1m":
                results.append(await _download_klines_dataset(
                    session, sem, data_dir, "klines_1m", "1m", symbols_df, completed_months, partial_date
                ))
            elif ds == "funding":
                results.append(await _download_funding_dataset(
                    session, sem, data_dir, symbols_df, completed_months
                ))
            elif ds == "metrics":
                results.append(await _download_metrics_dataset(
                    session, sem, data_dir, symbols_df, completed_months, partial_date
                ))

    return results

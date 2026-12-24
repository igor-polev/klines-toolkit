# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

DuckDB query wrapper over the hive-partitioned Parquet market data store.
"""

import logging
from pathlib import Path

import duckdb
import pandas as pd

from kt.config import ALLOWED_DATASETS, DEFAULT_DATA_DIR, INTERVAL_MS

LOGGER = logging.getLogger(__name__)

BYTES_PER_MIB = 1024.0 * 1024.0


class MarketStore:
    """Read-only DuckDB query interface over partitioned Parquet datasets."""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self._conn    = duckdb.connect(":memory:")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MarketStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _dataset_glob(self, dataset: str) -> str | None:
        if dataset not in ALLOWED_DATASETS:
            LOGGER.error("MarketStore._dataset_glob: invalid dataset '%s'", dataset)
            return None
        ds_dir = self.data_dir / dataset
        if not ds_dir.exists():
            return None
        return str(ds_dir / "symbol=*" / "*.parquet")

    def load_symbols(self) -> pd.DataFrame | None:
        path = self.data_dir / "symbols.parquet"
        if not path.exists():
            LOGGER.error("MarketStore.load_symbols: file not found: %s", path)
            return None
        return pd.read_parquet(path)

    def _load_time_series(
        self,
        dataset  : str,
        ts_col   : str,
        symbol   : str,
        start_ms : int | None = None,
        end_ms   : int | None = None,
    ) -> pd.DataFrame:
        glob_path = self._dataset_glob(dataset)
        if glob_path is None:
            return pd.DataFrame()

        conditions = ["symbol = ?"]
        params: list = [symbol]
        if start_ms is not None:
            conditions.append(f"{ts_col} >= ?")
            params.append(int(start_ms))
        if end_ms is not None:
            conditions.append(f"{ts_col} <= ?")
            params.append(int(end_ms))

        where_sql = " AND ".join(conditions)
        query = f"""
            SELECT * EXCLUDE (symbol)
            FROM read_parquet('{glob_path}', hive_partitioning=true)
            WHERE {where_sql}
            ORDER BY {ts_col}
        """
        return self._conn.execute(query, params).df()

    def load_klines(
        self,
        symbol   : str,
        interval : str,
        start_ms : int | None = None,
        end_ms   : int | None = None,
    ) -> pd.DataFrame:
        if interval not in INTERVAL_MS:
            LOGGER.error("MarketStore.load_klines: unsupported interval '%s'", interval)
            return pd.DataFrame()
        return self._load_time_series(f"klines_{interval}", "open_time", symbol, start_ms, end_ms)

    def load_funding(
        self,
        symbol   : str,
        start_ms : int | None = None,
        end_ms   : int | None = None,
    ) -> pd.DataFrame:
        return self._load_time_series("funding", "calc_time", symbol, start_ms, end_ms)

    def load_metrics(
        self,
        symbol   : str,
        start_ms : int | None = None,
        end_ms   : int | None = None,
    ) -> pd.DataFrame:
        return self._load_time_series("metrics", "open_time", symbol, start_ms, end_ms)

    def dataset_summary(self) -> pd.DataFrame:
        """Return symbol counts, row counts, UTC bounds, and disk size per dataset."""
        rows: list[dict] = []
        for ds in ALLOWED_DATASETS:
            ds_dir = self.data_dir / ds
            if not ds_dir.exists():
                continue
            parquet_files = list(ds_dir.glob("symbol=*/*.parquet"))
            if not parquet_files:
                continue

            ts_col    = "calc_time" if ds == "funding" else "open_time"
            glob_path = str(ds_dir / "symbol=*" / "*.parquet")
            size_mb   = sum(p.stat().st_size for p in parquet_files) / BYTES_PER_MIB

            stats = self._conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT symbol) AS symbols,
                    COUNT(*)               AS rows,
                    MIN({ts_col})          AS min_ts,
                    MAX({ts_col})          AS max_ts
                FROM read_parquet('{glob_path}', hive_partitioning=true)
                """
            ).fetchone()

            min_utc = pd.to_datetime(stats[2], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M") if stats[2] else ""
            max_utc = pd.to_datetime(stats[3], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M") if stats[3] else ""
            rows.append(
                {
                    "dataset" : ds,
                    "symbols" : int(stats[0]),
                    "files"   : len(parquet_files),
                    "rows"    : int(stats[1]),
                    "min_utc" : min_utc,
                    "max_utc" : max_utc,
                    "size_mb" : round(size_mb, 2),
                }
            )
        return pd.DataFrame(rows)

# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Binance USD-M futures server time lookup and liquid perpetual symbol selection.
"""

import logging
import os
from pathlib import Path

import aiohttp
import pandas as pd

from kt.config import (
    BINANCE_FAPI_URL,
    DEFAULT_DATA_DIR,
    DEFAULT_TOP_N,
    HTTP_TIMEOUT_SEC,
    MIN_ONBOARD_DAYS,
    MS_PER_DAY,
    PARQUET_COMPRESSION,
    REQUIRED_SYMBOLS,
)

LOGGER = logging.getLogger(__name__)

SERVER_TIME_PATH   = "/fapi/v1/time"
EXCHANGE_INFO_PATH = "/fapi/v1/exchangeInfo"
TICKER_24H_PATH    = "/fapi/v1/ticker/24hr"


async def fetch_server_time_ms(session: aiohttp.ClientSession) -> int | None:
    """Fetch true current UTC server time in milliseconds from Binance Futures."""
    url = f"{BINANCE_FAPI_URL}{SERVER_TIME_PATH}"
    try:
        async with session.get(url) as resp:
            if resp.status != 200:
                LOGGER.error("fetch_server_time_ms: HTTP %s for %s", resp.status, url)
                return None
            payload = await resp.json()
            return int(payload["serverTime"])
    except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as exc:
        LOGGER.error("fetch_server_time_ms: failed for %s: %s", url, exc)
        return None


async def _fetch_json(session: aiohttp.ClientSession, path: str) -> dict | list | None:
    url = f"{BINANCE_FAPI_URL}{path}"
    try:
        async with session.get(url) as resp:
            if resp.status != 200:
                LOGGER.error("_fetch_json: HTTP %s for %s", resp.status, url)
                return None
            return await resp.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        LOGGER.error("_fetch_json: failed for %s: %s", url, exc)
        return None


async def select_top_symbols(
    data_dir         : Path = DEFAULT_DATA_DIR,
    top_n            : int  = DEFAULT_TOP_N,
    min_onboard_days : int  = MIN_ONBOARD_DAYS,
) -> pd.DataFrame | None:
    """Select top liquid USDT perpetual symbols and write symbols.parquet atomically."""
    if top_n < len(REQUIRED_SYMBOLS):
        LOGGER.error("select_top_symbols: top_n=%s smaller than REQUIRED_SYMBOLS", top_n)
        return None

    timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
        server_time_ms = await fetch_server_time_ms(session)
        exchange_info  = await _fetch_json(session, EXCHANGE_INFO_PATH)
        tickers_24h    = await _fetch_json(session, TICKER_24H_PATH)

    if server_time_ms is None or exchange_info is None or tickers_24h is None:
        LOGGER.error("select_top_symbols: failed to fetch required Binance metadata")
        return None

    volume_map = {
        str(row["symbol"]): (
            float(row.get("quoteVolume", 0.0)),
            int(row.get("count", 0)),
        )
        for row in tickers_24h
    }

    min_onboard_cutoff = server_time_ms - min_onboard_days * MS_PER_DAY
    records: list[dict] = []

    for sym_info in exchange_info.get("symbols", []):
        if (
            sym_info.get("contractType") != "PERPETUAL"
            or sym_info.get("quoteAsset") != "USDT"
            or sym_info.get("status") != "TRADING"
        ):
            continue

        symbol       = str(sym_info["symbol"])
        onboard_date = int(sym_info.get("onboardDate", 0))
        if onboard_date <= 0 or (onboard_date > min_onboard_cutoff and symbol not in REQUIRED_SYMBOLS):
            continue

        tick_size = 0.0
        step_size = 0.0
        min_qty   = 0.0
        for flt in sym_info.get("filters", []):
            flt_type = flt.get("filterType")
            if flt_type == "PRICE_FILTER":
                tick_size = float(flt.get("tickSize", 0.0))
            elif flt_type == "LOT_SIZE":
                step_size = float(flt.get("stepSize", 0.0))
                min_qty   = float(flt.get("minQty", 0.0))

        quote_vol_24h, trade_cnt_24h = volume_map.get(symbol, (0.0, 0))
        records.append(
            {
                "symbol"             : symbol,
                "base_asset"         : str(sym_info.get("baseAsset", "")),
                "quote_asset"        : str(sym_info.get("quoteAsset", "")),
                "onboard_date"       : onboard_date,
                "tick_size"          : tick_size,
                "step_size"          : step_size,
                "min_qty"            : min_qty,
                "price_precision"    : int(sym_info.get("pricePrecision", 0)),
                "quantity_precision" : int(sym_info.get("quantityPrecision", 0)),
                "quote_volume_24h"   : quote_vol_24h,
                "trade_count_24h"    : trade_cnt_24h,
                "snapshot_time_ms"   : server_time_ms,
            }
        )

    if not records:
        LOGGER.error("select_top_symbols: no eligible USDT perpetual symbols found")
        return None

    df = pd.DataFrame(records).sort_values("quote_volume_24h", ascending=False).reset_index(drop=True)

    # Guarantee required benchmark symbols are retained even if volume ranking shifts.
    required_mask = df["symbol"].isin(REQUIRED_SYMBOLS)
    required_df   = df.loc[required_mask]
    others_df     = df.loc[~required_mask].head(max(0, top_n - len(required_df)))
    selected      = pd.concat([required_df, others_df], ignore_index=True)
    selected      = selected.sort_values("quote_volume_24h", ascending=False).reset_index(drop=True)

    selected = selected.astype(
        {
            "onboard_date"       : "int64",
            "tick_size"          : "float64",
            "step_size"          : "float64",
            "min_qty"            : "float64",
            "price_precision"    : "int32",
            "quantity_precision" : "int32",
            "quote_volume_24h"   : "float64",
            "trade_count_24h"    : "int64",
            "snapshot_time_ms"   : "int64",
        }
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "symbols.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    selected.to_parquet(tmp_path, index=False, compression=PARQUET_COMPRESSION)
    os.replace(tmp_path, out_path)

    LOGGER.info(
        "select_top_symbols: saved %d symbols to %s (top=%s, min_vol=%.2e USDT)",
        len(selected),
        out_path,
        selected["symbol"].iloc[0],
        selected["quote_volume_24h"].min(),
    )
    return selected

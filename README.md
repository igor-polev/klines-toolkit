# Klines Toolkit

Continuous collection and analysis of Binance futures candlestick data: a REST collector that
runs unattended as a Linux service, a local SQLite store, and command-line tools for exploring
and plotting the accumulated history.

## What it does

The toolkit keeps a growing local history of OHLCV klines for the whole Binance USDⓈ-M futures
market — several hundred symbols at a five-minute resolution — and makes that history queryable
without touching the exchange again.

- **Collection.** `kt_script.py` pulls klines from the Binance futures REST API in chunks,
  detects gaps in the stored history and backfills them, and watches for the conditions that
  silently corrupt a candle series: changed tick size, intervals with zero trades, symbols
  delisted mid-history.
- **Storage.** A single SQLite database holds the series together with derived tables — detected
  extremums, grouped patterns and their classification — so analysis runs as SQL rather than as
  a full re-scan of the raw candles.
- **Analysis.** `kt_explore.py` builds distributions of an arbitrary factor against the outcome
  class and prints the resulting probability table; `kt_graph.py` and `kt_plot.py` render the
  series and the detected structures with plotly.
- **Operation.** The collector is designed for long uptimes: a systemd unit template runs several
  worker threads, errors are written to per-category logs, and a stop file lets a run finish the
  current chunk and exit cleanly. Optional Telegram bots report state and alerts.

## Layout

| Path | Purpose |
|---|---|
| `kt_script.py` | main collection and processing loop, one worker per thread index |
| `kt_binancedb.py` | database layer: schema, queries, gap detection, async SQLite access |
| `kt_kanalizer.py` | detection and classification of price structures |
| `kt_graph.py`, `kt_plot.py` | plotly rendering of series and detected groups |
| `kt_explore.py` | ad-hoc statistical exploration of the stored results |
| `kt_monitor.py` | price monitoring loop with Telegram notifications |
| `kt_params.py` | all configuration |
| `kt_secrets_example.py` | template for local secrets, copy to `kt_secrets.py` |
| `kt_utils.py` | cooperative file locking and logging |
| `binance_get_data/` | standalone bulk downloader for historical archives |
| `win/` | helper scripts for Windows |
| `ktlk-p@.service`, `kt-start.sh` | systemd unit template and local launcher |

## Requirements

Python 3.9 or newer — developed and run on 3.11 — with `numpy`, `pandas`, `plotly` and
`nest_asyncio`. HTTP calls use the standard library, and SQLite ships with Python, so there is
nothing else to install. Linux is the target platform for the service mode; the analysis scripts
run anywhere.

```bash
pip install numpy pandas plotly nest_asyncio
```

## Setup

```bash
git clone https://github.com/igor-polev/klines-toolkit.git
cd klines-toolkit
cp kt_secrets_example.py kt_secrets.py     # leave empty if you do not use Telegram
```

Then edit `kt_params.py`:

| Parameter | Meaning |
|---|---|
| `_HOME_DIR`, `_DB_FILE`, `_SERVICE_DIR` | where the database and the service files live |
| `_INTERVAL` | candle interval in minutes |
| `_PARAM_SET` | named set of detection parameters to use |
| `_SYMBOL_FILTER` | restrict collection to a list of symbols; empty means the whole market |
| `_USE_BOTS` | enable Telegram notifications; requires values in `kt_secrets.py` |
| `_GET_NEW_DATA`, `_PROCESS_DATA` | run collection, run analysis, or both |

## Running

Collect and process, verbose, single worker:

```bash
python3 kt_script.py -v 3 -t 0
```

As a service, four workers:

```bash
sudo cp ktlk-p@.service /etc/systemd/system/
sudo systemctl enable --now ktlk-p@{0,1,2,3}
```

Explore the accumulated results:

```bash
python3 kt_explore.py
```

Bulk-download historical archives before starting live collection:

```bash
python3 binance_get_data/binance_get_data.py
```

## Notes on scope

This is a personal research project, published as a working example rather than as a packaged
product. The detection and classification logic in `kt_kanalizer.py` encodes one specific set of
ideas about price structure; it is deliberately not documented as a general method, and nothing
here is trading advice or a trading system.

No API keys are needed — only public market-data endpoints are used.

## Licence

MIT.

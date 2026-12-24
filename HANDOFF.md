# Klines Toolkit — Session Handoff (Ready for Phase 3)

This document captures the full state, decisions, code map, verified results, pitfalls, and next steps from Phases 0 through 2b so a fresh session on the **RTX 3080 (10 GB)** machine can start **Phase 3** immediately.

---

## 1. Project Goal & Agreed Decisions

- **Goal:** Autonomous scalping bots on Binance USDⓈ-M Futures (Bybit later).
- **Strategy Scope:** Develop **both** horizontal-level **bounces** and **breakouts** together under one unified event framework.
- **Storage:** New clean package under `src/kt/` using **Parquet + DuckDB** in `data/` (`zstd`-compressed, gitignored). Legacy `kt_*.py` scripts are left untouched as reference.
- **Initial Universe:** Top **40** liquid USDT perpetual pairs (always including `BTCUSDT` and `ETHUSDT`, min 180 days history), 2-year window (`2024-12-01` to `2026-12-22`).
- **Compute Split:** CPU/DuckDB/LightGBM for data & tabular models; **NVIDIA RTX 3080 (10 GB VRAM)** for PyTorch sequence models in Phase 3.
- **Git Status:** Phases 0–1 are committed. Phase 2 / 2b files are currently uncommitted (see Section 2).

---

## 2. Codebase Map

| Path | Purpose | Status |
|---|---|---|
| `pyproject.toml` | Package config & deps (`numpy`, `pandas`, `pyarrow`, `duckdb`, `aiohttp`, `lightgbm`, `scikit-learn`, `plotly`, `pytest`) | Committed |
| `src/kt/config.py` | Central paths, defaults, endpoints, schemas, and Phase 1 / 2 / 2b constants | Modified (Phase 2/2b) |
| `src/kt/symbols.py` | Binance server time lookup & top-40 liquid USDT perpetual selector | Committed |
| `src/kt/download.py` | Async resumable Binance Vision downloader (`klines_5m`, `klines_1m`, `funding`, daily→monthly `metrics`) | Committed |
| `src/kt/store.py` | `MarketStore` DuckDB query wrapper with parameterized SQL | Committed |
| `src/kt/integrity.py` | Per-symbol audit (uniqueness, gaps, OHLCV invariants, zero-vol streaks, tick changes, coverage) | Committed |
| `src/kt/levels.py` | Phase 1 strictly causal `5m` horizontal-level detector + `verify_prefix_invariance` | Committed |
| `src/kt/labeling.py` | `1m`-resolution triple-barrier simulator (both bounce & breakout) + optional `min_risk_pct` floor | Modified (Phase 2) |
| `src/kt/evaluation.py` | 4 expanding chronological walk-forward folds (1-day purge gap), daily-clustered t-stats & 95% bootstrap CIs | Committed |
| `src/kt/features.py` | Phase 2a causal feature pipeline (76 features on `5m` events) | New (uncommitted) |
| `src/kt/model_gbdt.py` | Phase 2a walk-forward LightGBM (3-class + dual-head Huber `net_r_taker`) | New (uncommitted) |
| `src/kt/levels_v2.py` | Phase 2b `15m` resampler + sharp liquidity detector (`SWING_SWEEP`, `SWING_BREAK`, `24H_SWEEP`, `24H_BREAK`) | New (uncommitted) |
| `src/kt/features_v2.py` | Phase 2b 47 direction-symmetric, shortcut-free features (incl. `1m` intra-bar climax/flow & `15m` OI change) | New (uncommitted) |
| `src/kt/model_phase2b.py` | Phase 2b raw sharp-event diagnostics + binary pure-outcome (`TP` vs `SL`) LightGBM + anti-drift report | New (uncommitted) |
| `scripts/phase0_sync.py` | CLI for Phase 0 symbol selection, download, DuckDB summary, and integrity audit | Committed |
| `scripts/phase1_baseline.py` | CLI for Phase 1 causality check, event generation, and legacy baseline evaluation | Committed |
| `scripts/phase2_discover.py` | CLI for Phase 2a feature build and LightGBM run | New (uncommitted) |
| `scripts/phase2b_discover.py` | CLI for Phase 2b sharp `15m` event build and pure-outcome LightGBM run | New (uncommitted) |

### Generated Artifacts in `data/` (~2.7 GB total, gitignored)
- Raw store: `symbols.parquet`, `integrity_report.json`, `klines_5m/` (350 MB), `klines_1m/` (1,647 MB), `funding/` (3.2 MB), `metrics/` (395 MB).
- Phase 1: `phase1_events.parquet` (388,496 rows), `phase1_random_baseline.parquet`, `phase1_baseline_report.json`.
- Phase 2a: `phase2_dataset.parquet` (388,357 rows × 76 features), `phase2_random.parquet`, `phase2_oos_predictions.parquet`, `phase2_report.json`.
- Phase 2b: `phase2b_dataset.parquet` (91,774 rows × 47 features), `phase2b_random.parquet`, `phase2b_oos_predictions.parquet`, `phase2b_report.json`.

---

## 3. Completed Phases & Key Empirical Findings

### Phase 0 — Environment & Data Store (PASS)
- Downloaded `2024-12-01` to `2026-12-22` for 40 liquid USDT perpetuals (`funding` ends `2026-11-30`, monthly archive only).
- Rows: `klines_5m` **7,485,681**, `klines_1m` **37,428,405**, `funding` **113,376**, `metrics` **7,482,953**.
- Integrity: **0** duplicates, **0** OHLC violations, **0** `taker_buy_volume > volume`, **0** NaN/inf in klines, **0** exchange-wide outages. `metrics` coverage `1.000`, `funding` median coverage `0.970`.
- Minor symbol notes: `PUMPUSDT` has 1 symbol-specific gap and a 2,592-bar zero-vol streak; `SOLUSDT`, `BTWUSDT`, `QUSDT` show historical tick-size changes vs. current `symbols.parquet`.
- Proxy note: `aiohttp.ClientSession(..., trust_env=True)` is required when behind an HTTP proxy.

### Phase 1 — Causal `5m` Baseline (PASS — Explained the Main Issue)
- Causality check: `verify_prefix_invariance` **PASS** on `BTCUSDT` (277 events matched identically).
- Barriers: `SL = 1.0 ATR`, `TP = 1.5 ATR`, `horizon = 120m`; fees: taker RT `14 bps`, maker-entry RT `9 bps`.
- Simulator sanity: `random_timestamp` gross `mean_r = +0.0007` (`t = 0.31`, TP rate `0.3941` vs. theoretical `0.4000`).
- Legacy `KAnalizer`: `kanalizer_all` gross `mean_r = +0.0016` (`t = 0.00`) — matches random choice.
- Cost bottleneck: median `1.0 × 5m ATR` stop was only **35.4 bps**, so `14 bps` taker cost ate **~0.59R/trade** (maker `-0.38R`). Higher legacy `rank` only looked better after fees (`-0.30R` vs `-0.59R`) because it selected higher-volatility bars, while its gross `mean_r` was actually *worse* (`-0.0140R`).

### Phase 2a — Fee-Viable `5m` Barriers + 76 Features (NO-GO)
- Barriers: `SL = 2.0 ATR`, `TP = 3.0 ATR`, `MIN_RISK_PCT = 0.80%`, `horizon = 360m`. Taker fee drag dropped from `-0.59R` to **`-0.15R`**.
- Causality check: `verify_feature_causality` **PASS** on `BTCUSDT` (277 events × 76 features).
- Result: **NO-GO**. Both Dual-Head Huber (`net_r_taker`) and 3-Class LightGBM degraded monotonically with confidence (`top20%` gross `-0.0071R` → `top2%` gross `-0.0432R`).
- Root causes caught by TreeSHAP & anti-drift checks:
  1. Shortcut overfitting on `atr_pct`, `hour_sin/cos`, `dow_sin/cos`, and `btc_ret_24h`.
  2. `net_r_taker` Huber target chased quiet `TIME`-out trades (`tp_rate` fell from `0.3356` to `0.2476`).
  3. 2025–2026 altcoin sample has downward drift (`random_SHORT +0.0287R` gross vs. `random_LONG -0.0266R` gross).

### Phase 2b — Sharp `15m` Liquidity Events + Pure-Outcome LightGBM (BREAKTHROUGH)
- Trigger: **91,774** sharp `15m` interactions only (`SWING_SWEEP`: 42,918, `SWING_BREAK`: 31,703, `24H_SWEEP`: 10,538, `24H_BREAK`: 6,615).
- Barriers: `SL = 1.5 × ATR_15m`, `TP = 2.25 × ATR_15m` (1.5 R:R), `MIN_RISK_PCT = 1.00%` (median stop `100.9 bps`), `horizon = 720m`. Timeout rate dropped to **7.7% / 7.3%**.
- Features: **47 direction-symmetric, shortcut-free features** (removed `hour_*`, `dow_*`, raw `side`, raw `atr_pct`, raw unsigned returns; added `1m` intra-bar climax/absorption and `15m` OI change).
- Causality checks: Both `verify_sharp_causality` and `verify_sharp_feature_causality` **PASS** on `BTCUSDT` (74 events × 47 features).
- OOS ROC-AUC (resolved trades, Folds 1–4):
  - Bounce mean: **`0.5097`** (`[0.4927, 0.5229, 0.5036, 0.5196]`)
  - Breakout mean: **`0.5118`** (`[0.5056, 0.5215, 0.5078, 0.5120]`)

#### Phase 2b OOS Results (Folds 1–4, `2026-01-02` to `2026-12-22`, 48,374 events)

| Strategy / Threshold | Trades | Days | Gross `mean_r` (`t`) | Maker `mean_r` (9 bps) | Taker `mean_r` (14 bps) | Taker PF |
|---|---:|---:|---:|---:|---:|---:|
| `random_all` | 48,374 | 352 | `-0.0089` (`-1.64`) | `-0.0847` | `-0.1269` | `0.799` |
| `random_LONG` | 24,083 | 352 | `-0.0454` (`-2.85`) | `-0.1211` | `-0.1631` | `0.749` |
| `random_SHORT` | 24,291 | 352 | `+0.0274` (`1.79`) | `-0.0487` | `-0.0910` | `0.852` |
| `p >= 0.44` | 2,707 | 183 | `+0.0576` (`-0.62`) | `-0.0190` | `-0.0616` | `0.897` |
| `p >= 0.46` | 1,218 | 133 | `+0.0914` (`0.13`) | **`+0.0143`** | `-0.0285` | `0.951` |
| `p >= 0.48` | 656 | 86 | **`+0.1574`** (`0.97`) | **`+0.0800`** | **`+0.0371`** | **`1.066`** |
| `p >= 0.50` | 427 | 60 | **`+0.2679`** (`1.71`) | **`+0.1903`** | **`+0.1472`** | **`1.289`** |

- **All 4 folds positive gross** on `top10%`: `fold_1 +0.0959R`, `fold_2 +0.1067R`, `fold_3 +0.0592R`, `fold_4 +0.0234R`.
- **Both directions beat random (gross):** `indep_LONG_top10% +0.0564R` (**+0.1018R** over `random_LONG`), `indep_SHORT_top10% +0.0549R` (**+0.0275R** over `random_SHORT`).
- **Both setups positive gross:** `top10_bounce +0.0845R` (`+0.0216R` maker), `top10_breakout +0.0621R` (`-0.0156R` maker).
- **Standout raw-type slice:** `top10_24H_SW` (24h liquidity sweep) — 271 trades, **49.8% win rate**, **`+0.2263R` gross / `+0.1571R` maker / `+0.1186R` taker** (`PF = 1.223`).
- **Top TreeSHAP features:** `signed_btc_ret_1h`, `btc_vol_ratio_1h`, `signed_top_ls_log`, `m1_climax_pos`, `atr_ratio_15m_24h`, `signed_ret_16_atr`, `signed_btc_ret_15m`, `avg_trade_size_ratio`, `signed_global_ls_log`, `m1_last3_taker_imb`.
- **Known caveat to fix first in Phase 3:** The 1-month validation split (~3,800 rows) caused noisy early stopping (`fold_1` stopped at `iter=1`, `fold_4` at `iter=3`), and at `p >= 0.50` trades cluster into 60 days (`daily_t_stat = +1.71` gross / `+1.04` maker / `+0.67` taker).

---

## 4. Hard Rules & Pitfalls to Preserve

1. **Zero look-ahead:** Keep `verify_*_causality` mandatory before training. All rolling windows must be backward (`<= event_time`), all joins must use `pd.merge_asof(..., direction="backward")`, and `1m` intra-bar features must strictly stay inside `[event_time, event_time + 14m]`.
2. **Conservative execution:** Same-bar `SL` + `TP` on `1m` always assigns `SL`.
3. **Anti-drift evaluation:** Always report daily-clustered t-stats, 95% day-block bootstrap CIs, per-fold stability, `bounce` vs `breakout`, and `LONG` vs `SHORT` excess return over matched directional random baselines.
4. **No shortcut features:** Keep models free of `hour_*`, `dow_*`, raw `side`, raw `atr_pct`, and unsigned directional returns until proven non-overfitting.
5. **Pandas 3.x quirks:** Use `to_numpy(dtype=np.float64, copy=True)` before mutating (Copy-on-Write) and `.dt.as_unit("ms").astype("int64")` for UTC epoch ms. Always fetch real UTC time from Binance `/fapi/v1/time`, never the local system clock.

---

## 5. Next Steps (Phase 3–5 Roadmap)

### Phase 3 — Stabilize GBDT + Train 3-Stage Neural Architecture (RTX 3080)
1. **Stabilize LightGBM benchmark:** Replace single 1-month early stopping with K-fold inner CV / multi-seed bagged boosting + Platt/isotonic probability calibration; verify smoother fold AUC and stronger daily-clustered t-stat.
2. **Model 1 — Case Detection (`15m` + `1m` sequence fused with 47 tabular features):** PyTorch 1D-CNN / TCN / small Transformer on the RTX 3080; ensemble with stabilized LightGBM. Keep only if out-of-sample AUC and after-fee `E[R]` improve.
3. **Model 2 — Entry Timing (`1m` bars after trigger closes):** Predict maker-limit entry timing (`enter_now`, `wait`, `cancel`) — capturing maker execution saves **5 bps/trade** (`~0.05R`).
4. **Model 3 — Exit Management:** Start with a strong rule-based benchmark (ATR trailing stop, breakeven shift, time-stop); train a learned exit model only if it beats the rule-based exit OOS.
5. **Event-driven portfolio backtest:** Realistic latency, spread/slippage, fees, max concurrent/correlated positions, and max drawdown.

### Phase 4 — Live Binance Futures Bot & Risk Manager
- WebSocket feeds (`kline`, `aggTrade`, `bookTicker`, `markPrice`), turning `kt_monitor.py` into the live engine.
- Hard Risk Manager outside ML models (fixed risk/trade, max open/correlated positions, exchange-side hard SL, daily drawdown kill switch, restart reconciliation).
- Exit gate: 24/7 clean run on **Binance Futures Testnet**.

### Phase 5 — Shadow Mode, Micro-Live & Retraining
- 2–4 weeks paper/shadow mode matching live trades vs. backtest, then micro-capital live test and Telegram control/alert panel.

---

## 6. Setup on the RTX 3080 Machine

```bash
# 1. Pull code (after committing & pushing Phase 2/2b files + HANDOFF.md)
git pull

# 2. Create venv and install dependencies + CUDA PyTorch
uv venv .venv --python python3
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124

# 3. Verify GPU
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Copy `data/` (~2.7 GB, gitignored) from the original machine:
```bash
rsync -av --progress /home/igor/klines-toolkit/data/ <user>@<rtx3080-host>:/path/to/klines-toolkit/data/
```

Then start a new Antigravity chat on the RTX 3080 machine with:
> `Read @The_Project.md and @HANDOFF.md, then proceed with Phase 3.`

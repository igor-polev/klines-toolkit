# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Walk-forward LightGBM training and anti-drift OOS evaluation for Phase 2.
Trains both a 3-class classifier (no_trade / bounce / breakout) and a dual-head
Huber regressor predicting expected net R after taker costs for bounce and breakout.
"""

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from kt.config import (
    LGBM_COLSAMPLE,
    LGBM_EARLY_STOPPING,
    LGBM_LEARNING_RATE,
    LGBM_MAX_ROUNDS,
    LGBM_MIN_CHILD,
    LGBM_NUM_LEAVES,
    LGBM_REG_ALPHA,
    LGBM_REG_LAMBDA,
    LGBM_SUBSAMPLE,
    LGBM_THREADS,
    RANDOM_SEED,
    WALK_FORWARD_FOLDS,
)
from kt.evaluation import _select_direction_arrays, evaluate_returns, get_fold_masks

LOGGER = logging.getLogger(__name__)

TOP_SHAP_K    = 20
SHAP_MAX_ROWS = 10_000


def _base_lgb_params(seed: int) -> dict:
    return {
        "learning_rate"     : LGBM_LEARNING_RATE,
        "num_leaves"        : LGBM_NUM_LEAVES,
        "min_child_samples" : LGBM_MIN_CHILD,
        "subsample"         : LGBM_SUBSAMPLE,
        "subsample_freq"    : 1,
        "colsample_bytree"  : LGBM_COLSAMPLE,
        "reg_alpha"         : LGBM_REG_ALPHA,
        "reg_lambda"        : LGBM_REG_LAMBDA,
        "n_jobs"            : LGBM_THREADS,
        "seed"              : seed,
        "verbose"           : -1,
    }


def _compute_shap_top(
    booster      : lgb.Booster,
    X_sample     : np.ndarray,
    feature_cols : list[str],
) -> np.ndarray:
    contrib = booster.predict(X_sample, pred_contrib=True)
    return np.mean(np.abs(contrib[:, :-1]), axis=0)


def _symbol_tier(sym: str, rank_map: dict[str, int]) -> str:
    r = rank_map.get(sym, 999)
    if r <= 2:
        return "tier1_BTC_ETH"
    if r <= 15:
        return "tier2_top3_15"
    return "tier3_16_40"


def train_and_evaluate_walk_forward(
    df           : pd.DataFrame,
    random_df    : pd.DataFrame,
    feature_cols : list[str],
    symbols_df   : pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Train walk-forward LightGBM models and return (report_dict, oos_predictions_df)."""
    oos_parts: list[pd.DataFrame] = []
    rd_oos_parts: list[pd.DataFrame] = []
    shap_b_acc  = np.zeros(len(feature_cols), dtype=np.float64)
    shap_br_acc = np.zeros(len(feature_cols), dtype=np.float64)
    shap_folds  = 0

    for f_idx, fold in enumerate(WALK_FORWARD_FOLDS):
        fold_name = fold[0]
        tr_m, va_m, te_m = get_fold_masks(df, fold)
        df_tr = df.loc[tr_m]
        df_va = df.loc[va_m]
        df_te = df.loc[te_m].copy()
        if df_tr.empty or df_va.empty or df_te.empty:
            LOGGER.warning("train_and_evaluate_walk_forward: empty split in %s", fold_name)
            continue

        X_tr = df_tr[feature_cols].to_numpy(dtype=np.float32)
        X_va = df_va[feature_cols].to_numpy(dtype=np.float32)
        X_te = df_te[feature_cols].to_numpy(dtype=np.float32)

        # Model A: 3-class classifier (0=no_trade, 1=bounce, 2=breakout).
        params_cls = _base_lgb_params(RANDOM_SEED + f_idx)
        params_cls.update({"objective": "multiclass", "num_class": 3, "metric": "multi_logloss"})
        d_tr_c = lgb.Dataset(X_tr, label=df_tr["label"].to_numpy(dtype=np.int32))
        d_va_c = lgb.Dataset(X_va, label=df_va["label"].to_numpy(dtype=np.int32), reference=d_tr_c)
        clf    = lgb.train(
            params_cls,
            d_tr_c,
            num_boost_round=LGBM_MAX_ROUNDS,
            valid_sets=[d_va_c],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
        )
        p_va = clf.predict(X_va)
        p_te = clf.predict(X_te)

        # Model B: Dual-head Huber regressors predicting expected net R after taker costs.
        params_reg = _base_lgb_params(RANDOM_SEED + 100 + f_idx)
        params_reg.update({"objective": "huber", "alpha": 1.0, "metric": "mae"})

        d_tr_b = lgb.Dataset(X_tr, label=df_tr["bounce_net_r_taker"].to_numpy(dtype=np.float64))
        d_va_b = lgb.Dataset(X_va, label=df_va["bounce_net_r_taker"].to_numpy(dtype=np.float64), reference=d_tr_b)
        reg_b  = lgb.train(
            params_reg,
            d_tr_b,
            num_boost_round=LGBM_MAX_ROUNDS,
            valid_sets=[d_va_b],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
        )

        d_tr_br = lgb.Dataset(X_tr, label=df_tr["breakout_net_r_taker"].to_numpy(dtype=np.float64))
        d_va_br = lgb.Dataset(X_va, label=df_va["breakout_net_r_taker"].to_numpy(dtype=np.float64), reference=d_tr_br)
        reg_br  = lgb.train(
            params_reg,
            d_tr_br,
            num_boost_round=LGBM_MAX_ROUNDS,
            valid_sets=[d_va_br],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
        )

        pred_b_va  = reg_b.predict(X_va)
        pred_br_va = reg_br.predict(X_va)
        pred_b_te  = reg_b.predict(X_te)
        pred_br_te = reg_br.predict(X_te)

        best_r_va = np.maximum(pred_b_va, pred_br_va)
        best_r_te = np.maximum(pred_b_te, pred_br_te)
        best_p_va = np.maximum(p_va[:, 1], p_va[:, 2])
        best_p_te = np.maximum(p_te[:, 1], p_te[:, 2])

        # Compute validation-only thresholds (zero test leakage).
        for q_name, q_val in (("q80", 80.0), ("q90", 90.0), ("q95", 95.0), ("q98", 98.0)):
            df_te[f"reg_{q_name}_thr"] = float(np.percentile(best_r_va, q_val))
            df_te[f"cls_{q_name}_thr"] = float(np.percentile(best_p_va, q_val))

        # Independent LONG/SHORT candidate scores for balanced anti-drift test.
        side_va      = df_va["side"].to_numpy(dtype=np.int64)
        pred_long_va = np.where(side_va == -1, pred_b_va, pred_br_va)
        pred_shrt_va = np.where(side_va ==  1, pred_b_va, pred_br_va)
        df_te["long_q90_thr"]  = float(np.percentile(pred_long_va, 90.0))
        df_te["short_q90_thr"] = float(np.percentile(pred_shrt_va, 90.0))

        df_te["fold"]            = fold_name
        df_te["p_no_trade"]      = p_te[:, 0]
        df_te["p_bounce"]        = p_te[:, 1]
        df_te["p_breakout"]      = p_te[:, 2]
        df_te["cls_best_p"]      = best_p_te
        df_te["cls_best_action"] = np.where(p_te[:, 1] >= p_te[:, 2], 1, 2).astype(np.int8)
        df_te["pred_r_bounce"]   = pred_b_te
        df_te["pred_r_breakout"] = pred_br_te
        df_te["reg_best_r"]      = best_r_te
        df_te["reg_best_action"] = np.where(pred_b_te >= pred_br_te, 1, 2).astype(np.int8)
        df_te["pred_r_long"]     = np.where(df_te["side"].to_numpy() == -1, pred_b_te, pred_br_te)
        df_te["pred_r_short"]    = np.where(df_te["side"].to_numpy() ==  1, pred_b_te, pred_br_te)
        df_te["reg_trade_dir"]   = np.where(
            df_te["reg_best_action"].to_numpy() == 1,
            -df_te["side"].to_numpy(),
            df_te["side"].to_numpy(),
        ).astype(np.int8)

        oos_parts.append(df_te)

        _, _, rd_te_m = get_fold_masks(random_df, fold)
        rd_te = random_df.loc[rd_te_m].copy()
        if not rd_te.empty:
            rd_te["fold"] = fold_name
            rd_oos_parts.append(rd_te)

        # Accumulate TreeSHAP on deterministic sample.
        rng = np.random.default_rng(RANDOM_SEED + f_idx)
        n_s = min(SHAP_MAX_ROWS, len(X_te))
        idx = rng.choice(len(X_te), size=n_s, replace=False)
        shap_b_acc  += _compute_shap_top(reg_b, X_te[idx], feature_cols)
        shap_br_acc += _compute_shap_top(reg_br, X_te[idx], feature_cols)
        shap_folds  += 1

        LOGGER.info(
            "Fold %s done | tr=%d va=%d te=%d | iter(cls=%d, b=%d, br=%d)",
            fold_name, len(df_tr), len(df_va), len(df_te),
            clf.best_iteration, reg_b.best_iteration, reg_br.best_iteration,
        )

    oos    = pd.concat(oos_parts, ignore_index=True)
    rd_oos = pd.concat(rd_oos_parts, ignore_index=True)

    # 1. Phase 2 baselines on fee-viable barriers.
    rd_dir  = -rd_oos["side"].to_numpy(dtype=np.int64)
    all_b   = np.ones(len(oos), dtype=bool)
    all_br  = np.zeros(len(oos), dtype=bool)
    kan_b   = oos["touch_count"].to_numpy() <= 2
    reg_b_m = oos["reg_best_action"].to_numpy() == 1
    cls_b_m = oos["cls_best_action"].to_numpy() == 1

    baselines: dict[str, list[dict]] = {}
    reg_sweep: dict[str, list[dict]] = {}
    cls_sweep: dict[str, list[dict]] = {}

    for cost in ("gross", "maker", "taker"):
        b_rows: list[dict] = []
        r, tp, mfe, mae = _select_direction_arrays(rd_oos, np.ones(len(rd_oos), dtype=bool), cost)
        b_rows.append(evaluate_returns(rd_oos, r, tp, mfe, mae, "random_all"))

        sub_l = rd_oos.loc[rd_dir == 1]
        r, tp, mfe, mae = _select_direction_arrays(sub_l, np.ones(len(sub_l), dtype=bool), cost)
        b_rows.append(evaluate_returns(sub_l, r, tp, mfe, mae, "random_LONG"))

        sub_s = rd_oos.loc[rd_dir == -1]
        r, tp, mfe, mae = _select_direction_arrays(sub_s, np.ones(len(sub_s), dtype=bool), cost)
        b_rows.append(evaluate_returns(sub_s, r, tp, mfe, mae, "random_SHORT"))

        for name, mask_b in (("always_bounce", all_b), ("always_breakout", all_br), ("kanalizer_all", kan_b)):
            r, tp, mfe, mae = _select_direction_arrays(oos, mask_b, cost)
            b_rows.append(evaluate_returns(oos, r, tp, mfe, mae, name))
        baselines[cost] = b_rows

        # Dual-head regressor sweep.
        r_rows: list[dict] = []
        for label, sel in (
            ("top20%",      oos["reg_best_r"] >= oos["reg_q80_thr"]),
            ("top10%",      oos["reg_best_r"] >= oos["reg_q90_thr"]),
            ("top5%",       oos["reg_best_r"] >= oos["reg_q95_thr"]),
            ("top2%",       oos["reg_best_r"] >= oos["reg_q98_thr"]),
            ("pred_r>0.00", oos["reg_best_r"] > 0.0),
            ("pred_r>0.05", oos["reg_best_r"] > 0.05),
        ):
            sub = oos.loc[sel]
            r, tp, mfe, mae = _select_direction_arrays(sub, reg_b_m[sel.to_numpy()], cost)
            r_rows.append(evaluate_returns(sub, r, tp, mfe, mae, label))
        reg_sweep[cost] = r_rows

        # 3-class classifier sweep.
        c_rows: list[dict] = []
        for label, sel in (
            ("top20%", oos["cls_best_p"] >= oos["cls_q80_thr"]),
            ("top10%", oos["cls_best_p"] >= oos["cls_q90_thr"]),
            ("top5%",  oos["cls_best_p"] >= oos["cls_q95_thr"]),
            ("top2%",  oos["cls_best_p"] >= oos["cls_q98_thr"]),
        ):
            sub = oos.loc[sel]
            r, tp, mfe, mae = _select_direction_arrays(sub, cls_b_m[sel.to_numpy()], cost)
            c_rows.append(evaluate_returns(sub, r, tp, mfe, mae, label))
        cls_sweep[cost] = c_rows

    # 2. Anti-drift diagnostics on Dual-Head top10%.
    sel_10 = (oos["reg_best_r"] >= oos["reg_q90_thr"]).to_numpy()
    sub_10 = oos.loc[sel_10]
    sub_10_b = reg_b_m[sel_10]

    per_fold_top10: list[dict] = []
    for f_name in [f[0] for f in WALK_FORWARD_FOLDS]:
        fm = (sub_10["fold"] == f_name).to_numpy()
        sf = sub_10.loc[fm]
        if sf.empty:
            continue
        r_t, tp_t, mfe_t, mae_t = _select_direction_arrays(sf, sub_10_b[fm], "taker")
        r_m, _, _, _            = _select_direction_arrays(sf, sub_10_b[fm], "maker")
        row = evaluate_returns(sf, r_t, tp_t, mfe_t, mae_t, f"{f_name}_taker")
        row["maker_mean_r"] = round(float(r_m.mean()), 4)
        per_fold_top10.append(row)

    # Bounce vs. Breakout and LONG vs. SHORT on top10%.
    breakdown_top10: list[dict] = []
    for b_name, mask in (
        ("top10_bounce",   sub_10_b),
        ("top10_breakout", ~sub_10_b),
        ("top10_LONG",     sub_10["reg_trade_dir"].to_numpy() == 1),
        ("top10_SHORT",    sub_10["reg_trade_dir"].to_numpy() == -1),
    ):
        sf = sub_10.loc[mask]
        if sf.empty:
            continue
        r_t, tp_t, mfe_t, mae_t = _select_direction_arrays(sf, sub_10_b[mask], "taker")
        r_m, _, _, _            = _select_direction_arrays(sf, sub_10_b[mask], "maker")
        r_g, _, _, _            = _select_direction_arrays(sf, sub_10_b[mask], "gross")
        row = evaluate_returns(sf, r_t, tp_t, mfe_t, mae_t, b_name)
        row["gross_mean_r"] = round(float(r_g.mean()), 4)
        row["maker_mean_r"] = round(float(r_m.mean()), 4)
        breakdown_top10.append(row)

    # Balanced independent LONG-top10% and SHORT-top10% tests (taker).
    balanced_dir: list[dict] = []
    for name, sel, is_b in (
        ("indep_LONG_top10%",  oos["pred_r_long"]  >= oos["long_q90_thr"],  oos["side"].to_numpy() == -1),
        ("indep_SHORT_top10%", oos["pred_r_short"] >= oos["short_q90_thr"], oos["side"].to_numpy() ==  1),
    ):
        sel_np = sel.to_numpy()
        sf     = oos.loc[sel_np]
        r_t, tp_t, mfe_t, mae_t = _select_direction_arrays(sf, is_b[sel_np], "taker")
        r_m, _, _, _            = _select_direction_arrays(sf, is_b[sel_np], "maker")
        r_g, _, _, _            = _select_direction_arrays(sf, is_b[sel_np], "gross")
        row = evaluate_returns(sf, r_t, tp_t, mfe_t, mae_t, name)
        row["gross_mean_r"] = round(float(r_g.mean()), 4)
        row["maker_mean_r"] = round(float(r_m.mean()), 4)
        balanced_dir.append(row)

    # Symbol tier breakdown on top10% (taker).
    rank_map = {str(sym): i + 1 for i, sym in enumerate(symbols_df["symbol"].tolist())}
    tiers    = sub_10["symbol"].map(lambda s: _symbol_tier(str(s), rank_map)).to_numpy()
    tier_rows: list[dict] = []
    for t_name in ("tier1_BTC_ETH", "tier2_top3_15", "tier3_16_40"):
        tm = tiers == t_name
        sf = sub_10.loc[tm]
        if sf.empty:
            continue
        r_t, tp_t, mfe_t, mae_t = _select_direction_arrays(sf, sub_10_b[tm], "taker")
        r_m, _, _, _            = _select_direction_arrays(sf, sub_10_b[tm], "maker")
        row = evaluate_returns(sf, r_t, tp_t, mfe_t, mae_t, t_name)
        row["maker_mean_r"] = round(float(r_m.mean()), 4)
        tier_rows.append(row)

    # Top-20 TreeSHAP features.
    if shap_folds > 0:
        sb = shap_b_acc / shap_folds
        sbr = shap_br_acc / shap_folds
    else:
        sb, sbr = shap_b_acc, shap_br_acc

    def _top_shap(arr: np.ndarray) -> list[dict]:
        order = np.argsort(arr)[::-1][:TOP_SHAP_K]
        return [{"feature": feature_cols[i], "mean_abs_shap": round(float(arr[i]), 5)} for i in order]

    report = {
        "oos_events"         : int(len(oos)),
        "feature_count"      : len(feature_cols),
        "baselines_by_cost"  : baselines,
        "reg_sweep_by_cost"  : reg_sweep,
        "cls_sweep_by_cost"  : cls_sweep,
        "per_fold_top10"     : per_fold_top10,
        "breakdown_top10"    : breakdown_top10,
        "balanced_dir_top10" : balanced_dir,
        "tier_breakdown"     : tier_rows,
        "shap_bounce_top20"  : _top_shap(sb),
        "shap_breakout_top20": _top_shap(sbr),
    }

    keep_pred_cols = [
        "symbol", "event_time", "entry_time", "side", "fold", "touch_count",
        "risk_pct", "label",
        "bounce_gross_r", "bounce_net_r_maker", "bounce_net_r_taker",
        "breakout_gross_r", "breakout_net_r_maker", "breakout_net_r_taker",
        "p_no_trade", "p_bounce", "p_breakout", "cls_best_action",
        "pred_r_bounce", "pred_r_breakout", "reg_best_r", "reg_best_action",
        "reg_q80_thr", "reg_q90_thr", "reg_q95_thr", "reg_q98_thr",
        "reg_trade_dir",
    ]
    return report, oos[keep_pred_cols]

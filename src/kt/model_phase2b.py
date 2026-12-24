# -*- coding: utf-8 -*-
"""
Author: Gemini (Gemini Neon)
Supervisor: Igor Polev

Phase 2b raw sharp-event diagnostics and walk-forward binary pure-outcome LightGBM
evaluation (trained ONLY on resolved TP-vs-SL outcomes, evaluated on ALL OOS events).
"""

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from kt.config import (
    LGBM_EARLY_STOPPING,
    LGBM_MAX_ROUNDS,
    LGBM_THREADS,
    P2B_COLSAMPLE,
    P2B_LEARNING_RATE,
    P2B_MAX_DEPTH,
    P2B_MIN_CHILD,
    P2B_NUM_LEAVES,
    P2B_REG_ALPHA,
    P2B_REG_LAMBDA,
    P2B_SUBSAMPLE,
    RANDOM_SEED,
    WALK_FORWARD_FOLDS,
)
from kt.evaluation import _select_direction_arrays, evaluate_returns, get_fold_masks

LOGGER = logging.getLogger(__name__)

TOP_SHAP_K    = 20
SHAP_MAX_ROWS = 10_000


def _p2b_lgb_params(seed: int) -> dict:
    return {
        "objective"         : "binary",
        "metric"            : "binary_logloss",
        "max_depth"         : P2B_MAX_DEPTH,
        "num_leaves"        : P2B_NUM_LEAVES,
        "min_child_samples" : P2B_MIN_CHILD,
        "learning_rate"     : P2B_LEARNING_RATE,
        "colsample_bytree"  : P2B_COLSAMPLE,
        "subsample"         : P2B_SUBSAMPLE,
        "subsample_freq"    : 1,
        "reg_alpha"         : P2B_REG_ALPHA,
        "reg_lambda"        : P2B_REG_LAMBDA,
        "n_jobs"            : LGBM_THREADS,
        "seed"              : seed,
        "verbose"           : -1,
    }


def _train_binary_head(
    X_tr      : np.ndarray,
    outcome_tr: np.ndarray,
    X_va      : np.ndarray,
    outcome_va: np.ndarray,
    seed      : int,
) -> lgb.Booster:
    tr_res = np.isin(outcome_tr, ["TP", "SL"])
    va_res = np.isin(outcome_va, ["TP", "SL"])
    d_tr   = lgb.Dataset(X_tr[tr_res], label=(outcome_tr[tr_res] == "TP").astype(np.int32))
    d_va   = lgb.Dataset(X_va[va_res], label=(outcome_va[va_res] == "TP").astype(np.int32), reference=d_tr)
    return lgb.train(
        _p2b_lgb_params(seed),
        d_tr,
        num_boost_round=LGBM_MAX_ROUNDS,
        valid_sets=[d_va],
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
    )


def train_and_evaluate_phase2b(
    df           : pd.DataFrame,
    random_df    : pd.DataFrame,
    feature_cols : list[str],
) -> tuple[dict, pd.DataFrame]:
    """Run raw sharp-event diagnostics and walk-forward pure-outcome LightGBM."""
    oos_parts: list[pd.DataFrame]    = []
    rd_oos_parts: list[pd.DataFrame] = []
    auc_b_list: list[float]          = []
    auc_br_list: list[float]         = []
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
            continue

        X_tr = df_tr[feature_cols].to_numpy(dtype=np.float32)
        X_va = df_va[feature_cols].to_numpy(dtype=np.float32)
        X_te = df_te[feature_cols].to_numpy(dtype=np.float32)

        clf_b = _train_binary_head(
            X_tr, df_tr["bounce_outcome"].to_numpy(),
            X_va, df_va["bounce_outcome"].to_numpy(),
            RANDOM_SEED + f_idx,
        )
        clf_br = _train_binary_head(
            X_tr, df_tr["breakout_outcome"].to_numpy(),
            X_va, df_va["breakout_outcome"].to_numpy(),
            RANDOM_SEED + 100 + f_idx,
        )

        pb_va, pbr_va = clf_b.predict(X_va), clf_br.predict(X_va)
        pb_te, pbr_te = clf_b.predict(X_te), clf_br.predict(X_te)

        # OOS AUC on resolved test rows only.
        ob_te  = df_te["bounce_outcome"].to_numpy()
        obr_te = df_te["breakout_outcome"].to_numpy()
        mb = np.isin(ob_te,  ["TP", "SL"])
        mr = np.isin(obr_te, ["TP", "SL"])
        auc_b  = float(roc_auc_score((ob_te[mb]  == "TP").astype(int), pb_te[mb]))  if mb.any() else float("nan")
        auc_br = float(roc_auc_score((obr_te[mr] == "TP").astype(int), pbr_te[mr])) if mr.any() else float("nan")
        auc_b_list.append(auc_b)
        auc_br_list.append(auc_br)

        best_p_va = np.maximum(pb_va, pbr_va)
        best_p_te = np.maximum(pb_te, pbr_te)
        for q_name, q_val in (("q80", 80.0), ("q90", 90.0), ("q95", 95.0), ("q98", 98.0)):
            df_te[f"p_{q_name}_thr"] = float(np.percentile(best_p_va, q_val))

        side_va = df_va["side"].to_numpy(dtype=np.int64)
        df_te["long_q90_thr"]  = float(np.percentile(np.where(side_va == -1, pb_va, pbr_va), 90.0))
        df_te["short_q90_thr"] = float(np.percentile(np.where(side_va ==  1, pb_va, pbr_va), 90.0))

        df_te["fold"]        = fold_name
        df_te["p_bounce"]    = pb_te
        df_te["p_breakout"]  = pbr_te
        df_te["best_p"]      = best_p_te
        df_te["best_action"] = np.where(pb_te >= pbr_te, 1, 2).astype(np.int8)
        df_te["p_long"]      = np.where(df_te["side"].to_numpy() == -1, pb_te, pbr_te)
        df_te["p_short"]     = np.where(df_te["side"].to_numpy() ==  1, pb_te, pbr_te)
        df_te["trade_dir"]   = np.where(
            df_te["best_action"].to_numpy() == 1,
            -df_te["side"].to_numpy(),
            df_te["side"].to_numpy(),
        ).astype(np.int8)
        oos_parts.append(df_te)

        _, _, rd_te_m = get_fold_masks(random_df, fold)
        rd_te = random_df.loc[rd_te_m].copy()
        if not rd_te.empty:
            rd_te["fold"] = fold_name
            rd_oos_parts.append(rd_te)

        rng = np.random.default_rng(RANDOM_SEED + f_idx)
        n_s = min(SHAP_MAX_ROWS, len(X_te))
        idx = rng.choice(len(X_te), size=n_s, replace=False)
        shap_b_acc  += np.mean(np.abs(clf_b.predict(X_te[idx],  pred_contrib=True)[:, :-1]), axis=0)
        shap_br_acc += np.mean(np.abs(clf_br.predict(X_te[idx], pred_contrib=True)[:, :-1]), axis=0)
        shap_folds  += 1

        LOGGER.info(
            "Fold %s | tr=%d va=%d te=%d | iter(b=%d, br=%d) | AUC(b=%.4f, br=%.4f)",
            fold_name, len(df_tr), len(df_va), len(df_te),
            clf_b.best_iteration, clf_br.best_iteration, auc_b, auc_br,
        )

    oos    = pd.concat(oos_parts, ignore_index=True)
    rd_oos = pd.concat(rd_oos_parts, ignore_index=True)

    # 1. Raw pre-ML sharp-event diagnostics (gross + maker + taker).
    rd_dir = -rd_oos["side"].to_numpy(dtype=np.int64)
    raw_by_cost: dict[str, list[dict]] = {}
    for cost in ("gross", "maker", "taker"):
        rows: list[dict] = []
        r, tp, mfe, mae = _select_direction_arrays(rd_oos, np.ones(len(rd_oos), dtype=bool), cost)
        rows.append(evaluate_returns(rd_oos, r, tp, mfe, mae, "random_all"))

        for d_name, d_val in (("random_LONG", 1), ("random_SHORT", -1)):
            sub = rd_oos.loc[rd_dir == d_val]
            r, tp, mfe, mae = _select_direction_arrays(sub, np.ones(len(sub), dtype=bool), cost)
            rows.append(evaluate_returns(sub, r, tp, mfe, mae, d_name))

        for et in ("SWING_SWEEP", "SWING_BREAK", "24H_SWEEP", "24H_BREAK"):
            sub = oos.loc[oos["event_type"] == et]
            if sub.empty:
                continue
            for act_name, is_b in (("bounce", True), ("breakout", False)):
                mask_b = np.full(len(sub), is_b, dtype=bool)
                r, tp, mfe, mae = _select_direction_arrays(sub, mask_b, cost)
                rows.append(evaluate_returns(sub, r, tp, mfe, mae, f"{et}_{act_name}"))
        raw_by_cost[cost] = rows

    # 2. Pure-outcome LightGBM threshold sweep.
    is_b_all = oos["best_action"].to_numpy() == 1
    ml_sweep: dict[str, list[dict]] = {}
    selectors = (
        ("top20%",  oos["best_p"] >= oos["p_q80_thr"]),
        ("top10%",  oos["best_p"] >= oos["p_q90_thr"]),
        ("top5%",   oos["best_p"] >= oos["p_q95_thr"]),
        ("top2%",   oos["best_p"] >= oos["p_q98_thr"]),
        ("p>=0.44", oos["best_p"] >= 0.44),
        ("p>=0.46", oos["best_p"] >= 0.46),
        ("p>=0.48", oos["best_p"] >= 0.48),
        ("p>=0.50", oos["best_p"] >= 0.50),
    )
    for cost in ("gross", "maker", "taker"):
        s_rows: list[dict] = []
        for s_name, sel in selectors:
            sel_np = sel.to_numpy()
            sub    = oos.loc[sel_np]
            if sub.empty:
                s_rows.append({"name": s_name, "n_trades": 0})
                continue
            r, tp, mfe, mae = _select_direction_arrays(sub, is_b_all[sel_np], cost)
            s_rows.append(evaluate_returns(sub, r, tp, mfe, mae, s_name))
        ml_sweep[cost] = s_rows

    # 3. Anti-drift breakdown on top10%.
    sel_10   = (oos["best_p"] >= oos["p_q90_thr"]).to_numpy()
    sub_10   = oos.loc[sel_10]
    sub_10_b = is_b_all[sel_10]

    per_fold_top10: list[dict] = []
    for f_name in [f[0] for f in WALK_FORWARD_FOLDS]:
        fm = (sub_10["fold"] == f_name).to_numpy()
        sf = sub_10.loc[fm]
        if sf.empty:
            continue
        r_t, tp_t, mfe_t, mae_t = _select_direction_arrays(sf, sub_10_b[fm], "taker")
        r_m, _, _, _            = _select_direction_arrays(sf, sub_10_b[fm], "maker")
        r_g, _, _, _            = _select_direction_arrays(sf, sub_10_b[fm], "gross")
        row = evaluate_returns(sf, r_t, tp_t, mfe_t, mae_t, f"{f_name}_top10")
        row["gross_mean_r"] = round(float(r_g.mean()), 4)
        row["maker_mean_r"] = round(float(r_m.mean()), 4)
        per_fold_top10.append(row)

    breakdown_top10: list[dict] = []
    for b_name, mask in (
        ("top10_bounce",   sub_10_b),
        ("top10_breakout", ~sub_10_b),
        ("top10_LONG",     sub_10["trade_dir"].to_numpy() == 1),
        ("top10_SHORT",    sub_10["trade_dir"].to_numpy() == -1),
        ("top10_SWING_SW", (sub_10["event_type"] == "SWING_SWEEP").to_numpy()),
        ("top10_SWING_BR", (sub_10["event_type"] == "SWING_BREAK").to_numpy()),
        ("top10_24H_SW",   (sub_10["event_type"] == "24H_SWEEP").to_numpy()),
        ("top10_24H_BR",   (sub_10["event_type"] == "24H_BREAK").to_numpy()),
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

    balanced_dir: list[dict] = []
    for name, sel, is_b in (
        ("indep_LONG_top10%",  oos["p_long"]  >= oos["long_q90_thr"],  oos["side"].to_numpy() == -1),
        ("indep_SHORT_top10%", oos["p_short"] >= oos["short_q90_thr"], oos["side"].to_numpy() ==  1),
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

    def _top_shap(arr: np.ndarray) -> list[dict]:
        order = np.argsort(arr)[::-1][:TOP_SHAP_K]
        return [{"feature": feature_cols[i], "mean_abs_shap": round(float(arr[i]), 5)} for i in order]

    sb  = shap_b_acc  / max(1, shap_folds)
    sbr = shap_br_acc / max(1, shap_folds)

    report = {
        "oos_events"         : int(len(oos)),
        "feature_count"      : len(feature_cols),
        "auc_bounce_mean"    : round(float(np.nanmean(auc_b_list)), 4),
        "auc_breakout_mean"  : round(float(np.nanmean(auc_br_list)), 4),
        "auc_bounce_folds"   : [round(x, 4) for x in auc_b_list],
        "auc_breakout_folds" : [round(x, 4) for x in auc_br_list],
        "raw_by_cost"        : raw_by_cost,
        "ml_sweep_by_cost"   : ml_sweep,
        "per_fold_top10"     : per_fold_top10,
        "breakdown_top10"    : breakdown_top10,
        "balanced_dir_top10" : balanced_dir,
        "shap_bounce_top20"  : _top_shap(sb),
        "shap_breakout_top20": _top_shap(sbr),
    }

    keep_cols = [
        "symbol", "event_time", "entry_time", "side", "event_type", "fold",
        "risk_pct", "bounce_outcome", "breakout_outcome",
        "bounce_gross_r", "bounce_net_r_maker", "bounce_net_r_taker",
        "breakout_gross_r", "breakout_net_r_maker", "breakout_net_r_taker",
        "p_bounce", "p_breakout", "best_p", "best_action", "trade_dir",
        "p_q80_thr", "p_q90_thr", "p_q95_thr", "p_q98_thr",
    ]
    return report, oos[keep_cols]

import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, classification_report

DATA = "dark-fleet-round2"


def fast_macro_f1(y_true, y_pred, n_cls):
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_cls)
    pred_cnt = np.bincount(y_pred, minlength=n_cls)
    true_cnt = np.bincount(y_true, minlength=n_cls)
    denom = pred_cnt + true_cnt
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def optimize_multipliers_fast(probs, y_true, n_iters=4, l2_reg=0.0):
    """Fast vectorized coordinate ascent for per-class log-multipliers maximizing Macro-F1."""
    n_cls = probs.shape[1]
    log_w = np.zeros(n_cls, dtype=np.float64)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    best_score = fast_macro_f1(y_true, log_p.argmax(axis=1), n_cls)
    grid = np.linspace(-2.5, 4.0, 131)

    for _ in range(n_iters):
        for c in range(n_cls):
            scores_other = log_p + log_w[None, :]
            scores_other[:, c] = -1e9
            max_other_val = scores_other.max(axis=1)
            max_other_cls = scores_other.argmax(axis=1)
            base_c = log_p[:, c]

            # Precompute baseline counts without class c
            true_cnt = np.bincount(y_true, minlength=n_cls)
            best_t = log_w[c]
            best_obj = best_score - l2_reg * (log_w ** 2).mean()
            for t in grid:
                preds = np.where(base_c + t > max_other_val, c, max_other_cls)
                tp = np.bincount(y_true[y_true == preds], minlength=n_cls)
                pc = np.bincount(preds, minlength=n_cls)
                sc = float((2.0 * tp / np.maximum(pc + true_cnt, 1)).mean())
                obj = sc - l2_reg * ((np.sum(log_w ** 2) - log_w[c] ** 2 + t ** 2) / n_cls)
                if obj > best_obj:
                    best_obj = obj
                    best_score = sc
                    best_t = t
            log_w[c] = best_t
    return log_w, fast_macro_f1(y_true, (log_p + log_w[None, :]).argmax(axis=1), n_cls)


def eval_nested_mult(probs, y_true, folds, l2_reg=0.0):
    n_cls = probs.shape[1]
    oof_preds = np.zeros(len(y_true), dtype=int)
    fold_lws = []
    for tr_idx, va_idx in folds:
        lw, _ = optimize_multipliers_fast(probs[tr_idx], y_true[tr_idx], n_iters=4, l2_reg=l2_reg)
        fold_lws.append(lw)
        oof_preds[va_idx] = (np.log(np.clip(probs[va_idx], 1e-12, 1.0)) + lw[None, :]).argmax(axis=1)
    return fast_macro_f1(y_true, oof_preds, n_cls), oof_preds, np.mean(fold_lws, axis=0)


def get_feature_cols(X_tr):
    ABS_DROP = {
        "ts_min", "ts_max", "lat_mean", "lon_mean", "lat_min", "lat_max",
        "lon_min", "lon_max", "first_lat", "first_lon", "last_lat", "last_lon",
        "enc_comp_id", "days_since_last_reg",
    }
    SEA_RAW_DROP = {
        "n_pings", "dt_med_min", "dt_p95_h", "dt_max_h", "pings_per_h",
        "sog_mean", "sog_std", "sog_min", "sog_p10", "sog_p25", "sog_p50", "sog_p75", "sog_p90", "sog_max",
        "sog_t1", "sog_t2", "sog_t3", "sog_first5", "sog_last5",
        "depth_mean", "depth_min", "depth_max", "shore_mean", "shore_min", "shore_max",
        "rssi_mean", "curr_mean", "wind_mean", "wave_mean",
    }
    return [c for c in X_tr.columns if c not in ABS_DROP and c not in SEA_RAW_DROP]


def main():
    t0 = time.time()
    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr = pd.read_parquet("cache/features_train.parquet")
    X_te = pd.read_parquet("cache/features_test.parquet")
    X_un = pd.read_parquet("cache/features_unlab.parquet")
    y_tr = labels.reindex(X_tr.index)

    feat_cols = get_feature_cols(X_tr)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    for c in cat_cols:
        cats = sorted(list(
            set(X_tr[c].astype(str).unique()) |
            set(X_te[c].astype(str).unique()) |
            set(X_un[c].astype(str).unique())
        ))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
        X_un[c] = pd.Categorical(X_un[c].astype(str), categories=cats)

    classes = sorted(y_tr.unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(cls_to_idx).values
    groups = X_tr["enc_comp_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(X_tr[feat_cols], y_int, groups))

    print(f"Training ensemble on {len(feat_cols)} features, {len(X_tr)} train, {len(X_te)} test, {len(X_un)} unlab", flush=True)

    # 1. LightGBM (Unweighted)
    oof_lgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=420, learning_rate=0.04, num_leaves=31,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=20, reg_alpha=0.5, reg_lambda=1.0,
            verbose=-1, random_state=42 + fold, n_jobs=8
        )
        m.fit(X_tr[feat_cols].iloc[tr], y_int[tr])
        oof_lgb[va] = m.predict_proba(X_tr[feat_cols].iloc[va])
        te_lgb += m.predict_proba(X_te[feat_cols]) / 5.0
        un_lgb += m.predict_proba(X_un[feat_cols]) / 5.0
        print(f"  [LGBM] fold {fold} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_lgb.npy", oof_lgb)
    np.save("cache/te_lgb.npy", te_lgb)
    np.save("cache/un_lgb.npy", un_lgb)
    f1_lgb_raw = fast_macro_f1(y_int, oof_lgb.argmax(axis=1), 18)
    f1_lgb_opt, _, _ = eval_nested_mult(oof_lgb, y_int, folds, l2_reg=0.001)
    print(f"[LGBM] argmax={f1_lgb_raw:.4f} | nested_opt={f1_lgb_opt:.4f}", flush=True)

    # 2. Noise-Cleaned LightGBM (downweight likely mislabeled samples using Stage-1 OOF)
    p_given = oof_lgb[np.arange(len(y_int)), y_int]
    oof_lgb_clean = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb_clean = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb_clean = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        w_tr = np.where(p_given[tr] < 0.025, 0.1, np.where(p_given[tr] < 0.06, 0.4, 1.0))
        m = lgb.LGBMClassifier(
            n_estimators=420, learning_rate=0.04, num_leaves=31,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=20, reg_alpha=0.5, reg_lambda=1.0,
            verbose=-1, random_state=142 + fold, n_jobs=8
        )
        m.fit(X_tr[feat_cols].iloc[tr], y_int[tr], sample_weight=w_tr)
        oof_lgb_clean[va] = m.predict_proba(X_tr[feat_cols].iloc[va])
        te_lgb_clean += m.predict_proba(X_te[feat_cols]) / 5.0
        un_lgb_clean += m.predict_proba(X_un[feat_cols]) / 5.0
        print(f"  [LGBM-Clean] fold {fold} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_lgb_clean.npy", oof_lgb_clean)
    np.save("cache/te_lgb_clean.npy", te_lgb_clean)
    np.save("cache/un_lgb_clean.npy", un_lgb_clean)
    f1_cl_raw = fast_macro_f1(y_int, oof_lgb_clean.argmax(axis=1), 18)
    f1_cl_opt, _, _ = eval_nested_mult(oof_lgb_clean, y_int, folds, l2_reg=0.001)
    print(f"[LGBM-Clean] argmax={f1_cl_raw:.4f} | nested_opt={f1_cl_opt:.4f}", flush=True)

    # 3. XGBoost
    oof_xgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_xgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_xgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = xgb.XGBClassifier(
            n_estimators=420, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=10,
            reg_alpha=0.5, reg_lambda=2.0, tree_method="hist",
            enable_categorical=True, random_state=42 + fold, n_jobs=8,
            eval_metric="mlogloss"
        )
        m.fit(X_tr[feat_cols].iloc[tr], y_int[tr])
        oof_xgb[va] = m.predict_proba(X_tr[feat_cols].iloc[va])
        te_xgb += m.predict_proba(X_te[feat_cols]) / 5.0
        un_xgb += m.predict_proba(X_un[feat_cols]) / 5.0
        print(f"  [XGB] fold {fold} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_xgb.npy", oof_xgb)
    np.save("cache/te_xgb.npy", te_xgb)
    np.save("cache/un_xgb.npy", un_xgb)
    f1_xgb_raw = fast_macro_f1(y_int, oof_xgb.argmax(axis=1), 18)
    f1_xgb_opt, _, _ = eval_nested_mult(oof_xgb, y_int, folds, l2_reg=0.001)
    print(f"[XGB] argmax={f1_xgb_raw:.4f} | nested_opt={f1_xgb_opt:.4f}", flush=True)

    # 4. CatBoost
    X_tr_cb = X_tr[feat_cols].copy()
    X_te_cb = X_te[feat_cols].copy()
    X_un_cb = X_un[feat_cols].copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)
        X_un_cb[c] = X_un_cb[c].astype(str)

    oof_cb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_cb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_cb = np.zeros((len(X_un), 18), dtype=np.float32)
    te_pool = Pool(X_te_cb, cat_features=cat_cols)
    un_pool = Pool(X_un_cb, cat_features=cat_cols)
    for fold, (tr, va) in enumerate(folds):
        cb = CatBoostClassifier(
            iterations=700, learning_rate=0.06, depth=6,
            l2_leaf_reg=5.0, random_seed=42 + fold,
            thread_count=8, verbose=0
        )
        cb.fit(X_tr_cb.iloc[tr], y_int[tr], cat_features=cat_cols)
        oof_cb[va] = cb.predict_proba(X_tr_cb.iloc[va])
        te_cb += cb.predict_proba(te_pool) / 5.0
        un_cb += cb.predict_proba(un_pool) / 5.0
        print(f"  [CatBoost] fold {fold} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_cb.npy", oof_cb)
    np.save("cache/te_cb.npy", te_cb)
    np.save("cache/un_cb.npy", un_cb)
    f1_cb_raw = fast_macro_f1(y_int, oof_cb.argmax(axis=1), 18)
    f1_cb_opt, _, _ = eval_nested_mult(oof_cb, y_int, folds, l2_reg=0.001)
    print(f"[CatBoost] argmax={f1_cb_raw:.4f} | nested_opt={f1_cb_opt:.4f}", flush=True)

    # 5. Blend evaluation
    oof_ens = 0.30 * oof_lgb + 0.25 * oof_lgb_clean + 0.25 * oof_xgb + 0.20 * oof_cb
    f1_ens_raw = fast_macro_f1(y_int, oof_ens.argmax(axis=1), 18)
    f1_ens_opt, ens_preds, mean_lw = eval_nested_mult(oof_ens, y_int, folds, l2_reg=0.001)
    print(f"\n=== [ENSEMBLE] argmax={f1_ens_raw:.4f} | nested_opt={f1_ens_opt:.4f} ===", flush=True)
    print(classification_report(y_int, ens_preds, target_names=classes, digits=4), flush=True)


if __name__ == "__main__":
    main()

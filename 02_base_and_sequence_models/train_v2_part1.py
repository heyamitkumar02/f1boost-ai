import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedGroupKFold
from train_models import fast_macro_f1, eval_nested_mult

DATA = "dark-fleet-round2"


def get_v2_feature_cols(X_tr):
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
        "enc_n_5km", "enc_total_bins",
    }
    return [c for c in X_tr.columns if c not in ABS_DROP and c not in SEA_RAW_DROP]


def main():
    t0 = time.time()
    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr = pd.read_parquet("cache/features_train_v2.parquet")
    X_te = pd.read_parquet("cache/features_test_v2.parquet")
    X_un = pd.read_parquet("cache/features_unlab_v2.parquet")
    y_tr = labels.reindex(X_tr.index)

    feat_cols = get_v2_feature_cols(X_tr)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    for c in cat_cols:
        cats = sorted(list(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)) | set(X_un[c].astype(str))))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
        X_un[c] = pd.Categorical(X_un[c].astype(str), categories=cats)

    classes = sorted(y_tr.unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(cls_to_idx).values
    groups = X_tr["enc_comp_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(X_tr[feat_cols], y_int, groups))

    # Noise weights from V1 unweighted LGBM OOF (or re-estimate)
    oof_lgb_v1 = np.load("cache/oof_lgb.npy")
    p_given = oof_lgb_v1[np.arange(len(y_int)), y_int]
    w_all = np.where(p_given < 0.025, 0.1, np.where(p_given < 0.06, 0.4, 1.0))

    print(f"V2 training on {len(feat_cols)} features...", flush=True)

    # 1. LGBM-V2 (2-seed average per fold for lower variance!)
    oof_lgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        for seed_off in (0, 1000):
            m = lgb.LGBMClassifier(
                n_estimators=700, learning_rate=0.045, num_leaves=27, max_depth=6,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
                min_child_samples=25, reg_alpha=1.0, reg_lambda=3.0,
                verbose=-1, random_state=42 + fold + seed_off, n_jobs=8
            )
            m.fit(
                X_tr[feat_cols].iloc[tr], y_int[tr], sample_weight=w_all[tr],
                eval_set=[(X_tr[feat_cols].iloc[va], y_int[va])],
                callbacks=[lgb.early_stopping(35, verbose=False)]
            )
            oof_lgb[va] += m.predict_proba(X_tr[feat_cols].iloc[va]) / 2.0
            te_lgb += m.predict_proba(X_te[feat_cols]) / 10.0
            un_lgb += m.predict_proba(X_un[feat_cols]) / 10.0
        print(f"  [LGBM-V2] fold {fold} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_lgb_v2.npy", oof_lgb)
    np.save("cache/te_lgb_v2.npy", te_lgb)
    np.save("cache/un_lgb_v2.npy", un_lgb)
    print(f"[LGBM-V2] nested_opt={eval_nested_mult(oof_lgb, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)

    # One-hot categoricals for XGB & CatBoost
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    num_cols = [c for c in feat_cols if c not in cat_cols]
    X_tr_mat = np.hstack([X_tr[num_cols].values.astype(np.float32), ohe.iloc[:len(X_tr)].values])
    X_te_mat = np.hstack([X_te[num_cols].values.astype(np.float32), ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values])
    X_un_mat = np.hstack([X_un[num_cols].values.astype(np.float32), ohe.iloc[len(X_tr)+len(X_te):].values])

    # 2. XGB-V2
    oof_xgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_xgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_xgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.65, min_child_weight=10,
            reg_alpha=0.8, reg_lambda=2.5, tree_method="hist", max_bin=128,
            random_state=42 + fold, n_jobs=8, eval_metric="mlogloss",
            early_stopping_rounds=35
        )
        m.fit(X_tr_mat[tr], y_int[tr], sample_weight=w_all[tr],
              eval_set=[(X_tr_mat[va], y_int[va])], verbose=False)
        oof_xgb[va] = m.predict_proba(X_tr_mat[va])
        te_xgb += m.predict_proba(X_te_mat) / 5.0
        un_xgb += m.predict_proba(X_un_mat) / 5.0
        print(f"  [XGB-V2] fold {fold} best_iter={m.best_iteration} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_xgb_v2.npy", oof_xgb)
    np.save("cache/te_xgb_v2.npy", te_xgb)
    np.save("cache/un_xgb_v2.npy", un_xgb)
    print(f"[XGB-V2] nested_opt={eval_nested_mult(oof_xgb, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)

    # 3. CatBoost-V2
    oof_cb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_cb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_cb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        cb = CatBoostClassifier(
            iterations=500, learning_rate=0.08, depth=5,
            l2_leaf_reg=6.0, random_seed=42 + fold,
            thread_count=8, verbose=0, early_stopping_rounds=35
        )
        tr_pool = Pool(X_tr_mat[tr], y_int[tr], weight=w_all[tr])
        va_pool = Pool(X_tr_mat[va], y_int[va])
        cb.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof_cb[va] = cb.predict_proba(X_tr_mat[va])
        te_cb += cb.predict_proba(X_te_mat) / 5.0
        un_cb += cb.predict_proba(X_un_mat) / 5.0
        print(f"  [CatBoost-V2] fold {fold} best_iter={cb.get_best_iteration()} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_cb_v2.npy", oof_cb)
    np.save("cache/te_cb_v2.npy", te_cb)
    np.save("cache/un_cb_v2.npy", un_cb)
    print(f"[CatBoost-V2] nested_opt={eval_nested_mult(oof_cb, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()

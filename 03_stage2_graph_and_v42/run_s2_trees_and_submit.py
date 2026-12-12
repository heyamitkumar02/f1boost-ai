import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss
from train_v4_stage2 import add_v4_graph_features, log_model_stats
from v4_utils import apply_v4_sweet_prep, eval_nested_mult_ultra, fast_macro_f1
import stack_and_submit_v4 as stacker

DATA = "dark-fleet-round2"


def main():
    t0 = time.time()
    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr_raw = pd.read_parquet("cache/features_train_v4.parquet")
    X_te_raw = pd.read_parquet("cache/features_test_v4.parquet")
    X_un_raw = pd.read_parquet("cache/features_unlab_v4.parquet")
    y_tr = labels.reindex(X_tr_raw.index)
    classes = sorted(y_tr.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(c2i).values
    groups = X_tr_raw["enc_comp_id"].values
    folds = list(StratifiedGroupKFold(n_splits=5).split(X_tr_raw, y_int, groups))

    # Load all 5 cached Stage-1 V4 models!
    oof_lgb = np.load("cache/oof_lgb_v4.npy"); te_lgb = np.load("cache/te_lgb_v4.npy"); un_lgb = np.load("cache/un_lgb_v4.npy")
    oof_et = np.load("cache/oof_et_v4.npy"); te_et = np.load("cache/te_et_v4.npy"); un_et = np.load("cache/un_et_v4.npy")
    oof_xgb = np.load("cache/oof_xgb_v4.npy"); te_xgb = np.load("cache/te_xgb_v4.npy"); un_xgb = np.load("cache/un_xgb_v4.npy")
    oof_cb = np.load("cache/oof_cb_v4.npy"); te_cb = np.load("cache/te_cb_v4.npy"); un_cb = np.load("cache/un_cb_v4.npy")
    oof_mlp = np.load("cache/oof_mlp_v4.npy"); te_mlp = np.load("cache/te_mlp_v4.npy"); un_mlp = np.load("cache/un_mlp_v4.npy")

    w_s1 = (0.12, 0.28, 0.30, 0.08, 0.22)
    oof_s1 = w_s1[0]*oof_lgb + w_s1[1]*oof_et + w_s1[2]*oof_xgb + w_s1[3]*oof_cb + w_s1[4]*oof_mlp
    te_s1 = w_s1[0]*te_lgb + w_s1[1]*te_et + w_s1[2]*te_xgb + w_s1[3]*te_cb + w_s1[4]*te_mlp
    un_s1 = w_s1[0]*un_lgb + w_s1[1]*un_et + w_s1[2]*un_xgb + w_s1[3]*un_cb + w_s1[4]*un_mlp
    log_model_stats("S1-5MOD-V4", oof_s1, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # Clean V4 features + 1-hop graph propagation (NO BB pseudo-labels!)
    X_tr = apply_v4_sweet_prep(X_tr_raw)
    X_bb_raw = pd.concat([X_te_raw, X_un_raw], axis=0)
    X_bb = apply_v4_sweet_prep(X_bb_raw)

    p_g2 = oof_s1[np.arange(len(y_int)), y_int]
    w_s2 = np.where(p_g2 < 0.02, 0.03, np.where(p_g2 < 0.06, 0.30, 1.0)).astype(np.float32)

    oof_df = pd.DataFrame(oof_s1, index=X_tr_raw.index, columns=classes)
    bb_df = pd.DataFrame(np.vstack([te_s1, un_s1]), index=X_bb_raw.index, columns=classes)
    X_tr2 = add_v4_graph_features(X_tr, X_tr_raw, oof_df, classes)
    X_bb2 = add_v4_graph_features(X_bb, X_bb_raw, bb_df, classes)
    X_te2 = X_bb2.loc[X_te_raw.index].copy()
    X_un2 = X_bb2.loc[X_un_raw.index].copy()

    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    for c in cat_cols:
        cats = sorted(list(set(X_tr2[c].astype(str)) | set(X_te2[c].astype(str)) | set(X_un2[c].astype(str))))
        X_tr2[c] = pd.Categorical(X_tr2[c].astype(str), categories=cats)
        X_te2[c] = pd.Categorical(X_te2[c].astype(str), categories=cats)
        X_un2[c] = pd.Categorical(X_un2[c].astype(str), categories=cats)
    num_cols2 = [c for c in X_tr2.columns if c not in cat_cols]

    # S2-LGBM-V4
    oof_lgb2 = np.zeros((len(X_tr2), 18), dtype=np.float32)
    te_lgb2 = np.zeros((len(X_te2), 18), dtype=np.float32)
    un_lgb2 = np.zeros((len(X_un2), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=550, learning_rate=0.06, num_leaves=28, max_depth=6,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.58,
            min_child_samples=4, reg_alpha=0.15, reg_lambda=0.45,
            verbose=-1, random_state=300 + fold, n_jobs=8
        )
        m.fit(X_tr2.iloc[tr], y_int[tr], sample_weight=w_s2[tr],
              eval_set=[(X_tr2.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(25, verbose=False)])
        oof_lgb2[va] = m.predict_proba(X_tr2.iloc[va])
        te_lgb2 += m.predict_proba(X_te2) / 5.0
        un_lgb2 += m.predict_proba(X_un2) / 5.0
    np.save("cache/oof_s2_lgb_v4.npy", oof_lgb2); np.save("cache/te_s2_lgb_v4.npy", te_lgb2); np.save("cache/un_s2_lgb_v4.npy", un_lgb2)
    log_model_stats("S2-LGBM-V4", oof_lgb2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # S2-ET-V4
    oof_et2 = np.zeros((len(X_tr2), 18), dtype=np.float32)
    te_et2 = np.zeros((len(X_te2), 18), dtype=np.float32)
    un_et2 = np.zeros((len(X_un2), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=650, learning_rate=0.06, num_leaves=36, max_depth=7,
            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6,
            verbose=-1, random_state=350 + fold, n_jobs=8
        )
        m.fit(X_tr2.iloc[tr], y_int[tr], sample_weight=w_s2[tr],
              eval_set=[(X_tr2.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(28, verbose=False)])
        oof_et2[va] = m.predict_proba(X_tr2.iloc[va])
        te_et2 += m.predict_proba(X_te2) / 5.0
        un_et2 += m.predict_proba(X_un2) / 5.0
    np.save("cache/oof_s2_et_v4.npy", oof_et2); np.save("cache/te_s2_et_v4.npy", te_et2); np.save("cache/un_s2_et_v4.npy", un_et2)
    log_model_stats("S2-ET-V4", oof_et2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # S2-XGB-V4 (fast 1-seed!)
    all_cat2 = pd.concat([X_tr2[cat_cols].astype(str), X_te2[cat_cols].astype(str), X_un2[cat_cols].astype(str)], axis=0)
    ohe2 = pd.get_dummies(all_cat2, drop_first=False, dtype=np.float32)
    X2_tr_m = np.hstack([X_tr2[num_cols2].values.astype(np.float32), ohe2.iloc[:len(X_tr2)].values])
    X2_te_m = np.hstack([X_te2[num_cols2].values.astype(np.float32), ohe2.iloc[len(X_tr2):len(X_tr2)+len(X_te2)].values])
    X2_un_m = np.hstack([X_un2[num_cols2].values.astype(np.float32), ohe2.iloc[len(X_tr2)+len(X_te2):].values])

    oof_xgb2 = np.zeros((len(X_tr2), 18), dtype=np.float32)
    te_xgb2 = np.zeros((len(X_te2), 18), dtype=np.float32)
    un_xgb2 = np.zeros((len(X_un2), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = xgb.XGBClassifier(
            n_estimators=420, learning_rate=0.065, max_depth=5,
            subsample=0.8, colsample_bytree=0.58, min_child_weight=0.15,
            reg_alpha=0.15, reg_lambda=0.6, tree_method="hist", max_bin=128,
            random_state=301 + fold, n_jobs=8, eval_metric="mlogloss",
            early_stopping_rounds=25
        )
        m.fit(X2_tr_m[tr], y_int[tr], sample_weight=w_s2[tr],
              eval_set=[(X2_tr_m[va], y_int[va])], verbose=False)
        oof_xgb2[va] = m.predict_proba(X2_tr_m[va])
        te_xgb2 += m.predict_proba(X2_te_m) / 5.0
        un_xgb2 += m.predict_proba(X2_un_m) / 5.0
    np.save("cache/oof_s2_xgb_v4.npy", oof_xgb2); np.save("cache/te_s2_xgb_v4.npy", te_xgb2); np.save("cache/un_s2_xgb_v4.npy", un_xgb2)
    log_model_stats("S2-XGB-V4", oof_xgb2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    print(f"\nRunning stack_and_submit_v4 at {time.time()-t0:.1f}s...", flush=True)
    stacker.main()


if __name__ == "__main__":
    main()

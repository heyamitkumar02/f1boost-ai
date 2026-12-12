import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from train_mlp import TabResNet
from v4_utils import apply_v4_sweet_prep, eval_nested_mult_ultra, fast_macro_f1

DATA = "dark-fleet-round2"


def log_model_stats(name, oof, y_int, folds, X_tr_raw, y_tr, classes, t0):
    f1_raw = fast_macro_f1(y_int, oof.argmax(axis=1), 18)
    f1_opt, _, _ = eval_nested_mult_ultra(oof, y_int, folds, l2_reg=0.001)
    ll = log_loss(y_int, np.clip(oof, 1e-6, 1.0))
    p_id = oof[X_tr_raw["n_dim_chg"] > 0, classes.index("identity_swap")].mean()
    p_spk = oof[X_tr_raw["n_spike_jumps"] > 0, classes.index("gps_spoofing")].mean()
    p_rsc = oof[(X_tr_raw["frac_ns2"] > 0) & (y_tr == "rescue_assist"), classes.index("rescue_assist")].mean()
    print(f"  [{name:14s}] argmax={f1_raw:.4f} | nested_F1={f1_opt:.4f} | ll={ll:.4f} | "
          f"P(id|dim)={p_id:.3f} P(spk|spk)={p_spk:.3f} P(rsc|ns2)={p_rsc:.3f} ({time.time()-t0:.1f}s)", flush=True)
    return f1_opt


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(8)

    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr_raw = pd.read_parquet("cache/features_train_v4.parquet")
    X_te_raw = pd.read_parquet("cache/features_test_v4.parquet")
    X_un_raw = pd.read_parquet("cache/features_unlab_v4.parquet")
    y_tr = labels.reindex(X_tr_raw.index)

    X_tr = apply_v4_sweet_prep(X_tr_raw)
    X_bb = apply_v4_sweet_prep(pd.concat([X_te_raw, X_un_raw], axis=0))
    X_te = X_bb.loc[X_te_raw.index].copy()
    X_un = X_bb.loc[X_un_raw.index].copy()

    feat_cols = list(X_tr.columns)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    num_cols = [c for c in feat_cols if c not in cat_cols]
    print(f"V4 Stage-1 Training on {len(feat_cols)} clean sea-invariant features ({len(num_cols)} num)...", flush=True)

    for c in cat_cols:
        cats = sorted(list(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)) | set(X_un[c].astype(str))))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
        X_un[c] = pd.Categorical(X_un[c].astype(str), categories=cats)

    classes = sorted(y_tr.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(c2i).values
    groups = X_tr_raw["enc_comp_id"].values
    folds = list(StratifiedGroupKFold(n_splits=5).split(X_tr, y_int, groups))

    # Clean sample weights from V3 blend INCLUDING TabMLP so rare identity_swap rows keep weight=1.0!
    oof_v3_clean = 0.20 * np.load("cache/oof_lgb_v3.npy") + 0.35 * np.load("cache/oof_xgb_v3.npy") + 0.45 * np.load("cache/oof_mlp_v3.npy")
    p_given = oof_v3_clean[np.arange(len(y_int)), y_int]
    w_clean = np.where(p_given < 0.02, 0.05, np.where(p_given < 0.06, 0.35, 1.0)).astype(np.float32)

    eff_cnt = np.bincount(y_int, weights=w_clean, minlength=18)
    cls_boost_25 = np.clip((eff_cnt.max() / np.maximum(eff_cnt, 1.0)) ** 0.25, 1.0, 5.5)
    w_boost = (w_clean * cls_boost_25[y_int]).astype(np.float32)

    # 1. LGBM-V4 (boosted rare splits, low reg_lambda so 8-row leaves converge!)
    oof_lgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.042, num_leaves=28, max_depth=6,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            min_child_samples=4, reg_alpha=0.15, reg_lambda=0.45,
            verbose=-1, random_state=42 + fold, n_jobs=8
        )
        m.fit(X_tr.iloc[tr], y_int[tr], sample_weight=w_boost[tr],
              eval_set=[(X_tr.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(35, verbose=False)])
        oof_lgb[va] = m.predict_proba(X_tr.iloc[va])
        te_lgb += m.predict_proba(X_te) / 5.0
        un_lgb += m.predict_proba(X_un) / 5.0
    np.save("cache/oof_lgb_v4.npy", oof_lgb)
    np.save("cache/te_lgb_v4.npy", te_lgb)
    np.save("cache/un_lgb_v4.npy", un_lgb)
    log_model_stats("LGBM-V4", oof_lgb, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 2. LGBM-ExtraTrees-V4 (unboosted calibrated + randomized extra_trees splits!)
    oof_lgb_et = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb_et = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb_et = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=950, learning_rate=0.042, num_leaves=36, max_depth=7,
            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6,
            verbose=-1, random_state=100 + fold, n_jobs=8
        )
        m.fit(X_tr.iloc[tr], y_int[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_lgb_et[va] = m.predict_proba(X_tr.iloc[va])
        te_lgb_et += m.predict_proba(X_te) / 5.0
        un_lgb_et += m.predict_proba(X_un) / 5.0
    np.save("cache/oof_et_v4.npy", oof_lgb_et)
    np.save("cache/te_et_v4.npy", te_lgb_et)
    np.save("cache/un_et_v4.npy", un_lgb_et)
    log_model_stats("LGBM-ET-V4", oof_lgb_et, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # OHE matrix for XGB & TabResNet
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr)].values
    ohe_te = ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values
    ohe_un = ohe.iloc[len(X_tr)+len(X_te):].values

    X_tr_mat = np.hstack([X_tr[num_cols].values.astype(np.float32), ohe_tr])
    X_te_mat = np.hstack([X_te[num_cols].values.astype(np.float32), ohe_te])
    X_un_mat = np.hstack([X_un[num_cols].values.astype(np.float32), ohe_un])

    # 3. XGBoost-V4 (2-seed depth 5 + depth 6 blend, min_child_weight=0.15, low reg!)
    oof_xgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_xgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_xgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for seed_idx, (seed, depth, sw_cur) in enumerate([(42, 5, w_boost), (777, 6, w_clean)]):
        for fold, (tr, va) in enumerate(folds):
            m = xgb.XGBClassifier(
                n_estimators=650, learning_rate=0.045, max_depth=depth,
                subsample=0.8, colsample_bytree=0.58, min_child_weight=0.15,
                reg_alpha=0.15, reg_lambda=0.6, tree_method="hist", max_bin=128,
                random_state=seed + fold, n_jobs=8, eval_metric="mlogloss",
                early_stopping_rounds=35
            )
            m.fit(X_tr_mat[tr], y_int[tr], sample_weight=sw_cur[tr],
                  eval_set=[(X_tr_mat[va], y_int[va])], verbose=False)
            oof_xgb[va] += m.predict_proba(X_tr_mat[va]) * 0.5
            te_xgb += m.predict_proba(X_te_mat) / 10.0
            un_xgb += m.predict_proba(X_un_mat) / 10.0
    np.save("cache/oof_xgb_v4.npy", oof_xgb)
    np.save("cache/te_xgb_v4.npy", te_xgb)
    np.save("cache/un_xgb_v4.npy", un_xgb)
    log_model_stats("XGB-V4-2seed", oof_xgb, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 4. CatBoost-V4 (native categoricals + oblivious trees, l2=1.5)
    X_tr_cb = X_tr.copy(); X_te_cb = X_te.copy(); X_un_cb = X_un.copy()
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
        tr_pool = Pool(X_tr_cb.iloc[tr], y_int[tr], cat_features=cat_cols, weight=w_clean[tr])
        va_pool = Pool(X_tr_cb.iloc[va], y_int[va], cat_features=cat_cols)
        cb = CatBoostClassifier(
            iterations=1050, learning_rate=0.065, depth=6,
            l2_leaf_reg=1.5, min_data_in_leaf=4,
            random_seed=42 + fold, thread_count=8, verbose=0, early_stopping_rounds=45
        )
        cb.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof_cb[va] = cb.predict_proba(va_pool)
        te_cb += cb.predict_proba(te_pool) / 5.0
        un_cb += cb.predict_proba(un_pool) / 5.0
    np.save("cache/oof_cb_v4.npy", oof_cb)
    np.save("cache/te_cb_v4.npy", te_cb)
    np.save("cache/un_cb_v4.npy", un_cb)
    log_model_stats("CatBoost-V4", oof_cb, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 5. TabResNet-V4 (2-seed PyTorch TabResNet WITH clean sample_weight w_clean!)
    X_num_tr = X_tr[num_cols].astype(np.float32).copy()
    X_num_te = X_te[num_cols].astype(np.float32).copy()
    X_num_un = X_un[num_cols].astype(np.float32).copy()
    skew_cols = [
        "n_step_err_gt15", "n_spike_12", "step_err_at_dim_max", "max_consec_mpa_h",
        "sog_t1_over_t3", "sog_t3_over_t1", "sog_first5_over_last5",
        "owner_fleet_size", "pc_dur_mean", "pc_dur_max", "n_pc", "n_reg",
        "interp_min_d", "interp_min_d_off", "interp_dur_1km_h", "interp_dur_2km_h",
        "interp_off_dur_15km_h", "interp_off_slow_2km_h",
        "interp_min_d_reefer", "interp_dur_reefer_2km_h", "interp_min_d_bunker",
        "interp_dur_bunker_2km_h", "interp_min_d_tug", "interp_dur_tug_3km_h",
        "interp_min_d_tanker_slow", "interp_min_d_ns2", "sanc_tanker_score", "drift_signal_v4",
    ]
    for c in skew_cols:
        if c in X_num_tr.columns:
            for df_n in (X_num_tr, X_num_te, X_num_un):
                v = df_n[c].values
                df_n[c] = np.where(np.isnan(v), np.nan, np.sign(v) * np.log1p(np.abs(v)))

    oof_mlp = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_mlp = np.zeros((len(X_te), 18), dtype=np.float32)
    un_mlp = np.zeros((len(X_un), 18), dtype=np.float32)
    for seed_idx, seed in enumerate([42, 2026]):
        torch.manual_seed(seed)
        np.random.seed(seed)
        for fold, (tr, va) in enumerate(folds):
            med = X_num_tr.iloc[tr].median().fillna(0.0)
            scaler = StandardScaler()
            tr_sc = np.clip(scaler.fit_transform(X_num_tr.iloc[tr].fillna(med).values), -8.0, 8.0)
            va_sc = np.clip(scaler.transform(X_num_tr.iloc[va].fillna(med).values), -8.0, 8.0)
            te_sc = np.clip(scaler.transform(X_num_te.fillna(med).values), -8.0, 8.0)
            un_sc = np.clip(scaler.transform(X_num_un.fillna(med).values), -8.0, 8.0)

            X_f_tr = np.hstack([tr_sc, ohe_tr[tr]]).astype(np.float32)
            X_f_va = np.hstack([va_sc, ohe_tr[va]]).astype(np.float32)
            X_f_te = np.hstack([te_sc, ohe_te]).astype(np.float32)
            X_f_un = np.hstack([un_sc, ohe_un]).astype(np.float32)

            tr_ds = TensorDataset(torch.from_numpy(X_f_tr), torch.from_numpy(y_int[tr]).long(), torch.from_numpy(w_clean[tr]))
            tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True, drop_last=True)

            model = TabResNet(X_f_tr.shape[1], n_cls=18, hidden=256, dropout=0.25)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
            epochs = 24
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)

            best_loss, best_probs, best_state = 1e9, None, None
            va_x, va_y = torch.from_numpy(X_f_va), torch.from_numpy(y_int[va]).long()
            va_w = torch.from_numpy(w_clean[va])
            for _ in range(epochs):
                model.train()
                for bx, by, bw in tr_dl:
                    opt.zero_grad()
                    loss = (crit(model(bx), by) * bw).mean()
                    loss.backward()
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    logits = model(va_x)
                    vloss = (nn.CrossEntropyLoss(reduction="none")(logits, va_y) * va_w).mean().item()
                    if vloss < best_loss:
                        best_loss = vloss
                        best_probs = torch.softmax(logits, dim=1).numpy()
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}

            oof_mlp[va] += best_probs * 0.5
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                te_mlp += torch.softmax(model(torch.from_numpy(X_f_te)), dim=1).numpy() / 10.0
                un_mlp += torch.softmax(model(torch.from_numpy(X_f_un)), dim=1).numpy() / 10.0
    np.save("cache/oof_mlp_v4.npy", oof_mlp)
    np.save("cache/te_mlp_v4.npy", te_mlp)
    np.save("cache/un_mlp_v4.npy", un_mlp)
    log_model_stats("TabResNet-V4", oof_mlp, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # Blend summary
    oof_s1 = 0.22 * oof_lgb + 0.13 * oof_lgb_et + 0.30 * oof_xgb + 0.15 * oof_cb + 0.20 * oof_mlp
    log_model_stats("STAGE1-V4-ENS", oof_s1, y_int, folds, X_tr_raw, y_tr, classes, t0)


if __name__ == "__main__":
    main()

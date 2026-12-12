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


def add_v4_graph_features(X_df, X_raw, prob_df, classes):
    """Strict 1-hop graph propagation over BOTH best_interp_partner (<4.5km) and best_tight_partner (<1.5km)."""
    out = X_df.copy()
    idx_map = {s: i for i, s in enumerate(prob_df.index)}
    P = prob_df.values
    raw_idx_map = {s: i for i, s in enumerate(X_raw.index)}

    focus_cls = ["rescue_assist", "drifting_breakdown", "catch_transshipment", "fuel_transfer",
                 "at_anchor", "rendezvous_wait", "trawling", "longlining", "purse_seining"]

    new_cols = {}
    for prefix, col_name in [("ip_", "best_interp_partner"), ("tp_", "best_tight_partner")]:
        partners = X_raw[col_name].values
        has_p = (partners != "NONE")
        new_cols[f"{prefix}has_partner"] = has_p.astype(np.int8)
        p_idx = np.array([idx_map.get(p, -1) for p in partners], dtype=np.int32)
        valid = p_idx >= 0
        for c in focus_cls:
            ci = classes.index(c)
            arr = np.zeros(len(out), dtype=np.float32)
            arr[valid] = P[p_idx[valid], ci]
            new_cols[f"{prefix}p_{c}"] = arr

        # Partner physical state (sea-invariant!)
        rx_idx = np.array([raw_idx_map.get(p, -1) for p in partners], dtype=np.int32)
        vx = rx_idx >= 0
        for phys in ["frac_ns2", "n_draught_chg", "has_lic", "sog_mean_vt_pct", "is_foc_all"]:
            vals = X_raw[phys].values.astype(np.float32)
            arr = np.zeros(len(out), dtype=np.float32)
            arr[vx] = vals[rx_idx[vx]]
            new_cols[f"{prefix}{phys}"] = arr
        vts = X_raw["vessel_type"].astype(str).values
        for vt in ["reefer", "bunker", "tug", "tanker", "fishing"]:
            arr = np.zeros(len(out), dtype=np.int8)
            arr[vx] = (vts[rx_idx[vx]] == vt).astype(np.int8)
            new_cols[f"{prefix}is_{vt}"] = arr

    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def log_model_stats(name, oof, y_int, folds, X_tr_raw, y_tr, classes, t0):
    f1_raw = fast_macro_f1(y_int, oof.argmax(axis=1), 18)
    f1_opt, _, _ = eval_nested_mult_ultra(oof, y_int, folds, l2_reg=0.001)
    ll = log_loss(y_int, np.clip(oof, 1e-6, 1.0))
    p_id = oof[X_tr_raw["n_dim_chg"] > 0, classes.index("identity_swap")].mean()
    p_spk = oof[X_tr_raw["n_spike_jumps"] > 0, classes.index("gps_spoofing")].mean()
    p_rsc = oof[(X_tr_raw["frac_ns2"] > 0) & (y_tr == "rescue_assist"), classes.index("rescue_assist")].mean()
    print(f"  [{name:15s}] argmax={f1_raw:.4f} | nested_F1={f1_opt:.4f} | ll={ll:.4f} | "
          f"P(id|dim)={p_id:.3f} P(spk|spk)={p_spk:.3f} P(rsc|ns2)={p_rsc:.3f} ({time.time()-t0:.1f}s)", flush=True)


def main():
    t0 = time.time()
    torch.manual_seed(123)
    np.random.seed(123)
    torch.set_num_threads(8)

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

    # Load all Stage-1 V4 models (INCLUDING SeqCNN-V4!)
    w_s1 = (0.20, 0.12, 0.25, 0.15, 0.16, 0.12)
    models_s1 = ["lgb_v4", "et_v4", "xgb_v4", "cb_v4", "mlp_v4", "seq_v4"]
    oof_s1 = sum(w * np.load(f"cache/oof_{m}.npy") for w, m in zip(w_s1, models_s1))
    te_s1 = sum(w * np.load(f"cache/te_{m}.npy") for w, m in zip(w_s1, models_s1))
    un_s1 = sum(w * np.load(f"cache/un_{m}.npy") for w, m in zip(w_s1, models_s1))
    log_model_stats("S1-6MODEL-MIX", oof_s1, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 2nd-stage improved noise weights from Stage-1 6-model OOF
    p_given = oof_s1[np.arange(len(y_int)), y_int]
    w_clean = np.where(p_given < 0.02, 0.03, np.where(p_given < 0.06, 0.30, 1.0)).astype(np.float32)
    eff_cnt = np.bincount(y_int, weights=w_clean, minlength=18)
    cls_boost = np.clip((eff_cnt.max() / np.maximum(eff_cnt, 1.0)) ** 0.25, 1.0, 5.5)
    w_boost = (w_clean * cls_boost[y_int]).astype(np.float32)

    # Build sea-invariant V4 features + 1-hop graph propagation (NO BB pseudo-labeling!)
    X_tr = apply_v4_sweet_prep(X_tr_raw)
    X_bb_raw = pd.concat([X_te_raw, X_un_raw], axis=0)
    X_bb = apply_v4_sweet_prep(X_bb_raw)

    oof_df = pd.DataFrame(oof_s1, index=X_tr_raw.index, columns=classes)
    bb_df = pd.DataFrame(np.vstack([te_s1, un_s1]), index=X_bb_raw.index, columns=classes)

    X_tr = add_v4_graph_features(X_tr, X_tr_raw, oof_df, classes)
    X_bb = add_v4_graph_features(X_bb, X_bb_raw, bb_df, classes)
    X_te = X_bb.loc[X_te_raw.index].copy()
    X_un = X_bb.loc[X_un_raw.index].copy()

    feat_cols = list(X_tr.columns)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    num_cols = [c for c in feat_cols if c not in cat_cols]
    print(f"Stage-2 V4 clean feature count: {len(feat_cols)} (with 1-hop encounter graph)", flush=True)

    for c in cat_cols:
        cats = sorted(list(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)) | set(X_un[c].astype(str))))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
        X_un[c] = pd.Categorical(X_un[c].astype(str), categories=cats)

    # 1. Stage-2 LGBM (fast lr=0.06, early stopping=25)
    oof_lgb2 = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb2 = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb2 = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=550, learning_rate=0.06, num_leaves=28, max_depth=6,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.58,
            min_child_samples=4, reg_alpha=0.15, reg_lambda=0.45,
            verbose=-1, random_state=300 + fold, n_jobs=8
        )
        m.fit(X_tr.iloc[tr], y_int[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(25, verbose=False)])
        oof_lgb2[va] = m.predict_proba(X_tr.iloc[va])
        te_lgb2 += m.predict_proba(X_te) / 5.0
        un_lgb2 += m.predict_proba(X_un) / 5.0
    np.save("cache/oof_s2_lgb_v4.npy", oof_lgb2)
    np.save("cache/te_s2_lgb_v4.npy", te_lgb2)
    np.save("cache/un_s2_lgb_v4.npy", un_lgb2)
    log_model_stats("S2-LGBM-V4", oof_lgb2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # Also add S2-LGBM-ExtraTrees-V4 (extra_trees=True + w_clean, fast lr=0.06)
    oof_et2 = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_et2 = np.zeros((len(X_te), 18), dtype=np.float32)
    un_et2 = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=650, learning_rate=0.06, num_leaves=36, max_depth=7,
            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6,
            verbose=-1, random_state=350 + fold, n_jobs=8
        )
        m.fit(X_tr.iloc[tr], y_int[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr.iloc[va], y_int[va])], callbacks=[lgb.early_stopping(28, verbose=False)])
        oof_et2[va] = m.predict_proba(X_tr.iloc[va])
        te_et2 += m.predict_proba(X_te) / 5.0
        un_et2 += m.predict_proba(X_un) / 5.0
    np.save("cache/oof_s2_et_v4.npy", oof_et2)
    np.save("cache/te_s2_et_v4.npy", te_et2)
    np.save("cache/un_s2_et_v4.npy", un_et2)
    log_model_stats("S2-ET-V4", oof_et2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 2. Stage-2 XGBoost (fast 1-seed lr=0.06, early_stopping=25)
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr)].values
    ohe_te = ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values
    ohe_un = ohe.iloc[len(X_tr)+len(X_te):].values

    X_tr_mat = np.hstack([X_tr[num_cols].values.astype(np.float32), ohe_tr])
    X_te_mat = np.hstack([X_te[num_cols].values.astype(np.float32), ohe_te])
    X_un_mat = np.hstack([X_un[num_cols].values.astype(np.float32), ohe_un])

    oof_xgb2 = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_xgb2 = np.zeros((len(X_te), 18), dtype=np.float32)
    un_xgb2 = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = xgb.XGBClassifier(
            n_estimators=450, learning_rate=0.06, max_depth=5,
            subsample=0.8, colsample_bytree=0.58, min_child_weight=0.15,
            reg_alpha=0.15, reg_lambda=0.6, tree_method="hist", max_bin=128,
            random_state=301 + fold, n_jobs=8, eval_metric="mlogloss",
            early_stopping_rounds=25
        )
        m.fit(X_tr_mat[tr], y_int[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr_mat[va], y_int[va])], verbose=False)
        oof_xgb2[va] = m.predict_proba(X_tr_mat[va])
        te_xgb2 += m.predict_proba(X_te_mat) / 5.0
        un_xgb2 += m.predict_proba(X_un_mat) / 5.0
    np.save("cache/oof_s2_xgb_v4.npy", oof_xgb2)
    np.save("cache/te_s2_xgb_v4.npy", te_xgb2)
    np.save("cache/un_s2_xgb_v4.npy", un_xgb2)
    log_model_stats("S2-XGB-V4", oof_xgb2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    # 3. Skip slow Stage-2 CatBoost on CPU (already have Stage-1 CatBoost-V4); use S2-TabResNet fast 1-seed!
    X_num_tr = X_tr[num_cols].astype(np.float32).copy()
    X_num_te = X_te[num_cols].astype(np.float32).copy()
    X_num_un = X_un[num_cols].astype(np.float32).copy()
    skew_cols = [c for c in X_num_tr.columns if ("interp_" in c or "step_err" in c or "n_spike" in c or "fleet" in c or "pc_dur" in c or "over_" in c or "mpa_h" in c or "sanc_" in c or "drift_" in c)]
    for c in skew_cols:
        for df_n in (X_num_tr, X_num_te, X_num_un):
            v = df_n[c].values
            df_n[c] = np.where(np.isnan(v), np.nan, np.sign(v) * np.log1p(np.abs(v)))
    oof_mlp2 = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_mlp2 = np.zeros((len(X_te), 18), dtype=np.float32)
    un_mlp2 = np.zeros((len(X_un), 18), dtype=np.float32)
    torch.manual_seed(301)
    np.random.seed(301)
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
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-4)
        epochs = 18
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)
        va_x, va_y, va_w = torch.from_numpy(X_f_va), torch.from_numpy(y_int[va]).long(), torch.from_numpy(w_clean[va])
        best_loss, best_probs, best_state = 1e9, None, None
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
        oof_mlp2[va] = best_probs
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_mlp2 += torch.softmax(model(torch.from_numpy(X_f_te)), dim=1).numpy() / 5.0
            un_mlp2 += torch.softmax(model(torch.from_numpy(X_f_un)), dim=1).numpy() / 5.0
    np.save("cache/oof_s2_mlp_v4.npy", oof_mlp2)
    np.save("cache/te_s2_mlp_v4.npy", te_mlp2)
    np.save("cache/un_s2_mlp_v4.npy", un_mlp2)
    log_model_stats("S2-MLP-V4", oof_mlp2, y_int, folds, X_tr_raw, y_tr, classes, t0)

    oof_s2 = 0.20*oof_lgb2 + 0.22*oof_et2 + 0.34*oof_xgb2 + 0.24*oof_mlp2
    log_model_stats("S2-4MODEL-MIX", oof_s2, y_int, folds, X_tr_raw, y_tr, classes, t0)
    oof_grand = 0.55*oof_s2 + 0.45*oof_s1
    log_model_stats("GRAND-S1+S2-V4", oof_grand, y_int, folds, X_tr_raw, y_tr, classes, t0)


if __name__ == "__main__":
    main()

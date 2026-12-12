import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from train_models import fast_macro_f1, eval_nested_mult
from train_mlp import TabResNet
from train_v2_part1 import get_v2_feature_cols

DATA = "dark-fleet-round2"


def get_v3_feature_cols(X_tr):
    cols = get_v2_feature_cols(X_tr)
    return [c for c in cols if c != "best_tight_partner"]


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(8)

    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr = pd.read_parquet("cache/features_train_v3.parquet")
    X_te = pd.read_parquet("cache/features_test_v3.parquet")
    X_un = pd.read_parquet("cache/features_unlab_v3.parquet")
    y_tr = labels.reindex(X_tr.index)

    feat_cols = get_v3_feature_cols(X_tr)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    num_cols = [c for c in feat_cols if c not in cat_cols]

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

    oof_lgb_v1 = np.load("cache/oof_lgb.npy")
    p_given = oof_lgb_v1[np.arange(len(y_int)), y_int]
    w_all = np.where(p_given < 0.025, 0.1, np.where(p_given < 0.06, 0.4, 1.0))

    print(f"Stage-1 V3 on {len(feat_cols)} features...", flush=True)

    # 1. LGBM-V3
    oof_lgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_lgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_lgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.045, num_leaves=27, max_depth=6,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            min_child_samples=25, reg_alpha=1.0, reg_lambda=3.0,
            verbose=-1, random_state=42 + fold, n_jobs=8
        )
        m.fit(
            X_tr[feat_cols].iloc[tr], y_int[tr], sample_weight=w_all[tr],
            eval_set=[(X_tr[feat_cols].iloc[va], y_int[va])],
            callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        oof_lgb[va] = m.predict_proba(X_tr[feat_cols].iloc[va])
        te_lgb += m.predict_proba(X_te[feat_cols]) / 5.0
        un_lgb += m.predict_proba(X_un[feat_cols]) / 5.0
        print(f"  [LGBM-V3] fold {fold} best_iter={m.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_lgb_v3.npy", oof_lgb)
    np.save("cache/te_lgb_v3.npy", te_lgb)
    np.save("cache/un_lgb_v3.npy", un_lgb)
    print(f"[LGBM-V3] nested_F1={eval_nested_mult(oof_lgb, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)

    # One-hot for XGB & MLP
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr)].values
    ohe_te = ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values
    ohe_un = ohe.iloc[len(X_tr)+len(X_te):].values

    X_tr_mat = np.hstack([X_tr[num_cols].values.astype(np.float32), ohe_tr])
    X_te_mat = np.hstack([X_te[num_cols].values.astype(np.float32), ohe_te])
    X_un_mat = np.hstack([X_un[num_cols].values.astype(np.float32), ohe_un])

    # 2. XGB-V3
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
        print(f"  [XGB-V3] fold {fold} best_iter={m.best_iteration} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_xgb_v3.npy", oof_xgb)
    np.save("cache/te_xgb_v3.npy", te_xgb)
    np.save("cache/un_xgb_v3.npy", un_xgb)
    print(f"[XGB-V3] nested_F1={eval_nested_mult(oof_xgb, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)

    # 3. TabResNet-V3
    X_num_tr = X_tr[num_cols].astype(np.float32).copy()
    X_num_te = X_te[num_cols].astype(np.float32).copy()
    X_num_un = X_un[num_cols].astype(np.float32).copy()
    skew_cols = [
        "sog_err_max", "sog_err_p95", "sog_err_mean", "gap_diff_max", "gap_diff_sum",
        "gap_diff_over_sog", "gap_diff_sum_over_sog", "total_km", "net_km", "bbox_km",
        "gross_tonnage", "dist_from_last_port_km", "hours_since_last_pc", "min_zd_km",
        "mean_zd_km", "min_real_port_km", "dist_offshore_anch_km", "enc_min_d", "enc_min_d_multi",
        "turn_net_sum",
    ]
    for c in skew_cols:
        if c in X_num_tr.columns:
            for df_n in (X_num_tr, X_num_te, X_num_un):
                v = df_n[c].values
                df_n[c] = np.where(np.isnan(v), np.nan, np.sign(v) * np.log1p(np.abs(v)))

    oof_mlp = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_mlp = np.zeros((len(X_te), 18), dtype=np.float32)
    un_mlp = np.zeros((len(X_un), 18), dtype=np.float32)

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

        tr_ds = TensorDataset(torch.from_numpy(X_f_tr), torch.from_numpy(y_int[tr]).long())
        tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True)

        model = TabResNet(X_f_tr.shape[1], n_cls=18, hidden=256, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_loss, best_probs, best_state = 1e9, None, None
        va_x, va_y = torch.from_numpy(X_f_va), torch.from_numpy(y_int[va]).long()
        for _ in range(epochs):
            model.train()
            for bx, by in tr_dl:
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                logits = model(va_x)
                vloss = nn.CrossEntropyLoss()(logits, va_y).item()
                if vloss < best_loss:
                    best_loss = vloss
                    best_probs = torch.softmax(logits, dim=1).numpy()
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        oof_mlp[va] = best_probs
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_mlp += torch.softmax(model(torch.from_numpy(X_f_te)), dim=1).numpy() / 5.0
            un_mlp += torch.softmax(model(torch.from_numpy(X_f_un)), dim=1).numpy() / 5.0
        print(f"  [TabMLP-V3] fold {fold} val_ce={best_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_mlp_v3.npy", oof_mlp)
    np.save("cache/te_mlp_v3.npy", te_mlp)
    np.save("cache/un_mlp_v3.npy", un_mlp)
    print(f"[TabMLP-V3] nested_F1={eval_nested_mult(oof_mlp, y_int, folds, l2_reg=0.001)[0]:.4f}", flush=True)

    oof_s1 = 0.25 * oof_lgb + 0.45 * oof_xgb + 0.30 * oof_mlp
    print(f"\n=== [STAGE-1 V3 ENSEMBLE] nested_F1={eval_nested_mult(oof_s1, y_int, folds, l2_reg=0.001)[0]:.4f} | logloss={log_loss(y_int, np.clip(oof_s1, 1e-6, 1.0)):.4f} ===", flush=True)


if __name__ == "__main__":
    main()

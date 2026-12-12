import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from imblearn.ensemble import BalancedRandomForestClassifier
import optuna
import shap
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, f1_score, classification_report
from train_mlp import TabResNet
from train_v4_stage2 import add_v4_graph_features
from stack_and_submit_v4 import saerens_em_priors
from v4_utils import (
    apply_v4_sweet_prep, eval_nested_mult_ultra,
    optimize_multipliers_ultra, optimize_expected_macro_f1_ultra, fast_macro_f1
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
DATA = "dark-fleet-round2"

KEEP_V42 = [
    "net_drift_curr_cos", "drift_cos_late", "drift_wv_late", "sog_lt18_shift",
    "mpa_sog_ratio", "mpa_dcog_in", "mpa_ns7_frac_in", "mg_crosses_mpa",
    "cpa_off_slow_4km_h", "cpa_min_d_reefer", "cpa_min_d_bunker",
    "cpa_min_d_tanker_slow", "cpa_min_d_tug", "cpa_min_d_ns2", "cpa_part_dr_chg",
]


def make_v42_df(raw_df, ext_df):
    out = apply_v4_sweet_prep(raw_df)
    for c in KEEP_V42:
        out[c] = ext_df[c].astype(np.float32)

    # Fixed sea-invariant gear matching + clean MPA/decay ratios
    is_ps = raw_df["sog_std_vt_pct"].values > 0.72
    is_ll = (~is_ps) & (raw_df["sog_mean_vt_pct"].values > 0.62)
    m_gear_v3 = np.where(
        is_ps, raw_df["frac_purse_ok"].values,
        np.where(is_ll, raw_df["frac_longline_ok"].values, raw_df["frac_trawl_ok"].values)
    )
    has_lic = raw_df["has_lic"].values
    out["matched_gear_ok_v3"] = m_gear_v3.astype(np.float32)
    out["gear_mismatch_v3"] = (has_lic * (raw_df["frac_sd_ok"].values - m_gear_v3)).astype(np.float32)
    out["best_gear_sd_ok"] = np.maximum.reduce([
        raw_df["frac_trawl_ok"].values, raw_df["frac_longline_ok"].values, raw_df["frac_purse_ok"].values
    ]).astype(np.float32)

    n_slow_est = np.maximum(raw_df["n_pings"] * (raw_df["sog_lt_03"] + raw_df["sog_03_15"] + raw_df["sog_15_5"]), 1.0)
    out["mpa_slow_over_slow"] = np.clip(raw_df["n_slow_in_mpa"] / n_slow_est, 0.0, 1.0).astype(np.float32)
    out["sog_decay_rel"] = np.clip((raw_df["sog_first5"] - raw_df["sog_last5"]) / (raw_df["sog_max"] + 0.5), -2.0, 2.0).astype(np.float32)
    out["sog_t1_t3_diff_rel"] = np.clip((raw_df["sog_t1"] - raw_df["sog_t3"]) / (raw_df["sog_t1"] + 0.5), -2.0, 2.0).astype(np.float32)
    out["mg_dark_sig"] = raw_df["mg_dark_sig"].astype(np.int8)
    return out


def log_stats(name, oof, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0):
    f1_all, pr, _ = eval_nested_mult_ultra(oof, yi, folds, l2_reg=0.001)
    f1_cln = fast_macro_f1(yi[clean_mask], pr[clean_mask], 18)
    ll = log_loss(yi, np.clip(oof, 1e-6, 1.0))
    ll_cln = log_loss(yi[clean_mask], np.clip(oof[clean_mask], 1e-6, 1.0))
    p_id = oof[X_tr_raw["n_dim_chg"] > 0, classes.index("identity_swap")].mean()
    p_rsc = oof[(X_tr_raw["frac_ns2"] > 0) & (y_tr == "rescue_assist"), classes.index("rescue_assist")].mean()
    print(f"  [{name:15s}] AS_F1={f1_all:.4f} Clean_F1={f1_cln:.4f} | LL={ll:.4f} ClnLL={ll_cln:.4f} | P(id)={p_id:.3f} P(rsc)={p_rsc:.3f} ({time.time()-t0:.1f}s)", flush=True)


def add_cpa_graph_features(X_df, X_raw, ext_df, prob_df, classes):
    out = add_v4_graph_features(X_df, X_raw, prob_df, classes)
    idx_map = {s: i for i, s in enumerate(prob_df.index)}
    P = prob_df.values
    raw_idx_map = {s: i for i, s in enumerate(X_raw.index)}
    focus_cls = ["rescue_assist", "drifting_breakdown", "catch_transshipment", "fuel_transfer", "at_anchor", "rendezvous_wait"]
    partners = ext_df["best_cpa_partner"].values
    p_idx = np.array([idx_map.get(p, -1) for p in partners], dtype=np.int32)
    valid = p_idx >= 0
    new_cols = {"cpa_has_partner": (partners != "NONE").astype(np.int8)}
    for c in focus_cls:
        ci = classes.index(c)
        arr = np.zeros(len(out), dtype=np.float32)
        arr[valid] = P[p_idx[valid], ci]
        new_cols[f"cpa_p_{c}"] = arr
    rx_idx = np.array([raw_idx_map.get(p, -1) for p in partners], dtype=np.int32)
    vx = rx_idx >= 0
    for phys in ["frac_ns2", "n_draught_chg"]:
        vals = X_raw[phys].values.astype(np.float32)
        arr = np.zeros(len(out), dtype=np.float32)
        arr[vx] = vals[rx_idx[vx]]
        new_cols[f"cpa_part_{phys}"] = arr
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def deconfound_probs(oof_tr, y_tr_idx, oof_va, damp_inv=0.5):
    maxp = oof_tr.max(axis=1)
    conf = maxp > 0.35
    W = np.zeros((18, 18), dtype=np.float64)
    for i in range(18):
        p_i = np.where(conf, oof_tr[:, i], 0.0)
        for j in range(18):
            W[i, j] = p_i[y_tr_idx == j].sum()
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1.0)
    T = (1.0 - damp_inv) * np.eye(18) + damp_inv * W
    P = oof_va.astype(np.float64).copy()
    for _ in range(12):
        pred_obs = np.clip(P @ T, 1e-9, 1.0)
        ratio = oof_va / pred_obs
        P = P * (ratio @ T.T)
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    return P


def fit_dirichlet(oof_list, y_int, weights):
    M = len(oof_list)
    clipped = [np.clip(o, 1e-6, 1.0) for o in oof_list]
    def loss_fn(w):
        w = np.maximum(w, 0.0)
        if w.sum() <= 0: return 10.0
        w /= w.sum()
        p = sum(wi * oi for wi, oi in zip(w, clipped))
        return float(-np.sum(weights * np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-6, 1.0))) / weights.sum())
    res = minimize(loss_fn, np.ones(M) / M, method="Nelder-Mead", options={"maxiter": 800})
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    sample_sub = pd.read_csv(f"{DATA}/sample_submission.csv")
    X_tr_raw = pd.read_parquet("cache/features_train_v4.parquet")
    X_te_raw = pd.read_parquet("cache/features_test_v4.parquet")
    X_un_raw = pd.read_parquet("cache/features_unlab_v4.parquet")
    e_tr = pd.read_parquet("cache/v42_extra_train.parquet")
    e_te = pd.read_parquet("cache/v42_extra_test.parquet")
    e_un = pd.read_parquet("cache/v42_extra_unlab.parquet")

    y_tr = labels.reindex(X_tr_raw.index)
    classes = sorted(y_tr.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    yi = y_tr.map(c2i).values
    groups = X_tr_raw["enc_comp_id"].values
    folds = list(StratifiedGroupKFold(5).split(X_tr_raw, yi, groups))

    X_tr = make_v42_df(X_tr_raw, e_tr)
    X_bb_raw = pd.concat([X_te_raw, X_un_raw], axis=0)
    e_bb = pd.concat([e_te, e_un], axis=0)
    X_bb = make_v42_df(X_bb_raw, e_bb)
    X_te = X_bb.loc[X_te_raw.index].copy()
    X_un = X_bb.loc[X_un_raw.index].copy()

    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    for c in cat_cols:
        cats = sorted(list(set(X_tr[c].astype(str)) | set(X_te[c].astype(str)) | set(X_un[c].astype(str))))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
        X_un[c] = pd.Categorical(X_un[c].astype(str), categories=cats)

    # Clean sample weights from V4 Stage-1 5-model blend (strictly AS OOF!)
    oof_v4_s1 = (0.28*np.load("cache/oof_et_v4.npy") + 0.30*np.load("cache/oof_xgb_v4.npy") +
                 0.22*np.load("cache/oof_mlp_v4.npy") + 0.12*np.load("cache/oof_lgb_v4.npy") + 0.08*np.load("cache/oof_cb_v4.npy"))
    p_given = oof_v4_s1[np.arange(len(yi)), yi]
    w_clean = np.where(p_given < 0.02, 0.04, np.where(p_given < 0.06, 0.32, 1.0)).astype(np.float32)
    clean_mask = (p_given >= 0.05) | (X_tr_raw["n_dim_chg"].values > 0) | (X_tr_raw["n_spike_jumps"].values > 0) | ((X_tr_raw["frac_ns2"].values > 0) & (y_tr.values == "rescue_assist"))
    eff_cnt = np.bincount(yi, weights=w_clean, minlength=18)
    cls_boost = np.clip((eff_cnt.max() / np.maximum(eff_cnt, 1.0)) ** 0.25, 1.0, 5.5)
    w_boost = (w_clean * cls_boost[yi]).astype(np.float32)

    print(f"V4.2 matrix ready: {X_tr.shape} ({len(num_cols)} num). Training diverse models...", flush=True)

    # 1. LGBM-ExtraTrees V4.2 + SHAP Audit
    oof_et = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_et = np.zeros((len(X_te), 18), dtype=np.float32)
    un_et = np.zeros((len(X_un), 18), dtype=np.float32)
    m_fold0 = None
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.04, num_leaves=34, max_depth=7,
            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.52,
            min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6,
            verbose=-1, random_state=420 + fold, n_jobs=8
        )
        m.fit(X_tr.iloc[tr], yi[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr.iloc[va], yi[va])], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_et[va] = m.predict_proba(X_tr.iloc[va])
        te_et += m.predict_proba(X_te) / 5.0
        un_et += m.predict_proba(X_un) / 5.0
        if fold == 0:
            m_fold0 = m
    np.save("cache/oof_et_v42.npy", oof_et); np.save("cache/te_et_v42.npy", te_et); np.save("cache/un_et_v42.npy", un_et)
    log_stats("LGBM-ET-V42", oof_et, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    # SHAP inspection on weak classes (fast subset n=600)
    try:
        expl = shap.TreeExplainer(m_fold0)
        idx_s = np.random.choice(len(X_tr), size=600, replace=False)
        sv = expl.shap_values(X_tr.iloc[idx_s])
        print("SHAP top drivers for weak classes:", flush=True)
        for cname in ["drifting_breakdown", "rescue_assist", "fuel_transfer", "catch_transshipment", "mpa_fishing", "unlicensed_fishing", "going_dark"]:
            ci = c2i[cname]
            vals = np.abs(sv[:, :, ci]).mean(axis=0) if isinstance(sv, np.ndarray) and sv.ndim == 3 else np.abs(sv[ci]).mean(axis=0)
            top5 = pd.Series(vals, index=X_tr.columns).sort_values(ascending=False).head(5)
            print(f"  {cname:20s}: { {k:round(float(v),3) for k,v in top5.items()} }", flush=True)
    except Exception as ex:
        print(f"SHAP check note: {ex}", flush=True)

    # 2. XGBoost V4.2 (2-seed)
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr)].values
    ohe_te = ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values
    ohe_un = ohe.iloc[len(X_tr)+len(X_te):].values

    X_tr_m = np.hstack([X_tr[num_cols].values.astype(np.float32), ohe_tr])
    X_te_m = np.hstack([X_te[num_cols].values.astype(np.float32), ohe_te])
    X_un_m = np.hstack([X_un[num_cols].values.astype(np.float32), ohe_un])

    oof_xgb = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_xgb = np.zeros((len(X_te), 18), dtype=np.float32)
    un_xgb = np.zeros((len(X_un), 18), dtype=np.float32)
    for seed, depth, sw in [(420, 5, w_boost), (999, 6, w_clean)]:
        for fold, (tr, va) in enumerate(folds):
            m = xgb.XGBClassifier(
                n_estimators=650, learning_rate=0.045, max_depth=depth,
                subsample=0.8, colsample_bytree=0.55, min_child_weight=0.15,
                reg_alpha=0.15, reg_lambda=0.6, tree_method="hist", max_bin=128,
                random_state=seed + fold, n_jobs=8, eval_metric="mlogloss",
                early_stopping_rounds=35
            )
            m.fit(X_tr_m[tr], yi[tr], sample_weight=sw[tr], eval_set=[(X_tr_m[va], yi[va])], verbose=False)
            oof_xgb[va] += m.predict_proba(X_tr_m[va]) * 0.5
            te_xgb += m.predict_proba(X_te_m) / 10.0
            un_xgb += m.predict_proba(X_un_m) / 10.0
    np.save("cache/oof_xgb_v42.npy", oof_xgb); np.save("cache/te_xgb_v42.npy", te_xgb); np.save("cache/un_xgb_v42.npy", un_xgb)
    log_stats("XGB-V42-2seed", oof_xgb, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    # 3. imblearn BalancedRandomForestClassifier (non-boosting class-balanced bagging on clean core!)
    oof_brf = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_brf = np.zeros((len(X_te), 18), dtype=np.float32)
    un_brf = np.zeros((len(X_un), 18), dtype=np.float32)
    X_tr_imp = np.nan_to_num(X_tr_m, nan=-999.0)
    X_te_imp = np.nan_to_num(X_te_m, nan=-999.0)
    X_un_imp = np.nan_to_num(X_un_m, nan=-999.0)
    for fold, (tr, va) in enumerate(folds):
        med = np.nanmedian(X_tr_m[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        def fill_arr(arr):
            out_a = arr.copy()
            nan_m = np.isnan(out_a)
            if nan_m.any():
                out_a[nan_m] = np.take(med, np.where(nan_m)[1])
            return out_a
        tr_clean = tr[w_clean[tr] >= 0.3]
        brf = BalancedRandomForestClassifier(
            n_estimators=220, max_depth=18, min_samples_leaf=3,
            max_features="sqrt", sampling_strategy="all", replacement=True,
            n_jobs=8, random_state=42 + fold
        )
        brf.fit(fill_arr(X_tr_m[tr_clean]), yi[tr_clean])
        oof_brf[va] = brf.predict_proba(fill_arr(X_tr_m[va]))
        te_brf += brf.predict_proba(fill_arr(X_te_m)) / 5.0
        un_brf += brf.predict_proba(fill_arr(X_un_m)) / 5.0
    np.save("cache/oof_brf_v42.npy", oof_brf); np.save("cache/te_brf_v42.npy", te_brf); np.save("cache/un_brf_v42.npy", un_brf)
    log_stats("BalancedRF-V42", oof_brf, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    # 4. Logit-Adjusted PyTorch TabResNet-V4.2 (tau=0.35 balances minority logits natively!)
    X_num_tr = X_tr[num_cols].astype(np.float32).copy()
    X_num_te = X_te[num_cols].astype(np.float32).copy()
    X_num_un = X_un[num_cols].astype(np.float32).copy()
    for c in num_cols:
        if any(k in c for k in ["interp_", "cpa_min_", "cpa_off_", "step_err", "n_spike", "fleet", "pc_dur", "over_", "mpa_h", "sanc_", "drift_"]):
            for df_n in (X_num_tr, X_num_te, X_num_un):
                v = df_n[c].values
                df_n[c] = np.where(np.isnan(v), np.nan, np.sign(v) * np.log1p(np.abs(v)))

    oof_mlp = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_mlp = np.zeros((len(X_te), 18), dtype=np.float32)
    un_mlp = np.zeros((len(X_un), 18), dtype=np.float32)
    pi_tr_prior = np.log(np.clip(np.bincount(yi, weights=w_clean, minlength=18) / w_clean.sum(), 1e-6, 1.0))
    la_offset = torch.tensor(0.35 * pi_tr_prior, dtype=torch.float32)

    for seed in [42, 2026]:
        torch.manual_seed(seed); np.random.seed(seed)
        for fold, (tr, va) in enumerate(folds):
            med = X_num_tr.iloc[tr].median().fillna(0.0)
            sc = StandardScaler()
            tr_sc = np.clip(sc.fit_transform(X_num_tr.iloc[tr].fillna(med).values), -8.0, 8.0)
            va_sc = np.clip(sc.transform(X_num_tr.iloc[va].fillna(med).values), -8.0, 8.0)
            te_sc = np.clip(sc.transform(X_num_te.fillna(med).values), -8.0, 8.0)
            un_sc = np.clip(sc.transform(X_num_un.fillna(med).values), -8.0, 8.0)

            xt = torch.from_numpy(np.hstack([tr_sc, ohe_tr[tr]]).astype(np.float32))
            yt = torch.from_numpy(yi[tr]).long()
            wt = torch.from_numpy(w_clean[tr])
            xv = torch.from_numpy(np.hstack([va_sc, ohe_tr[va]]).astype(np.float32))
            yv = torch.from_numpy(yi[va]).long()
            wv = torch.from_numpy(w_clean[va])
            xte = torch.from_numpy(np.hstack([te_sc, ohe_te]).astype(np.float32))
            xun = torch.from_numpy(np.hstack([un_sc, ohe_un]).astype(np.float32))

            model = TabResNet(xt.shape[1], n_cls=18, hidden=256, dropout=0.25)
            opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=2e-4)
            epochs = 24
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.02)
            vcrit = nn.CrossEntropyLoss(reduction="none")

            best_loss, best_probs, best_state = 1e9, None, None
            ntr = len(xt)
            for _ in range(epochs):
                model.train()
                perm = torch.randperm(ntr)
                for i in range(0, ntr - 255, 256):
                    idx = perm[i:i+256]
                    opt.zero_grad()
                    logits_la = model(xt[idx]) + la_offset[None, :]
                    loss = (crit(logits_la, yt[idx]) * wt[idx]).mean()
                    loss.backward()
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    logits = model(xv)
                    vloss = (vcrit(logits + la_offset[None, :], yv) * wv).mean().item()
                    if vloss < best_loss:
                        best_loss = vloss
                        best_probs = torch.softmax(logits, dim=1).numpy()
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}

            oof_mlp[va] += best_probs * 0.5
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                te_mlp += torch.softmax(model(xte), dim=1).numpy() / 10.0
                un_mlp += torch.softmax(model(xun), dim=1).numpy() / 10.0
    np.save("cache/oof_mlp_la_v42.npy", oof_mlp); np.save("cache/te_mlp_la_v42.npy", te_mlp); np.save("cache/un_mlp_la_v42.npy", un_mlp)
    log_stats("TabResNet-LA", oof_mlp, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    # 5. Conditional Sub-Cluster Specialists (Slow/Drift/Enc + Fishing Subtypes)
    slow_cls = ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer", "rescue_assist"]
    fish_cls = ["trawling", "longlining", "purse_seining", "mpa_fishing", "unlicensed_fishing", "going_dark", "catch_transshipment"]
    s_idx = [c2i[c] for c in slow_cls]
    f_idx = [c2i[c] for c in fish_cls]

    def run_specialist(sub_cls_idx, name_tag):
        map_loc = {g: i for i, g in enumerate(sub_cls_idx)}
        k_cls = len(sub_cls_idx)
        in_sub = np.isin(yi, sub_cls_idx)
        oof_sub = np.zeros((len(X_tr), k_cls), dtype=np.float32)
        te_sub = np.zeros((len(X_te), k_cls), dtype=np.float32)
        un_sub = np.zeros((len(X_un), k_cls), dtype=np.float32)
        for fold, (tr, va) in enumerate(folds):
            tr_m = tr[in_sub[tr] & (w_clean[tr] >= 0.25)]
            y_loc = np.array([map_loc[y] for y in yi[tr_m]], dtype=int)
            m = lgb.LGBMClassifier(
                n_estimators=750, learning_rate=0.04, num_leaves=28, max_depth=6,
                extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
                min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6, verbose=-1,
                random_state=700 + fold, n_jobs=8
            )
            m.fit(X_tr.iloc[tr_m], y_loc, sample_weight=w_clean[tr_m])
            oof_sub[va] = m.predict_proba(X_tr.iloc[va])
            te_sub += m.predict_proba(X_te) / 5.0
            un_sub += m.predict_proba(X_un) / 5.0
        print(f"  Specialist [{name_tag}] done ({time.time()-t0:.1f}s)", flush=True)
        return oof_sub, te_sub, un_sub

    oof_spec_s, te_spec_s, un_spec_s = run_specialist(s_idx, "Slow5")
    oof_spec_f, te_spec_f, un_spec_f = run_specialist(f_idx, "Fish7")
    np.save("cache/oof_spec_s_v42.npy", oof_spec_s); np.save("cache/te_spec_s_v42.npy", te_spec_s); np.save("cache/un_spec_s_v42.npy", un_spec_s)
    np.save("cache/oof_spec_f_v42.npy", oof_spec_f); np.save("cache/te_spec_f_v42.npy", te_spec_f); np.save("cache/un_spec_f_v42.npy", un_spec_f)

    # 6. Stage-2 Widened 7.5km+4.5km+1.5km Graph Propagation (from V4.2 Stage-1 + SeqCNN if available!)
    s1_parts = [oof_et, oof_xgb, oof_mlp, np.load("cache/oof_et_v4.npy"), np.load("cache/oof_xgb_v4.npy")]
    te_parts = [te_et, te_xgb, te_mlp, np.load("cache/te_et_v4.npy"), np.load("cache/te_xgb_v4.npy")]
    un_parts = [un_et, un_xgb, un_mlp, np.load("cache/un_et_v4.npy"), np.load("cache/un_xgb_v4.npy")]
    if os.path.exists("cache/oof_seq_v4.npy"):
        s1_parts.append(np.load("cache/oof_seq_v4.npy"))
        te_parts.append(np.load("cache/te_seq_v4.npy"))
        un_parts.append(np.load("cache/un_seq_v4.npy"))
        print("Included SeqCNN-V4 in Stage-2 Graph!", flush=True)
    oof_s1_mix = sum(s1_parts) / len(s1_parts)
    te_s1_mix = sum(te_parts) / len(te_parts)
    un_s1_mix = sum(un_parts) / len(un_parts)

    oof_df = pd.DataFrame(oof_s1_mix, index=X_tr_raw.index, columns=classes)
    bb_df = pd.DataFrame(np.vstack([te_s1_mix, un_s1_mix]), index=X_bb_raw.index, columns=classes)
    X_tr2 = add_cpa_graph_features(X_tr, X_tr_raw, e_tr, oof_df, classes)
    X_bb2 = add_cpa_graph_features(X_bb, X_bb_raw, e_bb, bb_df, classes)
    X_te2 = X_bb2.loc[X_te_raw.index].copy()
    X_un2 = X_bb2.loc[X_un_raw.index].copy()
    for c in cat_cols:
        cats = X_tr[c].cat.categories
        X_tr2[c] = pd.Categorical(X_tr2[c].astype(str), categories=cats)
        X_te2[c] = pd.Categorical(X_te2[c].astype(str), categories=cats)
        X_un2[c] = pd.Categorical(X_un2[c].astype(str), categories=cats)
    num_cols2 = [c for c in X_tr2.columns if c not in cat_cols]

    oof_s2_et = np.zeros((len(X_tr2), 18), dtype=np.float32)
    te_s2_et = np.zeros((len(X_te2), 18), dtype=np.float32)
    un_s2_et = np.zeros((len(X_un2), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.055, num_leaves=34, max_depth=7,
            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.52,
            min_child_samples=4, reg_alpha=0.2, reg_lambda=0.6, verbose=-1, random_state=520 + fold, n_jobs=8
        )
        m.fit(X_tr2.iloc[tr], yi[tr], sample_weight=w_clean[tr],
              eval_set=[(X_tr2.iloc[va], yi[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
        oof_s2_et[va] = m.predict_proba(X_tr2.iloc[va])
        te_s2_et += m.predict_proba(X_te2) / 5.0
        un_s2_et += m.predict_proba(X_un2) / 5.0
    np.save("cache/oof_s2_et_v42.npy", oof_s2_et); np.save("cache/te_s2_et_v42.npy", te_s2_et); np.save("cache/un_s2_et_v42.npy", un_s2_et)
    log_stats("S2-ET-V42", oof_s2_et, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    X2_tr_m = np.hstack([X_tr2[num_cols2].values.astype(np.float32), ohe_tr])
    X2_te_m = np.hstack([X_te2[num_cols2].values.astype(np.float32), ohe_te])
    X2_un_m = np.hstack([X_un2[num_cols2].values.astype(np.float32), ohe_un])
    oof_s2_xgb = np.zeros((len(X_tr2), 18), dtype=np.float32)
    te_s2_xgb = np.zeros((len(X_te2), 18), dtype=np.float32)
    un_s2_xgb = np.zeros((len(X_un2), 18), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        m = xgb.XGBClassifier(
            n_estimators=480, learning_rate=0.055, max_depth=5,
            subsample=0.8, colsample_bytree=0.55, min_child_weight=0.15,
            reg_alpha=0.15, reg_lambda=0.6, tree_method="hist", max_bin=128,
            random_state=521 + fold, n_jobs=8, eval_metric="mlogloss", early_stopping_rounds=30
        )
        m.fit(X2_tr_m[tr], yi[tr], sample_weight=w_clean[tr], eval_set=[(X2_tr_m[va], yi[va])], verbose=False)
        oof_s2_xgb[va] = m.predict_proba(X2_tr_m[va])
        te_s2_xgb += m.predict_proba(X2_te_m) / 5.0
        un_s2_xgb += m.predict_proba(X2_un_m) / 5.0
    np.save("cache/oof_s2_xgb_v42.npy", oof_s2_xgb); np.save("cache/te_s2_xgb_v42.npy", te_s2_xgb); np.save("cache/un_s2_xgb_v42.npy", un_s2_xgb)
    log_stats("S2-XGB-V42", oof_s2_xgb, yi, folds, X_tr_raw, y_tr, classes, clean_mask, t0)

    # 7. OPTUNA + NESTED BLEND ACROSS ALL CLEAN DIVERSE MODELS (V4 + V4.2 + SeqCNN + BalancedRF + LogitAdj + S2)
    cand_names = ["et_v4", "xgb_v4", "mlp_v4", "cb_v4", "s2_et_v4", "s2_xgb_v4",
                  "et_v42", "xgb_v42", "mlp_la_v42", "brf_v42", "s2_et_v42", "s2_xgb_v42"]
    if os.path.exists("cache/oof_seq_v4.npy"):
        cand_names.append("seq_v4")

    all_oofs = [np.load(f"cache/oof_{m}.npy") for m in cand_names]
    all_tes = [np.load(f"cache/te_{m}.npy") for m in cand_names]
    all_uns = [np.load(f"cache/un_{m}.npy") for m in cand_names]

    oof_ens = np.zeros_like(all_oofs[0])
    te_ens = np.zeros_like(all_tes[0])
    un_ens = np.zeros_like(all_uns[0])
    for fold, (tr, va) in enumerate(folds):
        wf = fit_dirichlet([o[tr] for o in all_oofs], yi[tr], w_clean[tr])
        oof_ens[va] = sum(wi * o[va] for wi, o in zip(wf, all_oofs))
        te_ens += sum(wi * t for wi, t in zip(wf, all_tes)) / 5.0
        un_ens += sum(wi * u for wi, u in zip(wf, all_uns)) / 5.0
        if fold == 4:
            print("\nDirichlet-CleanLogLoss Ensemble Weights:", {n: round(float(wi), 3) for n, wi in zip(cand_names, wf)}, flush=True)

    # Conditional hierarchical blend test (nested weight alpha via Optuna on inner folds!)
    def build_hier(probs, spec_s, spec_f, alpha_s, alpha_f):
        out_p = probs.copy()
        if alpha_s > 0:
            sum_s = probs[:, s_idx].sum(axis=1, keepdims=True)
            out_p[:, s_idx] = (1.0 - alpha_s) * probs[:, s_idx] + alpha_s * sum_s * spec_s
        if alpha_f > 0:
            sum_f = probs[:, f_idx].sum(axis=1, keepdims=True)
            out_p[:, f_idx] = (1.0 - alpha_f) * probs[:, f_idx] + alpha_f * sum_f * spec_f
        return out_p / np.maximum(out_p.sum(axis=1, keepdims=True), 1e-12)

    def obj_post(trial):
        alpha_s = trial.suggest_float("alpha_s", 0.0, 0.45)
        alpha_f = trial.suggest_float("alpha_f", 0.0, 0.45)
        damp_t = trial.suggest_float("damp_t", 0.0, 0.70)
        mix_cln = trial.suggest_float("mix_cln", 0.3, 1.0)
        oo_h = build_hier(oof_ens, oof_spec_s, oof_spec_f, alpha_s, alpha_f)
        pr_eval = np.zeros(len(yi), dtype=int)
        for tr, va in folds:
            oo_dec_tr = deconfound_probs(oo_h[tr], yi[tr], oo_h[tr], damp_inv=damp_t) if damp_t > 0.05 else oo_h[tr]
            oo_dec_va = deconfound_probs(oo_h[tr], yi[tr], oo_h[va], damp_inv=damp_t) if damp_t > 0.05 else oo_h[va]
            lw_a, _ = optimize_multipliers_ultra(oo_dec_tr, yi[tr], n_iters=4, l2_reg=0.002)
            lw_c, _ = optimize_multipliers_ultra(oo_dec_tr[clean_mask[tr]], yi[tr][clean_mask[tr]], n_iters=4, l2_reg=0.002)
            lw_m = (1.0 - mix_cln) * lw_a + mix_cln * lw_c
            pr_eval[va] = (np.log(np.clip(oo_dec_va, 1e-12, 1.0)) + lw_m[None, :]).argmax(1)
        f1_a = fast_macro_f1(yi, pr_eval, 18)
        f1_c = fast_macro_f1(yi[clean_mask], pr_eval[clean_mask], 18)
        return 0.4 * f1_a + 0.6 * f1_c

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(obj_post, n_trials=45)
    bp = study.best_params
    print("\nOptuna best post-process params:", {k: round(v, 3) for k, v in bp.items()}, "obj=", round(study.best_value, 4), flush=True)

    best_oof = build_hier(oof_ens, oof_spec_s, oof_spec_f, bp["alpha_s"], bp["alpha_f"])
    best_te = build_hier(te_ens, te_spec_s, te_spec_f, bp["alpha_s"], bp["alpha_f"])
    best_un = build_hier(un_ens, un_spec_s, un_spec_f, bp["alpha_s"], bp["alpha_f"])

    if bp["damp_t"] > 0.05:
        oof_dec = np.zeros_like(best_oof)
        for tr, va in folds:
            oof_dec[va] = deconfound_probs(best_oof[tr], yi[tr], best_oof[va], damp_inv=bp["damp_t"])
        te_dec = deconfound_probs(best_oof, yi, best_te, damp_inv=bp["damp_t"])
        un_dec = deconfound_probs(best_oof, yi, best_un, damp_inv=bp["damp_t"])
    else:
        oof_dec, te_dec, un_dec = best_oof, best_te, best_un

    _, pr_as_final, lw_as = eval_nested_mult_ultra(oof_dec, yi, folds, l2_reg=0.002)
    lw_cln, _ = optimize_multipliers_ultra(oof_dec[clean_mask], yi[clean_mask], n_iters=5, l2_reg=0.002)
    lw_src = (1.0 - bp["mix_cln"]) * lw_as + bp["mix_cln"] * lw_cln

    f1_final_as = fast_macro_f1(yi, (np.log(np.clip(oof_dec, 1e-12, 1.0)) + lw_src[None, :]).argmax(1), 18)
    f1_final_cln = fast_macro_f1(yi[clean_mask], (np.log(np.clip(oof_dec[clean_mask], 1e-12, 1.0)) + lw_src[None, :]).argmax(1), 18)
    print(f"\n[FINAL V4.2 ENSEMBLE] AS_F1={f1_final_as:.4f} | CleanCore_F1={f1_final_cln:.4f} | LL={log_loss(yi, np.clip(oof_dec,1e-6,1)):.4f}", flush=True)

    # BB gentle EM + Expected-F1 blending
    pi_src = np.bincount(yi, weights=w_clean, minlength=18) / w_clean.sum()
    bb_probs = np.vstack([te_dec, un_dec])
    _, _, bb_post_d15 = saerens_em_priors(bb_probs, pi_src, damp=0.15)
    te_post = bb_post_d15[:len(te_dec)]
    lw_bb_exp, _ = optimize_expected_macro_f1_ultra(bb_post_d15, n_iters=5, l2_reg=0.002)

    lw_final = 0.55 * lw_src + 0.45 * lw_bb_exp
    preds_final = (np.log(np.clip(te_post, 1e-12, 1.0)) + lw_final[None, :]).argmax(axis=1)

    np.save("cache/oof_v42_best.npy", oof_dec)
    np.save("cache/te_v42_best.npy", te_dec)
    np.save("cache/un_v42_best.npy", un_dec)

    plab = pd.Series([classes[i] for i in preds_final], index=X_te.index)
    print("\n=== 5th_submission.csv CLASS COUNTS (n=15000) ===", flush=True)
    print(plab.value_counts().to_string(), flush=True)
    print("\nPhysical Triggers Check:", flush=True)
    print("  dim>0 (58):", plab[X_te_raw["n_dim_chg"] > 0].value_counts().to_dict())
    print("  spk>0 (88):", plab[X_te_raw["n_spike_jumps"] > 0].value_counts().to_dict())
    print("  ns2>0 (341):", plab[X_te_raw["frac_ns2"] > 0].value_counts().to_dict())

    sub = pd.DataFrame({
        "id": sample_sub["id"],
        "label": plab.reindex(sample_sub["id"]).values,
    })
    assert len(sub) == 15000 and sub["label"].isna().sum() == 0 and set(sub["label"]).issubset(set(classes))
    sub.to_csv("5th_submission.csv", index=False)
    print(f"\nSaved 5th_submission.csv cleanly in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

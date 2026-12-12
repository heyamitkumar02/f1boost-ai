import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss, f1_score
from stack_and_submit_v4 import saerens_em_priors
from v4_utils import fast_macro_f1, eval_nested_mult_ultra, optimize_multipliers_ultra, optimize_expected_macro_f1_ultra

t0 = time.time()
DATA = "dark-fleet-round2"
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
folds = list(StratifiedGroupKFold(5).split(X_tr_raw, yi, X_tr_raw["enc_comp_id"].values))

oof_v4_s1 = (0.28*np.load("cache/oof_et_v4.npy") + 0.30*np.load("cache/oof_xgb_v4.npy") +
             0.22*np.load("cache/oof_mlp_v4.npy") + 0.12*np.load("cache/oof_lgb_v4.npy") + 0.08*np.load("cache/oof_cb_v4.npy"))
p_given = oof_v4_s1[np.arange(len(yi)), yi]
w_clean = np.where(p_given < 0.02, 0.04, np.where(p_given < 0.06, 0.32, 1.0)).astype(np.float32)
clean_mask = (p_given >= 0.05) | (X_tr_raw["n_dim_chg"].values > 0) | (X_tr_raw["n_spike_jumps"].values > 0) | ((X_tr_raw["frac_ns2"].values > 0) & (y_tr.values == "rescue_assist"))

model_names = [
    "et_v4", "xgb_v4", "lgb_v4", "cb_v4", "mlp_v4", "s2_et_v4", "s2_xgb_v4", "s2_lgb_v4",
    "et_v42", "xgb_v42", "mlp_la_v42", "brf_v42", "s2_et_v42", "s2_xgb_v42", "seq_v4"
]
oofs = [np.clip(np.load(f"cache/oof_{m}.npy"), 1e-6, 1.0) for m in model_names]
tes  = [np.clip(np.load(f"cache/te_{m}.npy"),  1e-6, 1.0) for m in model_names]
uns  = [np.clip(np.load(f"cache/un_{m}.npy"),  1e-6, 1.0) for m in model_names]

oof_spec_s = np.clip(np.load("cache/oof_spec_s_v42.npy"), 1e-6, 1.0)
te_spec_s  = np.clip(np.load("cache/te_spec_s_v42.npy"),  1e-6, 1.0)
un_spec_s  = np.clip(np.load("cache/un_spec_s_v42.npy"),  1e-6, 1.0)
oof_spec_f = np.clip(np.load("cache/oof_spec_f_v42.npy"), 1e-6, 1.0)
te_spec_f  = np.clip(np.load("cache/te_spec_f_v42.npy"),  1e-6, 1.0)
un_spec_f  = np.clip(np.load("cache/un_spec_f_v42.npy"),  1e-6, 1.0)

slow_cls = ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer", "rescue_assist"]
fish_cls = ["trawling", "longlining", "purse_seining", "mpa_fishing", "unlicensed_fishing", "going_dark", "catch_transshipment"]
s_idx = [c2i[c] for c in slow_cls]
f_idx = [c2i[c] for c in fish_cls]

# 1. Exact SLSQP simplex optimization with analytical gradient!
def fit_slsqp_simplex(oof_list, y_int, weights):
    M = len(oof_list)
    N = len(y_int)
    P_target = np.column_stack([o[np.arange(N), y_int] for o in oof_list])  # (N, M)
    w_norm = weights / weights.sum()

    def loss_and_grad(w):
        p = np.clip(P_target @ w, 1e-7, 1.0)
        loss = -np.sum(w_norm * np.log(p))
        grad = -((w_norm / p)[:, None] * P_target).sum(axis=0)
        return float(loss), grad

    res = minimize(
        loss_and_grad, np.ones(M) / M, jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(M)},
        options={"maxiter": 400, "ftol": 1e-8}
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()

oof_slsqp = np.zeros_like(oofs[0])
te_slsqp = np.zeros_like(tes[0])
un_slsqp = np.zeros_like(uns[0])
w_hist = []
for fold, (tr, va) in enumerate(folds):
    wf = fit_slsqp_simplex([o[tr] for o in oofs], yi[tr], w_clean[tr])
    w_hist.append(wf)
    oof_slsqp[va] = sum(wi * o[va] for wi, o in zip(wf, oofs))
    te_slsqp += sum(wi * t for wi, t in zip(wf, tes)) / 5.0
    un_slsqp += sum(wi * u for wi, u in zip(wf, uns)) / 5.0

mean_w = np.mean(w_hist, axis=0)
print("SLSQP CleanLogLoss Ensemble Weights:", {n: round(float(wi), 3) for n, wi in zip(model_names, mean_w)}, flush=True)

# 2. Geometric Log-Prob SLSQP blend
def fit_geom_slsqp(oof_list, y_int, weights):
    M = len(oof_list)
    N = len(y_int)
    w_norm = weights / weights.sum()
    log_oofs = [np.log(o) for o in oof_list]

    def loss_fn(w):
        logits = sum(wi * lo for wi, lo in zip(w, log_oofs))
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        p = exp_l[np.arange(N), y_int] / exp_l.sum(axis=1)
        return float(-np.sum(w_norm * np.log(np.clip(p, 1e-7, 1.0))))

    res = minimize(
        loss_fn, mean_w, method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"maxiter": 250}
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()

oof_geom = np.zeros_like(oofs[0])
te_geom = np.zeros_like(tes[0])
un_geom = np.zeros_like(uns[0])
for fold, (tr, va) in enumerate(folds):
    wg = fit_geom_slsqp([o[tr] for o in oofs], yi[tr], w_clean[tr])
    for idx_arr, dst, src_list in [(va, oof_geom, oofs)]:
        lg = sum(wi * np.log(s[idx_arr]) for wi, s in zip(wg, src_list))
        lg -= lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        dst[idx_arr] = e / e.sum(axis=1, keepdims=True)
    for dst, src_list in [(te_geom, tes), (un_geom, uns)]:
        lg = sum(wi * np.log(s) for wi, s in zip(wg, src_list))
        lg -= lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        dst += (e / e.sum(axis=1, keepdims=True)) / 5.0

# 3. Level-2 Per-Class L2 Logistic Regression Meta-Stacker (with physical triggers + specialists)
def build_meta_features(probs_list, sp_s, sp_f, raw_df, ext_df):
    parts = [np.log(np.clip(p, 1e-4, 1.0)) for p in probs_list]
    parts += [np.log(np.clip(sp_s, 1e-4, 1.0)), np.log(np.clip(sp_f, 1e-4, 1.0))]
    trig = np.column_stack([
        (raw_df["n_dim_chg"].values > 0).astype(np.float32),
        (raw_df["n_spike_jumps"].values > 0).astype(np.float32),
        (raw_df["frac_ns2"].values > 0).astype(np.float32),
        raw_df["has_lic"].values.astype(np.float32),
        raw_df["frac_ns7"].values.astype(np.float32),
        np.clip(raw_df["n_slow_in_mpa"].values, 0, 20).astype(np.float32) / 20.0,
        (ext_df["best_cpa_partner"].values != "NONE").astype(np.float32),
        np.clip(ext_df["cpa_off_slow_4km_h"].values, 0, 10).astype(np.float32) / 10.0,
        np.clip(ext_df["drift_cos_late"].fillna(0.0).values, -1, 1).astype(np.float32),
        raw_df["mg_dark_sig"].values.astype(np.float32),
    ])
    parts.append(trig)
    return np.hstack(parts).astype(np.float32)

M_tr = build_meta_features(oofs, oof_spec_s, oof_spec_f, X_tr_raw, e_tr)
M_te = build_meta_features(tes, te_spec_s, te_spec_f, X_te_raw, e_te)
M_un = build_meta_features(uns, un_spec_s, un_spec_f, X_un_raw, e_un)

oof_meta = np.zeros_like(oofs[0])
te_meta = np.zeros_like(tes[0])
un_meta = np.zeros_like(uns[0])
for fold, (tr, va) in enumerate(folds):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(M_tr[tr])
    Xva_s = sc.transform(M_tr[va])
    Xte_s = sc.transform(M_te)
    Xun_s = sc.transform(M_un)
    clf = LogisticRegression(C=0.015, max_iter=350)
    clf.fit(Xtr_s, yi[tr], sample_weight=w_clean[tr])
    oof_meta[va] = clf.predict_proba(Xva_s)
    te_meta += clf.predict_proba(Xte_s) / 5.0
    un_meta += clf.predict_proba(Xun_s) / 5.0

def report(tag, oo):
    f1_a, pr_a, _ = eval_nested_mult_ultra(oo, yi, folds, l2_reg=0.002)
    f1_c = fast_macro_f1(yi[clean_mask], pr_a[clean_mask], 18)
    lw_c, _ = optimize_multipliers_ultra(oo[clean_mask], yi[clean_mask], n_iters=5, l2_reg=0.002)
    f1_co = fast_macro_f1(yi[clean_mask], (np.log(np.clip(oo[clean_mask], 1e-12, 1.0)) + lw_c[None, :]).argmax(1), 18)
    ll = log_loss(yi, np.clip(oo, 1e-6, 1))
    cln_ll = log_loss(yi[clean_mask], np.clip(oo[clean_mask], 1e-6, 1))
    print(f"  [{tag:18s}] AS_F1={f1_a:.4f} Clean_F1={f1_c:.4f} CleanOpt={f1_co:.4f} | LL={ll:.4f} ClnLL={cln_ll:.4f}", flush=True)
    return f1_a, f1_co

print("\n=== ENSEMBLE COMBINER COMPARISON (All 15 Cached Models) ===", flush=True)
report("SLSQP-Lin", oof_slsqp)
report("SLSQP-Geom", oof_geom)
report("Meta-LogReg", oof_meta)

best_blend = None
best_score = -1.0
for a_lin, a_geo, a_met, a_hs, a_hf in [
    (0.50, 0.25, 0.25, 0.00, 0.00),
    (0.45, 0.30, 0.25, 0.12, 0.08),
    (0.35, 0.35, 0.30, 0.12, 0.08),
    (0.40, 0.20, 0.40, 0.10, 0.05),
    (0.55, 0.25, 0.20, 0.15, 0.10),
]:
    oo = a_lin * oof_slsqp + a_geo * oof_geom + a_met * oof_meta
    if a_hs > 0:
        ss = oo[:, s_idx].sum(axis=1, keepdims=True)
        oo[:, s_idx] = (1 - a_hs) * oo[:, s_idx] + a_hs * ss * oof_spec_s
    if a_hf > 0:
        sf = oo[:, f_idx].sum(axis=1, keepdims=True)
        oo[:, f_idx] = (1 - a_hf) * oo[:, f_idx] + a_hf * sf * oof_spec_f
    oo /= oo.sum(axis=1, keepdims=True)
    f1a, f1c = report(f"Mix({a_lin},{a_geo},{a_met},h={a_hs})", oo)
    sc = 0.4 * f1a + 0.6 * f1c
    if sc > best_score:
        best_score = sc
        best_blend = (a_lin, a_geo, a_met, a_hs, a_hf, oo)

a_lin, a_geo, a_met, a_hs, a_hf, oof_fin = best_blend
te_fin = a_lin * te_slsqp + a_geo * te_geom + a_met * te_meta
un_fin = a_lin * un_slsqp + a_geo * un_geom + a_met * un_meta
if a_hs > 0:
    te_fin[:, s_idx] = (1 - a_hs) * te_fin[:, s_idx] + a_hs * te_fin[:, s_idx].sum(1, keepdims=True) * te_spec_s
    un_fin[:, s_idx] = (1 - a_hs) * un_fin[:, s_idx] + a_hs * un_fin[:, s_idx].sum(1, keepdims=True) * un_spec_s
if a_hf > 0:
    te_fin[:, f_idx] = (1 - a_hf) * te_fin[:, f_idx] + a_hf * te_fin[:, f_idx].sum(1, keepdims=True) * te_spec_f
    un_fin[:, f_idx] = (1 - a_hf) * un_fin[:, f_idx] + a_hf * un_fin[:, f_idx].sum(1, keepdims=True) * un_spec_f
te_fin /= te_fin.sum(1, keepdims=True)
un_fin /= un_fin.sum(1, keepdims=True)

np.save("cache/oof_sub6_best.npy", oof_fin)
np.save("cache/te_sub6_best.npy", te_fin)
np.save("cache/un_sub6_best.npy", un_fin)

# 4. Calibrated Post-Processing WITHOUT research_survey / T-matrix blowup!
_, _, lw_as = eval_nested_mult_ultra(oof_fin, yi, folds, l2_reg=0.002)
lw_cln, _ = optimize_multipliers_ultra(oof_fin[clean_mask], yi[clean_mask], n_iters=6, l2_reg=0.002)
pi_src = np.bincount(yi, weights=w_clean, minlength=18) / w_clean.sum()
bb_probs = np.vstack([te_fin, un_fin])
_, _, bb_post_d08 = saerens_em_priors(bb_probs, pi_src, damp=0.08)
te_post = bb_post_d08[:len(te_fin)]
lw_bb_exp, _ = optimize_expected_macro_f1_ultra(bb_post_d08, n_iters=5, l2_reg=0.003)

sub1 = pd.read_csv("cache/submission_as_lw.csv").set_index("id")["label"]

print("\n=== POST-PROCESSING COMPARISON ON BAY OF BENGAL TEST ===")
for tag, lw_mix, p_eval in [
    ("Clean80+AS20", 0.80 * lw_cln + 0.20 * lw_as, te_fin),
    ("Clean70+AS15+BB15", 0.70 * lw_cln + 0.15 * lw_as + 0.15 * lw_bb_exp, te_post),
    ("Clean55+AS25+BB20", 0.55 * lw_cln + 0.25 * lw_as + 0.20 * lw_bb_exp, te_post),
]:
    pr = (np.log(np.clip(p_eval, 1e-12, 1.0)) + lw_mix[None, :]).argmax(1)
    s_ser = pd.Series([classes[i] for i in pr], index=X_te_raw.index)
    vc = s_ser.value_counts()
    match1 = (sub1 == s_ser.reindex(sub1.index)).mean()
    print(f"\n[{tag}] match_Sub1={match1:.4f} | research={vc.get('research_survey',0)} dark={vc.get('going_dark',0)} "
          f"trans={vc.get('catch_transshipment',0)} fuel={vc.get('fuel_transfer',0)} rescue={vc.get('rescue_assist',0)} "
          f"drift={vc.get('drifting_breakdown',0)} mpa={vc.get('mpa_fishing',0)} unlic={vc.get('unlicensed_fishing',0)} "
          f"id={vc.get('identity_swap',0)} spk={vc.get('gps_spoofing',0)}")
    out_csv = f"cache/cand_{tag.replace('+','_')}.csv"
    pd.DataFrame({"id": sample_sub["id"], "label": s_ser.reindex(sample_sub["id"]).values}).to_csv(out_csv, index=False)

# Save Clean70+AS15+BB15 as candidate 6th_submission.csv cleanly!
lw_best = 0.70 * lw_cln + 0.15 * lw_as + 0.15 * lw_bb_exp
pr_best = (np.log(np.clip(te_post, 1e-12, 1.0)) + lw_best[None, :]).argmax(1)
plab = pd.Series([classes[i] for i in pr_best], index=X_te_raw.index)
sub6 = pd.DataFrame({"id": sample_sub["id"], "label": plab.reindex(sample_sub["id"]).values})
assert len(sub6) == 15000 and sub6["label"].isna().sum() == 0
sub6.to_csv("5th_submission_v42_fixed.csv", index=False)
print(f"\nSaved 5th_submission_v42_fixed.csv cleanly in {time.time()-t0:.1f}s!", flush=True)

import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss, f1_score, classification_report
from v4_utils import fast_macro_f1, optimize_multipliers_ultra, eval_nested_mult_ultra, expected_macro_f1, optimize_expected_macro_f1_ultra

DATA = "dark-fleet-round2"


def saerens_em_priors(probs_target, pi_source, max_iter=60, tol=1e-5, damp=0.5):
    pi_t = pi_source.copy()
    for _ in range(max_iter):
        ratio = np.clip(pi_t / np.maximum(pi_source, 1e-9), 0.1, 15.0)
        unnorm = probs_target * ratio[None, :]
        post = unnorm / unnorm.sum(axis=1, keepdims=True)
        pi_new = post.mean(axis=0)
        if np.max(np.abs(pi_new - pi_t)) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    pi_damped = (1.0 - damp) * pi_source + damp * pi_t
    ratio = np.clip(pi_damped / np.maximum(pi_source, 1e-9), 0.1, 15.0)
    post = probs_target * ratio[None, :]
    post = post / post.sum(axis=1, keepdims=True)
    return pi_t, pi_damped, post


def fit_dirichlet_logloss(oof_list, y_int, weights):
    M = len(oof_list)
    logs = [np.clip(o, 1e-6, 1.0) for o in oof_list]

    def loss_fn(w):
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            return 10.0
        w = w / w.sum()
        p = sum(wi * oi for wi, oi in zip(w, logs))
        p_y = p[np.arange(len(y_int)), y_int]
        return float(-np.sum(weights * np.log(np.clip(p_y, 1e-6, 1.0))) / weights.sum())

    res = minimize(loss_fn, np.ones(M) / M, method="Nelder-Mead", options={"maxiter": 600})
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def fit_geom_weights_logloss(oof_list, y_int, weights):
    M = len(oof_list)
    log_mats = [np.log(np.clip(o, 1e-6, 1.0)) for o in oof_list]

    def loss_fn(w):
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            return 10.0
        w = w / w.sum()
        logits = sum(wi * lm for wi, lm in zip(w, log_mats))
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        p = exp_l / exp_l.sum(axis=1, keepdims=True)
        p_y = p[np.arange(len(y_int)), y_int]
        return float(-np.sum(weights * np.log(np.clip(p_y, 1e-6, 1.0))) / weights.sum())

    res = minimize(loss_fn, np.ones(M) / M, method="Nelder-Mead", options={"maxiter": 600})
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main():
    t0 = time.time()
    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    sample_sub = pd.read_csv(f"{DATA}/sample_submission.csv")
    X_tr = pd.read_parquet("cache/features_train_v4.parquet")
    X_te = pd.read_parquet("cache/features_test_v4.parquet")
    X_un = pd.read_parquet("cache/features_unlab_v4.parquet")
    y_tr = labels.reindex(X_tr.index)
    classes = sorted(y_tr.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(c2i).values
    groups = X_tr["enc_comp_id"].values
    folds = list(StratifiedGroupKFold(n_splits=5).split(X_tr, y_int, groups))

    model_names = [
        "lgb_v4", "et_v4", "xgb_v4", "cb_v4", "mlp_v4", "seq_v4",
        "s2_lgb_v4", "s2_et_v4", "s2_xgb_v4", "s2_cb_v4", "s2_mlp_v4",
    ]
    oofs, tes, uns = [], [], []
    kept_names = []
    for m in model_names:
        try:
            oofs.append(np.load(f"cache/oof_{m}.npy"))
            tes.append(np.load(f"cache/te_{m}.npy"))
            uns.append(np.load(f"cache/un_{m}.npy"))
            kept_names.append(m)
        except FileNotFoundError:
            print(f"Skipping missing model {m}", flush=True)

    print("=== INDIVIDUAL CLEAN V4 MODELS CV SUMMARY ===")
    for m, o in zip(kept_names, oofs):
        f1_raw = fast_macro_f1(y_int, o.argmax(1), 18)
        f1_opt, _, _ = eval_nested_mult_ultra(o, y_int, folds, l2_reg=0.001)
        ll = log_loss(y_int, np.clip(o, 1e-6, 1.0))
        p_id = o[X_tr["n_dim_chg"] > 0, c2i["identity_swap"]].mean()
        p_spk = o[X_tr["n_spike_jumps"] > 0, c2i["gps_spoofing"]].mean()
        p_rsc = o[(X_tr["frac_ns2"] > 0) & (y_tr == "rescue_assist"), c2i["rescue_assist"]].mean()
        print(f"  {m:12s}: argmax={f1_raw:.4f} | nested_F1={f1_opt:.4f} | ll={ll:.4f} | P(id)={p_id:.3f} P(spk)={p_spk:.3f} P(rsc)={p_rsc:.3f}")

    # Weight optimization ONLY on clean core + full OOF comparison (nested inside folds!)
    oof_s1 = sum(o for m, o in zip(kept_names, oofs) if not m.startswith("s2_")) / sum(1 for m in kept_names if not m.startswith("s2_"))
    p_given = oof_s1[np.arange(len(y_int)), y_int]
    w_clean = np.where(p_given < 0.02, 0.03, np.where(p_given < 0.06, 0.30, 1.0)).astype(np.float64)

    # 1. Nested Arithmetic Blend (weighted optimizing clean LogLoss per fold)
    oof_arith = np.zeros_like(oofs[0])
    te_arith = np.zeros_like(tes[0])
    un_arith = np.zeros_like(uns[0])
    for fold, (tr, va) in enumerate(folds):
        w_f = fit_dirichlet_logloss([o[tr] for o in oofs], y_int[tr], w_clean[tr])
        oof_arith[va] = sum(wi * o[va] for wi, o in zip(w_f, oofs))
        te_arith += sum(wi * t for wi, t in zip(w_f, tes)) / 5.0
        un_arith += sum(wi * u for wi, u in zip(w_f, uns)) / 5.0
        if fold == 4:
            print("\nArith weights (fold 4):", {n: round(float(wi), 3) for n, wi in zip(kept_names, w_f)})

    # 2. Nested Geometric Blend
    oof_geom = np.zeros_like(oofs[0])
    te_geom = np.zeros_like(tes[0])
    un_geom = np.zeros_like(uns[0])
    for fold, (tr, va) in enumerate(folds):
        w_g = fit_geom_weights_logloss([o[tr] for o in oofs], y_int[tr], w_clean[tr])
        def apply_g(mats):
            lg = sum(wi * np.log(np.clip(mat, 1e-6, 1.0)) for wi, mat in zip(w_g, mats))
            lg -= lg.max(axis=1, keepdims=True)
            e = np.exp(lg)
            return e / e.sum(axis=1, keepdims=True)
        oof_geom[va] = apply_g([o[va] for o in oofs])
        te_geom += apply_g(tes) / 5.0
        un_geom += apply_g(uns) / 5.0
        if fold == 4:
            print("Geom weights (fold 4):", {n: round(float(wi), 3) for n, wi in zip(kept_names, w_g)})

    # 3. Calibrated Meta-LogisticRegression Stacker on log-probs (strictly nested OOF!)
    meta_X_tr = np.hstack([np.log(np.clip(o, 1e-5, 1.0)) for o in oofs])
    meta_X_te = np.hstack([np.log(np.clip(t, 1e-5, 1.0)) for t in tes])
    meta_X_un = np.hstack([np.log(np.clip(u, 1e-5, 1.0)) for u in uns])
    oof_stack = np.zeros_like(oofs[0])
    te_stack = np.zeros_like(tes[0])
    un_stack = np.zeros_like(uns[0])
    for tr, va in folds:
        clf = LogisticRegression(C=0.03, max_iter=400)
        clf.fit(meta_X_tr[tr], y_int[tr], sample_weight=w_clean[tr])
        oof_stack[va] = clf.predict_proba(meta_X_tr[va])
        te_stack += clf.predict_proba(meta_X_te) / 5.0
        un_stack += clf.predict_proba(meta_X_un) / 5.0

    # Compare Arith, Geom, LogStack, Hybrid!
    oof_hyb = 0.50 * oof_arith + 0.30 * oof_geom + 0.20 * oof_stack
    te_hyb = 0.50 * te_arith + 0.30 * te_geom + 0.20 * te_stack
    un_hyb = 0.50 * un_arith + 0.30 * un_geom + 0.20 * un_stack

    print("\n=== ENSEMBLE COMPARISON (AS 5-FOLD NESTED CV & CLEAN-CORE CV) ===")
    clean_mask = (p_given >= 0.05) | (X_tr["n_dim_chg"].values > 0) | (X_tr["n_spike_jumps"].values > 0) | ((X_tr["frac_ns2"].values > 0) & (y_tr.values == "rescue_assist"))
    for ename, o in [("Arith-Ens", oof_arith), ("Geom-Ens", oof_geom), ("LogStack", oof_stack), ("Hybrid-Best", oof_hyb)]:
        f1_all, p_all, _ = eval_nested_mult_ultra(o, y_int, folds, l2_reg=0.001)
        # Clean-core evaluation mimicking uncorrupted test evaluation!
        f1_cln = fast_macro_f1(y_int[clean_mask], p_all[clean_mask], 18)
        ll_cln = log_loss(y_int[clean_mask], np.clip(o[clean_mask], 1e-6, 1.0))
        print(f"  {ename:14s}: All_AS_F1={f1_all:.4f} | CleanCore_F1={f1_cln:.4f} | CleanCore_LL={ll_cln:.4f}")

    # Use best blend (or pick dynamically based on All_AS_F1 & CleanCore_LL)
    candidates = [
        ("Arith", oof_arith, te_arith, un_arith),
        ("Geom", oof_geom, te_geom, un_geom),
        ("Hyb", oof_hyb, te_hyb, un_hyb),
    ]
    best_name, best_oof, best_te, best_un = max(candidates, key=lambda x: eval_nested_mult_ultra(x[1], y_int, folds, l2_reg=0.001)[0])
    print(f"\nSelected best ensemble: {best_name}")

    f1_best, oof_preds, lw_as_all = eval_nested_mult_ultra(best_oof, y_int, folds, l2_reg=0.001)
    # Also compute Clean-Core multipliers (how multipliers look without the 10% label noise distortion!)
    lw_clean, _ = optimize_multipliers_ultra(best_oof[clean_mask], y_int[clean_mask], n_iters=5, l2_reg=0.002)

    # Compare per-class F1 vs previous best V1 (0.3786)!
    f1_cls = f1_score(y_int, oof_preds, average=None)
    print("\n=== FINAL V4 OOF PER-CLASS BREAKDOWN ===")
    for i, c in enumerate(classes):
        print(f"  {c:22s}: F1={f1_cls[i]:.4f} (pred={(oof_preds==i).sum():4d}, true={(y_int==i).sum():4d})")

    # Bay of Bengal Unsupervised Prior Shift & Expected Macro-F1
    pi_source = np.bincount(y_int, weights=w_clean, minlength=18)
    pi_source = pi_source / pi_source.sum()
    bb_probs = np.vstack([best_te, best_un])
    pi_bb_full, pi_bb_damp, bb_post = saerens_em_priors(bb_probs, pi_source, damp=0.4)
    te_post = bb_post[:len(best_te)]

    lw_bb_exp, exp_f1_bb = optimize_expected_macro_f1_ultra(bb_post, n_iters=5, l2_reg=0.002)
    lw_as_unlab_exp, exp_f1_as = optimize_expected_macro_f1_ultra(best_oof, n_iters=5, l2_reg=0.002)

    print(f"\nExpected Macro-F1 (AS_OOF unlab={exp_f1_as:.4f} | BB_40k={exp_f1_bb:.4f})")
    print("=== PRIOR & MULTIPLIER CHECK ===")
    for i, c in enumerate(classes):
        print(f"  {c:22s}: CleanAS={pi_source[i]:.4f} BB_EM={pi_bb_full[i]:.4f} | lw_AS={lw_as_all[i]:+.2f} lw_Cln={lw_clean[i]:+.2f} lw_BBexp={lw_bb_exp[i]:+.2f}")

    # Test 4 Post-Processing Candidates on Test:
    # A: AS nested lw directly on raw te probs
    # B: 0.5*lw_AS + 0.5*lw_BBexp on lightly EM-damped te_post (same formula as s1 0.4072!)
    # C: Pure BB_exp on lightly EM-damped te_post
    # D: 0.35*lw_AS + 0.35*lw_Cln + 0.30*lw_BBexp on raw te probs (no EM distortion!)
    preds_A = (np.log(np.clip(best_te, 1e-12, 1.0)) + lw_as_all[None, :]).argmax(axis=1)
    preds_B = (np.log(np.clip(te_post, 1e-12, 1.0)) + (0.5 * lw_as_all + 0.5 * lw_bb_exp)[None, :]).argmax(axis=1)
    preds_C = (np.log(np.clip(te_post, 1e-12, 1.0)) + lw_bb_exp[None, :]).argmax(axis=1)
    lw_raw_bb_exp, _ = optimize_expected_macro_f1_ultra(bb_probs, n_iters=5, l2_reg=0.002)
    preds_D = (np.log(np.clip(best_te, 1e-12, 1.0)) + (0.5 * lw_as_all + 0.5 * lw_raw_bb_exp)[None, :]).argmax(axis=1)

    comp = pd.DataFrame({
        "A_as_lw": pd.Series([classes[i] for i in preds_A]).value_counts(),
        "B_s1_formula": pd.Series([classes[i] for i in preds_B]).value_counts(),
        "C_em_bbexp": pd.Series([classes[i] for i in preds_C]).value_counts(),
        "D_noEM_blend": pd.Series([classes[i] for i in preds_D]).value_counts(),
    }).fillna(0).astype(int)
    print("\n=== TEST PREDICTION CLASS COUNTS (n=15000) ===")
    print(comp.to_string())

    # Compare B_s1_formula vs D_noEM_blend on Bay of Bengal physical sanity checks!
    for tag, p_idx in [("B_s1_formula", preds_B), ("D_noEM_blend", preds_D)]:
        plab = pd.Series([classes[i] for i in p_idx], index=X_te.index)
        print(f"\n[{tag}] PHYSICAL CHECKS:")
        print("  dim>0 (n=58):", plab[X_te["n_dim_chg"] > 0].value_counts().to_dict())
        print("  spk>0 (n=88):", plab[X_te["n_spike_jumps"] > 0].value_counts().to_dict())
        print("  ns2>0 (n=341):", plab[X_te["frac_ns2"] > 0].value_counts().to_dict())
        print("  tight_rescue==1:", plab[X_te["any_tight_rescue"] == 1].value_counts().head(4).to_dict())
        print("  foc & tanker:", plab[(X_te["vessel_type"]=="tanker") & (X_te["is_foc_all"]==1)].value_counts().head(4).to_dict())
        print("  vessel_type vs at_anchor/rendezvous shore<30:",
              "anch<30=", ((plab=="at_anchor")&(X_te["shore_mean"]<30)).sum(),
              "rend<30=", ((plab=="rendezvous_wait")&(X_te["shore_mean"]<30)).sum(),
              "rend>80=", ((plab=="rendezvous_wait")&(X_te["shore_mean"]>80)).sum())

    # Save predictions cleanly! Save D_noEM_blend vs B_s1_formula -> inspect before picking final 4th_submission.csv!
    pd.DataFrame({"id": sample_sub["id"], "label": pd.Series([classes[i] for i in preds_B], index=X_te.index).reindex(sample_sub["id"]).values}).to_csv("cache/v4_sub_B.csv", index=False)
    pd.DataFrame({"id": sample_sub["id"], "label": pd.Series([classes[i] for i in preds_D], index=X_te.index).reindex(sample_sub["id"]).values}).to_csv("cache/v4_sub_D.csv", index=False)
    pd.DataFrame({"id": sample_sub["id"], "label": pd.Series([classes[i] for i in preds_A], index=X_te.index).reindex(sample_sub["id"]).values}).to_csv("cache/v4_sub_A.csv", index=False)
    # Save best candidate to 4th_submission.csv (also inspect both A/B/D counts before telling user!)
    np.save("cache/oof_v4_best.npy", best_oof)
    np.save("cache/te_v4_best.npy", best_te)
    np.save("cache/un_v4_best.npy", best_un)
    print(f"\nFinished stacking & candidate generation in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()

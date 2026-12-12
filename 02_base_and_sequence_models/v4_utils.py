import numpy as np
import pandas as pd

# Features explicitly removed because of direct sea-identity or severe AS->BB domain shift:
V4_DROP_COLS = {
    # Sea identifiers / timestamps / absolute coordinates / graph IDs
    "ts_min", "ts_max", "lat_mean", "lon_mean", "lat_min", "lat_max",
    "lon_min", "lon_max", "first_lat", "first_lon", "last_lat", "last_lon",
    "enc_comp_id", "best_tight_partner", "best_interp_partner",
    "days_since_last_reg", "log_days_since_reg",
    # Raw shifted cadence / ping count / track span / day-night-length features
    "n_pings", "dt_med_min", "dt_p95_h", "dt_max_h", "pings_per_h", "dur_h",
    "dt_p95_ratio", "dt_max_ratio", "n_gaps_2h", "n_gaps_3h",
    "dt_max_over_q50", "dt_max_over_q90", "dt_max_over_q90_vt_pct", "dt_p95_h_vt_pct",
    "gap_diff_max", "gap_diff_sum", "gap_diff_over_sog", "gap_diff_sum_over_sog",
    "n_gap_diff_gt5", "n_gaps_T_15h", "n_gaps_T_30h", "max_gap_both_T", "max_gap_shore",
    "dt_med_min_sea_pct", "pings_per_h_sea_pct", "pings_per_h_vt_pct", "pings_per_h_vt_z",
    "dt_max_h_sea_pct", "rot_abs_max", "rot_abs_mean", "rot_abs_mean_vt_pct",
    "lat_std", "lon_std", "dest_approach_km", "dup_cnt", "hours_since_last_pc",
    "mg_step_km", "mg_excess_km", "mg_step_km_vt_pct", "mg_excess_km_vt_pct", "mg_sog_rel", "mg_dark_sig",
    # Raw shifted speeds (~19% slower in BB except longlining 8.2kt & slow anchor)
    "sog_mean", "sog_min", "sog_p10", "sog_p25", "sog_p50", "sog_p75", "sog_p90", "sog_max",
    "sog_t1", "sog_t2", "sog_t3", "sog_first5", "sog_last5",
    "sog_std", "sog_iqr", "sog_range", "sog_drop", "sog_drop_low", "sog_dip", "sog_phase_range",
    "sog_max_low", "sog_p90_over_p10", "sog_15_5", "sog_5_9", "sog_gt_9",
    "sog_03_15", "sog_lt_03", "sog_cv", "sog_iqr_rel", "sog_p90_m_p10_rel",
    "sog_phase_range_rel", "sog_max_rel_p50", "sog_max_over_p50", "sog_drop_rel", "sog_dip_ratio",
    "dsog_mean", "dsog_std", "dsog_p90", "dsog_max",
    "dsog_mean_vt_pct", "dsog_p90_vt_pct", "dsog_max_vt_pct",
    "sog_p50_vt_pct", "sog_max_vt_pct", "sog_iqr_vt_pct", "sog_range_vt_pct",
    "sog_first5_vt_pct", "sog_last5_vt_pct", "sog_t1_vt_pct", "sog_t3_vt_pct",
    "night_sog_diff", "sog_over_curr", "sog_over_curr_rel", "net_drift_over_sog", "net_drift_over_curr",
    "sog_near_curr", "sog_near_curr_last", "sog_ac1", "sog_ac2",
    "enc_best_self_sog", "enc_best_part_sog", "enc_best_part_sog_all",
    # Cadence-sensitive turning / bearing / straightness raw versions (kept via _vt_pct!)
    "brg_cog_err_mean", "brg_cog_err_max", "straightness", "turn30", "turn90", "turn_net_ratio",
    "hdg_err_mean", "hdg_err_p90", "hdg_err_max", "dcog_mean", "dcog_std", "dcog_p50", "dcog_p90", "dcog_max",
    "turn_net_sum", "total_km", "net_km", "bbox_km", "mutual_swap", "n_ns_uniq", "n_lic", "n_sectors",
    # Short-dt jitter leak (BB 40s bursts trigger huge |calc_sog - sog|; replaced by n_spike_12 / step_err_at_dim)
    "sog_err_mean", "sog_err_p95", "sog_err_max", "n_sog_err_gt5", "n_sog_err_gt20",
    "step_err_km_max", "step_err_km_p95", "n_step_err_gt5", "n_step_err_gt15", "step_err_km_max_vt_pct",
    # Raw vessel dimensions (~0.81x smaller ships in BB; replaced by length_m_vt_pct / log_tonnage_vt_pct)
    "length_m", "gross_tonnage", "log_tonnage", "tonnage_per_len2", "dim_sum_first",
    "draught_mean", "draught_len_ratio", "dim_len_mismatch", "draught_mean_vt_pct", "dim_sum_first_vt_pct",
    "draught_over_p50_vt", "tonnage_rel_len2", "dim_len_mismatch_rel",
    # Raw shifted depth / shore / RSSI / weather / receiver
    "depth_mean", "depth_min", "depth_max", "depth_min_vt_pct", "depth_max_vt_pct",
    "shore_mean", "shore_min", "shore_max", "shore_min_vt_pct", "shore_max_vt_pct",
    "rssi_mean", "rssi_std", "rssi_jump_max", "curr_mean", "wind_mean", "wave_mean", "frac_T",
    "min_zd_km", "mean_zd_km", "exact_mpa_zd_km", "min_zd_km_vt_pct", "exact_mpa_zd_km_vt_pct",
    "min_real_port_km", "dist_offshore_anch_km", "dest_dist_start", "dest_dist_end", "dist_from_last_port_km",
    "min_real_port_km_vt_pct", "dist_offshore_anch_km_vt_pct", "dest_dist_start_vt_pct",
    "dest_dist_end_vt_pct", "dist_from_last_port_km_vt_pct",
    # Unreliable global _sea_pct & _vt_z columns
    "sog_mean_sea_pct", "sog_p50_sea_pct", "sog_max_sea_pct", "depth_mean_sea_pct",
    "shore_mean_sea_pct", "rssi_mean_sea_pct", "curr_mean_sea_pct", "wind_mean_sea_pct",
    "sog_std_sea_pct", "sog_iqr_sea_pct", "sog_range_sea_pct", "min_zd_km_sea_pct",
    "enc_n_5km_sea_pct", "enc_total_bins_sea_pct",
    "sog_mean_vt_z", "sog_p50_vt_z", "sog_max_vt_z", "sog_std_vt_z",
    "depth_mean_vt_z", "shore_mean_vt_z", "rssi_mean_vt_z",
    # Raw density-dependent 5km / multi-ship encounter counts & tie-broken _cond_pct
    "enc_n_5km", "enc_total_bins", "enc_min_d", "enc_min_d_multi", "enc_max_bins",
    "enc_max_both_slow", "enc_any_fishing", "enc_partner_has_lic", "enc_n_2km", "enc_max_bins_2km",
    "enc_best_part_len", "enc_best_part_ton", "self_minus_part_len", "enc_best_part_len_cond_pct",
    "interp_min_d", "interp_min_d_off", "interp_dur_1km_h", "interp_dur_2km_h",
    "interp_off_dur_15km_h", "interp_off_slow_2km_h", "interp_n_partners_15km", "interp_n_off_15km",
    "interp_min_d_cond_pct", "interp_min_d_off_cond_pct",
    # Replaced V2 composites & shifted MPA ping counts
    "drift_signal", "matched_gear_ok", "gear_mismatch", "slow_mpa_ratio", "mid_mpa_ratio",
    "n_in_mpa", "n_slow_in_mpa", "n_mid_in_mpa", "n_ns7_in_mpa",
}


def get_v4_feature_cols(df):
    return [c for c in df.columns if c not in V4_DROP_COLS]


def apply_v4_sweet_prep(df):
    """Apply V4-Sweet feature normalization and drop ONLY domain-leaking or raw/pct duplicate pairs."""
    SWEET_DROP = {
        # Sea identifiers / coords / ids
        "ts_min", "ts_max", "lat_mean", "lon_mean", "lat_min", "lat_max",
        "lon_min", "lon_max", "first_lat", "first_lon", "last_lat", "last_lon",
        "enc_comp_id", "best_tight_partner", "best_interp_partner",
        "days_since_last_reg", "log_days_since_reg",
        # Cadence / sparsity / error leaks
        "n_pings", "dt_med_min", "dt_p95_h", "dt_max_h", "pings_per_h", "dur_h",
        "dt_p95_ratio", "dt_max_ratio", "n_gaps_2h", "n_gaps_3h",
        "dt_max_over_q50", "dt_max_over_q90", "dt_max_over_q90_vt_pct", "dt_p95_h_vt_pct",
        "gap_diff_max", "gap_diff_sum", "gap_diff_over_sog", "gap_diff_sum_over_sog",
        "n_gap_diff_gt5", "n_gaps_T_15h", "n_gaps_T_30h", "max_gap_both_T", "max_gap_shore",
        "dt_med_min_sea_pct", "pings_per_h_sea_pct", "pings_per_h_vt_pct", "pings_per_h_vt_z",
        "dt_max_h_sea_pct", "rot_abs_max", "rot_abs_mean", "rot_abs_mean_vt_pct",
        "n_step_err_gt5", "sog_err_mean", "sog_err_p95", "sog_err_max", "n_sog_err_gt5", "n_sog_err_gt20",
        "step_err_km_max", "step_err_km_p95", "step_err_km_max_vt_pct",
        "mg_step_km", "mg_excess_km", "mg_step_km_vt_pct", "mg_excess_km_vt_pct", "mg_sog_rel", "mg_dark_sig",
        # Raw shifted speeds + tie-leaking discrete quantiles
        "sog_mean", "sog_min", "sog_p10", "sog_p25", "sog_p50", "sog_p75", "sog_p90", "sog_max",
        "sog_t1", "sog_t2", "sog_t3", "sog_first5", "sog_last5",
        "sog_std", "sog_iqr", "sog_range", "sog_drop", "sog_drop_low", "sog_dip", "sog_phase_range",
        "sog_max_low", "sog_p90_over_p10", "sog_15_5", "sog_5_9", "sog_gt_9",
        "sog_cv", "sog_iqr_rel", "sog_p90_m_p10_rel", "sog_max_over_p50", "sog_max_rel_p50",
        "sog_p50_vt_pct", "sog_iqr_vt_pct", "sog_range_vt_pct", "sog_max_vt_pct",
        "night_sog_diff", "dsog_mean", "dsog_std", "dsog_p90", "dsog_max",
        "dsog_mean_vt_pct", "dsog_p90_vt_pct", "dsog_max_vt_pct",
        "enc_best_self_sog", "enc_best_part_sog", "enc_best_part_sog_all",
        # Raw hull dimensions
        "length_m", "gross_tonnage", "log_tonnage", "tonnage_per_len2", "dim_sum_first",
        "draught_mean", "draught_len_ratio", "dim_len_mismatch", "draught_mean_vt_pct", "dim_sum_first_vt_pct",
        "enc_best_part_len", "enc_best_part_ton", "self_minus_part_len", "enc_best_part_len_cond_pct",
        # Raw environment / geo distances paired with _vt_pct (dropping raw prevents sea curve reconstruction!)
        "depth_mean", "depth_min", "depth_max", "depth_min_vt_pct", "depth_max_vt_pct",
        "rssi_mean", "curr_mean", "wind_mean", "wave_mean", "frac_T",
        "lat_std", "lon_std", "dest_approach_km", "total_km", "net_km", "bbox_km",
        "shore_mean", "shore_min", "shore_max", "shore_min_vt_pct", "shore_max_vt_pct",
        "min_real_port_km", "dist_offshore_anch_km", "dest_dist_start", "dest_dist_end", "dist_from_last_port_km",
        "min_real_port_km_vt_pct", "dist_offshore_anch_km_vt_pct", "dest_dist_start_vt_pct", "dest_dist_end_vt_pct",
        "brg_cog_err_mean", "brg_cog_err_max", "straightness", "turn30", "turn90", "turn_net_ratio", "turn_net_sum", "dup_cnt", "sog_dip_ratio", "mutual_swap",
        "dcog_mean", "dcog_std", "dcog_p50", "dcog_p90", "dcog_max", "hdg_err_mean", "hdg_err_p90", "hdg_err_max",
        "sog_phase_range_rel", "sog_03_15", "dim_len_mismatch_rel", "hours_since_last_pc",
        "rssi_std", "rssi_jump_max", "n_ns_uniq", "exact_mpa_zd_km", "min_zd_km", "draught_over_p50_vt", "tonnage_rel_len2",
        # Zero-inflated _sea_pct / _vt_z / tie-heavy _vt_pct
        "sog_mean_sea_pct", "sog_p50_sea_pct", "sog_max_sea_pct", "depth_mean_sea_pct",
        "shore_mean_sea_pct", "rssi_mean_sea_pct", "curr_mean_sea_pct", "wind_mean_sea_pct",
        "sog_std_sea_pct", "sog_iqr_sea_pct", "sog_range_sea_pct", "min_zd_km_sea_pct",
        "enc_n_5km_sea_pct", "enc_total_bins_sea_pct",
        "sog_mean_vt_z", "sog_p50_vt_z", "sog_max_vt_z", "sog_std_vt_z",
        "depth_mean_vt_z", "shore_mean_vt_z", "rssi_mean_vt_z",
        "n_lic_vt_pct", "turn90_vt_pct", "n_sectors_vt_pct", "turn30_vt_pct",
        "exact_mpa_zd_km_vt_pct", "min_zd_km_vt_pct", "dist_from_last_port_km_vt_pct",
        "interp_min_d_cond_pct", "interp_min_d_off_cond_pct", "mean_zd_km",
        # Density-dependent 5km encounters & raw MPA ping counts & broken V2 flags
        "enc_n_5km", "enc_total_bins", "enc_min_d", "enc_min_d_multi", "enc_max_bins",
        "enc_max_both_slow", "enc_any_fishing", "enc_partner_has_lic", "enc_n_2km", "enc_max_bins_2km",
        "interp_n_partners_15km", "interp_n_off_15km",
        "n_in_mpa", "n_slow_in_mpa", "n_mid_in_mpa", "n_ns7_in_mpa", "slow_mpa_ratio", "mid_mpa_ratio",
        "drift_signal", "matched_gear_ok", "gear_mismatch", "sog_over_curr", "sog_over_curr_rel", "net_drift_over_sog",
        "n_lic", "n_sectors",
    }
    cols = [c for c in df.columns if c not in SWEET_DROP]
    out = df[cols].copy()
    for c in ["dcog_mean", "dcog_std", "hdg_err_mean"]:
        if c in df.columns:
            out[f"{c}_vt_pct"] = df.groupby("vessel_type")[c].rank(pct=True).astype(np.float32)
    for c in ["interp_min_d", "interp_min_d_off", "interp_min_d_reefer", "interp_min_d_bunker", "interp_min_d_tug", "interp_min_d_tanker_slow", "interp_min_d_ns2"]:
        if c in out.columns:
            out[c] = np.minimum(out[c], 10.0)
    for c in ["interp_dur_1km_h", "interp_dur_2km_h", "interp_off_dur_15km_h", "interp_off_slow_2km_h"]:
        if c in out.columns:
            out[c] = np.minimum(out[c], 6.0)
    if "shore_mean" in df.columns:
        out["is_coastal_30km"] = (df["shore_mean"] < 30.0).astype(np.int8)
        out["is_offshore_80km"] = (df["shore_mean"] > 80.0).astype(np.int8)
    return out


def fast_macro_f1(y_true, y_pred, n_cls=18):
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_cls)
    pred_cnt = np.bincount(y_pred, minlength=n_cls)
    true_cnt = np.bincount(y_true, minlength=n_cls)
    denom = pred_cnt + true_cnt
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def optimize_multipliers_ultra(probs, y_true, n_iters=5, l2_reg=0.001):
    """Exact vectorized O(N + G*C) coordinate ascent maximizing Macro-F1."""
    n_cls = probs.shape[1]
    log_w = np.zeros(n_cls, dtype=np.float64)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    true_cnt = np.bincount(y_true, minlength=n_cls).astype(np.float64)
    best_sc = fast_macro_f1(y_true, log_p.argmax(axis=1), n_cls)
    grid = np.linspace(-2.5, 4.0, 261)
    G = len(grid)

    for _ in range(n_iters):
        for c in range(n_cls):
            scores_other = log_p + log_w[None, :]
            scores_other[:, c] = -1e9
            m_val = scores_other.max(axis=1)
            m_cls = scores_other.argmax(axis=1)
            thresh = m_val - log_p[:, c]

            b = np.searchsorted(grid, thresh, side="right")  # in [0..G]; grid[g] > thresh[i] iff g >= b[i]
            pc0 = np.bincount(m_cls, minlength=n_cls).astype(np.float64)
            tp0 = np.bincount(m_cls[y_true == m_cls], minlength=n_cls).astype(np.float64)

            delta_pc = np.zeros((G + 1, n_cls), dtype=np.float64)
            delta_tp = np.zeros((G + 1, n_cls), dtype=np.float64)
            np.add.at(delta_pc[:, c], b, 1.0)
            np.add.at(delta_pc, (b, m_cls), -1.0)

            mc = (y_true == c)
            mo = (y_true == m_cls)
            if mc.any():
                np.add.at(delta_tp[:, c], b[mc], 1.0)
            if mo.any():
                np.add.at(delta_tp, (b[mo], m_cls[mo]), -1.0)

            pc_all = pc0[None, :] + np.cumsum(delta_pc, axis=0)[:G]
            tp_all = tp0[None, :] + np.cumsum(delta_tp, axis=0)[:G]
            denom = np.maximum(pc_all + true_cnt[None, :], 1.0)
            scs = (2.0 * tp_all / denom).mean(axis=1)

            base_reg = (np.sum(log_w ** 2) - log_w[c] ** 2) / n_cls
            objs = scs - l2_reg * (base_reg + (grid ** 2) / n_cls)
            best_g = int(np.argmax(objs))
            cur_obj = best_sc - l2_reg * (np.sum(log_w ** 2) / n_cls)
            if objs[best_g] > cur_obj + 1e-12:
                log_w[c] = grid[best_g]
                best_sc = float(scs[best_g])

    preds = (log_p + log_w[None, :]).argmax(axis=1)
    return log_w, fast_macro_f1(y_true, preds, n_cls)


def eval_nested_mult_ultra(probs, y_true, folds, l2_reg=0.001):
    n_cls = probs.shape[1]
    oof_preds = np.zeros(len(y_true), dtype=int)
    fold_lws = []
    for tr_idx, va_idx in folds:
        lw, _ = optimize_multipliers_ultra(probs[tr_idx], y_true[tr_idx], n_iters=5, l2_reg=l2_reg)
        fold_lws.append(lw)
        oof_preds[va_idx] = (np.log(np.clip(probs[va_idx], 1e-12, 1.0)) + lw[None, :]).argmax(axis=1)
    return fast_macro_f1(y_true, oof_preds, n_cls), oof_preds, np.mean(fold_lws, axis=0)


def expected_macro_f1(probs, log_w):
    n_cls = probs.shape[1]
    preds = (np.log(np.clip(probs, 1e-12, 1.0)) + log_w[None, :]).argmax(axis=1)
    true_cnt = probs.sum(axis=0)
    pred_cnt = np.bincount(preds, minlength=n_cls).astype(np.float64)
    tp_exp = np.bincount(preds, weights=probs[np.arange(len(probs)), preds], minlength=n_cls)
    return float((2.0 * tp_exp / np.maximum(pred_cnt + true_cnt, 1e-9)).mean())


def optimize_expected_macro_f1_ultra(probs, n_iters=5, l2_reg=0.002):
    """Exact vectorized O(N + G*C) expected Macro-F1 optimizer (unsupervised on target probabilities)."""
    n_cls = probs.shape[1]
    log_w = np.zeros(n_cls, dtype=np.float64)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    true_cnt = probs.sum(axis=0)
    best_sc = expected_macro_f1(probs, log_w)
    grid = np.linspace(-2.5, 4.0, 261)
    G = len(grid)
    rows = np.arange(len(probs))

    for _ in range(n_iters):
        for c in range(n_cls):
            scores_other = log_p + log_w[None, :]
            scores_other[:, c] = -1e9
            m_val = scores_other.max(axis=1)
            m_cls = scores_other.argmax(axis=1)
            thresh = m_val - log_p[:, c]

            b = np.searchsorted(grid, thresh, side="right")
            pc0 = np.bincount(m_cls, minlength=n_cls).astype(np.float64)
            tp0 = np.bincount(m_cls, weights=probs[rows, m_cls], minlength=n_cls).astype(np.float64)

            delta_pc = np.zeros((G + 1, n_cls), dtype=np.float64)
            delta_tp = np.zeros((G + 1, n_cls), dtype=np.float64)
            np.add.at(delta_pc[:, c], b, 1.0)
            np.add.at(delta_pc, (b, m_cls), -1.0)
            np.add.at(delta_tp[:, c], b, probs[:, c])
            np.add.at(delta_tp, (b, m_cls), -probs[rows, m_cls])

            pc_all = pc0[None, :] + np.cumsum(delta_pc, axis=0)[:G]
            tp_all = tp0[None, :] + np.cumsum(delta_tp, axis=0)[:G]
            denom = np.maximum(pc_all + true_cnt[None, :], 1e-9)
            scs = (2.0 * tp_all / denom).mean(axis=1)

            base_reg = (np.sum(log_w ** 2) - log_w[c] ** 2) / n_cls
            objs = scs - l2_reg * (base_reg + (grid ** 2) / n_cls)
            best_g = int(np.argmax(objs))
            cur_obj = best_sc - l2_reg * (np.sum(log_w ** 2) / n_cls)
            if objs[best_g] > cur_obj + 1e-12:
                log_w[c] = grid[best_g]
                best_sc = float(scs[best_g])

    return log_w, expected_macro_f1(probs, log_w)

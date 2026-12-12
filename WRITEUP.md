# Round 2: Dark Fleet — Solution Summary

## 1. Domain Shift & Noisy-Label Formulation
- **Cross-Sea Transfer (Arabian Sea -> Bay of Bengal):** Spatial coordinates (`lat`, `lon`), sea-specific ports, and raw geography cause severe domain shift (`Adversarial AUC -> 1.0` when leaked). All features used in V4/V4.2 drop raw geography (`V4_DROP_COLS` in `v4_utils.py`) and normalize vessel kinematics using **within-sea, within-vessel-type percentile ranks** (`_vt_pct`) alongside physics-invariant triggers (`n_dim_chg`, `n_spike_jumps`, `frac_ns2`, licence validity `frac_sec_ok` / `frac_date_ok`, MPA speed ratios, and CPA partner encounters).
- **Label-Noise Robustness:** Training labels on the Arabian Sea contain systematic noise (~10% overall corruption, concentrated in rare operational behaviors). We compute clean sample confidence weights (`w_clean`) strictly via 5-fold `StratifiedGroupKFold` (grouped by encounter component `enc_comp_id` to prevent encounter leakage) from Stage-1 out-of-fold probabilities, down-weighting likely label-noise rows during Stage-2 training and post-processing.

## 2. Feature Engineering (`build_features.py` -> `build_v4_2_targeted.py`)
- **Kinematics & Dark Fleet Triggers:** Speed quantiles, acceleration/turning rates (`turn_60_125_frac`), heading-vs-COG misalignment (`hdg_cog_med`), ocean-current drift alignment (`net_drift_curr_cos`, `drift_cos_late`, `drift_wv_late`), speed drop below 1.8 kt (`sog_lt18_shift`), AIS dimension switches (`n_dim_chg`), GPS jump spikes (`n_spike_jumps`), navigation-status transitions (`frac_ns2`, `frac_ns7`), and longest dark-gap crossing MPAs (`mg_dark_sig`, `mg_crosses_mpa`, `mpa_sog_ratio`).
- **Vessel Encounters & Graph Propagation:** Close-point-of-approach (CPA) pairing across `train` and concatenated `test + unlabelled` tracks (`1.5 km`, `4.5 km`, and `7.5 km` radii), extracting partner vessel types (`cpa_min_d_reefer`, `cpa_min_d_bunker`, `cpa_min_d_tug`, `cpa_off_slow_4km_h`, `cpa_part_dr_chg`) and Stage-2 neighbor class probabilities.
- **Temporal Sequence Tensor (`build_seq_v4.py`):** 96 time bins x 6 channels (`SeqTrajResNet` with strided 1D convolutions + dilated residual block + temporal attention + static metadata head).

## 3. Model Diversity & Stacking (`build_fast_best_sub6.py`)
We combine **15 diverse out-of-fold models** plus **2 conditional specialists** (`Slow5` and `Fish7`):
- **V4 Models:** `lgb_v4`, `et_v4`, `xgb_v4`, `cb_v4`, `mlp_v4` (`TabResNet`), Stage-2 `s2_lgb_v4`, `s2_et_v4`, `s2_xgb_v4`.
- **V4.2 & Neural Sequence Models:** `et_v42` (LGBM-ExtraTrees), `xgb_v42` (2-seed depth 5/6), `mlp_la_v42` (Logit-Adjusted `TabResNet`, `tau=0.35`), `brf_v42` (`imblearn.BalancedRandomForestClassifier`), Stage-2 `s2_et_v42`, `s2_xgb_v42`, and `seq_v4` (`SeqTrajResNet`).
- **Combiner & Observed 5-Fold Nested CV (`StratifiedGroupKFold`, `n=25,000`):**
  - Best Single Model (`S2-XGB-V42`): `AS_F1=0.3774`, `CleanCore_F1=0.5126`, `CleanLogLoss=0.9598`
  - `SeqTrajResNet` (`SeqCNN-V4`): `AS_F1=0.3708`, `P(id|dim)=0.810`
  - `SLSQP-Geom`: `AS_F1=0.3758`, `Clean_F1=0.5105`, `LogLoss=1.2222`
  - **Final Blend (`0.55 SLSQP-Lin + 0.25 SLSQP-Geom + 0.20 L2 Meta-LogReg` + hierarchical `Slow5`/`Fish7`):** `AS_F1=0.3767`, `Clean_F1=0.5123`, `CleanOpt_F1=0.5194`, `LogLoss=1.2250`, `CleanLogLoss=0.9439`.

## 4. Macro-F1 Post-Processing & Reproducibility
- Threshold log-multipliers are fitted using regularized coordinate ascent (`optimize_multipliers_ultra`) blending **CleanCore** multipliers (70%), nested **All-AS** multipliers (15%), and damped **Bay of Bengal** Saerens EM + expected Macro-F1 adjustment (`damp=0.08`, 15%), preventing rare-class collapse and majority-class over-inflation.
- Run `python reproduce_best.py --full` (from raw parquets) or `python reproduce_best.py --from-cache` (from cached predictions) to reproduce and verify `5th_submission_v42_fixed.csv`.

# Round 2: Dark Fleet — Ordered Reproducible Code Submission

This directory contains the complete, ordered codebase that produces **`5th_submission_v42_fixed.csv`** from `dark-fleet-round2/` (`train_pings.parquet`, `test_pings.parquet`, `unlabelled_pings.parquet`, `train_labels.csv`, and auxiliary metadata CSVs).

## Quick Start (from project root containing `dark-fleet-round2/`)
```bash
python final_code_submission/reproduce_best.py --full
```
Or, if cached stage predictions exist in `cache/`:
```bash
python final_code_submission/reproduce_best.py --from-cache
```

---

## Folder Structure & Execution Order

### `01_feature_engineering/` — Cross-Sea Feature Pipeline
All raw geographic leaks (`lat`, `lon`, sea-specific port IDs, raw coastal coordinates) are excluded via `V4_DROP_COLS`, while vessel kinematics are normalized using within-sea, within-vessel-type percentiles (`_vt_pct`).
1. `build_features.py` — Ship kinematics, speeds, turns, AIS dimension changes (`n_dim_chg`), GPS spikes (`n_spike_jumps`), navigation status transitions (`frac_ns2`, `frac_ns7`), licence/registry/port-call matching.
2. `add_extra_features.py` — Drift-vs-current residuals, dark-gap kinematics, and encounter summaries.
3. `add_v2_features.py` — Sea-invariant percentile normalization (`_vt_pct`) across Arabian Sea and Bay of Bengal.
4. `add_v3_tight_features.py` — Tight CPA encounter flags (`any_tight_rescue`, `any_tight_transship`, `any_tight_fuel`) and interpolated partner types.
5. `build_v4_features.py` — Enhanced V4 matrix (`features_{train,test,unlab}_v4.parquet`): MPA transitions, license-date validity, and dark-gap crossings.
6. `build_seq_v4.py` — 96 time-bin x 6-channel AIS sequence tensors (`seq_{train,test,unlab}_v4.npy`).
7. `build_v4_2_targeted.py` — V4.2 surgical features (`v42_extra_*.parquet`): late current-drift cosines (`drift_cos_late`, `sog_lt18_shift`), widened 4–7.5 km CPA encounters (`cpa_off_slow_4km_h`, partner draught changes), and MPA internal speed ratios.

### `02_base_and_sequence_models/` — Stage-1 Tabular & Sequence Models (5-Fold `StratifiedGroupKFold`)
8. `v4_utils.py` — Shared cross-sea column filtering (`apply_v4_sweet_prep`), coordinate-ascent threshold optimizer (`optimize_multipliers_ultra`), nested evaluation (`eval_nested_mult_ultra`), and fast Macro-F1 scoring. *(Helper module)*
   - `train_v2_part1.py` — V2 clean sample weighting utilities. *(Helper module)*
   - `train_mlp.py` — PyTorch `TabResNet` architecture + V1 MLP OOF predictions.
9. `train_models.py` — Stage-0 V1 LightGBM baseline OOF predictions (used for initial noisy-label sample weighting).
10. `train_v3_stage1.py` — V3 Stage-1 LightGBM, XGBoost, and `TabResNet` OOF predictions.
11. `train_v4_stage1.py` — V4 Stage-1 LightGBM, LGBM-ExtraTrees, XGBoost, CatBoost, and `TabResNet` (`lgb_v4`, `et_v4`, `xgb_v4`, `cb_v4`, `mlp_v4`).
12. `train_seq_v4.py` — Strided 1D-Conv + dilated residual + temporal-attention `SeqTrajResNet` (`seq_v4`, nested `AS_F1=0.3708`, `P(id|dim)=0.810`).

### `03_stage2_graph_and_v42/` — CPA Encounter Graph & V4.2 Specialist Models
- `train_v4_stage2.py` — `add_v4_graph_features` neighbor probability propagation helper.
13. `run_s2_trees_and_submit.py` — V4 Stage-2 graph models (`s2_lgb_v4`, `s2_et_v4`, `s2_xgb_v4`).
14. `train_v42_and_stack.py` — Trains V4.2 LGBM-ET (`et_v42`: `0.3720`), 2-seed XGBoost (`xgb_v42`: `0.3743`), class-balanced `BalancedRandomForestClassifier` (`brf_v42`: `P(id)=0.874`, `P(rsc)=0.555`), Logit-Adjusted `TabResNet-LA` (`mlp_la_v42`: `P(id)=0.993`), conditional sub-cluster specialists (`Slow5`, `Fish7`), and V4.2 Stage-2 CPA graph models (`s2_et_v42`: `0.3699`, best single model **`s2_xgb_v42`: `AS_F1=0.3774`, `Clean_F1=0.5126`**).

### `04_ensemble_and_calibration/` — Multi-Combiner Blending & Post-Processing
- `stack_and_submit_v4.py` — Damped Saerens EM domain-prior helper (`saerens_em_priors`).
15. `build_fast_best_sub6.py` — Combines all **15 cached OOF models** via analytical **SLSQP CleanLogLoss Linear**, **SLSQP Geometric** (`AS_F1=0.3758`, `LL=1.2222`), and **L2 Meta-LogReg** (`ClnLL=0.9295`) + hierarchical `Slow5`/`Fish7` blending (`AS_F1=0.3767`, `Clean_F1=0.5123`, `CleanOpt=0.5194`), followed by CleanCore-anchored Macro-F1 multiplier calibration (`0.70 Clean + 0.15 AS + 0.15 damped BB EM`), producing verified **`5th_submission_v42_fixed.csv`** (`15,000` rows, `18/18` classes).

---

## Documents & Output
- `WRITEUP.md` — Technical summary of domain-shift handling, noisy-label filtering, CPA encounter graph, and validation results.
- `5th_submission_v42_fixed.csv` — Final verified leaderboard submission.

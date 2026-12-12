"""
Ordered End-to-End Runner for Round 2: Dark Fleet (`final_code_submission/`).

Run from the workspace root containing `dark-fleet-round2/`:
    python final_code_submission/reproduce_best.py --full
    python final_code_submission/reproduce_best.py --from-cache
"""

import argparse
import os
import subprocess
import sys
import pandas as pd


HERE = os.path.dirname(os.path.abspath(__file__))
SUBDIRS = [
    os.path.join(HERE, "01_feature_engineering"),
    os.path.join(HERE, "02_base_and_sequence_models"),
    os.path.join(HERE, "03_stage2_graph_and_v42"),
    os.path.join(HERE, "04_ensemble_and_calibration"),
]

FULL_STAGES = [
    ("01. Base ship & AIS features", "01_feature_engineering/build_features.py"),
    ("02. Extra drift, gap, & encounters", "01_feature_engineering/add_extra_features.py"),
    ("03. V2 cross-sea percentile norms", "01_feature_engineering/add_v2_features.py"),
    ("04. V3 tight CPA triggers", "01_feature_engineering/add_v3_tight_features.py"),
    ("05. V4 enhanced matrix", "01_feature_engineering/build_v4_features.py"),
    ("06. V4 96-bin sequence tensors", "01_feature_engineering/build_seq_v4.py"),
    ("07. V4.2 surgical CPA/drift/MPA features", "01_feature_engineering/build_v4_2_targeted.py"),
    ("08. V1 baseline models", "02_base_and_sequence_models/train_models.py"),
    ("09. V3 Stage-1 models", "02_base_and_sequence_models/train_v3_stage1.py"),
    ("10. V4 Stage-1 5-model suite", "02_base_and_sequence_models/train_v4_stage1.py"),
    ("11. V4 Stage-2 graph models", "03_stage2_graph_and_v42/run_s2_trees_and_submit.py"),
    ("12. V4 SeqTrajResNet (Conv1d + Attention)", "02_base_and_sequence_models/train_seq_v4.py"),
    ("13. V4.2 ET/XGB/BRF/TabResNet-LA/Specialists/S2", "03_stage2_graph_and_v42/train_v42_and_stack.py"),
    ("14. Final 15-model SLSQP + Meta-LogReg & calibration", "04_ensemble_and_calibration/build_fast_best_sub6.py"),
]


def make_env() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    extra = os.pathsep.join(SUBDIRS + ([os.getcwd()] if os.getcwd() not in SUBDIRS else []))
    env["PYTHONPATH"] = f"{extra}{os.pathsep}{existing}" if existing else extra
    return env


def run_stage(desc: str, rel_script: str, env: dict) -> None:
    script_path = os.path.join(HERE, rel_script)
    print(f"\n>>> [{desc}] {rel_script}", flush=True)
    res = subprocess.run([sys.executable, "-u", script_path], env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Stage failed ({res.returncode}): {rel_script}")


def verify_submission(path: str = "5th_submission_v42_fixed.csv") -> None:
    sub = pd.read_csv(path)
    sample = pd.read_csv("dark-fleet-round2/sample_submission.csv")
    labels = pd.read_csv("dark-fleet-round2/train_labels.csv")["label"].unique()
    assert list(sub.columns) == ["id", "label"], f"Bad columns: {sub.columns}"
    assert len(sub) == 15000, f"Expected 15000 rows, got {len(sub)}"
    assert sub["label"].isna().sum() == 0, "NaNs found in label"
    assert (sub["id"].values == sample["id"].values).all(), "ID order mismatch"
    assert set(sub["label"].unique()).issubset(set(labels)), "Invalid class label"
    print(f"\n[VERIFIED] {path}: {len(sub)} rows, {sub['label'].nunique()}/18 classes, 0 NaNs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Dark Fleet Round 2 final submission.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run full raw-to-submission pipeline.")
    mode.add_argument("--from-cache", action="store_true", help="Re-run final step from cached arrays.")
    args = parser.parse_args()

    os.makedirs("cache", exist_ok=True)
    if args.full:
        stages = FULL_STAGES
    elif args.from_cache:
        stages = FULL_STAGES[-1:]
    else:
        req = ["cache/oof_s2_xgb_v42.npy", "cache/oof_seq_v4.npy", "cache/oof_mlp_v4.npy"]
        stages = FULL_STAGES[-1:] if all(os.path.exists(p) for p in req) else FULL_STAGES

    env = make_env()
    for desc, rel_script in stages:
        run_stage(desc, rel_script, env)
    verify_submission("5th_submission_v42_fixed.csv")


if __name__ == "__main__":
    main()

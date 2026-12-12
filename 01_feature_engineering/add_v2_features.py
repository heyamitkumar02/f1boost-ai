import numpy as np
import pandas as pd


def enrich_sea(df):
    df = df.copy()
    # 1. Sea-normalized variability & encounter density
    for c in ["sog_std", "sog_iqr", "sog_range", "dt_max_h", "min_zd_km", "enc_n_5km", "enc_total_bins"]:
        df[f"{c}_sea_pct"] = df[c].rank(pct=True)

    df["sog_std_vt_pct"] = df.groupby("vessel_type")["sog_std"].rank(pct=True)
    vt_m = df.groupby("vessel_type")["sog_std"].transform("mean")
    vt_s = df.groupby("vessel_type")["sog_std"].transform("std").clip(lower=1e-3)
    df["sog_std_vt_z"] = (df["sog_std"] - vt_m) / vt_s

    # 2. Sea-invariant speed shape features
    df["sog_max_low"] = np.minimum(df["sog_max"], 6.0)
    df["sog_max_over_p50"] = df["sog_max"] / (df["sog_p50"] + 0.2)
    df["sog_p90_over_p10"] = df["sog_p90"] / (df["sog_p10"] + 0.2)
    df["sog_drop_rel"] = df["sog_drop"] / (df["sog_first5"] + 0.5)
    df["sog_drop_low"] = np.where(df["sog_mean"] < 4.5, df["sog_drop"], 0.0)
    df["sog_phase_range_rel"] = df["sog_phase_range"] / (df["sog_max"] + 0.5)
    df["drift_signal"] = (
        (df["sog_mean"] < 3.0).astype(float)
        * (df["sog_std"] > 0.4).astype(float)
        * (df["shore_mean_sea_pct"] > 0.4).astype(float)
        + 2.0 * (df["frac_ns2"] > 0).astype(float)
        + np.nan_to_num(df["curr_align_last"], nan=0.0)
    )

    # 3. Going dark & spoofing/swap invariants
    df["gap_diff_over_sog"] = df["gap_diff_max"] / (df["sog_mean"] + 0.5)
    df["gap_diff_sum_over_sog"] = df["gap_diff_sum"] / (df["sog_mean"] + 0.5)
    df["is_dim_swap"] = (df["n_dim_chg"] > 0).astype(np.int8)
    df["is_spike_spoof"] = ((df["n_spike_jumps"] > 0) & (df["n_dim_chg"] == 0)).astype(np.int8)
    df["is_perm_non_dim"] = ((df["n_perm_jumps"] > 0) & (df["n_dim_chg"] == 0)).astype(np.int8)

    # 4. MPA & Licence gear matching & Sanctions composite
    df["fish_in_mpa_flag"] = ((df["n_slow_in_mpa"] > 0) & (df["vessel_type"] == "fishing")).astype(np.int8)
    df["slow_mpa_ratio"] = df["n_slow_in_mpa"] / (df["n_pings"] + 1.0)
    df["mid_mpa_ratio"] = df["n_mid_in_mpa"] / (df["n_pings"] + 1.0)

    is_ps = df["sog_std"] > 2.0
    is_ll = (~is_ps) & (df["sog_mean"] > 6.0)
    df["matched_gear_ok"] = np.where(is_ps, df["frac_purse_ok"], np.where(is_ll, df["frac_longline_ok"], df["frac_trawl_ok"]))
    df["gear_mismatch"] = df["has_lic"] * (df["frac_sd_ok"] - df["matched_gear_ok"])

    df["sanctions_score"] = (
        df["n_reg"] + 2.0 * df["n_name_chg"] + df["owner_S"]
        + (df["n_pc_offshore"] > 0).astype(float) + (df["sog_dip"] > 0.3).astype(float)
    )
    return df


def main():
    X_tr = pd.read_parquet("cache/features_train.parquet")
    X_te = pd.read_parquet("cache/features_test.parquet")
    X_un = pd.read_parquet("cache/features_unlab.parquet")

    X_tr = enrich_sea(X_tr)
    X_bb = enrich_sea(pd.concat([X_te, X_un], axis=0))

    X_tr.to_parquet("cache/features_train_v2.parquet")
    X_bb.loc[X_te.index].to_parquet("cache/features_test_v2.parquet")
    X_bb.loc[X_un.index].to_parquet("cache/features_unlab_v2.parquet")
    print("Saved V2 features:", X_tr.shape, X_bb.loc[X_te.index].shape, X_bb.loc[X_un.index].shape)


if __name__ == "__main__":
    main()

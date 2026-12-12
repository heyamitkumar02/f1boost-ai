import time
import numpy as np
import pandas as pd

DATA = "dark-fleet-round2"


def compute_extra_for_sea(raw_df, X_existing, region, lic):
    t0 = time.time()
    dup_mask = raw_df.duplicated(["ship_id", "ts"])
    df = raw_df.loc[~dup_mask].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    n = len(df)
    sids = df["ship_id"].values
    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    rec = df["receiver"].values
    shore = df["dist_shore_km"].values.astype(np.float64)

    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (sids[1:] == sids[:-1])
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = (sids[1:] == sids[:-1])
    same_both = same_prev & same_next

    # Consecutive dt & step_km & sog_err
    dt = np.where(same_prev, ts - np.r_[0.0, ts[:-1]], np.nan)
    cos_lat = np.cos(np.radians(lat))
    step_km = np.where(
        same_prev,
        np.hypot((lon - np.r_[0.0, lon[:-1]]) * 111.32 * cos_lat, (lat - np.r_[0.0, lat[:-1]]) * 110.57),
        np.nan,
    )
    calc_sog = (step_km / (dt / 3600.0 + 1e-9)) / 1.852
    sog_err = np.abs(calc_sog - sog)

    # Skip-1 distance (i-1 to i+1) for temporary GPS spike vs permanent swap
    dt_skip = np.where(same_both, np.r_[ts[1:], 0.0] - np.r_[0.0, ts[:-1]], np.nan)
    step_skip = np.where(
        same_both,
        np.hypot((np.r_[lon[1:], 0.0] - np.r_[0.0, lon[:-1]]) * 111.32 * cos_lat,
                 (np.r_[lat[1:], 0.0] - np.r_[0.0, lat[:-1]]) * 110.57),
        np.nan,
    )
    calc_sog_skip = (step_skip / (dt_skip / 3600.0 + 1e-9)) / 1.852
    skip_err = np.abs(calc_sog_skip - sog)

    next_sog_err = np.where(same_next, np.r_[sog_err[1:], 0.0], 0.0)
    is_spike = ((sog_err > 15.0) & (next_sog_err > 15.0) & (skip_err < 5.0)).astype(np.int8)
    is_perm = ((sog_err > 15.0) & (is_spike == 0) & ((~same_next) | (skip_err >= 15.0))).astype(np.int8)

    # Terrestrial gaps
    prev_T = np.zeros(n, dtype=bool)
    prev_T[1:] = same_prev[1:] & (rec[:-1] == "T")
    cur_T = (rec == "T")
    both_T = prev_T & cur_T
    gap_T_15h = (both_T & (dt > 5400.0)).astype(np.int8)
    gap_T_30h = (both_T & (dt > 10800.0)).astype(np.int8)

    df_tmp = pd.DataFrame({
        "ship_id": sids,
        "dt": dt,
        "is_spike": is_spike,
        "is_perm": is_perm,
        "gap_T_15h": gap_T_15h,
        "gap_T_30h": gap_T_30h,
        "both_T": both_T.astype(np.int8),
        "shore": shore,
    })
    g = df_tmp.groupby("ship_id", sort=False)
    extra = pd.DataFrame({
        "n_spike_jumps": g["is_spike"].sum(),
        "n_perm_jumps": g["is_perm"].sum(),
        "n_gaps_T_15h": g["gap_T_15h"].sum(),
        "n_gaps_T_30h": g["gap_T_30h"].sum(),
    })

    # Endpoints of max gap per ship
    idx_max_dt = g["dt"].idxmax().dropna().astype(int)
    max_sids = df_tmp.loc[idx_max_dt, "ship_id"].values
    max_both_T = df_tmp.loc[idx_max_dt, "both_T"].values
    max_shore = df_tmp.loc[idx_max_dt, "shore"].values
    extra["max_gap_both_T"] = pd.Series(max_both_T, index=max_sids).reindex(extra.index).fillna(0).astype(np.int8)
    extra["max_gap_shore"] = pd.Series(max_shore, index=max_sids).reindex(extra.index).fillna(999.0).astype(np.float32)

    # Full gear-specific licence compliance
    lon0 = 60.0 if region == "AS" else 80.0
    row_idx = np.floor((lat - 8.0) / 2.0).astype(int)
    col_idx = np.floor((lon - lon0) / 2.0).astype(int)
    df["sector_id"] = [f"{region}{r}-{c}" for r, c in zip(row_idx, col_idx)]
    df["date_str"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%Y-%m-%d")

    lic_dict = {}
    for r in lic.itertuples():
        lic_dict.setdefault(r.ship_id, []).append((r.sector_id, r.gear, r.valid_from, r.valid_to))

    ll_ok_map, ps_ok_map = {}, {}
    for sid, grp in df.groupby("ship_id", sort=False):
        lics = lic_dict.get(sid, [])
        if not lics:
            ll_ok_map[sid] = 0.0
            ps_ok_map[sid] = 0.0
            continue
        secs = grp["sector_id"].values
        dates = grp["date_str"].values
        ll_ok = np.zeros(len(secs), dtype=bool)
        ps_ok = np.zeros(len(secs), dtype=bool)
        for s_id, g_id, vf, vt in lics:
            if g_id == "longline":
                ll_ok |= (dates >= vf) & (dates <= vt) & (secs == s_id)
            elif g_id == "purse_seine":
                ps_ok |= (dates >= vf) & (dates <= vt) & (secs == s_id)
        ll_ok_map[sid] = float(ll_ok.mean())
        ps_ok_map[sid] = float(ps_ok.mean())

    extra["frac_longline_ok"] = pd.Series(ll_ok_map)
    extra["frac_purse_ok"] = pd.Series(ps_ok_map)

    out = X_existing.join(extra.reindex(X_existing.index))
    out["frac_sec_ok_date_bad"] = out["frac_sec_ok"] - out["frac_sd_ok"]
    out["frac_date_ok_sec_bad"] = out["frac_date_ok"] - out["frac_sd_ok"]
    print(f"  [{region}] added {extra.shape[1]+2} extra cols in {time.time()-t0:.1f}s")
    return out


def main():
    cols = ["ship_id", "ts", "lat", "lon", "sog", "receiver", "dist_shore_km"]
    lic = pd.read_csv(f"{DATA}/licences.csv")

    X_tr = pd.read_parquet("cache/features_train.parquet")
    tr_raw = pd.read_parquet(f"{DATA}/train_pings.parquet", columns=cols)
    X_tr = compute_extra_for_sea(tr_raw, X_tr, "AS", lic)
    del tr_raw
    X_tr.to_parquet("cache/features_train.parquet")

    X_te = pd.read_parquet("cache/features_test.parquet")
    X_un = pd.read_parquet("cache/features_unlab.parquet")
    te_raw = pd.read_parquet(f"{DATA}/test_pings.parquet", columns=cols)
    un_raw = pd.read_parquet(f"{DATA}/unlabelled_pings.parquet", columns=cols)
    bb_raw = pd.concat([te_raw, un_raw], ignore_index=True)
    del te_raw, un_raw
    X_bb = pd.concat([X_te, X_un], axis=0)
    X_bb = compute_extra_for_sea(bb_raw, X_bb, "BB", lic)
    del bb_raw
    X_bb.loc[X_te.index].to_parquet("cache/features_test.parquet")
    X_bb.loc[X_un.index].to_parquet("cache/features_unlab.parquet")
    print("Updated all cached feature files!")


if __name__ == "__main__":
    main()

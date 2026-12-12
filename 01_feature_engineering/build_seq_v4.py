import time
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

DATA = "dark-fleet-round2"
T_STEPS = 48
N_CH = 12


def build_seq_for_sea(raw_df, ship_order, vessels, zones, region):
    t0 = time.time()
    dup = raw_df.duplicated(["ship_id", "ts"])
    df = raw_df.loc[~dup].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    n = len(df)
    sids = df["ship_id"].values
    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    cog = df["cog"].values.astype(np.float64)
    hdg = df["heading"].values.astype(np.float64)
    cdir = df["current_dir"].values.astype(np.float64)
    shore = df["dist_shore_km"].values.astype(np.float64)
    ns = df["nav_status"].values.astype(np.int32)
    dim_sum = (df["dim_bow"].values + df["dim_stern"].values).astype(np.float64)

    same_prev = np.zeros(n, dtype=bool); same_prev[1:] = (sids[1:] == sids[:-1])
    same_next = np.zeros(n, dtype=bool); same_next[:-1] = (sids[1:] == sids[:-1])
    dt_h = np.where(same_prev, (ts - np.r_[0.0, ts[:-1]]) / 3600.0, np.nan)
    cos_l = np.cos(np.radians(lat))
    step_km = np.where(same_prev, np.hypot((lat - np.r_[0.0, lat[:-1]]) * 110.57, (lon - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l), np.nan)
    sog_err = np.abs((step_km / np.maximum(dt_h, 1e-6)) / 1.852 - sog)
    dt_s1 = np.where(same_prev & same_next, (np.r_[ts[1:], 0.0] - np.r_[0.0, ts[:-1]]) / 3600.0, np.nan)
    km_s1 = np.where(same_prev & same_next, np.hypot((np.r_[lat[1:], 0.0] - np.r_[0.0, lat[:-1]]) * 110.57, (np.r_[lon[1:], 0.0] - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l), np.nan)
    s1_err = np.abs((km_s1 / np.maximum(dt_s1, 1e-6)) / 1.852 - sog)
    next_sog_err = np.where(same_next, np.r_[sog_err[1:], 0.0], 0.0)
    is_spike = ((sog_err > 15.0) & (next_sog_err > 15.0) & (np.abs(step_km - sog * 1.852 * dt_h) > 3.0) & (s1_err < 5.0)).astype(np.float32)
    is_dim_j = (same_prev & (dim_sum != np.r_[0.0, dim_sum[:-1]])).astype(np.float32)
    is_tfar = ((df["receiver"].values == "T") & (shore > 100.0)).astype(np.float32)

    # Ping-level sea x vessel_type smooth empirical CDF for speed (invariant across AS/BB!)
    vtypes = vessels.reindex(sids)["vessel_type"].fillna("UNK").values
    sog_pct = np.empty(n, dtype=np.float32)
    qs = np.linspace(0, 1, 257)
    for vt in np.unique(vtypes):
        m = (vtypes == vt)
        grid_v = np.quantile(sog[m], qs)
        sog_pct[m] = np.interp(sog[m], grid_v, qs).astype(np.float32)

    shore_grid = np.quantile(shore, qs)
    shore_pct = np.interp(shore, shore_grid, qs).astype(np.float32)

    # Sea cadence normalization scale (median of dt_q90 across pings -> makes gap relative to sea!)
    sea_dt_scale = float(np.nanquantile(dt_h, 0.90))

    # MPA flag per ping
    rz = zones[zones["region"] == region]
    in_mpa = np.zeros(n, dtype=np.float32)
    pts_ll = np.column_stack([lat, lon])
    for _, zdf in rz.groupby("zone_id"):
        zdf = zdf.sort_values("vertex")
        mp = MplPath(np.column_stack([zdf["lat"].values, zdf["lon"].values]))
        b = (lat >= zdf["lat"].min()) & (lat <= zdf["lat"].max()) & (lon >= zdf["lon"].min()) & (lon <= zdf["lon"].max())
        if b.any():
            in_mpa[b] = np.maximum(in_mpa[b], mp.contains_points(pts_ll[b]).astype(np.float32))

    curr_align = np.cos(np.radians(cog - cdir)).astype(np.float32)
    hdg_err = np.where(hdg != 511.0, np.abs((hdg - cog + 180.0) % 360.0 - 180.0) / 180.0, 0.0).astype(np.float32)
    ns1 = (ns == 1).astype(np.float32)
    ns2 = (ns == 2).astype(np.float32)
    ns7 = (ns == 7).astype(np.float32)
    cog_sin = np.sin(np.radians(cog)).astype(np.float32)
    cog_cos = np.cos(np.radians(cog)).astype(np.float32)

    # Build contiguous slices per ship_id
    sid_to_row = {s: i for i, s in enumerate(ship_order)}
    n_ships = len(ship_order)
    X_seq = np.zeros((n_ships, T_STEPS, N_CH), dtype=np.float32)

    uniq_s, st_idx, cnts = np.unique(sids, return_index=True, return_counts=True)
    for sid, st, cnt in zip(uniq_s, st_idx, cnts):
        r = sid_to_row.get(sid, -1)
        if r < 0 or cnt < 2:
            continue
        en = st + cnt
        t_s = ts[st:en]
        t_grid = np.linspace(t_s[0], t_s[-1], T_STEPS)

        # Interpolate smooth physical states on regular 48-step time grid
        sp = np.interp(t_grid, t_s, sog_pct[st:en])
        sh = np.interp(t_grid, t_s, shore_pct[st:en])
        ca = np.interp(t_grid, t_s, curr_align[st:en])
        he = np.interp(t_grid, t_s, hdg_err[st:en])
        mp = np.interp(t_grid, t_s, in_mpa[st:en])
        n1 = np.interp(t_grid, t_s, ns1[st:en])
        n2 = np.interp(t_grid, t_s, ns2[st:en])
        n7 = np.interp(t_grid, t_s, ns7[st:en])

        # Interpolated course rotation magnitude between consecutive uniform steps
        cs = np.interp(t_grid, t_s, cog_sin[st:en])
        cc = np.interp(t_grid, t_s, cog_cos[st:en])
        ang = np.arctan2(cs, cc)
        dc = np.zeros(T_STEPS, dtype=np.float32)
        dc[1:] = np.abs((np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi) / np.pi

        # Gap size around each grid step (distance in hours to nearest observed ping normalized by sea scale!)
        idx_r = np.searchsorted(t_s, t_grid, side="left")
        idx_l = np.clip(idx_r - 1, 0, cnt - 1)
        idx_r = np.clip(idx_r, 0, cnt - 1)
        d_near = np.minimum(np.abs(t_grid - t_s[idx_l]), np.abs(t_s[idx_r] - t_grid)) / 3600.0
        gap_rel = np.clip(np.log1p(d_near / max(sea_dt_scale, 0.1)), 0.0, 4.0).astype(np.float32)

        # Bin-max rare events (spikes, dim jumps, T_far) into nearest grid slot
        bins = np.clip(((t_s - t_s[0]) / max(t_s[-1] - t_s[0], 1.0) * (T_STEPS - 1)).round().astype(int), 0, T_STEPS - 1)
        anom = np.zeros(T_STEPS, dtype=np.float32)
        tfar = np.zeros(T_STEPS, dtype=np.float32)
        np.maximum.at(anom, bins, np.maximum(is_spike[st:en], is_dim_j[st:en]))
        np.maximum.at(tfar, bins, is_tfar[st:en])

        X_seq[r, :, 0] = sp
        X_seq[r, :, 1] = dc
        X_seq[r, :, 2] = sh
        X_seq[r, :, 3] = ca
        X_seq[r, :, 4] = he
        X_seq[r, :, 5] = mp
        X_seq[r, :, 6] = n1
        X_seq[r, :, 7] = n2
        X_seq[r, :, 8] = n7
        X_seq[r, :, 9] = gap_rel
        X_seq[r, :, 10] = anom
        X_seq[r, :, 11] = tfar

    print(f"  [{region}] Seq tensor shape={X_seq.shape} built in {time.time()-t0:.1f}s")
    return X_seq


def main():
    vessels = pd.read_csv(f"{DATA}/vessels.csv").set_index("ship_id")
    zones = pd.read_csv(f"{DATA}/protected_zones.csv")
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "current_dir", "dist_shore_km", "nav_status", "dim_bow", "dim_stern", "receiver"]

    X_tr = pd.read_parquet("cache/features_train_v4.parquet", columns=["vessel_type"])
    tr_raw = pd.read_parquet(f"{DATA}/train_pings.parquet", columns=cols)
    seq_tr = build_seq_for_sea(tr_raw, X_tr.index.values, vessels, zones, "AS")
    del tr_raw
    np.save("cache/seq_train_v4.npy", seq_tr)

    X_te = pd.read_parquet("cache/features_test_v4.parquet", columns=["vessel_type"])
    X_un = pd.read_parquet("cache/features_unlab_v4.parquet", columns=["vessel_type"])
    bb_raw = pd.concat([
        pd.read_parquet(f"{DATA}/test_pings.parquet", columns=cols),
        pd.read_parquet(f"{DATA}/unlabelled_pings.parquet", columns=cols),
    ], ignore_index=True)
    bb_ids = np.concatenate([X_te.index.values, X_un.index.values])
    seq_bb = build_seq_for_sea(bb_raw, bb_ids, vessels, zones, "BB")
    del bb_raw
    np.save("cache/seq_test_v4.npy", seq_bb[:len(X_te)])
    np.save("cache/seq_unlab_v4.npy", seq_bb[len(X_te):])
    print("Saved cache/seq_{train,test,unlab}_v4.npy cleanly!")


if __name__ == "__main__":
    main()

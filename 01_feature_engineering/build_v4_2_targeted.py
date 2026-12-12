import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from matplotlib.path import Path as MplPath

DATA = "dark-fleet-round2"


def compute_widened_cpa_encounters(df, vessels, has_dr_chg_map, region):
    """Widened 7.5km linearly-interpolated CPA & parallel/speed-drop encounter features."""
    t0 = time.time()
    ship_ids = df["ship_id"].unique()
    sid_to_idx = {s: i for i, s in enumerate(ship_ids)}
    n_ships = len(ship_ids)

    v_sub = vessels.reindex(ship_ids)
    vtypes = v_sub["vessel_type"].fillna("UNK").values

    sidx = df["ship_id"].map(sid_to_idx).values.astype(np.int32)
    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    cog = df["cog"].values.astype(np.float64)
    shore = df["dist_shore_km"].values.astype(np.float64)
    ns2 = (df["nav_status"].values == 2).astype(np.int8)

    uniq_sidx, start_s, cnt_s = np.unique(sidx, return_index=True, return_counts=True)
    ship_slices = [None] * n_ships
    ship_sog_mean = np.zeros(n_ships, dtype=np.float32)
    ship_has_ns2 = np.zeros(n_ships, dtype=np.int8)
    ship_dr_chg = np.array([has_dr_chg_map.get(s, 0) for s in ship_ids], dtype=np.int8)
    for u, st, cnt in zip(uniq_sidx, start_s, cnt_s):
        ship_slices[u] = (st, st + cnt)
        ship_sog_mean[u] = float(sog[st:st + cnt].mean())
        ship_has_ns2[u] = int(ns2[st:st + cnt].max() > 0)

    # 2h buckets, 7.5km candidate radius -> catches sparse BB encounters & towing/bunkering!
    tbin = (ts // 7200).astype(np.int64)
    sb = pd.DataFrame({
        "tbin": tbin, "sidx": sidx, "lat": lat, "lon": lon
    }).groupby(["tbin", "sidx"], as_index=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean")
    ).sort_values("tbin").reset_index(drop=True)

    tbins = sb["tbin"].values
    blat, blon, bsidx = sb["lat"].values, sb["lon"].values, sb["sidx"].values
    _, st_idx, cnts = np.unique(tbins, return_index=True, return_counts=True)

    cand_pairs = set()
    for st, cnt in zip(st_idx, cnts):
        if cnt < 2:
            continue
        en = st + cnt
        slat, slon = blat[st:en], blon[st:en]
        cos_l = np.cos(np.radians(slat.mean()))
        pts = np.column_stack([slat * 110.57, slon * 111.32 * cos_l])
        tree = cKDTree(pts)
        for a, b in tree.query_pairs(7.5):
            i, j = int(bsidx[st + a]), int(bsidx[st + b])
            if i != j:
                cand_pairs.add((i, j) if i < j else (j, i))

    cpa_min_d = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_min_d_off = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_dur_3km_h = np.zeros(n_ships, dtype=np.float32)
    cpa_dur_5km_h = np.zeros(n_ships, dtype=np.float32)
    cpa_off_slow_4km_h = np.zeros(n_ships, dtype=np.float32)
    cpa_sog_diff_min = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_cog_align_max = np.full(n_ships, -1.0, dtype=np.float32)
    cpa_slowest_self_rel = np.full(n_ships, 1.5, dtype=np.float32)

    cpa_min_d_reefer = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_min_d_bunker = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_min_d_tanker_slow = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_min_d_tug = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_min_d_ns2 = np.full(n_ships, 15.0, dtype=np.float32)
    cpa_part_dr_chg = np.zeros(n_ships, dtype=np.int8)

    best_partner = np.full(n_ships, -1, dtype=np.int32)
    best_score = np.full(n_ships, -1e9, dtype=np.float64)

    cog_sin = np.sin(np.radians(cog))
    cog_cos = np.cos(np.radians(cog))

    for i, j in cand_pairs:
        si, sj = ship_slices[i], ship_slices[j]
        if si is None or sj is None:
            continue
        ti, tj = ts[si[0]:si[1]], ts[sj[0]:sj[1]]
        t_lo, t_hi = max(ti[0], tj[0]), min(ti[-1], tj[-1])
        if t_hi - t_lo < 300.0:
            continue
        grid = np.arange(t_lo, t_hi + 1.0, 900.0)
        if len(grid) < 2:
            continue

        lati = np.interp(grid, ti, lat[si[0]:si[1]])
        loni = np.interp(grid, ti, lon[si[0]:si[1]])
        sogi = np.interp(grid, ti, sog[si[0]:si[1]])
        shoi = np.interp(grid, ti, shore[si[0]:si[1]])
        cogi = np.arctan2(np.interp(grid, ti, cog_sin[si[0]:si[1]]), np.interp(grid, ti, cog_cos[si[0]:si[1]]))

        latj = np.interp(grid, tj, lat[sj[0]:sj[1]])
        lonj = np.interp(grid, tj, lon[sj[0]:sj[1]])
        sogj = np.interp(grid, tj, sog[sj[0]:sj[1]])
        shoj = np.interp(grid, tj, shore[sj[0]:sj[1]])
        cogj = np.arctan2(np.interp(grid, tj, cog_sin[sj[0]:sj[1]]), np.interp(grid, tj, cog_cos[sj[0]:sj[1]]))

        cos_l = np.cos(np.radians(0.5 * (lati + latj)))
        dkm = np.hypot((lati - latj) * 110.57, (loni - lonj) * 111.32 * cos_l)
        md = float(dkm.min())
        if md > 7.5:
            continue

        off_m = (shoi > 25.0) & (shoj > 25.0)
        md_off = float(dkm[off_m].min()) if off_m.any() else 15.0
        d3 = float((dkm < 3.0).sum()) * 0.25
        d5 = float((dkm < 5.0).sum()) * 0.25
        dslow4 = float(((dkm < 4.0) & off_m & (sogi < 5.0) & (sogj < 5.0)).sum()) * 0.25

        near45 = dkm < 4.5
        if near45.any():
            sdiff = float(np.min(np.abs(sogi[near45] - sogj[near45])))
            calign = float(np.max(np.cos(cogi[near45] - cogj[near45])))
            si_rel = float(np.mean(sogi[near45])) / max(float(ship_sog_mean[i]), 0.3)
            sj_rel = float(np.mean(sogj[near45])) / max(float(ship_sog_mean[j]), 0.3)
        else:
            sdiff, calign, si_rel, sj_rel = 15.0, -1.0, 1.5, 1.5

        for u, v, u_rel in ((i, j, si_rel), (j, i, sj_rel)):
            if md < cpa_min_d[u]: cpa_min_d[u] = md
            if md_off < cpa_min_d_off[u]: cpa_min_d_off[u] = md_off
            if d3 > cpa_dur_3km_h[u]: cpa_dur_3km_h[u] = d3
            if d5 > cpa_dur_5km_h[u]: cpa_dur_5km_h[u] = d5
            if dslow4 > cpa_off_slow_4km_h[u]: cpa_off_slow_4km_h[u] = dslow4
            if sdiff < cpa_sog_diff_min[u]: cpa_sog_diff_min[u] = sdiff
            if calign > cpa_cog_align_max[u]: cpa_cog_align_max[u] = calign
            if u_rel < cpa_slowest_self_rel[u]: cpa_slowest_self_rel[u] = u_rel
            if md < 5.0 and ship_dr_chg[v] > 0:
                cpa_part_dr_chg[u] = 1

            vt_v = vtypes[v]
            if vt_v == "reefer" and md < cpa_min_d_reefer[u]: cpa_min_d_reefer[u] = md
            elif vt_v == "bunker" and md < cpa_min_d_bunker[u]: cpa_min_d_bunker[u] = md
            elif vt_v == "tug" and md < cpa_min_d_tug[u]: cpa_min_d_tug[u] = md
            elif vt_v in ("tanker", "cargo") and dslow4 > 0 and md_off < cpa_min_d_tanker_slow[u]:
                cpa_min_d_tanker_slow[u] = md_off
            if ship_has_ns2[v] > 0 and md < cpa_min_d_ns2[u]:
                cpa_min_d_ns2[u] = md

            sc = dslow4 * 4.0 + d3 * 2.5 + d5 * 1.0 - md
            if sc > best_score[u]:
                best_score[u] = sc
                best_partner[u] = v

    out = pd.DataFrame({
        "cpa_min_d": cpa_min_d,
        "cpa_min_d_off": cpa_min_d_off,
        "cpa_dur_3km_h": np.minimum(cpa_dur_3km_h, 8.0),
        "cpa_dur_5km_h": np.minimum(cpa_dur_5km_h, 10.0),
        "cpa_off_slow_4km_h": np.minimum(cpa_off_slow_4km_h, 6.0),
        "cpa_sog_diff_min": np.minimum(cpa_sog_diff_min, 15.0),
        "cpa_cog_align_max": cpa_cog_align_max,
        "cpa_slowest_self_rel": np.clip(cpa_slowest_self_rel, 0.0, 2.0),
        "cpa_min_d_reefer": cpa_min_d_reefer,
        "cpa_min_d_bunker": cpa_min_d_bunker,
        "cpa_min_d_tanker_slow": cpa_min_d_tanker_slow,
        "cpa_min_d_tug": cpa_min_d_tug,
        "cpa_min_d_ns2": cpa_min_d_ns2,
        "cpa_part_dr_chg": cpa_part_dr_chg,
        "best_cpa_partner": np.where(best_partner >= 0, ship_ids[np.maximum(best_partner, 0)], "NONE"),
    }, index=ship_ids)
    print(f"  [{region}] Widened CPA encounters ({len(cand_pairs)} pairs) in {time.time()-t0:.1f}s")
    return out


def compute_targeted_ping_signals(raw_df, X_v4, vessels, zones, region):
    """Compute drift-current vector, MPA internal behavior, and widened CPA signals."""
    t0 = time.time()
    dup = raw_df.duplicated(["ship_id", "ts"])
    df = raw_df.loc[~dup].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    n = len(df)
    sids = df["ship_id"].values
    same_prev = np.zeros(n, dtype=bool); same_prev[1:] = (sids[1:] == sids[:-1])
    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    cog = df["cog"].values.astype(np.float64)
    hdg = df["heading"].values.astype(np.float64)
    cdir = df["current_dir"].values.astype(np.float64)
    cspd = df["current_speed"].values.astype(np.float64)
    ns = df["nav_status"].values.astype(np.int32)

    cos_l = np.cos(np.radians(lat))
    dx = np.where(same_prev, (lon - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l, np.nan)
    dy = np.where(same_prev, (lat - np.r_[0.0, lat[:-1]]) * 110.57, np.nan)
    step_km = np.hypot(dx, dy)
    move_brg = np.degrees(np.arctan2(dx, dy)) % 360.0
    drift_cos = np.where(same_prev & (step_km > 0.02), np.cos(np.radians(move_brg - cdir)), np.nan)
    hdg_err = np.where(hdg != 511.0, np.abs((hdg - cog + 180.0) % 360.0 - 180.0), np.nan)
    dcog = np.where(same_prev, np.abs((np.r_[0.0, np.diff(cog)] + 180.0) % 360.0 - 180.0), np.nan)

    # Track half progress for drift detection (engine running early -> drifting late)
    grp_cnt = df.groupby("ship_id")["ts"].transform("size").values
    rank_in = df.groupby("ship_id").cumcount().values
    pct_in = rank_in / np.maximum(grp_cnt - 1, 1)
    second_half = pct_in >= 0.5
    first_half = pct_in < 0.5

    drift_weathervane = (second_half & (drift_cos > 0.65) & (hdg_err > 40.0) & (np.abs(sog - cspd) < 0.6)).astype(np.float32)
    drift_cos_late = np.where(second_half, drift_cos, np.nan)
    sog_lt18_late = np.where(second_half, (sog < 1.8).astype(np.float32), np.nan)
    sog_lt18_early = np.where(first_half, (sog < 1.8).astype(np.float32), np.nan)

    # MPA internal vs outside behavior
    rz = zones[zones["region"] == region]
    pts = np.column_stack([lat, lon])
    in_mpa = np.zeros(n, dtype=bool)
    for _, zdf in rz.groupby("zone_id"):
        zdf = zdf.sort_values("vertex")
        mp = MplPath(np.column_stack([zdf["lat"].values, zdf["lon"].values]))
        b = (lat >= zdf["lat"].min()) & (lat <= zdf["lat"].max()) & (lon >= zdf["lon"].min()) & (lon <= zdf["lon"].max())
        if b.any():
            in_mpa[b] |= mp.contains_points(pts[b])

    # Midpoint of max gap in MPA
    mid_lat = 0.5 * (lat + np.r_[lat[0], lat[:-1]])
    mid_lon = 0.5 * (lon + np.r_[lon[0], lon[:-1]])
    mid_in_mpa = np.zeros(n, dtype=bool)
    mpts = np.column_stack([mid_lat, mid_lon])
    for _, zdf in rz.groupby("zone_id"):
        zdf = zdf.sort_values("vertex")
        mp = MplPath(np.column_stack([zdf["lat"].values, zdf["lon"].values]))
        b = same_prev & (mid_lat >= zdf["lat"].min()) & (mid_lat <= zdf["lat"].max()) & (mid_lon >= zdf["lon"].min()) & (mid_lon <= zdf["lon"].max())
        if b.any():
            mid_in_mpa[b] |= mp.contains_points(mpts[b])

    sog_in_mpa = np.where(in_mpa, sog, np.nan)
    sog_out_mpa = np.where(~in_mpa, sog, np.nan)
    dcog_in_mpa = np.where(in_mpa, dcog, np.nan)
    ns7_in_mpa = np.where(in_mpa, (ns == 7).astype(np.float32), np.nan)

    tmp = pd.DataFrame({
        "ship_id": sids,
        "lat": lat, "lon": lon,
        "cdir_sin": np.sin(np.radians(cdir)), "cdir_cos": np.cos(np.radians(cdir)),
        "drift_cos_late": drift_cos_late,
        "drift_wv": drift_weathervane,
        "sog_lt18_late": sog_lt18_late,
        "sog_lt18_early": sog_lt18_early,
        "sog_in_mpa": sog_in_mpa,
        "sog_out_mpa": sog_out_mpa,
        "dcog_in_mpa": dcog_in_mpa,
        "ns7_in_mpa": ns7_in_mpa,
        "mid_in_mpa": mid_in_mpa.astype(np.int8),
        "dt": np.where(same_prev, ts - np.r_[0.0, ts[:-1]], np.nan),
    })
    g = tmp.groupby("ship_id", sort=False)
    first_lat = g["lat"].first(); first_lon = g["lon"].first()
    last_lat = g["lat"].last(); last_lon = g["lon"].last()
    net_dx = (last_lon - first_lat * 0.0 - first_lon) * 111.32 * np.cos(np.radians(0.5 * (first_lat + last_lat)))
    net_dy = (last_lat - first_lat) * 110.57
    net_brg = np.arctan2(net_dx, net_dy)
    mean_cdir = np.arctan2(g["cdir_sin"].mean(), g["cdir_cos"].mean())
    net_drift_curr_cos = np.where(np.hypot(net_dx, net_dy) > 0.2, np.cos(net_brg - mean_cdir), 0.0)

    # Max gap mid in MPA
    idx_mg = g["dt"].idxmax().dropna().astype(int)
    mg_mid_mpa = pd.Series(tmp.loc[idx_mg, "mid_in_mpa"].values, index=tmp.loc[idx_mg, "ship_id"].values).reindex(X_v4.index).fillna(0)

    res = pd.DataFrame({
        "net_drift_curr_cos": pd.Series(net_drift_curr_cos, index=first_lat.index),
        "drift_cos_late": g["drift_cos_late"].mean().fillna(0.0),
        "drift_wv_late": g["drift_wv"].mean().fillna(0.0),
        "sog_lt18_shift": (g["sog_lt18_late"].mean() - g["sog_lt18_early"].mean()).fillna(0.0),
        "mpa_sog_ratio": (g["sog_in_mpa"].mean() / np.maximum(g["sog_out_mpa"].mean(), 0.2)).fillna(1.0),
        "mpa_dcog_in": g["dcog_in_mpa"].mean().fillna(0.0),
        "mpa_ns7_frac_in": g["ns7_in_mpa"].mean().fillna(0.0),
        "mg_crosses_mpa": mg_mid_mpa,
    }).reindex(X_v4.index)

    has_dr_map = (X_v4["n_draught_chg"] > 0).astype(np.int8).to_dict()
    cpa_df = compute_widened_cpa_encounters(df[["ship_id", "ts", "lat", "lon", "sog", "cog", "dist_shore_km", "nav_status"]], vessels, has_dr_map, region)
    res = res.join(cpa_df)
    print(f"[{region}] V4.2 targeted signals done in {time.time()-t0:.1f}s")
    return res


def main():
    vessels = pd.read_csv(f"{DATA}/vessels.csv").set_index("ship_id")
    zones = pd.read_csv(f"{DATA}/protected_zones.csv")
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "nav_status", "dist_shore_km", "current_speed", "current_dir"]

    X_tr = pd.read_parquet("cache/features_train_v4.parquet")
    tr_raw = pd.read_parquet(f"{DATA}/train_pings.parquet", columns=cols)
    res_tr = compute_targeted_ping_signals(tr_raw, X_tr, vessels, zones, "AS")
    del tr_raw
    res_tr.to_parquet("cache/v42_extra_train.parquet")

    X_te = pd.read_parquet("cache/features_test_v4.parquet")
    X_un = pd.read_parquet("cache/features_unlab_v4.parquet")
    X_bb = pd.concat([X_te, X_un], axis=0)
    bb_raw = pd.concat([
        pd.read_parquet(f"{DATA}/test_pings.parquet", columns=cols),
        pd.read_parquet(f"{DATA}/unlabelled_pings.parquet", columns=cols),
    ], ignore_index=True)
    res_bb = compute_targeted_ping_signals(bb_raw, X_bb, vessels, zones, "BB")
    del bb_raw
    res_bb.loc[X_te.index].to_parquet("cache/v42_extra_test.parquet")
    res_bb.loc[X_un.index].to_parquet("cache/v42_extra_unlab.parquet")
    print("Saved cache/v42_extra_{train,test,unlab}.parquet cleanly!")


if __name__ == "__main__":
    main()

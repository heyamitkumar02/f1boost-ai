import os
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

DATA = "dark-fleet-round2"

FOC_FLAGS_HIGH = {"TG", "PA", "CM", "GA", "KM"}
FOC_FLAGS_ALL = {"TG", "PA", "CM", "GA", "KM", "MH"}
FOC_RISK_MAP = {"TG": 2.9, "PA": 2.2, "CM": 2.1, "GA": 2.1, "KM": 2.1, "MH": 1.7, "LR": 1.1}


def compute_interpolated_encounters(df, vessels, region):
    """Cadence-invariant 1h-bucket + linearly interpolated closest-approach encounters (<3.5km)."""
    t0 = time.time()
    ship_ids = df["ship_id"].unique()
    sid_to_idx = {s: i for i, s in enumerate(ship_ids)}
    n_ships = len(ship_ids)

    v_sub = vessels.reindex(ship_ids)
    vtypes = v_sub["vessel_type"].fillna("UNK").values

    # Build lightweight sorted arrays per ship for exact interpolation later
    sidx = df["ship_id"].map(sid_to_idx).values.astype(np.int32)
    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    shore = df["dist_shore_km"].values.astype(np.float64)
    ns2 = (df["nav_status"].values == 2).astype(np.int8)

    # First index & count per ship in df (already sorted by ship_id, ts!)
    uniq_sidx, start_s, cnt_s = np.unique(sidx, return_index=True, return_counts=True)
    ship_slices = [None] * n_ships
    for u, st, cnt in zip(uniq_sidx, start_s, cnt_s):
        ship_slices[u] = (st, st + cnt)

    # Coarser 1h (3600s) buckets for candidate pair discovery (handles BB sparser pings!)
    tbin = (ts // 3600).astype(np.int64)
    sb = pd.DataFrame({
        "tbin": tbin, "sidx": sidx, "lat": lat, "lon": lon, "sog": sog, "shore": shore
    }).groupby(["tbin", "sidx"], as_index=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), sog=("sog", "mean"), shore=("shore", "mean")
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
        for a, b in tree.query_pairs(4.5):
            i, j = int(bsidx[st + a]), int(bsidx[st + b])
            if i != j:
                cand_pairs.add((i, j) if i < j else (j, i))

    # Per-ship accumulators
    interp_min_d = np.full(n_ships, 99.0, dtype=np.float32)
    interp_min_d_off = np.full(n_ships, 99.0, dtype=np.float32)
    interp_dur_1km_h = np.zeros(n_ships, dtype=np.float32)
    interp_dur_2km_h = np.zeros(n_ships, dtype=np.float32)
    interp_off_dur_15km_h = np.zeros(n_ships, dtype=np.float32)
    interp_off_slow_2km_h = np.zeros(n_ships, dtype=np.float32)

    interp_min_d_reefer = np.full(n_ships, 99.0, dtype=np.float32)
    interp_dur_reefer_2km_h = np.zeros(n_ships, dtype=np.float32)
    interp_min_d_bunker = np.full(n_ships, 99.0, dtype=np.float32)
    interp_dur_bunker_2km_h = np.zeros(n_ships, dtype=np.float32)
    interp_min_d_tug = np.full(n_ships, 99.0, dtype=np.float32)
    interp_dur_tug_3km_h = np.zeros(n_ships, dtype=np.float32)
    interp_min_d_tanker_slow = np.full(n_ships, 99.0, dtype=np.float32)
    interp_min_d_ns2 = np.full(n_ships, 99.0, dtype=np.float32)
    interp_n_partners_15km = np.zeros(n_ships, dtype=np.int32)
    interp_n_off_15km = np.zeros(n_ships, dtype=np.int32)

    best_partner = np.full(n_ships, -1, dtype=np.int32)
    best_partner_score = np.full(n_ships, -1e9, dtype=np.float64)

    ship_has_ns2 = np.zeros(n_ships, dtype=np.int8)
    for u in range(n_ships):
        sl = ship_slices[u]
        if sl is not None and ns2[sl[0]:sl[1]].max() > 0:
            ship_has_ns2[u] = 1

    # Linear interpolation over 15-min (900s) grid across overlapping [t_lo, t_hi]
    for i, j in cand_pairs:
        si, sj = ship_slices[i], ship_slices[j]
        if si is None or sj is None:
            continue
        ti, tj = ts[si[0]:si[1]], ts[sj[0]:sj[1]]
        t_lo = max(ti[0], tj[0])
        t_hi = min(ti[-1], tj[-1])
        if t_hi - t_lo < 600.0:
            continue
        grid = np.arange(t_lo, t_hi + 1.0, 900.0)
        if len(grid) < 2:
            continue

        lati = np.interp(grid, ti, lat[si[0]:si[1]])
        loni = np.interp(grid, ti, lon[si[0]:si[1]])
        sogi = np.interp(grid, ti, sog[si[0]:si[1]])
        shoi = np.interp(grid, ti, shore[si[0]:si[1]])

        latj = np.interp(grid, tj, lat[sj[0]:sj[1]])
        lonj = np.interp(grid, tj, lon[sj[0]:sj[1]])
        sogj = np.interp(grid, tj, sog[sj[0]:sj[1]])
        shoj = np.interp(grid, tj, shore[sj[0]:sj[1]])

        cos_l = np.cos(np.radians(0.5 * (lati + latj)))
        dkm = np.hypot((lati - latj) * 110.57, (loni - lonj) * 111.32 * cos_l)
        md = float(dkm.min())
        if md > 4.5:
            continue

        d1 = float((dkm < 1.0).sum()) * 0.25
        d2 = float((dkm < 2.0).sum()) * 0.25
        d3 = float((dkm < 3.0).sum()) * 0.25
        off_m = (shoi > 25.0) & (shoj > 25.0)
        m_off_15 = (dkm < 1.5) & off_m
        doff15 = float(m_off_15.sum()) * 0.25
        md_off = float(dkm[off_m].min()) if off_m.any() else 99.0
        # Slow normalized: sog < 3.5 in either sea covers transfer & breakdown!
        dslow2 = float(((dkm < 2.0) & off_m & (sogi < 4.5) & (sogj < 4.5)).sum()) * 0.25
        vmean_rel = float(np.median(np.abs(sogi - sogj)[dkm < 2.5])) if (dkm < 2.5).any() else 9.9

        for u, v in ((i, j), (j, i)):
            if md < interp_min_d[u]: interp_min_d[u] = md
            if md_off < interp_min_d_off[u]: interp_min_d_off[u] = md_off
            if d1 > interp_dur_1km_h[u]: interp_dur_1km_h[u] = d1
            if d2 > interp_dur_2km_h[u]: interp_dur_2km_h[u] = d2
            if doff15 > interp_off_dur_15km_h[u]: interp_off_dur_15km_h[u] = doff15
            if dslow2 > interp_off_slow_2km_h[u]: interp_off_slow_2km_h[u] = dslow2
            if md < 1.5:
                interp_n_partners_15km[u] += 1
                if md_off < 1.5:
                    interp_n_off_15km[u] += 1

            vt_v = vtypes[v]
            if vt_v == "reefer":
                if md < interp_min_d_reefer[u]: interp_min_d_reefer[u] = md
                if d2 > interp_dur_reefer_2km_h[u]: interp_dur_reefer_2km_h[u] = d2
            elif vt_v == "bunker":
                if md < interp_min_d_bunker[u]: interp_min_d_bunker[u] = md
                if d2 > interp_dur_bunker_2km_h[u]: interp_dur_bunker_2km_h[u] = d2
            elif vt_v == "tug":
                if md < interp_min_d_tug[u]: interp_min_d_tug[u] = md
                if d3 > interp_dur_tug_3km_h[u]: interp_dur_tug_3km_h[u] = d3
            elif vt_v == "tanker" and vmean_rel < 2.5 and dslow2 > 0:
                if md < interp_min_d_tanker_slow[u]: interp_min_d_tanker_slow[u] = md

            if ship_has_ns2[v] > 0 and md < interp_min_d_ns2[u]:
                interp_min_d_ns2[u] = md

            sc = doff15 * 4.0 + d2 * 2.0 + d1 * 3.0 - md
            if sc > best_partner_score[u]:
                best_partner_score[u] = sc
                best_partner[u] = v

    enc_v4 = pd.DataFrame({
        "interp_min_d": interp_min_d,
        "interp_min_d_off": interp_min_d_off,
        "interp_dur_1km_h": interp_dur_1km_h,
        "interp_dur_2km_h": interp_dur_2km_h,
        "interp_off_dur_15km_h": interp_off_dur_15km_h,
        "interp_off_slow_2km_h": interp_off_slow_2km_h,
        "interp_min_d_reefer": interp_min_d_reefer,
        "interp_dur_reefer_2km_h": interp_dur_reefer_2km_h,
        "interp_min_d_bunker": interp_min_d_bunker,
        "interp_dur_bunker_2km_h": interp_dur_bunker_2km_h,
        "interp_min_d_tug": interp_min_d_tug,
        "interp_dur_tug_3km_h": interp_dur_tug_3km_h,
        "interp_min_d_tanker_slow": interp_min_d_tanker_slow,
        "interp_min_d_ns2": interp_min_d_ns2,
        "interp_n_partners_15km": interp_n_partners_15km,
        "interp_n_off_15km": interp_n_off_15km,
        "best_interp_partner": np.where(best_partner >= 0, ship_ids[np.maximum(best_partner, 0)], "NONE"),
    }, index=ship_ids)
    print(f"  [{region}] Interpolated encounters ({len(cand_pairs)} pairs) in {time.time()-t0:.1f}s")
    return enc_v4


def compute_v4_for_sea(raw_df, X_v3, vessels, reg, pc, lic, zones, region):
    t0 = time.time()
    dup = raw_df.duplicated(["ship_id", "ts"])
    df = raw_df.loc[~dup].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    n = len(df)
    sids = df["ship_id"].values
    same_prev = np.zeros(n, dtype=bool); same_prev[1:] = (sids[1:] == sids[:-1])
    same_next = np.zeros(n, dtype=bool); same_next[:-1] = (sids[1:] == sids[:-1])
    same_prev2 = np.zeros(n, dtype=bool); same_prev2[2:] = (sids[2:] == sids[:-2])
    same_next2 = np.zeros(n, dtype=bool); same_next2[:-2] = (sids[2:] == sids[:-2])

    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    cog = df["cog"].values.astype(np.float64)
    hdg = df["heading"].values.astype(np.float64)
    hdg_valid = np.where(hdg != 511.0, hdg, np.nan)
    cos_l = np.cos(np.radians(lat))
    shore = df["dist_shore_km"].values.astype(np.float64)
    ns = df["nav_status"].values.astype(np.int32)
    dim_sum = (df["dim_bow"].values + df["dim_stern"].values).astype(np.float64)

    # 1. Cadence-invariant step distance & dt_h & GPS spoofing
    dt_h = np.where(same_prev, (ts - np.r_[0.0, ts[:-1]]) / 3600.0, np.nan)
    step_km = np.where(same_prev, np.hypot((lat - np.r_[0.0, lat[:-1]]) * 110.57, (lon - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l), np.nan)
    expected_km = sog * 1.852 * dt_h
    step_err_km = np.abs(step_km - expected_km)
    calc_sog = (step_km / np.maximum(dt_h, 1e-6)) / 1.852
    sog_err = np.abs(calc_sog - sog)

    # Skip-1 and Skip-2 check for 1-ping & 2-ping spoofs!
    dt_s1 = np.where(same_prev & same_next, (np.r_[ts[1:], 0.0] - np.r_[0.0, ts[:-1]]) / 3600.0, np.nan)
    km_s1 = np.where(same_prev & same_next, np.hypot((np.r_[lat[1:], 0.0] - np.r_[0.0, lat[:-1]]) * 110.57,
                                                      (np.r_[lon[1:], 0.0] - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l), np.nan)
    sog_s1_err = np.abs((km_s1 / np.maximum(dt_s1, 1e-6)) / 1.852 - sog)
    km_s1_err = np.abs(km_s1 - sog * 1.852 * dt_s1)

    # Skip-2: check i-1 to i+2 when both i and i+1 jumped
    mask2 = same_prev & same_next & same_next2
    dt_s2 = np.where(mask2, (np.r_[ts[2:], 0.0, 0.0] - np.r_[0.0, ts[:-1]]) / 3600.0, np.nan)
    km_s2 = np.where(mask2, np.hypot((np.r_[lat[2:], 0.0, 0.0] - np.r_[0.0, lat[:-1]]) * 110.57,
                                     (np.r_[lon[2:], 0.0, 0.0] - np.r_[0.0, lon[:-1]]) * 111.32 * cos_l), np.nan)
    sog_s2_err = np.abs((km_s2 / np.maximum(dt_s2, 1e-6)) / 1.852 - sog)

    next_sog_err = np.where(same_next, np.r_[sog_err[1:], 0.0], 0.0)
    next_step_err = np.where(same_next, np.r_[step_err_km[1:], 0.0], 0.0)
    is_spike1 = ((sog_err > 15.0) & (next_sog_err > 15.0) & (step_err_km > 3.0) & (sog_s1_err < 5.0)).astype(np.int8)
    is_spike2 = (mask2 & (sog_err > 15.0) & (step_err_km > 3.0) & (sog_s2_err < 5.0) & (is_spike1 == 0)).astype(np.int8)

    dim_jump = same_prev & (dim_sum != np.r_[0.0, dim_sum[:-1]])
    step_err_at_dim = np.where(dim_jump, step_err_km, 0.0)

    # 2. Turns & Axial/Transect Geometry & Heading Error
    abs_dcog = np.where(same_prev, np.abs((np.r_[0.0, np.diff(cog)] + 180.0) % 360.0 - 180.0), np.nan)
    turn_60_125 = ((abs_dcog >= 60.0) & (abs_dcog <= 125.0)).astype(np.float32)
    turn_130_180 = (abs_dcog > 130.0).astype(np.float32)
    signed_hdg_cog = np.abs((hdg_valid - cog + 180.0) % 360.0 - 180.0)

    # 3. Exact MPA boundary & consecutive hours in MPA
    rz = zones[zones["region"] == region]
    pts_lonlat = np.column_stack([lon, lat])
    pts_latlon = np.column_stack([lat, lon])
    in_mpa = np.zeros(n, dtype=bool)
    from matplotlib.path import Path as MplPath
    polys_sh = []
    for _, zdf in rz.groupby("zone_id"):
        zdf = zdf.sort_values("vertex")
        poly_ll = np.column_stack([zdf["lon"].values, zdf["lat"].values])
        polys_sh.append(Polygon(poly_ll))
        mp = MplPath(np.column_stack([zdf["lat"].values, zdf["lon"].values]))
        lat0, lat1 = zdf["lat"].min(), zdf["lat"].max()
        lon0, lon1 = zdf["lon"].min(), zdf["lon"].max()
        b = (lat >= lat0) & (lat <= lat1) & (lon >= lon0) & (lon <= lon1)
        if b.any():
            in_mpa[b] |= mp.contains_points(pts_latlon[b])

    # Max consecutive hours inside MPA (vectorized run lengths weighted by dt_h)
    consec_mpa_h = np.zeros(n, dtype=np.float32)
    cur_h = 0.0
    for k in range(n):
        if not same_prev[k]:
            cur_h = 0.0
        elif in_mpa[k] and in_mpa[k - 1]:
            cur_h += dt_h[k]
        else:
            cur_h = 0.0
        consec_mpa_h[k] = cur_h

    df_tmp = pd.DataFrame({
        "ship_id": sids,
        "dt_h": dt_h,
        "step_km": step_km,
        "step_err_km": step_err_km,
        "is_spike_12": np.maximum(is_spike1, is_spike2),
        "step_err_at_dim": step_err_at_dim,
        "abs_dcog": abs_dcog,
        "turn_60_125": turn_60_125,
        "turn_130_180": turn_130_180,
        "hdg_cog_abs": signed_hdg_cog,
        "in_mpa": in_mpa.astype(np.int8),
        "in_mpa_non_anch": (in_mpa & (ns != 1)).astype(np.int8),
        "consec_mpa_h": consec_mpa_h,
        "is_S": (df["receiver"].values == "S").astype(np.int8),
    })

    g = df_tmp.groupby("ship_id", sort=False)
    idx_max = g["dt_h"].idxmax().dropna().astype(int)
    max_sids = df_tmp.loc[idx_max, "ship_id"].values
    mg_dt = pd.Series(df_tmp.loc[idx_max, "dt_h"].values, index=max_sids)
    mg_km = pd.Series(df_tmp.loc[idx_max, "step_km"].values, index=max_sids)
    mg_dcog = pd.Series(df_tmp.loc[idx_max, "abs_dcog"].values, index=max_sids)
    mg_S = pd.Series(df_tmp.loc[idx_max, "is_S"].values, index=max_sids)

    v4_ship = pd.DataFrame({
        "dt_q50_h": g["dt_h"].median(),
        "dt_q90_h": g["dt_h"].quantile(0.90),
        "step_err_km_max": g["step_err_km"].max(),
        "step_err_km_p95": g["step_err_km"].quantile(0.95),
        "n_step_err_gt5": (df_tmp["step_err_km"] > 5.0).groupby(sids, sort=False).sum(),
        "n_step_err_gt15": (df_tmp["step_err_km"] > 15.0).groupby(sids, sort=False).sum(),
        "n_spike_12": g["is_spike_12"].sum(),
        "step_err_at_dim_max": g["step_err_at_dim"].max(),
        "turn_60_125_frac": g["turn_60_125"].mean(),
        "turn_130_180_frac": g["turn_130_180"].mean(),
        "hdg_cog_med": g["hdg_cog_abs"].median(),
        "max_consec_mpa_h": g["consec_mpa_h"].max(),
        "frac_in_mpa_non_anch": g["in_mpa_non_anch"].mean(),
    }).reindex(X_v3.index)

    mg_dt = mg_dt.reindex(X_v3.index).fillna(0.0)
    mg_km = mg_km.reindex(X_v3.index).fillna(0.0)
    mg_dcog = mg_dcog.reindex(X_v3.index).fillna(0.0)
    mg_S = mg_S.reindex(X_v3.index).fillna(0.0)

    v4_ship["dt_max_over_q90"] = mg_dt / np.maximum(v4_ship["dt_q90_h"], 0.05)
    v4_ship["dt_max_over_q50"] = mg_dt / np.maximum(v4_ship["dt_q50_h"], 0.05)
    v4_ship["mg_step_km"] = mg_km
    v4_ship["mg_dcog"] = mg_dcog
    v4_ship["mg_is_S"] = mg_S
    mg_implied_sog = (mg_km / np.maximum(mg_dt, 1e-4)) / 1.852
    v4_ship["mg_sog_rel"] = mg_implied_sog / (X_v3["sog_p50"] + 0.3)
    v4_ship["mg_excess_km"] = np.maximum(0.0, mg_km - 1.852 * mg_dt * X_v3["sog_p50"])
    v4_ship["mg_dark_sig"] = ((mg_dt > 3.5 * v4_ship["dt_q90_h"]) & (mg_km > 10.0) & (mg_implied_sog > 1.5)).astype(np.int8)

    # Exact MPA distance via centroid -> polygon (fast!)
    mean_lon = X_v3["lon_mean"].values
    mean_lat = X_v3["lat_mean"].values
    cos_m = np.cos(np.radians(mean_lat))
    exact_zd = np.empty(len(X_v3), dtype=np.float32)
    for k in range(len(X_v3)):
        p = Point(mean_lon[k], mean_lat[k])
        md = 999.0
        for poly in polys_sh:
            np1, np2 = nearest_points(p, poly)
            d = np.hypot((np1.y - np2.y) * 110.57, (np1.x - np2.x) * 111.32 * cos_m[k])
            if d < md:
                md = d
        exact_zd[k] = md
    v4_ship["exact_mpa_zd_km"] = np.where(X_v3["n_in_mpa"] > 0, 0.0, exact_zd)

    # 4. Sea-invariant Net Drift & Relative Speeds & FOC/Sanctions & Fixed Licence Compliance
    net_drift_kt = (X_v3["net_km"] / np.maximum(X_v3["dur_h"], 0.5)) / 1.852
    v4_ship["net_drift_over_curr"] = net_drift_kt / (X_v3["curr_mean"] + 0.1)
    v4_ship["net_drift_over_sog"] = net_drift_kt / (X_v3["sog_mean"] + 0.1)
    v4_ship["sog_over_curr_rel"] = X_v3["sog_mean"] / (X_v3["curr_mean"] + 0.1)

    v4_ship["sog_p90_m_p10_rel"] = (X_v3["sog_p90"] - X_v3["sog_p10"]) / (X_v3["sog_p50"] + 0.3)
    v4_ship["sog_iqr_rel"] = X_v3["sog_iqr"] / (X_v3["sog_p50"] + 0.3)
    v4_ship["sog_t1_over_t3"] = (X_v3["sog_t1"] + 0.2) / (X_v3["sog_t3"] + 0.2)
    v4_ship["sog_t3_over_t1"] = (X_v3["sog_t3"] + 0.2) / (X_v3["sog_t1"] + 0.2)
    v4_ship["sog_first5_over_last5"] = (X_v3["sog_first5"] + 0.2) / (X_v3["sog_last5"] + 0.2)
    v4_ship["sog_max_rel_p50"] = X_v3["sog_max"] / (X_v3["sog_p50"] + 0.3)

    # Fixed unlicensed fishing features
    has_lic = X_v3["has_lic"].values
    v4_ship["eff_unlic_frac"] = np.where(has_lic == 0, 1.0, 1.0 - X_v3["frac_sd_ok"].values)
    v4_ship["eff_slow_unlic_frac"] = np.where(has_lic == 0, 1.0, X_v3["slow_unlic_frac"].values)
    v4_ship["eff_trawl_unlic_frac"] = np.where(has_lic == 0, 1.0, 1.0 - X_v3["frac_trawl_ok"].values)
    v4_ship["any_unlic_or_nolic"] = ((has_lic == 0) | (X_v3["frac_sd_ok"].values < 1.0)).astype(np.int8)

    # Recompute matched_gear_ok without raw speed leak on purse_seining!
    sog_std_vt_pct = X_v3["sog_std_vt_pct"].values
    sog_mean_vt_pct = X_v3["sog_mean_vt_pct"].values
    is_ps = sog_std_vt_pct > 0.72
    is_ll = (~is_ps) & (X_v3["sog_mean"].values > 6.2)
    v4_ship["matched_gear_ok_v2"] = np.where(is_ps, X_v3["frac_purse_ok"].values, np.where(is_ll, X_v3["frac_longline_ok"].values, X_v3["frac_trawl_ok"].values))
    v4_ship["gear_mismatch_v2"] = has_lic * (X_v3["frac_sd_ok"].values - v4_ship["matched_gear_ok_v2"].values)

    # Registry / FOC Flags / Restricted ports
    flags = X_v3["flag"].astype(str).values
    v4_ship["is_foc_high"] = np.isin(flags, list(FOC_FLAGS_HIGH)).astype(np.int8)
    v4_ship["is_foc_all"] = np.isin(flags, list(FOC_FLAGS_ALL)).astype(np.int8)
    v4_ship["foc_risk_wt"] = pd.Series(flags, index=X_v3.index).map(FOC_RISK_MAP).fillna(0.85).astype(np.float32)

    reg_s = reg[reg["ship_id"].isin(X_v3.index)].copy()
    reg_s["date_ts"] = pd.to_datetime(reg_s["date"]).astype("int64") // 10**9
    reg_s["to_foc"] = ((reg_s["field"] == "flag") & (reg_s["new_value"].isin(FOC_FLAGS_ALL))).astype(np.int8)
    reg_s["to_foc_hi"] = ((reg_s["field"] == "flag") & (reg_s["new_value"].isin(FOC_FLAGS_HIGH))).astype(np.int8)
    reg_agg = reg_s.groupby("ship_id").agg(
        n_reg_to_foc=("to_foc", "sum"),
        n_reg_to_foc_hi=("to_foc_hi", "sum"),
        last_reg_ts=("date_ts", "max"),
    ).reindex(X_v3.index)
    v4_ship["n_reg_to_foc"] = reg_agg["n_reg_to_foc"].fillna(0).astype(np.int16)
    v4_ship["n_reg_to_foc_hi"] = reg_agg["n_reg_to_foc_hi"].fillna(0).astype(np.int16)
    days_since_reg = (X_v3["ts_min"] - reg_agg["last_reg_ts"]) / 86400.0
    v4_ship["reg_recent_180d"] = (days_since_reg.fillna(99999.0) <= 180.0).astype(np.int8)
    v4_ship["reg_recent_365d"] = (days_since_reg.fillna(99999.0) <= 365.0).astype(np.int8)
    v4_ship["log_days_since_reg"] = np.where(reg_agg["last_reg_ts"].notna(), np.log1p(np.maximum(days_since_reg, 0.0)), -1.0).astype(np.float32)

    v4_ship["frac_pc_offshore"] = X_v3["n_pc_offshore"] / np.maximum(X_v3["n_pc"], 1.0)
    v4_ship["sanc_tanker_score"] = (
        (X_v3["vessel_type"] == "tanker").astype(float) * (
            X_v3["n_reg"] + 2.0 * X_v3["n_name_chg"] + 1.5 * v4_ship["n_reg_to_foc"]
            + 2.0 * X_v3["owner_S"] + v4_ship["is_foc_all"] + (X_v3["n_pc_offshore"] > 0).astype(float)
            + (X_v3["sog_std_vt_pct"] > 0.85).astype(float)
        )
    ).astype(np.float32)

    # Clean Sea-Normalized Drift signal (replaces leaked shore_mean_sea_pct + sog<3.0!)
    v4_ship["drift_signal_v4"] = (
        (X_v3["sog_mean"].values < 2.1).astype(float)
        * (X_v3["sog_std_vt_pct"].values > 0.35).astype(float)
        * (X_v3["shore_mean"].values > 40.0).astype(float)
        + 2.5 * (X_v3["frac_ns2"].values > 0).astype(float)
        + 0.8 * np.nan_to_num(X_v3["curr_align_last"].values, nan=0.0)
        + 0.5 * np.clip(v4_ship["net_drift_over_curr"].values, 0.0, 2.0)
    ).astype(np.float32)

    # Interpolated encounters
    enc_v4 = compute_interpolated_encounters(df[["ship_id", "ts", "lat", "lon", "sog", "dist_shore_km", "nav_status"]], vessels, region)
    out = pd.concat([X_v3, v4_ship, enc_v4], axis=1)

    # Clean continuous vessel_type percentiles for additional domain-invariant V4 features!
    for c in ["sog_iqr", "sog_range", "rot_abs_mean", "depth_min", "depth_max"]:
        out[f"{c}_vt_pct"] = out.groupby("vessel_type")[c].rank(pct=True)

    # Non-sparse quantile normalization for continuous dt_max_h
    out["dt_max_h_vt_pct"] = out.groupby("vessel_type")["dt_max_h"].rank(pct=True)
    out["dt_p95_h_vt_pct"] = out.groupby("vessel_type")["dt_p95_h"].rank(pct=True)
    out["sog_first5_vt_pct"] = out.groupby("vessel_type")["sog_first5"].rank(pct=True)
    out["sog_last5_vt_pct"] = out.groupby("vessel_type")["sog_last5"].rank(pct=True)
    out["sog_t1_vt_pct"] = out.groupby("vessel_type")["sog_t1"].rank(pct=True)
    out["sog_t3_vt_pct"] = out.groupby("vessel_type")["sog_t3"].rank(pct=True)

    # Clean encounter composites combining 06km + interp
    out["any_tight_rescue"] = (
        (out["frac_ns2"] > 0) & ((out["enc_max_bins_06km"] >= 1) | (out["interp_dur_2km_h"] >= 0.5) | (out["interp_min_d_tug"] < 3.0))
    ).astype(np.int8)
    out["any_tight_transship"] = (
        (out["interp_min_d_reefer"] < 2.0) | (out["enc_tight_reefer_off"] == 1)
    ).astype(np.int8)
    out["any_tight_fuel"] = (
        (out["interp_min_d_bunker"] < 2.0) | (out["enc_tight_bunker_off"] == 1) | ((out["vessel_type"] == "bunker") & (out["interp_off_slow_2km_h"] >= 0.5))
    ).astype(np.int8)

    # Drop temporary raw cadence helpers not meant for trees
    out.drop(columns=["dt_q50_h", "dt_q90_h"], inplace=True)
    print(f"[{region}] V4 finished in {time.time()-t0:.1f}s -> shape={out.shape}")
    return out


def main():
    t0 = time.time()
    vessels = pd.read_csv(f"{DATA}/vessels.csv").set_index("ship_id")
    reg = pd.read_csv(f"{DATA}/registry_history.csv")
    pc = pd.read_csv(f"{DATA}/port_calls.csv")
    lic = pd.read_csv(f"{DATA}/licences.csv")
    zones = pd.read_csv(f"{DATA}/protected_zones.csv")

    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "nav_status", "dist_shore_km", "receiver", "dim_bow", "dim_stern"]

    X_tr_v3 = pd.read_parquet("cache/features_train_v3.parquet")
    tr_raw = pd.read_parquet(f"{DATA}/train_pings.parquet", columns=cols)
    X_tr_v4 = compute_v4_for_sea(tr_raw, X_tr_v3, vessels, reg, pc, lic, zones, "AS")
    del tr_raw, X_tr_v3
    X_tr_v4.to_parquet("cache/features_train_v4.parquet")

    X_te_v3 = pd.read_parquet("cache/features_test_v3.parquet")
    X_un_v3 = pd.read_parquet("cache/features_unlab_v3.parquet")
    X_bb_v3 = pd.concat([X_te_v3, X_un_v3], axis=0)
    te_raw = pd.read_parquet(f"{DATA}/test_pings.parquet", columns=cols)
    un_raw = pd.read_parquet(f"{DATA}/unlabelled_pings.parquet", columns=cols)
    bb_raw = pd.concat([te_raw, un_raw], ignore_index=True)
    del te_raw, un_raw

    X_bb_v4 = compute_v4_for_sea(bb_raw, X_bb_v3, vessels, reg, pc, lic, zones, "BB")
    del bb_raw, X_bb_v3
    X_bb_v4.loc[X_te_v3.index].to_parquet("cache/features_test_v4.parquet")
    X_bb_v4.loc[X_un_v3.index].to_parquet("cache/features_unlab_v4.parquet")
    print(f"All V4 parquets saved in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()

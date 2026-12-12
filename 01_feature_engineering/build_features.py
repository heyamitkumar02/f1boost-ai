import os
import time
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

DATA = "dark-fleet-round2"


def load_side_tables():
    vessels = pd.read_csv(f"{DATA}/vessels.csv").set_index("ship_id")
    reg = pd.read_csv(f"{DATA}/registry_history.csv")
    pc = pd.read_csv(f"{DATA}/port_calls.csv")
    lic = pd.read_csv(f"{DATA}/licences.csv")
    ports = pd.read_csv(f"{DATA}/ports.csv").set_index("port_id")
    zones = pd.read_csv(f"{DATA}/protected_zones.csv")
    return vessels, reg, pc, lic, ports, zones


def compute_mpa_flags(df, zones, region):
    rz = zones[zones["region"] == region]
    pts = np.column_stack([df["lat"].values, df["lon"].values])
    # Also check segment midpoints (same ship consecutive pings)
    same_ship = (df["ship_id"].values[1:] == df["ship_id"].values[:-1])
    mid_lat = np.empty(len(df), dtype=np.float64)
    mid_lon = np.empty(len(df), dtype=np.float64)
    mid_lat[0] = pts[0, 0]
    mid_lon[0] = pts[0, 1]
    mid_lat[1:] = np.where(same_ship, 0.5 * (pts[1:, 0] + pts[:-1, 0]), pts[1:, 0])
    mid_lon[1:] = np.where(same_ship, 0.5 * (pts[1:, 1] + pts[:-1, 1]), pts[1:, 1])
    mid_pts = np.column_stack([mid_lat, mid_lon])

    in_mpa = np.zeros(len(df), dtype=bool)
    mid_in_mpa = np.zeros(len(df), dtype=bool)
    min_zd = np.full(len(df), 999.0, dtype=np.float32)

    for zid, zdf in rz.groupby("zone_id"):
        zdf = zdf.sort_values("vertex")
        poly_pts = np.column_stack([zdf["lat"].values, zdf["lon"].values])
        poly = MplPath(poly_pts)
        clat, clon = poly_pts[:, 0].mean(), poly_pts[:, 1].mean()
        rad = np.hypot((poly_pts[:, 0] - clat) * 110.57,
                       (poly_pts[:, 1] - clon) * 111.32 * np.cos(np.radians(clat))).mean()
        d_center = np.hypot((pts[:, 0] - clat) * 110.57,
                            (pts[:, 1] - clon) * 111.32 * np.cos(np.radians(clat)))
        min_zd = np.minimum(min_zd, np.maximum(0.0, d_center - rad).astype(np.float32))

        lat0, lat1 = poly_pts[:, 0].min(), poly_pts[:, 0].max()
        lon0, lon1 = poly_pts[:, 1].min(), poly_pts[:, 1].max()
        bbox = (pts[:, 0] >= lat0) & (pts[:, 0] <= lat1) & (pts[:, 1] >= lon0) & (pts[:, 1] <= lon1)
        if bbox.any():
            in_mpa[bbox] |= poly.contains_points(pts[bbox])
        mbbox = (mid_pts[:, 0] >= lat0) & (mid_pts[:, 0] <= lat1) & (mid_pts[:, 1] >= lon0) & (mid_pts[:, 1] <= lon1)
        if mbbox.any():
            mid_in_mpa[mbbox] |= poly.contains_points(mid_pts[mbbox])

    return in_mpa, mid_in_mpa, min_zd


def compute_encounters(df, vessels, lic_set, region_name):
    """Fast cKDTree encounter detection across all ships in a sea."""
    t0 = time.time()
    ship_ids = df["ship_id"].unique()
    sid_to_idx = {s: i for i, s in enumerate(ship_ids)}
    n_ships = len(ship_ids)

    sidx = df["ship_id"].map(sid_to_idx).values.astype(np.int32)
    tbin = (df["ts"].values // 1800).astype(np.int64)
    is_ns2 = (df["nav_status"].values == 2).astype(np.int8)

    sb = pd.DataFrame({
        "tbin": tbin,
        "sidx": sidx,
        "lat": df["lat"].values,
        "lon": df["lon"].values,
        "sog": df["sog"].values,
        "ns2": is_ns2,
    }).groupby(["tbin", "sidx"], as_index=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), sog=("sog", "mean"), ns2=("ns2", "max")
    ).sort_values("tbin").reset_index(drop=True)

    tbins = sb["tbin"].values
    lats = sb["lat"].values
    lons = sb["lon"].values
    sidxs = sb["sidx"].values
    sogs = sb["sog"].values
    ns2s = sb["ns2"].values

    _, start_idx, counts = np.unique(tbins, return_index=True, return_counts=True)
    pair_map = {}  # (i, j) -> [n_bins, min_d, sum_d, sum_sog1, sum_sog2, max_ns2_1, max_ns2_2, n_bins_2km, n_both_slow]

    for st, cnt in zip(start_idx, counts):
        if cnt < 2:
            continue
        en = st + cnt
        slat = lats[st:en]
        slon = lons[st:en]
        cos_l = np.cos(np.radians(slat.mean()))
        pts = np.column_stack([slat * 110.57, slon * 111.32 * cos_l])
        tree = cKDTree(pts)
        for a, b in tree.query_pairs(5.0):
            i, j = int(sidxs[st + a]), int(sidxs[st + b])
            if i == j:
                continue
            if i > j:
                i, j = j, i
                a, b = b, a
            d = float(np.linalg.norm(pts[a] - pts[b]))
            s1, s2 = float(sogs[st + a]), float(sogs[st + b])
            n1, n2 = int(ns2s[st + a]), int(ns2s[st + b])
            b2 = 1 if d < 2.0 else 0
            bs = 1 if (s1 < 3.5 and s2 < 3.5) else 0
            rec = pair_map.get((i, j))
            if rec is None:
                pair_map[(i, j)] = [1, d, d, s1, s2, n1, n2, b2, bs]
            else:
                rec[0] += 1
                if d < rec[1]:
                    rec[1] = d
                rec[2] += d
                rec[3] += s1
                rec[4] += s2
                if n1 > rec[5]:
                    rec[5] = n1
                if n2 > rec[6]:
                    rec[6] = n2
                rec[7] += b2
                rec[8] += bs

    # Per-ship vessel metadata for quick partner lookup
    v_sub = vessels.reindex(ship_ids)
    vtypes = v_sub["vessel_type"].values
    vlens = v_sub["length_m"].values.astype(np.float32)
    vtons = np.log1p(v_sub["gross_tonnage"].values).astype(np.float32)
    has_lic_arr = np.array([1 if s in lic_set else 0 for s in ship_ids], dtype=np.int8)

    # Ship-level track draught_chg & ns2 & sog_mean
    ship_ns2 = df.groupby("ship_id")["nav_status"].apply(lambda s: int((s == 2).any())).reindex(ship_ids).fillna(0).values
    ship_dr_chg = df.groupby("ship_id")["draught"].apply(lambda s: int((s.max() - s.min()) > 0.01)).reindex(ship_ids).fillna(0).values
    ship_sog_m = df.groupby("ship_id")["sog"].mean().reindex(ship_ids).fillna(0).values

    # Aggregate per ship
    # Score each partner edge to pick best partner: prioritize n_bins_2km, n_bins, -min_d
    enc_n_5km = np.zeros(n_ships, dtype=np.int32)
    enc_n_2km = np.zeros(n_ships, dtype=np.int32)
    enc_n_05km = np.zeros(n_ships, dtype=np.int32)
    enc_min_d = np.full(n_ships, 99.0, dtype=np.float32)
    enc_max_bins = np.zeros(n_ships, dtype=np.int32)
    enc_max_bins_2km = np.zeros(n_ships, dtype=np.int32)
    enc_max_both_slow = np.zeros(n_ships, dtype=np.int32)
    enc_total_bins = np.zeros(n_ships, dtype=np.int32)
    enc_min_d_multi = np.full(n_ships, 99.0, dtype=np.float32)

    # Partner type flags across ANY strong encounter (<5km, n_bins>=2 or min_d<1.0)
    enc_any_reefer = np.zeros(n_ships, dtype=np.int8)
    enc_any_fishing = np.zeros(n_ships, dtype=np.int8)
    enc_any_bunker = np.zeros(n_ships, dtype=np.int8)
    enc_any_tanker = np.zeros(n_ships, dtype=np.int8)
    enc_any_tug = np.zeros(n_ships, dtype=np.int8)
    enc_any_cargo = np.zeros(n_ships, dtype=np.int8)
    enc_partner_ns2 = np.zeros(n_ships, dtype=np.int8)
    enc_partner_dr_chg = np.zeros(n_ships, dtype=np.int8)
    enc_partner_has_lic = np.zeros(n_ships, dtype=np.int8)

    best_score = np.full(n_ships, -1e9, dtype=np.float64)
    best_partner = np.full(n_ships, -1, dtype=np.int32)
    best_self_sog_enc = np.full(n_ships, -1.0, dtype=np.float32)
    best_part_sog_enc = np.full(n_ships, -1.0, dtype=np.float32)

    strong_edges = []

    for (i, j), rec in pair_map.items():
        nb, md, sd, ss1, ss2, n1, n2, b2, bs = rec
        is_strong = (nb >= 2) or (md < 1.5)
        if is_strong:
            strong_edges.append((ship_ids[i], ship_ids[j]))

        for u, v, su, sv, nu, nv in ((i, j, ss1, ss2, n1, n2), (j, i, ss2, ss1, n2, n1)):
            enc_n_5km[u] += 1
            if md < 2.0:
                enc_n_2km[u] += 1
            if md < 0.5:
                enc_n_05km[u] += 1
            if md < enc_min_d[u]:
                enc_min_d[u] = md
            if nb > enc_max_bins[u]:
                enc_max_bins[u] = nb
            if b2 > enc_max_bins_2km[u]:
                enc_max_bins_2km[u] = b2
            if bs > enc_max_both_slow[u]:
                enc_max_both_slow[u] = bs
            enc_total_bins[u] += nb
            if nb >= 2 and md < enc_min_d_multi[u]:
                enc_min_d_multi[u] = md

            if is_strong:
                vt = vtypes[v]
                if vt == "reefer": enc_any_reefer[u] = 1
                elif vt == "fishing": enc_any_fishing[u] = 1
                elif vt == "bunker": enc_any_bunker[u] = 1
                elif vt == "tanker": enc_any_tanker[u] = 1
                elif vt == "tug": enc_any_tug[u] = 1
                elif vt == "cargo": enc_any_cargo[u] = 1
                if nv > 0 or ship_ns2[v] > 0: enc_partner_ns2[u] = 1
                if ship_dr_chg[v] > 0: enc_partner_dr_chg[u] = 1
                if has_lic_arr[v] > 0: enc_partner_has_lic[u] = 1

            score = b2 * 10.0 + nb * 2.0 + bs * 3.0 - md
            if score > best_score[u]:
                best_score[u] = score
                best_partner[u] = v
                best_self_sog_enc[u] = su / nb
                best_part_sog_enc[u] = sv / nb

    part_len = np.where(best_partner >= 0, vlens[np.maximum(best_partner, 0)], -1.0)
    part_ton = np.where(best_partner >= 0, vtons[np.maximum(best_partner, 0)], -1.0)
    part_sog_all = np.where(best_partner >= 0, ship_sog_m[np.maximum(best_partner, 0)], -1.0)

    part_vt = pd.Series(
        np.where(best_partner >= 0, vtypes[np.maximum(best_partner, 0)], "none"),
        index=ship_ids,
    )

    enc_df = pd.DataFrame({
        "enc_n_5km": enc_n_5km,
        "enc_n_2km": enc_n_2km,
        "enc_n_05km": enc_n_05km,
        "enc_min_d": enc_min_d,
        "enc_min_d_multi": enc_min_d_multi,
        "enc_max_bins": enc_max_bins,
        "enc_max_bins_2km": enc_max_bins_2km,
        "enc_max_both_slow": enc_max_both_slow,
        "enc_total_bins": enc_total_bins,
        "enc_any_reefer": enc_any_reefer,
        "enc_any_fishing": enc_any_fishing,
        "enc_any_bunker": enc_any_bunker,
        "enc_any_tanker": enc_any_tanker,
        "enc_any_tug": enc_any_tug,
        "enc_any_cargo": enc_any_cargo,
        "enc_partner_ns2": enc_partner_ns2,
        "enc_partner_dr_chg": enc_partner_dr_chg,
        "enc_partner_has_lic": enc_partner_has_lic,
        "enc_best_part_len": part_len,
        "enc_best_part_ton": part_ton,
        "enc_best_self_sog": best_self_sog_enc,
        "enc_best_part_sog": best_part_sog_enc,
        "enc_best_part_sog_all": part_sog_all,
        "enc_best_part_vtype": part_vt,
    }, index=ship_ids)

    # Interaction indicators
    self_vt = pd.Series(vtypes, index=ship_ids)
    enc_df["enc_fishing_reefer"] = (
        ((self_vt == "fishing") & (enc_df["enc_any_reefer"] == 1)) |
        ((self_vt == "reefer") & (enc_df["enc_any_fishing"] == 1))
    ).astype(np.int8)
    enc_df["enc_with_bunker"] = (
        (self_vt == "bunker") | (enc_df["enc_any_bunker"] == 1)
    ).astype(np.int8) & (enc_df["enc_max_bins"] >= 2)
    enc_df["enc_with_bunker"] = enc_df["enc_with_bunker"].astype(np.int8)
    enc_df["enc_tug_or_ns2"] = (
        ((self_vt == "tug") & (enc_df["enc_max_bins"] >= 2)) |
        (enc_df["enc_any_tug"] == 1) |
        (enc_df["enc_partner_ns2"] == 1) |
        ((ship_ns2 > 0) & (enc_df["enc_n_5km"] > 0))
    ).astype(np.int8)

    # Connected component ID for GroupKFold
    parent = list(range(n_ships))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for s1, s2 in strong_edges:
        r1, r2 = find(sid_to_idx[s1]), find(sid_to_idx[s2])
        if r1 != r2:
            parent[r1] = r2
    enc_df["enc_comp_id"] = [find(i) for i in range(n_ships)]

    print(f"  [{region_name}] encounters computed in {time.time()-t0:.1f}s ({len(strong_edges)} strong edges)")
    return enc_df


def detect_mutual_jumps(df):
    """Detect mutual position swap pairs (identity_swap) in a sea."""
    # Find pings with step_km > 30
    jumps = df[df["step_km"] > 30.0][["ship_id", "ts", "prev_lat", "prev_lon", "lat", "lon", "prev_dim", "cur_dim"]].copy()
    n_jumps = len(jumps)
    if n_jumps == 0:
        return pd.Series(0, index=df["ship_id"].unique(), dtype=np.int8)

    # Check if two different ships jumped near each other's opposite endpoints within 2h
    sids = jumps["ship_id"].values
    ts = jumps["ts"].values
    p_lat, p_lon = jumps["prev_lat"].values, jumps["prev_lon"].values
    c_lat, c_lon = jumps["lat"].values, jumps["lon"].values

    mutual = set()
    for i in range(n_jumps):
        dt = np.abs(ts - ts[i])
        cand = np.where((dt < 7200) & (sids != sids[i]))[0]
        if len(cand) == 0:
            continue
        cos_l = np.cos(np.radians(p_lat[i]))
        d1 = np.hypot((p_lat[i] - c_lat[cand]) * 110.57, (p_lon[i] - c_lon[cand]) * 111.32 * cos_l)
        d2 = np.hypot((c_lat[i] - p_lat[cand]) * 110.57, (c_lon[i] - p_lon[cand]) * 111.32 * cos_l)
        if np.any((d1 < 40.0) & (d2 < 40.0)):
            mutual.add(sids[i])

    out = pd.Series(0, index=df["ship_id"].unique(), dtype=np.int8)
    if mutual:
        out.loc[list(mutual)] = 1
    return out


def extract_sea_features(raw_df, region, vessels, reg, pc, lic, ports, zones):
    t0 = time.time()
    print(f"Extracting features for {region}: raw rows={len(raw_df)}...")

    # Duplicate count before dedup
    dup_mask = raw_df.duplicated(["ship_id", "ts"])
    dup_cnt = raw_df.loc[dup_mask].groupby("ship_id").size()

    df = raw_df.loc[~dup_mask].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    # Shift columns within ship
    same_ship = (df["ship_id"].values[1:] == df["ship_id"].values[:-1])
    n = len(df)

    ts = df["ts"].values.astype(np.float64)
    lat = df["lat"].values.astype(np.float64)
    lon = df["lon"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    cog = df["cog"].values.astype(np.float64)
    hdg = df["heading"].values.astype(np.float64)
    rot = df["rot"].values.astype(np.float64)
    ns = df["nav_status"].values
    dr = df["draught"].values.astype(np.float64)
    dbow = df["dim_bow"].values.astype(np.float64)
    dstern = df["dim_stern"].values.astype(np.float64)
    rssi = df["rssi"].values.astype(np.float64)
    curr_spd = df["current_speed"].values.astype(np.float64)
    curr_dir = df["current_dir"].values.astype(np.float64)
    shore = df["dist_shore_km"].values.astype(np.float64)

    dt = np.full(n, np.nan)
    dt[1:] = np.where(same_ship, ts[1:] - ts[:-1], np.nan)
    dlat = np.full(n, np.nan)
    dlat[1:] = np.where(same_ship, lat[1:] - lat[:-1], np.nan)
    dlon = np.full(n, np.nan)
    dlon[1:] = np.where(same_ship, lon[1:] - lon[:-1], np.nan)

    prev_lat = np.full(n, np.nan)
    prev_lat[1:] = np.where(same_ship, lat[:-1], np.nan)
    prev_lon = np.full(n, np.nan)
    prev_lon[1:] = np.where(same_ship, lon[:-1], np.nan)

    cos_lat = np.cos(np.radians(lat))
    move_dx = dlon * 111.32 * cos_lat
    move_dy = dlat * 110.57
    step_km = np.hypot(move_dx, move_dy)
    calc_sog = (step_km / (dt / 3600.0 + 1e-9)) / 1.852
    sog_err = np.abs(calc_sog - sog)
    exp_km = sog * 1.852 * (dt / 3600.0)
    gap_km_diff = np.abs(step_km - exp_km)

    dcog = np.full(n, np.nan)
    raw_dcog = np.abs(cog[1:] - cog[:-1])
    dcog[1:] = np.where(same_ship, np.minimum(raw_dcog, 360.0 - raw_dcog), np.nan)

    dsog = np.full(n, np.nan)
    dsog[1:] = np.where(same_ship, np.abs(sog[1:] - sog[:-1]), np.nan)

    move_brg = np.degrees(np.arctan2(move_dx, move_dy)) % 360.0
    brg_cog_err = np.abs((move_brg - cog + 180.0) % 360.0 - 180.0)
    brg_cog_err = np.where(step_km > 0.05, brg_cog_err, np.nan)

    hdg_err = np.where(hdg == 511, np.nan, np.abs((hdg - cog + 180.0) % 360.0 - 180.0))
    curr_align = np.where(step_km > 0.01, np.cos(np.radians(move_brg - curr_dir)), np.nan)

    # RSSI jump within same receiver
    same_rec = np.zeros(n, dtype=bool)
    rec = df["receiver"].values
    same_rec[1:] = same_ship & (rec[1:] == rec[:-1])
    rssi_jump = np.where(same_rec, np.abs(np.r_[0.0, np.diff(rssi)]), np.nan)

    # Dimension / draught / ais changes
    dim_sum = dbow + dstern
    dim_chg = np.zeros(n, dtype=np.int8)
    dim_chg[1:] = (same_ship & ((dbow[1:] != dbow[:-1]) | (dstern[1:] != dstern[:-1]))).astype(np.int8)
    dr_chg = np.zeros(n, dtype=np.int8)
    dr_chg[1:] = (same_ship & (np.abs(dr[1:] - dr[:-1]) > 0.01)).astype(np.int8)

    # Distance to declared destination port & bearing error
    dest_lats = ports.loc[df["destination"], "lat"].values
    dest_lons = ports.loc[df["destination"], "lon"].values
    dest_dx = (dest_lons - lon) * 111.32 * cos_lat
    dest_dy = (dest_lats - lat) * 110.57
    dest_dist_km = np.hypot(dest_dx, dest_dy)
    dest_brg = np.degrees(np.arctan2(dest_dx, dest_dy)) % 360.0
    dest_brg_err = np.abs((dest_brg - cog + 180.0) % 360.0 - 180.0)

    # MPA flags
    in_mpa, mid_in_mpa, min_zd = compute_mpa_flags(df, zones, region)
    slow_in_mpa = (in_mpa & (sog < 6.0)).astype(np.int8)
    ns7_in_mpa = (in_mpa & (ns == 7)).astype(np.int8)

    # Attach helper columns for fast Cython groupby
    df["dt_h"] = dt / 3600.0
    df["step_km"] = step_km
    df["sog_err"] = sog_err
    df["gap_km_diff"] = gap_km_diff
    df["dcog"] = dcog
    df["dsog"] = dsog
    df["brg_cog_err"] = brg_cog_err
    df["hdg_err"] = hdg_err
    df["curr_align"] = curr_align
    df["rssi_jump"] = rssi_jump
    df["dim_sum"] = dim_sum
    df["dim_chg"] = dim_chg
    df["dr_chg"] = dr_chg
    df["dest_dist_km"] = dest_dist_km
    df["dest_brg_err"] = dest_brg_err
    df["in_mpa"] = in_mpa.astype(np.int8)
    df["mid_in_mpa"] = mid_in_mpa.astype(np.int8)
    df["min_zd"] = min_zd
    df["slow_in_mpa"] = slow_in_mpa
    df["ns7_in_mpa"] = ns7_in_mpa

    # Vectorized boolean indicators
    df["is_ns0"] = (ns == 0).astype(np.int8)
    df["is_ns1"] = (ns == 1).astype(np.int8)
    df["is_ns2"] = (ns == 2).astype(np.int8)
    df["is_ns5"] = (ns == 5).astype(np.int8)
    df["is_ns7"] = (ns == 7).astype(np.int8)
    df["is_T"] = (rec == "T").astype(np.int8)
    df["is_A"] = (df["ais_class"].values == "A").astype(np.int8)
    df["is_msg3"] = (df["msg_type"].values == 3).astype(np.int8)
    df["hdg_miss"] = (hdg == 511).astype(np.int8)
    df["rot_miss"] = (rot == -128).astype(np.int8)
    df["rot_abs"] = np.where(rot == -128, np.nan, np.abs(rot))
    df["sog_lt_03"] = (sog < 0.3).astype(np.int8)
    df["sog_03_15"] = ((sog >= 0.3) & (sog < 1.5)).astype(np.int8)
    df["sog_15_5"] = ((sog >= 1.5) & (sog < 5.0)).astype(np.int8)
    df["sog_5_9"] = ((sog >= 5.0) & (sog < 9.5)).astype(np.int8)
    df["sog_gt_9"] = (sog >= 9.5).astype(np.int8)
    df["turn30"] = (dcog > 30.0).astype(np.int8)
    df["turn90"] = (dcog > 70.0).astype(np.int8)
    df["turn_rev"] = (dcog > 120.0).astype(np.int8)
    df["sog_err_gt5"] = (sog_err > 5.0).astype(np.int8)
    df["sog_err_gt20"] = (sog_err > 20.0).astype(np.int8)
    df["T_far"] = ((rec == "T") & (shore > 80.0)).astype(np.int8)
    df["gap_gt2h"] = (df["dt_h"] > 2.0).astype(np.int8)
    df["gap_gt3h"] = (df["dt_h"] > 3.0).astype(np.int8)
    df["gap_diff_gt5"] = (gap_km_diff > 5.0).astype(np.int8)
    df["sog_near_curr"] = (np.abs(sog - curr_spd) < 0.4).astype(np.int8)
    df["sog_over_curr"] = sog / (curr_spd + 0.05)
    df["ns_fish_fast"] = ((ns == 7) & (sog > 7.0)).astype(np.int8)
    df["ns_anch_fast"] = ((ns == 1) & (sog > 1.5)).astype(np.int8)
    df["ns_uw_stop"] = ((ns == 0) & (sog < 0.3)).astype(np.int8)
    df["dest_is_offshore"] = df["destination"].isin(["R01", "R02"]).astype(np.int8)
    df["night_sog"] = np.where(df["is_night"] == 1, sog, np.nan)
    df["day_sog"] = np.where(df["is_night"] == 0, sog, np.nan)

    # Precompute phase indices (0, 1, 2) and first5/last5
    grp_cnt = df.groupby("ship_id")["ts"].transform("size").values
    rank_in_ship = df.groupby("ship_id").cumcount().values
    pct_in_ship = rank_in_ship / np.maximum(grp_cnt - 1, 1)
    df["sog_p1"] = np.where(pct_in_ship < 0.333, sog, np.nan)
    df["sog_p2"] = np.where((pct_in_ship >= 0.333) & (pct_in_ship < 0.667), sog, np.nan)
    df["sog_p3"] = np.where(pct_in_ship >= 0.667, sog, np.nan)
    df["sog_first5"] = np.where(rank_in_ship < 5, sog, np.nan)
    df["sog_last5"] = np.where(rank_in_ship >= grp_cnt - 5, sog, np.nan)
    df["curr_align_last"] = np.where(pct_in_ship >= 0.5, df["curr_align"], np.nan)
    df["sog_near_curr_last"] = np.where(rank_in_ship >= grp_cnt - 5, df["sog_near_curr"], np.nan)

    # Mutual jump swap detection
    df["prev_lat"] = prev_lat
    df["prev_lon"] = prev_lon
    df["prev_dim"] = np.r_[0.0, dim_sum[:-1]]
    df["cur_dim"] = dim_sum
    mutual_swap = detect_mutual_jumps(df)

    # Main fast groupby aggregations
    g = df.groupby("ship_id", sort=False)
    X = pd.DataFrame({
        "n_pings": g.size(),
        "ts_min": g["ts"].min(),
        "ts_max": g["ts"].max(),
        "dur_h": (g["ts"].max() - g["ts"].min()) / 3600.0,
        "dt_med_min": g["dt_h"].median() * 60.0,
        "dt_p95_h": g["dt_h"].quantile(0.95),
        "dt_max_h": g["dt_h"].max(),
        "n_gaps_2h": g["gap_gt2h"].sum(),
        "n_gaps_3h": g["gap_gt3h"].sum(),
        "gap_diff_max": g["gap_km_diff"].max(),
        "gap_diff_sum": g["gap_km_diff"].sum(),
        "n_gap_diff_gt5": g["gap_diff_gt5"].sum(),
        "lat_mean": g["lat"].mean(),
        "lon_mean": g["lon"].mean(),
        "lat_std": g["lat"].std(),
        "lon_std": g["lon"].std(),
        "lat_min": g["lat"].min(),
        "lat_max": g["lat"].max(),
        "lon_min": g["lon"].min(),
        "lon_max": g["lon"].max(),
        "first_lat": g["lat"].first(),
        "first_lon": g["lon"].first(),
        "last_lat": g["lat"].last(),
        "last_lon": g["lon"].last(),
        "total_km": g["step_km"].sum(),
        "sog_mean": g["sog"].mean(),
        "sog_std": g["sog"].std(),
        "sog_min": g["sog"].min(),
        "sog_p10": g["sog"].quantile(0.10),
        "sog_p25": g["sog"].quantile(0.25),
        "sog_p50": g["sog"].quantile(0.50),
        "sog_p75": g["sog"].quantile(0.75),
        "sog_p90": g["sog"].quantile(0.90),
        "sog_max": g["sog"].max(),
        "sog_t1": g["sog_p1"].mean(),
        "sog_t2": g["sog_p2"].mean(),
        "sog_t3": g["sog_p3"].mean(),
        "sog_first5": g["sog_first5"].mean(),
        "sog_last5": g["sog_last5"].mean(),
        "sog_lt_03": g["sog_lt_03"].mean(),
        "sog_03_15": g["sog_03_15"].mean(),
        "sog_15_5": g["sog_15_5"].mean(),
        "sog_5_9": g["sog_5_9"].mean(),
        "sog_gt_9": g["sog_gt_9"].mean(),
        "dsog_mean": g["dsog"].mean(),
        "dsog_std": g["dsog"].std(),
        "dsog_p90": g["dsog"].quantile(0.90),
        "dsog_max": g["dsog"].max(),
        "sog_err_mean": g["sog_err"].mean(),
        "sog_err_p95": g["sog_err"].quantile(0.95),
        "sog_err_max": g["sog_err"].max(),
        "n_sog_err_gt5": g["sog_err_gt5"].sum(),
        "n_sog_err_gt20": g["sog_err_gt20"].sum(),
        "dcog_mean": g["dcog"].mean(),
        "dcog_std": g["dcog"].std(),
        "dcog_p50": g["dcog"].median(),
        "dcog_p90": g["dcog"].quantile(0.90),
        "dcog_max": g["dcog"].max(),
        "turn30": g["turn30"].mean(),
        "turn90": g["turn90"].mean(),
        "turn_rev": g["turn_rev"].mean(),
        "brg_cog_err_mean": g["brg_cog_err"].mean(),
        "brg_cog_err_max": g["brg_cog_err"].max(),
        "hdg_miss": g["hdg_miss"].mean(),
        "hdg_err_mean": g["hdg_err"].mean(),
        "hdg_err_p90": g["hdg_err"].quantile(0.90),
        "hdg_err_max": g["hdg_err"].max(),
        "rot_miss": g["rot_miss"].mean(),
        "rot_abs_mean": g["rot_abs"].mean(),
        "rot_abs_max": g["rot_abs"].max(),
        "curr_align_mean": g["curr_align"].mean(),
        "curr_align_last": g["curr_align_last"].mean(),
        "sog_near_curr": g["sog_near_curr"].mean(),
        "sog_near_curr_last": g["sog_near_curr_last"].mean(),
        "sog_over_curr": g["sog_over_curr"].mean(),
        "curr_mean": g["current_speed"].mean(),
        "wind_mean": g["wind_speed"].mean(),
        "wave_mean": g["wave_height"].mean(),
        "shore_mean": g["dist_shore_km"].mean(),
        "shore_min": g["dist_shore_km"].min(),
        "shore_max": g["dist_shore_km"].max(),
        "depth_mean": g["depth_m"].mean(),
        "depth_min": g["depth_m"].min(),
        "depth_max": g["depth_m"].max(),
        "frac_ns0": g["is_ns0"].mean(),
        "frac_ns1": g["is_ns1"].mean(),
        "frac_ns2": g["is_ns2"].mean(),
        "frac_ns5": g["is_ns5"].mean(),
        "frac_ns7": g["is_ns7"].mean(),
        "n_ns_uniq": g["nav_status"].nunique(),
        "ns_fish_fast": g["ns_fish_fast"].mean(),
        "ns_anch_fast": g["ns_anch_fast"].mean(),
        "ns_uw_stop": g["ns_uw_stop"].mean(),
        "frac_T": g["is_T"].mean(),
        "T_far_cnt": g["T_far"].sum(),
        "T_far_frac": g["T_far"].mean(),
        "rssi_mean": g["rssi"].mean(),
        "rssi_std": g["rssi"].std(),
        "rssi_jump_max": g["rssi_jump"].max(),
        "frac_A": g["is_A"].mean(),
        "n_ais_uniq": g["ais_class"].nunique(),
        "frac_msg3": g["is_msg3"].mean(),
        "n_fw_uniq": g["firmware"].nunique(),
        "dim_sum_first": g["dim_sum"].first(),
        "n_dim_chg": g["dim_chg"].sum(),
        "draught_mean": g["draught"].mean(),
        "draught_range": g["draught"].max() - g["draught"].min(),
        "n_draught_chg": g["dr_chg"].sum(),
        "n_dest_uniq": g["destination"].nunique(),
        "dest_is_offshore": g["dest_is_offshore"].mean(),
        "dest_dist_start": g["dest_dist_km"].first(),
        "dest_dist_end": g["dest_dist_km"].last(),
        "dest_brg_err_mean": g["dest_brg_err"].mean(),
        "frac_night": g["is_night"].mean(),
        "night_sog_diff": g["night_sog"].mean() - g["day_sog"].mean(),
        "n_in_mpa": g["in_mpa"].sum(),
        "frac_in_mpa": g["in_mpa"].mean(),
        "n_mid_in_mpa": g["mid_in_mpa"].sum(),
        "n_slow_in_mpa": g["slow_in_mpa"].sum(),
        "frac_slow_in_mpa": g["slow_in_mpa"].mean(),
        "n_ns7_in_mpa": g["ns7_in_mpa"].sum(),
        "min_zd_km": g["min_zd"].min(),
        "mean_zd_km": g["min_zd"].mean(),
    })

    # Derived geometric / relative features
    X["pings_per_h"] = X["n_pings"] / np.maximum(X["dur_h"], 0.1)
    X["dup_cnt"] = dup_cnt.reindex(X.index).fillna(0).astype(np.int32)
    X["dt_max_ratio"] = (X["dt_max_h"] * 60.0) / np.maximum(X["dt_med_min"], 1.0)
    X["dt_p95_ratio"] = (X["dt_p95_h"] * 60.0) / np.maximum(X["dt_med_min"], 1.0)
    X["sog_cv"] = X["sog_std"] / (X["sog_mean"] + 0.1)
    X["sog_iqr"] = X["sog_p75"] - X["sog_p25"]
    X["sog_range"] = X["sog_max"] - X["sog_min"]
    X["sog_drop"] = X["sog_first5"] - X["sog_last5"]
    X["sog_dip"] = 0.5 * (X["sog_t1"] + X["sog_t3"]) - X["sog_t2"]
    X["sog_dip_ratio"] = X["sog_t2"] / (0.5 * (X["sog_t1"] + X["sog_t3"]) + 0.1)
    X["sog_phase_range"] = np.maximum(np.maximum(X["sog_t1"], X["sog_t2"]), X["sog_t3"]) - np.minimum(np.minimum(X["sog_t1"], X["sog_t2"]), X["sog_t3"])
    X["dest_approach_km"] = X["dest_dist_start"] - X["dest_dist_end"]

    cos_m = np.cos(np.radians(X["lat_mean"].values))
    net_km = np.hypot((X["last_lon"] - X["first_lon"]) * 111.32 * cos_m, (X["last_lat"] - X["first_lat"]) * 110.57)
    bbox_km = np.hypot((X["lon_max"] - X["lon_min"]) * 111.32 * cos_m, (X["lat_max"] - X["lat_min"]) * 110.57)
    X["net_km"] = net_km
    X["bbox_km"] = bbox_km
    X["straightness"] = net_km / (X["total_km"] + 0.05)
    X["mutual_swap"] = mutual_swap.reindex(X.index).fillna(0).astype(np.int8)

    # Distance to regional ports & offshore anchorage
    r_ports = ports[ports["region"] == region]
    real_p = r_ports[r_ports["kind"] != "offshore_anchorage"]
    off_p = r_ports[r_ports["kind"] == "offshore_anchorage"]
    d_real = np.hypot(
        (X["lat_mean"].values[:, None] - real_p["lat"].values[None, :]) * 110.57,
        (X["lon_mean"].values[:, None] - real_p["lon"].values[None, :]) * 111.32 * cos_m[:, None],
    )
    X["min_real_port_km"] = d_real.min(axis=1)
    d_off = np.hypot(
        (X["lat_mean"].values[:, None] - off_p["lat"].values[None, :]) * 110.57,
        (X["lon_mean"].values[:, None] - off_p["lon"].values[None, :]) * 111.32 * cos_m[:, None],
    )
    X["dist_offshore_anch_km"] = d_off.min(axis=1)

    # Sector & Licence Compliance (exact formula)
    lon0 = 60.0 if region == "AS" else 80.0
    row_idx = np.floor((lat - 8.0) / 2.0).astype(int)
    col_idx = np.floor((lon - lon0) / 2.0).astype(int)
    df["sector_id"] = [f"{region}{r}-{c}" for r, c in zip(row_idx, col_idx)]
    df["date_str"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%Y-%m-%d")
    X["n_sectors"] = df.groupby("ship_id")["sector_id"].nunique().reindex(X.index)

    lic_dict = {}
    for r in lic.itertuples():
        lic_dict.setdefault(r.ship_id, []).append((r.sector_id, r.gear, r.valid_from, r.valid_to))

    lic_rows = {}
    for sid, grp in df.groupby("ship_id", sort=False):
        lics = lic_dict.get(sid, [])
        if not lics:
            lic_rows[sid] = (0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
            continue
        secs = grp["sector_id"].values
        dates = grp["date_str"].values
        s_vals = grp["sog"].values
        fish_mask = (s_vals >= 1.5) & (s_vals <= 9.5)

        s_ok = np.isin(secs, [x[0] for x in lics])
        d_ok = np.zeros(len(secs), dtype=bool)
        sd_ok = np.zeros(len(secs), dtype=bool)
        tr_ok = np.zeros(len(secs), dtype=bool)
        ll_ok = np.zeros(len(secs), dtype=bool)
        ps_ok = np.zeros(len(secs), dtype=bool)
        gears_present = set()
        for s_id, g_id, vf, vt in lics:
            gears_present.add(g_id)
            dm = (dates >= vf) & (dates <= vt)
            d_ok |= dm
            m = dm & (secs == s_id)
            sd_ok |= m
            if g_id == "trawl": tr_ok |= m
            elif g_id == "longline": ll_ok |= m
            elif g_id == "purse_seine": ps_ok |= m
        slow_unlic = float((~sd_ok[fish_mask]).mean()) if fish_mask.any() else 0.0
        lic_rows[sid] = (
            len(lics),
            1,
            int("trawl" in gears_present),
            int("longline" in gears_present),
            int("purse_seine" in gears_present),
            float(s_ok.mean()),
            float(d_ok.mean()),
            float(sd_ok.mean()),
            float(tr_ok.mean()),
            slow_unlic,
        )
    lic_feat = pd.DataFrame.from_dict(
        lic_rows, orient="index",
        columns=["n_lic", "has_lic", "lic_has_trawl", "lic_has_longline", "lic_has_purse",
                 "frac_sec_ok", "frac_date_ok", "frac_sd_ok", "frac_trawl_ok", "slow_unlic_frac"]
    )
    X = X.join(lic_feat)
    X["any_unlic_ping"] = ((X["has_lic"] == 1) & (X["frac_sd_ok"] < 1.0)).astype(np.int8)
    X["zero_lic_pings"] = ((X["has_lic"] == 1) & (X["frac_sd_ok"] == 0.0)).astype(np.int8)

    # Vessels, owner fleet size, registry history, port calls
    owner_cnt = vessels["owner_id"].value_counts()
    v_sub = vessels.reindex(X.index)
    X["vessel_type"] = v_sub["vessel_type"]
    X["flag"] = v_sub["flag"]
    X["length_m"] = v_sub["length_m"]
    X["gross_tonnage"] = v_sub["gross_tonnage"]
    X["log_tonnage"] = np.log1p(v_sub["gross_tonnage"])
    X["tonnage_per_len2"] = v_sub["gross_tonnage"] / (v_sub["length_m"] ** 2 + 1.0)
    X["year_built"] = v_sub["year_built"]
    X["has_imo"] = v_sub["has_imo"]
    X["owner_S"] = v_sub["owner_id"].str.startswith("S").astype(np.int8)
    X["owner_fleet_size"] = v_sub["owner_id"].map(owner_cnt).fillna(1).astype(np.float32)
    X["dim_len_mismatch"] = np.abs(X["dim_sum_first"] - X["length_m"])
    X["draught_len_ratio"] = X["draught_mean"] / (X["length_m"] + 1.0)

    # Registry history
    reg_s = reg[reg["ship_id"].isin(X.index)].copy()
    reg_s["date_ts"] = pd.to_datetime(reg_s["date"]).astype("int64") // 10**9
    reg_agg = reg_s.groupby("ship_id").agg(
        n_reg=("field", "size"),
        n_flag_chg=("field", lambda s: (s == "flag").sum()),
        n_name_chg=("field", lambda s: (s == "name").sum()),
        last_reg_ts=("date_ts", "max"),
    )
    X = X.join(reg_agg)
    X[["n_reg", "n_flag_chg", "n_name_chg"]] = X[["n_reg", "n_flag_chg", "n_name_chg"]].fillna(0)
    X["days_since_last_reg"] = np.where(X["last_reg_ts"].notna(), (X["ts_min"] - X["last_reg_ts"]) / 86400.0, 9999.0)
    X.drop(columns=["last_reg_ts"], inplace=True)

    # Port calls
    pc_s = pc[pc["ship_id"].isin(X.index)].copy()
    pc_s["arr_ts"] = pd.to_datetime(pc_s["arrival"]).astype("int64") // 10**9
    pc_s["dep_ts"] = pd.to_datetime(pc_s["departure"]).astype("int64") // 10**9
    pc_s["dur_h"] = (pc_s["dep_ts"] - pc_s["arr_ts"]) / 3600.0
    pc_s["pkind"] = ports.loc[pc_s["port_id"], "kind"].values
    pc_s = pc_s.sort_values(["ship_id", "dep_ts"])

    pc_agg = pc_s.groupby("ship_id").agg(
        n_pc=("port_id", "size"),
        n_uniq_ports=("port_id", "nunique"),
        pc_dur_mean=("dur_h", "mean"),
        pc_dur_max=("dur_h", "max"),
        last_dep=("dep_ts", "max"),
        last_pid=("port_id", "last"),
    )
    kind_cnt = pc_s.groupby(["ship_id", "pkind"]).size().unstack(fill_value=0)
    for k in ["commercial", "fishing", "offshore_anchorage"]:
        if k not in kind_cnt.columns:
            kind_cnt[k] = 0
    kind_cnt = kind_cnt[["commercial", "fishing", "offshore_anchorage"]].rename(
        columns={"commercial": "n_pc_comm", "fishing": "n_pc_fish", "offshore_anchorage": "n_pc_offshore"}
    )
    pc_agg = pc_agg.join(kind_cnt)
    X = X.join(pc_agg)
    X[["n_pc", "n_uniq_ports", "n_pc_comm", "n_pc_fish", "n_pc_offshore"]] = X[["n_pc", "n_uniq_ports", "n_pc_comm", "n_pc_fish", "n_pc_offshore"]].fillna(0)
    X["pc_dur_mean"] = X["pc_dur_mean"].fillna(0)
    X["pc_dur_max"] = X["pc_dur_max"].fillna(0)
    X["hours_since_last_pc"] = np.where(X["last_dep"].notna(), (X["ts_min"] - X["last_dep"]) / 3600.0, 9999.0)

    has_last = X["last_pid"].notna()
    lp_lat = np.where(has_last, ports.reindex(X["last_pid"].fillna("P01"))["lat"].values, X["first_lat"].values)
    lp_lon = np.where(has_last, ports.reindex(X["last_pid"].fillna("P01"))["lon"].values, X["first_lon"].values)
    X["dist_from_last_port_km"] = np.where(
        has_last,
        np.hypot((X["first_lat"].values - lp_lat) * 110.57, (X["first_lon"].values - lp_lon) * 111.32 * np.cos(np.radians(X["first_lat"].values))),
        -1.0,
    )
    X.drop(columns=["last_dep", "last_pid"], inplace=True)

    # Encounters across ALL ships in this sea
    lic_set = set(lic["ship_id"].unique())
    enc_df = compute_encounters(df[["ship_id", "ts", "lat", "lon", "sog", "nav_status", "draught"]], vessels, lic_set, region)
    X = X.join(enc_df)
    X["self_minus_part_len"] = np.where(X["enc_best_part_len"] >= 0, X["length_m"] - X["enc_best_part_len"], 0.0)

    # Domain-relative / Sea-normalized features (within sea, and within sea x vessel_type)
    shift_cols = ["sog_mean", "sog_p50", "sog_max", "dt_med_min", "pings_per_h", "depth_mean", "shore_mean", "rssi_mean", "curr_mean", "wind_mean"]
    for c in shift_cols:
        X[f"{c}_sea_pct"] = X[c].rank(pct=True)
    for c in ["sog_mean", "sog_p50", "sog_max", "pings_per_h", "depth_mean", "shore_mean", "rssi_mean"]:
        X[f"{c}_vt_pct"] = X.groupby("vessel_type")[c].rank(pct=True)
        vt_m = X.groupby("vessel_type")[c].transform("mean")
        vt_s = X.groupby("vessel_type")[c].transform("std").clip(lower=1e-3)
        X[f"{c}_vt_z"] = (X[c] - vt_m) / vt_s

    print(f"Finished {region} features: shape={X.shape} in {time.time()-t0:.1f}s")
    return X


def main():
    os.makedirs("cache", exist_ok=True)
    vessels, reg, pc, lic, ports, zones = load_side_tables()

    # 1. Arabian Sea (train)
    train_raw = pd.read_parquet(f"{DATA}/train_pings.parquet")
    X_train = extract_sea_features(train_raw, "AS", vessels, reg, pc, lic, ports, zones)
    del train_raw
    X_train.to_parquet("cache/features_train.parquet")

    # 2. Bay of Bengal (test + unlabelled COMBINED for encounters & domain normalization!)
    test_raw = pd.read_parquet(f"{DATA}/test_pings.parquet")
    unlab_raw = pd.read_parquet(f"{DATA}/unlabelled_pings.parquet")
    test_ids = test_raw["ship_id"].unique()
    unlab_ids = unlab_raw["ship_id"].unique()

    bb_raw = pd.concat([test_raw, unlab_raw], ignore_index=True)
    del test_raw, unlab_raw

    X_bb = extract_sea_features(bb_raw, "BB", vessels, reg, pc, lic, ports, zones)
    del bb_raw

    X_test = X_bb.loc[test_ids].copy()
    X_unlab = X_bb.loc[unlab_ids].copy()
    X_test.to_parquet("cache/features_test.parquet")
    X_unlab.to_parquet("cache/features_unlab.parquet")
    print("Saved cache/features_{train,test,unlab}.parquet successfully!")


if __name__ == "__main__":
    main()

import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA = "dark-fleet-round2"


def compute_v3_sea(raw_df, X_existing, vessels, region):
    t0 = time.time()
    dup = raw_df.duplicated(["ship_id", "ts"])
    df = raw_df.loc[~dup].sort_values(["ship_id", "ts"]).reset_index(drop=True)
    del raw_df

    n = len(df)
    sids = df["ship_id"].values
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (sids[1:] == sids[:-1])

    cog = df["cog"].values.astype(np.float64)
    sog = df["sog"].values.astype(np.float64)
    shore = df["dist_shore_km"].values.astype(np.float64)
    ns2 = (df["nav_status"].values == 2).astype(np.int8)

    # Signed dcog in [-180, 180]
    raw_diff = np.r_[0.0, cog[1:] - cog[:-1]]
    signed_dcog = np.where(same_prev, (raw_diff + 180.0) % 360.0 - 180.0, np.nan)
    abs_dcog = np.abs(signed_dcog)

    # Lag-1 and lag-2 sog products for fast autocorrelation proxy
    prev_sog1 = np.where(same_prev, np.r_[0.0, sog[:-1]], np.nan)
    same_prev2 = np.zeros(n, dtype=bool)
    same_prev2[2:] = (sids[2:] == sids[:-2])
    prev_sog2 = np.where(same_prev2, np.r_[0.0, 0.0, sog[:-2]], np.nan)

    tmp = pd.DataFrame({
        "ship_id": sids,
        "signed_dcog": signed_dcog,
        "abs_dcog": abs_dcog,
        "sog": sog,
        "sog_lag1": prev_sog1,
        "sog_lag2": prev_sog2,
        "sog_sq": sog * sog,
        "sog_x1": sog * prev_sog1,
        "sog_x2": sog * prev_sog2,
    })
    g = tmp.groupby("ship_id", sort=False)
    sum_signed = g["signed_dcog"].sum().abs()
    sum_abs = g["abs_dcog"].sum()
    turn_net_ratio = sum_signed / (sum_abs + 1.0)

    m_sog = g["sog"].mean()
    v_sog = g["sog"].var().clip(lower=1e-4)
    cov1 = g["sog_x1"].mean() - m_sog * g["sog_lag1"].mean()
    cov2 = g["sog_x2"].mean() - m_sog * g["sog_lag2"].mean()
    ac1 = (cov1 / v_sog).clip(-1.0, 1.0).fillna(0.0)
    ac2 = (cov2 / v_sog).clip(-1.0, 1.0).fillna(0.0)

    # Tight encounter features (< 0.3km, < 0.6km, < 1.2km, and offshore shore > 25km!)
    ship_ids = X_existing.index.values
    sid_to_idx = {s: i for i, s in enumerate(ship_ids)}
    n_ships = len(ship_ids)

    sidx = df["ship_id"].map(sid_to_idx).values.astype(np.int32)
    tbin = (df["ts"].values // 1800).astype(np.int64)
    sb = pd.DataFrame({
        "tbin": tbin, "sidx": sidx,
        "lat": df["lat"].values, "lon": df["lon"].values,
        "sog": sog, "shore": shore, "ns2": ns2,
    }).groupby(["tbin", "sidx"], as_index=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean"),
        sog=("sog", "mean"), shore=("shore", "mean"), ns2=("ns2", "max")
    ).sort_values("tbin").reset_index(drop=True)

    tbins = sb["tbin"].values
    lats, lons, sidxs = sb["lat"].values, sb["lon"].values, sb["sidx"].values
    sogs_b, shores_b, ns2s_b = sb["sog"].values, sb["shore"].values, sb["ns2"].values
    _, st_idx, cnts = np.unique(tbins, return_index=True, return_counts=True)

    # Store tight pairs (< 1.5 km)
    pair_map = {}  # (i,j) -> [n15, n06, n03, n_off15, n_off06, min_d, max_ns2_1, max_ns2_2, n_slow06]
    for st, cnt in zip(st_idx, cnts):
        if cnt < 2:
            continue
        en = st + cnt
        slat, slon = lats[st:en], lons[st:en]
        cos_l = np.cos(np.radians(slat.mean()))
        pts = np.column_stack([slat * 110.57, slon * 111.32 * cos_l])
        tree = cKDTree(pts)
        for a, b in tree.query_pairs(1.5):
            i, j = int(sidxs[st + a]), int(sidxs[st + b])
            if i == j:
                continue
            if i > j:
                i, j = j, i
                a, b = b, a
            d = float(np.linalg.norm(pts[a] - pts[b]))
            is06 = 1 if d < 0.6 else 0
            is03 = 1 if d < 0.3 else 0
            is_off = 1 if (shores_b[st + a] > 25.0 and shores_b[st + b] > 25.0) else 0
            is_off06 = is06 * is_off
            s1, s2 = float(sogs_b[st + a]), float(sogs_b[st + b])
            is_slow06 = 1 if (is06 and s1 < 3.5 and s2 < 3.5) else 0
            n1, n2 = int(ns2s_b[st + a]), int(ns2s_b[st + b])
            rec = pair_map.get((i, j))
            if rec is None:
                pair_map[(i, j)] = [1, is06, is03, is_off, is_off06, d, n1, n2, is_slow06]
            else:
                rec[0] += 1
                rec[1] += is06
                rec[2] += is03
                rec[3] += is_off
                rec[4] += is_off06
                if d < rec[5]:
                    rec[5] = d
                if n1 > rec[6]:
                    rec[6] = n1
                if n2 > rec[7]:
                    rec[7] = n2
                rec[8] += is_slow06

    v_sub = vessels.reindex(ship_ids)
    vtypes = v_sub["vessel_type"].values
    ship_ns2 = (X_existing["frac_ns2"].values > 0).astype(np.int8)
    ship_sog_drop = X_existing["sog_drop"].values
    ship_dr_chg = (X_existing["n_draught_chg"].values > 0).astype(np.int8)

    enc_n_03km = np.zeros(n_ships, dtype=np.int32)
    enc_n_06km = np.zeros(n_ships, dtype=np.int32)
    enc_max_bins_06km = np.zeros(n_ships, dtype=np.int32)
    enc_max_bins_03km = np.zeros(n_ships, dtype=np.int32)
    enc_off_bins_15km = np.zeros(n_ships, dtype=np.int32)
    enc_off_bins_06km = np.zeros(n_ships, dtype=np.int32)
    enc_off_slow_06km = np.zeros(n_ships, dtype=np.int32)
    enc_tight_bunker_off = np.zeros(n_ships, dtype=np.int8)
    enc_tight_reefer_off = np.zeros(n_ships, dtype=np.int8)
    enc_tight_ns2_partner = np.zeros(n_ships, dtype=np.int8)
    enc_tight_tug_or_drop = np.zeros(n_ships, dtype=np.int8)
    enc_tight_dr_chg = np.zeros(n_ships, dtype=np.int8)
    best_tight_partner = np.full(n_ships, -1, dtype=np.int32)
    best_tight_score = np.full(n_ships, -1e9, dtype=np.float64)

    for (i, j), rec in pair_map.items():
        n15, n06, n03, noff15, noff06, md, n1, n2, nslow06 = rec
        for u, v, nu, nv in ((i, j, n1, n2), (j, i, n2, n1)):
            if n03 > 0: enc_n_03km[u] += 1
            if n06 > 0: enc_n_06km[u] += 1
            if n06 > enc_max_bins_06km[u]: enc_max_bins_06km[u] = n06
            if n03 > enc_max_bins_03km[u]: enc_max_bins_03km[u] = n03
            if noff15 > enc_off_bins_15km[u]: enc_off_bins_15km[u] = noff15
            if noff06 > enc_off_bins_06km[u]: enc_off_bins_06km[u] = noff06
            if (noff06 > 0) and (nslow06 > enc_off_slow_06km[u]): enc_off_slow_06km[u] = nslow06

            is_tight = (n06 >= 2) or (md < 0.3)
            if is_tight:
                if noff15 >= 1:
                    if (vtypes[u] == "bunker") or (vtypes[v] == "bunker") or (vtypes[u] == "tanker" and vtypes[v] == "tanker"):
                        enc_tight_bunker_off[u] = 1
                    if (vtypes[u] == "fishing" and vtypes[v] == "reefer") or (vtypes[u] == "reefer" and vtypes[v] == "fishing"):
                        enc_tight_reefer_off[u] = 1
                if nv > 0 or ship_ns2[v] > 0:
                    enc_tight_ns2_partner[u] = 1
                if vtypes[v] == "tug" or ship_sog_drop[v] > 3.0:
                    enc_tight_tug_or_drop[u] = 1
                if ship_dr_chg[v] > 0:
                    enc_tight_dr_chg[u] = 1

            sc = n06 * 5.0 + n03 * 3.0 + noff06 * 2.0 - md
            if sc > best_tight_score[u]:
                best_tight_score[u] = sc
                best_tight_partner[u] = v

    v3 = pd.DataFrame({
        "turn_net_sum": sum_signed.reindex(ship_ids).fillna(0.0).values,
        "turn_net_ratio": turn_net_ratio.reindex(ship_ids).fillna(0.0).values,
        "sog_ac1": ac1.reindex(ship_ids).fillna(0.0).values,
        "sog_ac2": ac2.reindex(ship_ids).fillna(0.0).values,
        "enc_n_03km": enc_n_03km,
        "enc_n_06km": enc_n_06km,
        "enc_max_bins_06km": enc_max_bins_06km,
        "enc_max_bins_03km": enc_max_bins_03km,
        "enc_off_bins_15km": enc_off_bins_15km,
        "enc_off_bins_06km": enc_off_bins_06km,
        "enc_off_slow_06km": enc_off_slow_06km,
        "enc_tight_bunker_off": enc_tight_bunker_off,
        "enc_tight_reefer_off": enc_tight_reefer_off,
        "enc_tight_ns2_partner": enc_tight_ns2_partner,
        "enc_tight_tug_or_drop": enc_tight_tug_or_drop,
        "enc_tight_dr_chg": enc_tight_dr_chg,
        "enc_tight_rescue_sig": ((ship_ns2 > 0) & (enc_max_bins_06km >= 2)).astype(np.int8) | enc_tight_ns2_partner,
        "best_tight_partner": np.where(best_tight_partner >= 0, ship_ids[np.maximum(best_tight_partner, 0)], "NONE"),
    }, index=ship_ids)

    out = X_existing.join(v3)
    print(f"  [{region}] V3 tight features computed in {time.time()-t0:.1f}s")
    return out


def main():
    vessels = pd.read_csv(f"{DATA}/vessels.csv").set_index("ship_id")
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status", "dist_shore_km"]

    X_tr = pd.read_parquet("cache/features_train_v2.parquet")
    tr_raw = pd.read_parquet(f"{DATA}/train_pings.parquet", columns=cols)
    X_tr_v3 = compute_v3_sea(tr_raw, X_tr, vessels, "AS")
    del tr_raw
    X_tr_v3.to_parquet("cache/features_train_v3.parquet")

    X_te = pd.read_parquet("cache/features_test_v2.parquet")
    X_un = pd.read_parquet("cache/features_unlab_v2.parquet")
    te_raw = pd.read_parquet(f"{DATA}/test_pings.parquet", columns=cols)
    un_raw = pd.read_parquet(f"{DATA}/unlabelled_pings.parquet", columns=cols)
    bb_raw = pd.concat([te_raw, un_raw], ignore_index=True)
    del te_raw, un_raw
    X_bb = pd.concat([X_te, X_un], axis=0)
    X_bb_v3 = compute_v3_sea(bb_raw, X_bb, vessels, "BB")
    del bb_raw
    X_bb_v3.loc[X_te.index].to_parquet("cache/features_test_v3.parquet")
    X_bb_v3.loc[X_un.index].to_parquet("cache/features_unlab_v3.parquet")
    print("Saved V3 features cleanly!")


if __name__ == "__main__":
    main()

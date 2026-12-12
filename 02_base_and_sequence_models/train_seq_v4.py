import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from v4_utils import eval_nested_mult_ultra, fast_macro_f1

DATA = "dark-fleet-round2"


class SeqTrajResNet(nn.Module):
    def __init__(self, seq_ch, static_dim, n_cls=18):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(seq_ch, 40, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(40),
            nn.SiLU(),
        )
        self.blk1 = nn.Sequential(
            nn.Conv1d(40, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(48, 48, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.conv_proj = nn.Conv1d(40, 48, kernel_size=1)
        self.attn_w = nn.Linear(48, 1)

        self.static_net = nn.Sequential(
            nn.Linear(static_dim + seq_ch * 2, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        # seq pool (48*3 = 144) + static (64) = 208
        self.head = nn.Sequential(
            nn.Linear(144 + 64, 144),
            nn.BatchNorm1d(144),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(144, n_cls),
        )

    def forward(self, x_seq, x_stat):
        raw_mean = x_seq.mean(dim=1)
        raw_std = x_seq.std(dim=1, unbiased=False)
        h = self.stem(x_seq.transpose(1, 2))
        h = self.conv_proj(h) + self.blk1(h)
        g = h.transpose(1, 2)  # (B, T//2, 48)
        aw = torch.softmax(self.attn_w(g), dim=1)
        p_attn = (g * aw).sum(dim=1)
        p_mean = g.mean(dim=1)
        p_max = g.max(dim=1).values
        s = self.static_net(torch.cat([x_stat, raw_mean, raw_std], dim=1))
        return self.head(torch.cat([p_attn, p_mean, p_max, s], dim=1))


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(6)
    print(f"[SeqCNN-V4] Starting fast strided Conv1d (threads=6)...", flush=True)

    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr_raw = pd.read_parquet("cache/features_train_v4.parquet")
    X_te_raw = pd.read_parquet("cache/features_test_v4.parquet")
    X_un_raw = pd.read_parquet("cache/features_unlab_v4.parquet")
    y_tr = labels.reindex(X_tr_raw.index)
    classes = sorted(y_tr.unique())
    c2i = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(c2i).values

    seq_tr = np.load("cache/seq_train_v4.npy")
    seq_te = np.load("cache/seq_test_v4.npy")
    seq_un = np.load("cache/seq_unlab_v4.npy")

    # Compact static metadata / encounter / licence matrix (non-redundant with seq)
    stat_num_cols = [
        "length_m_vt_pct", "log_tonnage_vt_pct", "year_built", "has_imo", "owner_S", "owner_fleet_size",
        "n_reg", "n_flag_chg", "n_name_chg", "is_foc_high", "is_foc_all", "foc_risk_wt", "n_reg_to_foc",
        "n_pc", "n_uniq_ports", "pc_dur_mean", "n_pc_comm", "n_pc_fish", "n_pc_offshore", "frac_pc_offshore",
        "has_lic", "lic_has_trawl", "lic_has_longline", "lic_has_purse",
        "frac_sec_ok", "frac_date_ok", "frac_sd_ok", "frac_trawl_ok", "eff_unlic_frac", "matched_gear_ok_v2", "gear_mismatch_v2",
        "n_dim_chg", "n_spike_jumps", "n_spike_12", "step_err_at_dim_max", "T_far_frac",
        "any_tight_rescue", "any_tight_transship", "any_tight_fuel",
        "interp_min_d_reefer", "interp_min_d_bunker", "interp_min_d_tug", "interp_min_d_ns2",
        "max_consec_mpa_h", "is_coastal_30km", "is_offshore_80km", "sanc_tanker_score",
    ]
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    all_cat = pd.concat([X_tr_raw[cat_cols].astype(str), X_te_raw[cat_cols].astype(str), X_un_raw[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr_raw)].values
    ohe_te = ohe.iloc[len(X_tr_raw):len(X_tr_raw)+len(X_te_raw)].values
    ohe_un = ohe.iloc[len(X_tr_raw)+len(X_te_raw):].values

    # Add coastal/offshore indicators cleanly if reading raw V4 parquets
    for d in (X_tr_raw, X_te_raw, X_un_raw):
        if "is_coastal_30km" not in d.columns:
            d["is_coastal_30km"] = (d["shore_mean"] < 30.0).astype(np.int8)
        if "is_offshore_80km" not in d.columns:
            d["is_offshore_80km"] = (d["shore_mean"] > 80.0).astype(np.int8)

    sn_tr = X_tr_raw[stat_num_cols].copy()
    sn_te = X_te_raw[stat_num_cols].copy()
    sn_un = X_un_raw[stat_num_cols].copy()
    for c in ["interp_min_d_reefer", "interp_min_d_bunker", "interp_min_d_tug", "interp_min_d_ns2"]:
        for d in (sn_tr, sn_te, sn_un):
            d[c] = np.minimum(d[c], 10.0)
    for c in ["owner_fleet_size", "step_err_at_dim_max", "pc_dur_mean", "max_consec_mpa_h"]:
        for d in (sn_tr, sn_te, sn_un):
            d[c] = np.log1p(np.maximum(d[c].values, 0.0))

    groups = X_tr_raw["enc_comp_id"].values
    folds = list(StratifiedGroupKFold(n_splits=5).split(X_tr_raw, y_int, groups))

    # Use V4 Stage-1 ensemble OOF if available, else V3!
    try:
        oof_ref = (0.22*np.load("cache/oof_lgb_v4.npy") + 0.13*np.load("cache/oof_et_v4.npy") +
                   0.30*np.load("cache/oof_xgb_v4.npy") + 0.15*np.load("cache/oof_cb_v4.npy") + 0.20*np.load("cache/oof_mlp_v4.npy"))
    except FileNotFoundError:
        oof_ref = 0.20*np.load("cache/oof_lgb_v3.npy") + 0.35*np.load("cache/oof_xgb_v3.npy") + 0.45*np.load("cache/oof_mlp_v3.npy")
    p_given = oof_ref[np.arange(len(y_int)), y_int]
    w_clean = np.where(p_given < 0.02, 0.05, np.where(p_given < 0.06, 0.35, 1.0)).astype(np.float32)

    oof_seq = np.zeros((len(X_tr_raw), 18), dtype=np.float32)
    te_seq = np.zeros((len(X_te_raw), 18), dtype=np.float32)
    un_seq = np.zeros((len(X_un_raw), 18), dtype=np.float32)

    for fold, (tr, va) in enumerate(folds):
        med = sn_tr.iloc[tr].median().fillna(0.0)
        sc = StandardScaler()
        s_tr = np.hstack([np.clip(sc.fit_transform(sn_tr.iloc[tr].fillna(med).values), -8, 8), ohe_tr[tr]]).astype(np.float32)
        s_va = np.hstack([np.clip(sc.transform(sn_tr.iloc[va].fillna(med).values), -8, 8), ohe_tr[va]]).astype(np.float32)
        s_te = np.hstack([np.clip(sc.transform(sn_te.fillna(med).values), -8, 8), ohe_te]).astype(np.float32)
        s_un = np.hstack([np.clip(sc.transform(sn_un.fillna(med).values), -8, 8), ohe_un]).astype(np.float32)

        tr_seq_t = torch.from_numpy(seq_tr[tr]).contiguous()
        tr_stat_t = torch.from_numpy(s_tr).contiguous()
        tr_y_t = torch.from_numpy(y_int[tr]).long().contiguous()
        tr_w_t = torch.from_numpy(w_clean[tr]).contiguous()

        model = SeqTrajResNet(seq_tr.shape[2], s_tr.shape[1], n_cls=18)
        opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-4)
        epochs = 10
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)

        def predict_batched(xseq_np, xst_np, bs=2048):
            probs = []
            with torch.no_grad():
                for i in range(0, len(xseq_np), bs):
                    logits = model(torch.from_numpy(xseq_np[i:i+bs]), torch.from_numpy(xst_np[i:i+bs]))
                    probs.append(torch.softmax(logits, dim=1).numpy())
            return np.vstack(probs)

        best_loss, best_probs, best_state = 1e9, None, None
        ntr = len(tr)
        bs = 512
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(ntr)
            for i in range(0, ntr - bs + 1, bs):
                idx = perm[i:i+bs]
                opt.zero_grad()
                loss = (crit(model(tr_seq_t[idx], tr_stat_t[idx]), tr_y_t[idx]) * tr_w_t[idx]).mean()
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            vp = predict_batched(seq_tr[va], s_va)
            vloss = float((-np.log(np.clip(vp[np.arange(len(va)), y_int[va]], 1e-7, 1.0)) * w_clean[va]).mean())
            if vloss < best_loss:
                best_loss = vloss
                best_probs = vp
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if fold == 0 and ep in (0, 4, epochs - 1):
                print(f"    [SeqCNN-V4] fold 0 ep {ep+1}/{epochs} val_wce={vloss:.4f} ({time.time()-t0:.1f}s)", flush=True)

        oof_seq[va] = best_probs
        model.load_state_dict(best_state)
        model.eval()
        te_seq += predict_batched(seq_te, s_te) / 5.0
        un_seq += predict_batched(seq_un, s_un) / 5.0
        print(f"  [SeqCNN-V4] fold {fold} val_wce={best_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_seq_v4.npy", oof_seq)
    np.save("cache/te_seq_v4.npy", te_seq)
    np.save("cache/un_seq_v4.npy", un_seq)
    f1_opt, _, _ = eval_nested_mult_ultra(oof_seq, y_int, folds, l2_reg=0.001)
    p_id = oof_seq[X_tr_raw["n_dim_chg"] > 0, c2i["identity_swap"]].mean()
    print(f"[SeqCNN-V4] argmax={fast_macro_f1(y_int, oof_seq.argmax(1), 18):.4f} | nested_F1={f1_opt:.4f} | P(id|dim)={p_id:.3f} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

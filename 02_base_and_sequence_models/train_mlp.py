import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from train_models import fast_macro_f1, eval_nested_mult, get_feature_cols

DATA = "dark-fleet-round2"


class TabResNet(nn.Module):
    def __init__(self, in_dim, n_cls=18, hidden=256, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, n_cls),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(8)

    labels = pd.read_csv(f"{DATA}/train_labels.csv").set_index("ship_id")["label"]
    X_tr = pd.read_parquet("cache/features_train.parquet")
    X_te = pd.read_parquet("cache/features_test.parquet")
    X_un = pd.read_parquet("cache/features_unlab.parquet")
    y_tr = labels.reindex(X_tr.index)

    feat_cols = get_feature_cols(X_tr)
    cat_cols = ["vessel_type", "flag", "enc_best_part_vtype"]
    num_cols = [c for c in feat_cols if c not in cat_cols]

    # One-hot encode categoricals consistently across tr/te/un
    all_cat = pd.concat([X_tr[cat_cols].astype(str), X_te[cat_cols].astype(str), X_un[cat_cols].astype(str)], axis=0)
    ohe = pd.get_dummies(all_cat, drop_first=False, dtype=np.float32)
    ohe_tr = ohe.iloc[:len(X_tr)].values
    ohe_te = ohe.iloc[len(X_tr):len(X_tr)+len(X_te)].values
    ohe_un = ohe.iloc[len(X_tr)+len(X_te):].values

    # Numeric matrices with log1p on heavy-tailed positive skew columns
    X_num_tr = X_tr[num_cols].astype(np.float32).copy()
    X_num_te = X_te[num_cols].astype(np.float32).copy()
    X_num_un = X_un[num_cols].astype(np.float32).copy()

    skew_cols = [
        "sog_err_max", "sog_err_p95", "sog_err_mean", "gap_diff_max", "gap_diff_sum",
        "total_km", "net_km", "bbox_km", "gross_tonnage", "dist_from_last_port_km",
        "hours_since_last_pc", "min_zd_km", "mean_zd_km", "min_real_port_km",
        "dist_offshore_anch_km", "enc_min_d", "enc_min_d_multi",
    ]
    for c in skew_cols:
        if c in X_num_tr.columns:
            for df_n in (X_num_tr, X_num_te, X_num_un):
                v = df_n[c].values
                df_n[c] = np.where(np.isnan(v), np.nan, np.sign(v) * np.log1p(np.abs(v)))

    classes = sorted(y_tr.unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = y_tr.map(cls_to_idx).values
    groups = X_tr["enc_comp_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(X_tr, y_int, groups))

    oof_mlp = np.zeros((len(X_tr), 18), dtype=np.float32)
    te_mlp = np.zeros((len(X_te), 18), dtype=np.float32)
    un_mlp = np.zeros((len(X_un), 18), dtype=np.float32)

    for fold, (tr, va) in enumerate(folds):
        med = X_num_tr.iloc[tr].median().fillna(0.0)
        tr_imp = X_num_tr.iloc[tr].fillna(med).values
        va_imp = X_num_tr.iloc[va].fillna(med).values
        te_imp = X_num_te.fillna(med).values
        un_imp = X_num_un.fillna(med).values

        scaler = StandardScaler()
        tr_sc = np.clip(scaler.fit_transform(tr_imp), -8.0, 8.0)
        va_sc = np.clip(scaler.transform(va_imp), -8.0, 8.0)
        te_sc = np.clip(scaler.transform(te_imp), -8.0, 8.0)
        un_sc = np.clip(scaler.transform(un_imp), -8.0, 8.0)

        X_f_tr = np.hstack([tr_sc, ohe_tr[tr]]).astype(np.float32)
        X_f_va = np.hstack([va_sc, ohe_tr[va]]).astype(np.float32)
        X_f_te = np.hstack([te_sc, ohe_te]).astype(np.float32)
        X_f_un = np.hstack([un_sc, ohe_un]).astype(np.float32)

        tr_ds = TensorDataset(torch.from_numpy(X_f_tr), torch.from_numpy(y_int[tr]).long())
        tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True, drop_last=False)

        model = TabResNet(X_f_tr.shape[1], n_cls=18, hidden=256, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_loss = 1e9
        best_probs = None
        best_state = None
        va_x = torch.from_numpy(X_f_va)
        va_y = torch.from_numpy(y_int[va]).long()

        for ep in range(epochs):
            model.train()
            for bx, by in tr_dl:
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                logits = model(va_x)
                vloss = nn.CrossEntropyLoss()(logits, va_y).item()
                if vloss < best_loss:
                    best_loss = vloss
                    best_probs = torch.softmax(logits, dim=1).numpy()
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        oof_mlp[va] = best_probs
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_mlp += torch.softmax(model(torch.from_numpy(X_f_te)), dim=1).numpy() / 5.0
            un_mlp += torch.softmax(model(torch.from_numpy(X_f_un)), dim=1).numpy() / 5.0
        print(f"  [TabMLP] fold {fold} val_ce={best_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    np.save("cache/oof_mlp.npy", oof_mlp)
    np.save("cache/te_mlp.npy", te_mlp)
    np.save("cache/un_mlp.npy", un_mlp)
    f1_raw = fast_macro_f1(y_int, oof_mlp.argmax(axis=1), 18)
    f1_opt, _, _ = eval_nested_mult(oof_mlp, y_int, folds, l2_reg=0.001)
    print(f"[TabMLP] argmax={f1_raw:.4f} | nested_opt={f1_opt:.4f}", flush=True)


if __name__ == "__main__":
    main()

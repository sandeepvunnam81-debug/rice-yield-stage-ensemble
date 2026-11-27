"""
Step 6 - Stage-aware gated ensemble (CNN-LSTM + LightGBM + gating network).

All experts predict the yield residual from the per unit-season linear trend
(trend fitted on training years only), as in run_baselines.py.

Experts
  E0 trend      residual 0 (falls back on the trend)
  E1 lgbm       LightGBM on stage-wise weather + NDVI/EVI features + state-season
  E2 cnnlstm    1-D CNN -> LSTM over the dekadal sequence (weather + NDVI/EVI, raw and
                anomaly channels) with a growth-stage embedding at every dekad and a
                state-season embedding at the head

Gating network
  small MLP -> softmax weights over the experts; inputs are the state-season one-hot,
  stage-wise anomalies (NDVI/EVI and weather in the reproductive and grain-filling
  stages, irrigation proxy) and the experts' own predictions. It is trained on
  out-of-fold expert predictions from inner rolling years (T-K .. T-1, each predicted by
  experts trained only on earlier years), so the gate never sees in-sample predictions.

Evaluation: same rolling-origin folds as the baselines (test year T, train <= T-1).
Unusual yields are flagged per fold from training years only (--flag_mode fold) and excluded
from training; metrics use all test rows (metrics_overall_excl_flagged.csv drops the original flags).

Outputs (folder given by --out, default model_out_gated/):
  predictions.csv, metrics_overall.csv, metrics_by_state_season.csv, metrics_by_fold.csv,
  gate_weights.csv (mean gate weight per state-season x expert)
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
STAGES = ["pre", "est", "veg", "rep", "gf"]
KEYS = ["rain", "rainmax", "rainydays", "drydays", "tmax", "tmaxmax", "tmin",
        "tminmin", "tmean", "dtr", "gdd", "heatdays"]
VKEYS = ["ndvi", "ndvimax", "evi", "evimax"]
GATE_ANOM = ["rep_ndvi", "gf_ndvi", "rep_evi", "gf_evi", "season_ndvi_sum", "irr_proxy_ndvi",
             "rep_rain", "gf_rain", "rep_tmax", "gf_tmax", "rep_heatdays", "season_rain"]
GATE_ANOM_NOSTAGE = ["season_ndvi", "season_evi", "season_ndvimax", "season_ndvi_sum",
                     "irr_proxy_ndvi", "season_rain", "season_tmax", "season_heatdays"]
EXPERTS = ["E0_trend", "E1_lgbm", "E2_cnnlstm"]


# ---------------------------------------------------------------- trend
def fit_trend(d):
    out = {}
    for us, g in d.groupby("unit_season"):
        if g["year"].nunique() >= 5:
            b, a = np.polyfit(g["year"] - 2000, g["yield_t_ha"], 1)
        else:
            b, a = 0.0, g["yield_t_ha"].mean()
        out[us] = (b, a)
    return out


def apply_trend(d, tr, fallback):
    return np.array([tr[u][1] + tr[u][0] * (y - 2000) if u in tr else fallback
                     for u, y in zip(d["unit_season"], d["year"])])


def residualise(train, other):
    tr = fit_trend(train)
    gm = train["yield_t_ha"].mean()
    return (train["yield_t_ha"].to_numpy() - apply_trend(train, tr, gm),
            apply_trend(other, tr, gm))


# ---------------------------------------------------------------- LightGBM expert
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  verbose=-1, n_jobs=-1, deterministic=True)


ASYM = 1.0


def asym_obj(y_true, y_pred):
    w = np.where(y_pred > y_true, ASYM, 1.0)
    return 2 * w * (y_pred - y_true), 2 * w


def lgbm_expert(train, r_train, pred, feats, seed):
    cols = feats + ["stseason"]
    params = dict(LGB_PARAMS)
    if ASYM != 1.0:
        params["objective"] = asym_obj
    last = train["year"].max()
    fit, val = train["year"] < last, train["year"] == last
    m = lgb.LGBMRegressor(n_estimators=2000, random_state=seed, **params)
    m.fit(train.loc[fit, cols], r_train[fit.to_numpy()],
          eval_set=[(train.loc[val, cols], r_train[val.to_numpy()])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    n = max(int(m.best_iteration_ or 100), 20)
    m = lgb.LGBMRegressor(n_estimators=n, random_state=seed, **params)
    m.fit(train[cols], r_train)
    return m.predict(pred[cols])


# ---------------------------------------------------------------- CNN-LSTM expert
class CNNLSTM(nn.Module):
    def __init__(self, n_in, n_ss, n_stage=6, hid=32, drop=0.2):
        super().__init__()
        self.stage_emb = nn.Embedding(n_stage, 4)
        self.ss_emb = nn.Embedding(n_ss, 4)
        self.cnn = nn.Sequential(nn.Conv1d(n_in + 4, hid, 3, padding=1), nn.ReLU(), nn.Dropout(drop),
                                 nn.Conv1d(hid, hid, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(hid, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hid + 4, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, stage, ss):
        h = torch.cat([x, self.stage_emb(stage)], -1)            # (B, T, F+4)
        h = self.cnn(h.transpose(1, 2)).transpose(1, 2)         # (B, T, hid)
        _, (hn, _) = self.lstm(h)
        return self.head(torch.cat([hn[-1], self.ss_emb(ss)], -1)).squeeze(-1)


def seq_inputs(X, idx_train, idx_pred, us_train, us_pred):
    """Global z-score channels + anomaly channels (minus unit-season training mean)."""
    Xt = X[idx_train]
    mu = np.nanmean(Xt, axis=(0, 1))
    sd = np.nanstd(Xt, axis=(0, 1)) + 1e-6
    clim = {}
    for u in np.unique(us_train):
        clim[u] = np.nanmean(Xt[us_train == u], axis=0)

    def build(idx, us):
        Z = (X[idx] - mu) / sd
        A = np.stack([(X[i] - clim[u]) / sd if u in clim else np.zeros_like(X[i])
                      for i, u in zip(idx, us)])
        return np.nan_to_num(np.concatenate([Z, A], -1)).astype(np.float32)

    return build(idx_train, us_train), build(idx_pred, us_pred)


def cnnlstm_expert(train, r_train, pred, S, seed, epochs=80, patience=15):
    torch.manual_seed(seed)
    np.random.seed(seed)
    it, ip = train["row_id"].to_numpy(), pred["row_id"].to_numpy()
    Xa, Xp = seq_inputs(S["X"], it, ip, train["unit_season"].to_numpy(), pred["unit_season"].to_numpy())
    st_a = torch.tensor(np.where(S["stage_id"][it] < 0, 5, S["stage_id"][it]), dtype=torch.long)
    st_p = torch.tensor(np.where(S["stage_id"][ip] < 0, 5, S["stage_id"][ip]), dtype=torch.long)
    ss_a = torch.tensor(train["stseason"].cat.codes.to_numpy(), dtype=torch.long)
    ss_p = torch.tensor(pred["stseason"].cat.codes.to_numpy(), dtype=torch.long)
    ysd = r_train.std() + 1e-6
    y = torch.tensor(r_train / ysd, dtype=torch.float32)
    Xa, Xp = torch.tensor(Xa), torch.tensor(Xp)

    last = train["year"].to_numpy() == train["year"].max()  # early stopping on last training year
    fi, vi = np.where(~last)[0], np.where(last)[0]
    model = CNNLSTM(Xa.shape[-1], len(train["stseason"].cat.categories))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(fi)
        for b in range(0, len(perm), 64):
            j = perm[b:b + 64]
            opt.zero_grad()
            out_j = model(Xa[j], st_a[j], ss_a[j])
            w_j = torch.where(out_j > y[j], ASYM, 1.0)
            loss = (w_j * (out_j - y[j]) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            out_v = model(Xa[vi], st_a[vi], ss_a[vi])
            vl = (torch.where(out_v > y[vi], ASYM, 1.0) * (out_v - y[vi]) ** 2).mean().item()
        if vl < best - 1e-4:
            best, best_state, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(Xp, st_p, ss_p).numpy() * ysd


def experts_predict(train, pred, feats, S, seeds):
    r_train, trend_pred = residualise(train, pred)
    e1 = np.mean([lgbm_expert(train, r_train, pred, feats, s) for s in seeds], 0)
    e2 = np.mean([cnnlstm_expert(train, r_train, pred, S, s) for s in seeds], 0)
    return trend_pred, np.column_stack([np.zeros(len(pred)), e1, e2])


# ---------------------------------------------------------------- gate
class Gate(nn.Module):
    def __init__(self, n_in, n_exp, hid=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hid), nn.Tanh(), nn.Linear(hid, n_exp))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)  # start from equal weights

    def forward(self, g):
        return torch.softmax(self.net(g), -1)


def gate_inputs(ref, d, E, ss_cats, anom=GATE_ANOM):
    mu = ref.groupby("unit_season")[anom].mean()
    sd = ref[anom].std() + 1e-6
    A = ((d[anom].to_numpy() - mu.reindex(d["unit_season"]).to_numpy()) / sd.to_numpy())
    A = np.clip(np.nan_to_num(A), -4, 4)
    oh = (d["stseason"].to_numpy()[:, None] == np.array(ss_cats)[None, :]).astype(float)
    return np.concatenate([oh, A, E[:, 1:] / (np.abs(E[:, 1:]).std() + 1e-6)], 1).astype(np.float32)


def fit_gate(G, E, r, seed, epochs=400, wd=1e-2):
    torch.manual_seed(seed)
    G, E, r = map(lambda z: torch.tensor(z, dtype=torch.float32), (G, E, r))
    m = Gate(G.shape[1], E.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=5e-3, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss((m(G) * E).sum(1), r)
        loss.backward()
        opt.step()
    return m


def static_weights(E, r):
    """Non-negative weights summing to 1 (simplex least squares by projected gradient)."""
    w = np.ones(E.shape[1]) / E.shape[1]
    for _ in range(2000):
        w -= 0.05 * E.T @ (E @ w - r) / len(r)
        w = np.clip(w, 0, None)
        w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    return w


# ---------------------------------------------------------------- main
def metrics(y, p):
    e = p - y
    return {"n": len(y), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
            "MAPE_%": 100 * np.mean(np.abs(e) / y),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)}



def fold_flags(df, last_year, z_thr=4.0, min_years=6):
    """Leak-free version of the yield flag: robust z (MAD) of detrended log yield,
    computed per unit-season from years <= last_year only. Returns a boolean Series
    (True = unusual yield, excluded from training); rows after last_year are False."""
    out = pd.Series(False, index=df.index)
    h = df[df["year"] <= last_year]
    for _, x in h.groupby("unit_season"):
        if len(x) < min_years:
            continue
        ly = np.log(x["yield_t_ha"].to_numpy())
        b = np.polyfit(x["year"].to_numpy(), ly, 1)
        r = ly - np.polyval(b, x["year"].to_numpy())
        mad = np.median(np.abs(r - np.median(r))) * 1.4826
        if mad > 0:
            out.loc[x.index] = np.abs((r - np.median(r)) / mad) > z_thr
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--flag_mode", default="fold", choices=["fold", "global"],
                    help="fold: flag unusual yields per fold from training years only and evaluate on "
                         "all test rows (leak-free, default); global: original flags from the full series")
    ap.add_argument("--exclude_states", default="Tamil Nadu,Puducherry")
    ap.add_argument("--only_states", default="")
    ap.add_argument("--inner_years", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gate_wd", type=float, default=1e-3, help="weight decay of the gating network")
    ap.add_argument("--shrink", type=float, default=50,
                    help="shrinkage of per state-season weights toward global (pseudo-rows)")
    ap.add_argument("--out", default="model_out_gated")
    ap.add_argument("--ablation", default="none",
                    choices=["none", "nostage", "nostage_label", "nostage_agg", "nostage_gate"],
                    help="nostage: all three changes below together; nostage_label: CNN-LSTM sees one stage label "
                         "only; nostage_agg: LightGBM gets whole-season instead of stage-wise features; "
                         "nostage_gate: gate gets whole-season instead of stage anomalies")
    ap.add_argument("--asym", type=float, default=1.0,
                    help="asymmetric squared loss for both experts: over-predictions weighted by this factor "
                         "(1 = ordinary squared error)")
    ap.add_argument("--cutoff", default="gf", choices=["est", "veg", "rep", "gf"],
                    help="early-season forecast: use data only up to the end of this stage (gf = full season)")
    ap.add_argument("--folds", default="", help="comma-separated fold numbers to run (default all)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    root = Path(a.root)
    out = root / a.out
    out.mkdir(exist_ok=True)

    df = pd.read_csv(root / "model_in" / "stage_features.csv")
    Z = np.load(root / "model_in" / "sequences.npz")
    S = {"X": Z["X"], "stage_id": Z["stage_id"]}
    assert (Z["row_id"] == df["row_id"].to_numpy()).all()
    splits = pd.read_csv(root / "model_in" / "splits.csv")
    if a.folds:
        splits = splits[splits["fold"].isin([int(x) for x in a.folds.split(",")])]
    if a.exclude_states:
        df = df[~df["current_state"].isin([s.strip() for s in a.exclude_states.split(",")])]
    if a.only_states:
        df = df[df["current_state"].isin([s.strip() for s in a.only_states.split(",")])]
    df = df.copy()
    df["stseason"] = (df["current_state"] + "|" + df["season"]).astype("category")
    ss_cats = list(df["stseason"].cat.categories)
    df["flagged"] = df["yield_flag"].notna()
    feats = [f"{s}_{k}" for s in STAGES for k in KEYS + VKEYS] + \
            ["swm_rain", "nem_rain", "irr_proxy_ndvi", "season_ndvi_sum"]
    gate_anom = GATE_ANOM
    if a.ablation in ("nostage", "nostage_agg"):
        feats = [f"season_{k}" for k in KEYS + VKEYS] + \
                ["swm_rain", "nem_rain", "irr_proxy_ndvi", "season_ndvi_sum"]
    if a.ablation in ("nostage", "nostage_label"):
        S["stage_id"] = np.where(S["stage_id"] < 0, -1, 0).astype(np.int8)  # one stage only
    if a.ablation in ("nostage", "nostage_gate"):
        gate_anom = GATE_ANOM_NOSTAGE
    global ASYM
    ASYM = a.asym
    if a.cutoff != "gf":
        c = STAGES.index(a.cutoff)
        keep_st = STAGES[:c + 1]
        feats = [f"{s}_{k}" for s in keep_st for k in KEYS + VKEYS]   # no whole-season features
        X = S["X"].copy()
        late = S["stage_id"] > c
        X[late] = np.nan                                                # unseen dekads -> neutral (0 after scaling)
        S = {"X": X, "stage_id": np.where(late, -1, S["stage_id"]).astype(np.int8)}
        gate_anom = [f"{s}_{k}" for s in keep_st[-2:] for k in ("ndvi", "evi", "rain", "tmax")]
        print(f"early-season forecast: data up to end of '{a.cutoff}', {len(feats)} LightGBM features")
    seeds = list(range(42, 42 + a.seeds))

    preds, oof_rows = [], []
    for _, f in splits.iterrows():
        t0 = time.time()
        T = int(f.test_year)
        clean = df[~(fold_flags(df, T - 1) if a.flag_mode == "fold" else df["flagged"])]
        # inner out-of-fold expert predictions for the gate
        oof = []
        for Y in range(T - a.inner_years, T):
            tr, va = clean[clean.year < Y], clean[clean.year == Y]
            tp, E = experts_predict(tr, va, feats, S, seeds)
            oof.append((va, va["yield_t_ha"].to_numpy() - tp, E))
        va_all = pd.concat([o[0] for o in oof])
        r_oof = np.concatenate([o[1] for o in oof])
        E_oof = np.vstack([o[2] for o in oof])
        ref = clean[clean.year < T]
        G_oof = gate_inputs(ref, va_all, E_oof, ss_cats, gate_anom)
        gate = fit_gate(G_oof, E_oof, r_oof, seeds[0], wd=a.gate_wd)
        w_static = static_weights(E_oof, r_oof)
        # per state-season static weights, shrunk toward the global weights
        w_group = {}
        for ss in ss_cats:
            k = (va_all["stseason"] == ss).to_numpy()
            if k.sum() >= 10:
                lam = k.sum() / (k.sum() + a.shrink)
                w_group[ss] = lam * static_weights(E_oof[k], r_oof[k]) + (1 - lam) * w_static
        oof_rows.append(va_all[["row_id", "unit_season", "current_state", "season", "year"]].assign(
            fold=int(f.fold), resid=r_oof, **{f"oof_{e}": E_oof[:, i] for i, e in enumerate(EXPERTS)}))

        # final experts on all years <= T-1
        te = df[df.year == T].copy()
        tp, E = experts_predict(ref, te, feats, S, seeds)
        with torch.no_grad():
            W = gate(torch.tensor(gate_inputs(ref, te, E, ss_cats, gate_anom))).numpy()
        te["trend"] = tp
        for k, name in enumerate(EXPERTS):
            te[name] = tp + E[:, k]
            te[f"w_{name}"] = W[:, k]
        te["ENS_mean"] = tp + E[:, 1:].mean(1)
        te["ENS_static"] = tp + E @ w_static
        te["ENS_gated"] = tp + (W * E).sum(1)
        Wg = np.vstack([w_group.get(ss, w_static) for ss in te["stseason"]])
        te["ENS_group"] = tp + (Wg * E).sum(1)
        for k, name in enumerate(EXPERTS):
            te[f"wg_{name}"] = Wg[:, k]
        te["fold"] = int(f.fold)
        preds.append(te)
        print(f"fold {int(f.fold)} test {T}: static w = {np.round(w_static, 2)}  "
              f"gate mean w = {np.round(W.mean(0), 2)}  ({time.time() - t0:.0f}s)")

    P = pd.concat(preds, ignore_index=True)
    models = EXPERTS + ["ENS_mean", "ENS_static", "ENS_group", "ENS_gated"]
    pd.concat(oof_rows).to_csv(out / "oof_expert_predictions.csv", index=False)
    keep = ["fold", "row_id", "unit_season", "unit_name", "current_state", "season", "year",
            "yield_t_ha", "flagged"] + models + [f"w_{e}" for e in EXPERTS] + [f"wg_{e}" for e in EXPERTS]
    P[keep].to_csv(out / "predictions.csv", index=False)
    def overall(Q):
        res = Q.yield_t_ha - Q.E0_trend
        rows = []
        for mdl in models:
            m = metrics(Q.yield_t_ha.to_numpy(), Q[mdl].to_numpy())
            m["anomaly_R2"] = 1 - np.sum((Q[mdl] - Q.yield_t_ha) ** 2) / np.sum((res - res.mean()) ** 2)
            rows.append({"model": mdl, **m})
        ov = pd.DataFrame(rows)
        ov["skill_vs_trend_%"] = 100 * (1 - ov.RMSE / ov.loc[ov.model == "E0_trend", "RMSE"].iloc[0])
        return ov
    Q = P if a.flag_mode == "fold" else P[~P.flagged]
    ov = overall(Q)
    ov.round(4).to_csv(out / "metrics_overall.csv", index=False)
    overall(P[~P.flagged]).round(4).to_csv(out / "metrics_overall_excl_flagged.csv", index=False)
    pd.DataFrame([{"state": s, "season": se, "model": mdl, **metrics(g.yield_t_ha.to_numpy(), g[mdl].to_numpy())}
                  for (s, se), g in Q.groupby(["current_state", "season"]) for mdl in models]
                 ).round(4).to_csv(out / "metrics_by_state_season.csv", index=False)
    pd.DataFrame([{"fold": k, "test_year": g.year.iloc[0], "model": mdl,
                   **metrics(g.yield_t_ha.to_numpy(), g[mdl].to_numpy())}
                  for k, g in Q.groupby("fold") for mdl in models]).round(4).to_csv(
        out / "metrics_by_fold.csv", index=False)
    P.groupby(["current_state", "season"])[[f"w_{e}" for e in EXPERTS] + [f"wg_{e}" for e in EXPERTS]].mean().round(3).to_csv(
        out / "gate_weights.csv")
    print(ov.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

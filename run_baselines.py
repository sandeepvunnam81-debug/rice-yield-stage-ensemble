"""
Step 5b - Weather + yield baselines on rolling-origin splits.

Models (all predict yield_t_ha, t/ha):
  B0_persistence    yield of the same unit-season in the previous year
  B1_trend          per unit-season linear trend fitted on years <= T-1 (mean if < 5 years)
  B2_ridge_season   trend + Ridge on whole-season weather features (residual target)
  B3_ridge_stage    trend + Ridge on stage-wise weather features (residual target)
  B4_lgbm_season    trend + LightGBM on whole-season weather features
  B5_lgbm_stage     trend + LightGBM on stage-wise weather features
  (when ndvi_out/ is present, Step 3 vegetation features are added:)
  B6/B7  ridge/lgbm_ndvi_stage    stage-wise NDVI/EVI + irrigation proxy only
  B8/B9  ridge/lgbm_season_ndvi   whole-season weather + whole-season NDVI/EVI
  B10/B11 ridge/lgbm_stage_ndvi   stage-wise weather + stage-wise NDVI/EVI

Weather models learn the residual from the unit-season trend. Hyper-parameters
(Ridge alpha, LightGBM number of trees) are chosen on the validation year T-1 with the
trend fitted on years <= T-2; the final model and trend are then refitted on years
<= T-1 and used to predict test year T. Rows flagged in yield_flag are excluded from
training but kept in the test set (metrics are reported both with and without them).

Outputs (model_out/):
  predictions.csv, metrics_overall.csv, metrics_by_fold.csv, metrics_by_state_season.csv,
  lgbm_stage_importance.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
STAGES = ["pre", "est", "veg", "rep", "gf"]
KEYS = ["rain", "rainmax", "rainydays", "drydays", "tmax", "tmaxmax", "tmin",
        "tminmin", "tmean", "dtr", "gdd", "heatdays"]
VKEYS = ["ndvi", "ndvimax", "evi", "evimax"]
SEED = 42


def fit_trend(train):
    """Per unit-season (slope, intercept); slope 0 when fewer than 5 years."""
    out = {}
    for us, g in train.groupby("unit_season"):
        if len(g) >= 5 and g["year"].nunique() >= 5:
            b, a = np.polyfit(g["year"] - 2000, g["yield_t_ha"], 1)
        else:
            b, a = 0.0, g["yield_t_ha"].mean()
        out[us] = (b, a)
    return out


def apply_trend(df, tr, fallback):
    p = np.full(len(df), np.nan)
    for i, (us, yr) in enumerate(zip(df["unit_season"], df["year"])):
        if us in tr:
            b, a = tr[us]
            p[i] = a + b * (yr - 2000)
    p[np.isnan(p)] = fallback
    return p


def design(df, feats):
    X = df[feats].copy()
    for s in df["stseason"].cat.categories:
        X[f"is_{s}"] = (df["stseason"] == s).astype(float)
    return X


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
    ap.add_argument("--exclude_states", default="",
                    help='comma-separated current_state names to leave out, e.g. "Tamil Nadu,Puducherry"')
    ap.add_argument("--only_states", default="", help="comma-separated: keep only these states")
    ap.add_argument("--out", default="model_out")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / a.out
    out.mkdir(exist_ok=True)

    df = pd.read_csv(root / "model_in" / "stage_features.csv")
    splits = pd.read_csv(root / "model_in" / "splits.csv")
    if a.exclude_states:
        df = df[~df["current_state"].isin([s.strip() for s in a.exclude_states.split(",")])]
    if a.only_states:
        df = df[df["current_state"].isin([s.strip() for s in a.only_states.split(",")])]
    df = df.copy()
    df["stseason"] = (df["current_state"] + "|" + df["season"]).astype("category")
    df["flagged"] = df["yield_flag"].notna()

    season_feats = [f"season_{k}" for k in KEYS] + ["swm_rain", "nem_rain"]
    stage_feats = [f"{s}_{k}" for s in STAGES for k in KEYS] + ["swm_rain", "nem_rain"]
    feature_sets = {"season": season_feats, "stage": stage_feats}
    if "pre_ndvi" in df.columns and df["pre_ndvi"].notna().any():
        vi = [f"{s}_{k}" for s in STAGES for k in VKEYS] + ["irr_proxy_ndvi", "season_ndvi_sum"]
        feature_sets["ndvi_stage"] = vi
        feature_sets["stage_ndvi"] = stage_feats + vi
        feature_sets["season_ndvi"] = season_feats + [f"season_{k}" for k in VKEYS] + \
            ["irr_proxy_ndvi", "season_ndvi_sum"]
    num = {"season": (2, 4), "stage": (3, 5), "ndvi_stage": (6, 7),
           "season_ndvi": (8, 9), "stage_ndvi": (10, 11)}

    lag = df.set_index(["unit_season", "year"])["yield_t_ha"]
    preds, importances = [], []

    for _, f in splits.iterrows():
        T, V = f.test_year, f.val_year
        fl = fold_flags(df, V) if a.flag_mode == "fold" else df.flagged
        tr = df[(df.year <= f.train_last) & ~fl]
        va = df[(df.year == V) & ~fl]
        trva = df[(df.year <= V) & ~fl]
        te = df[df.year == T].copy()

        # B0 persistence (fallback: unit-season mean of training years)
        means = trva.groupby("unit_season")["yield_t_ha"].mean()
        te["B0_persistence"] = [lag.get((us, T - 1), means.get(us, trva.yield_t_ha.mean()))
                                for us in te.unit_season]
        # B1 trend
        trend_tr, trend_trva = fit_trend(tr), fit_trend(trva)
        gm = trva.yield_t_ha.mean()
        t_tr, t_va = apply_trend(tr, trend_tr, gm), apply_trend(va, trend_tr, gm)
        t_trva, t_te = apply_trend(trva, trend_trva, gm), apply_trend(te, trend_trva, gm)
        te["B1_trend"] = t_te
        r_tr, r_va, r_trva = tr.yield_t_ha - t_tr, va.yield_t_ha - t_va, trva.yield_t_ha - t_trva

        for fs_name, feats in feature_sets.items():
            # ---- Ridge
            best = None
            for alpha in [0.1, 1, 3, 10, 30, 100, 300, 1000]:
                m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
                m.fit(design(tr, feats), r_tr)
                rm = np.sqrt(np.mean((m.predict(design(va, feats)) - r_va) ** 2))
                if best is None or rm < best[0]:
                    best = (rm, alpha)
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best[1]))
            m.fit(design(trva, feats), r_trva)
            col = f"B{num[fs_name][0]}_ridge_{fs_name}"
            te[col] = t_te + m.predict(design(te, feats))

            # ---- LightGBM
            params = dict(objective="regression", learning_rate=0.03, num_leaves=15,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED,
                          verbose=-1, n_jobs=-1, deterministic=True)
            Xtr = tr[feats + ["stseason"]]
            m = lgb.LGBMRegressor(n_estimators=2000, **params)
            m.fit(Xtr, r_tr, eval_set=[(va[feats + ["stseason"]], r_va)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            n_best = max(int(m.best_iteration_ or 100), 20)
            m = lgb.LGBMRegressor(n_estimators=n_best, **params)
            m.fit(trva[feats + ["stseason"]], r_trva)
            col = f"B{num[fs_name][1]}_lgbm_{fs_name}"
            te[col] = t_te + m.predict(te[feats + ["stseason"]])
            if fs_name == ("stage_ndvi" if "stage_ndvi" in feature_sets else "stage"):
                importances.append(pd.DataFrame({
                    "fold": f.fold, "feature": feats + ["stseason"],
                    "gain": m.booster_.feature_importance("gain")}))
        te["fold"] = f.fold
        preds.append(te)

    P = pd.concat(preds, ignore_index=True)
    models = [c for c in P.columns if c.startswith("B") and c[1].isdigit()]
    keep = ["fold", "row_id", "unit_season", "unit_name", "current_state", "season", "year",
            "yield_t_ha", "flagged"] + models
    P[keep].to_csv(out / "predictions.csv", index=False)

    rows = []
    for subset, mask in [("all", np.ones(len(P), bool)), ("unflagged", ~P.flagged.to_numpy())]:
        for mdl in models:
            r = {"subset": subset, "model": mdl, **metrics(P.yield_t_ha[mask].to_numpy(),
                                                           P[mdl][mask].to_numpy())}
            rows.append(r)
    ov = pd.DataFrame(rows)
    rmse_trend = ov[ov.model == "B1_trend"].set_index("subset")["RMSE"]
    ov["skill_vs_trend_%"] = 100 * (1 - ov.RMSE / ov.subset.map(rmse_trend))
    # anomaly R2: share of the year-to-year departure from the unit-season trend that each model explains
    an = []
    for _, r in ov.iterrows():
        Q = P if r.subset == "all" else P[~P.flagged]
        res = Q.yield_t_ha - Q.B1_trend
        an.append(1 - np.sum((Q[r.model] - Q.yield_t_ha) ** 2) / np.sum((res - res.mean()) ** 2))
    ov["anomaly_R2"] = an
    ov.round(4).to_csv(out / "metrics_overall.csv", index=False)

    pd.DataFrame([{"fold": k, "test_year": g.year.iloc[0], "model": mdl,
                   **metrics(g.yield_t_ha.to_numpy(), g[mdl].to_numpy())}
                  for k, g in (P if a.flag_mode == "fold" else P[~P.flagged]).groupby("fold") for mdl in models]
                 ).round(4).to_csv(out / "metrics_by_fold.csv", index=False)
    pd.DataFrame([{"state": s, "season": se, "model": mdl,
                   **metrics(g.yield_t_ha.to_numpy(), g[mdl].to_numpy())}
                  for (s, se), g in (P if a.flag_mode == "fold" else P[~P.flagged]).groupby(["current_state", "season"])
                  for mdl in models]).round(4).to_csv(out / "metrics_by_state_season.csv", index=False)
    imp = pd.concat(importances)
    imp.groupby("feature")["gain"].mean().sort_values(ascending=False).reset_index() \
       .to_csv(out / "lgbm_stage_importance.csv", index=False)

    print(ov[ov.subset == ("all" if a.flag_mode == "fold" else "unflagged")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

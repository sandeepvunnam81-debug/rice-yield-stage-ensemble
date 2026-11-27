"""
Step 5a - Build model input tables for stage-aware rice yield prediction.

Inputs  (default paths relative to --root, e.g. C:\\RiceYield):
  yield_out/yield_clean.csv            target table (unit_code, season, year, yield_t_ha, ...)
  yield_out/weather_dekadal_units.csv  dekadal weather on the same analysis units
  stage_calendar.csv                   growth-stage windows per state-season (editable)

Dekad convention in stage_calendar.csv:
  dekad 1 = 1-10 Jan of the agricultural start year (year_label 2000-01 -> year 2000).
  Values > 36 fall in the following calendar year (37 = 1-10 Jan of year+1).
  Every window is inclusive: stage s covers [s_start, next_stage_start - 1];
  grain filling covers [gf_start, gf_end].

Outputs (model_in/):
  stage_features.csv   one row per unit-season-year: target + stage features + season-total features
  sequences.npz        dekadal sequence tensor X[n, T, F] for the CNN-LSTM, with stage_id[T] per row
  splits.csv           rolling-origin (expanding window) folds: train <= T-2, val = T-1, test = T
  feature_dictionary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["pre", "est", "veg", "rep", "gf"]
STAGE_NAMES = {"pre": "pre-season", "est": "establishment", "veg": "vegetative",
               "rep": "reproductive", "gf": "grain filling"}
SEQ_VARS = ["rain_sum", "rainy_days", "dry_days", "tmax_mean", "tmin_mean",
            "tmean", "dtr_mean", "gdd_sum", "heat_days", "ndvi", "evi"]


def stage_windows(row):
    """Return {stage: (first_dekad, last_dekad)} for one calendar row (inclusive)."""
    starts = [row[f"{s}_start"] for s in STAGES]
    ends = [x - 1 for x in starts[1:]] + [row["gf_end"]]
    return {s: (int(a), int(b)) for s, a, b in zip(STAGES, starts, ends)}


def agg_block(block):
    """Aggregate a block of dekads (DataFrame rows) into stage-level features."""
    return {
        "rain": block["rain_sum"].sum(),
        "rainmax": block["rain_max"].max(),
        "rainydays": block["rainy_days"].sum(),
        "drydays": block["dry_days"].sum(),
        "tmax": block["tmax_mean"].mean(),
        "tmaxmax": block["tmax_max"].max(),
        "tmin": block["tmin_mean"].mean(),
        "tminmin": block["tmin_min"].min(),
        "tmean": block["tmean"].mean(),
        "dtr": block["dtr_mean"].mean(),
        "gdd": block["gdd_sum"].sum(),
        "heatdays": block["heat_days"].sum(),
        "ndvi": block["ndvi"].mean(),
        "ndvimax": block["ndvi"].max(),
        "evi": block["evi"].mean(),
        "evimax": block["evi"].max(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--first_test_year", type=int, default=2013)
    ap.add_argument("--last_test_year", type=int, default=2022)
    ap.add_argument("--ndvi", default="ndvi_out/ndvi_dekadal_units.csv")
    ap.add_argument("--min_crop_pixels", type=int, default=20)
    ap.add_argument("--unit_shift", default="",
                    help="optional CSV (unit_code, season[, year], shift_dekads): shift every stage window of a "
                         "unit-season (or unit-season-year, if a year column is given) by this many dekads")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "model_in"
    out.mkdir(exist_ok=True)

    y = pd.read_csv(root / "yield_out" / "yield_clean.csv")
    w = pd.read_csv(root / "yield_out" / "weather_dekadal_units.csv")
    cal = pd.read_csv(root / "stage_calendar.csv")

    # optional satellite vegetation index (Step 3, AppEEARS or GEE)
    nd_path = root / a.ndvi
    use_ndvi = nd_path.exists()
    if use_ndvi:
        nd = pd.read_csv(nd_path)[["unit_code", "year", "dekad", "ndvi", "evi"]]
        mask_path = nd_path.parent / ("rice_mask_units.csv" if "rice" in nd_path.name
                                      else "cropland_mask_units.csv")
        if mask_path.exists():  # too little cropland for a usable mean -> leave NDVI blank
            mk = pd.read_csv(mask_path)
            bad = mk.loc[mk["cropland_pixels"] < a.min_crop_pixels, "unit_code"]
            nd.loc[nd["unit_code"].isin(bad), ["ndvi", "evi"]] = np.nan
            print(f"NDVI blanked for {len(bad)} units with < {a.min_crop_pixels} cropland pixels")
        w = w.merge(nd, on=["unit_code", "year", "dekad"], how="left")
    else:
        w["ndvi"] = np.nan
        w["evi"] = np.nan
        print(f"{nd_path} not found: building weather-only features")

    # absolute dekad index: 0 = 1-10 Jan 2000
    base_year = int(w["year"].min())
    w["abs_dek"] = (w["year"] - base_year) * 36 + (w["dekad"] - 1)
    w = w.sort_values(["unit_code", "abs_dek"])
    wd = {u: g.set_index("abs_dek") for u, g in w.groupby("unit_code")}

    y = y.merge(cal[["current_state", "season", "anchor_crop"] +
                    [f"{s}_start" for s in STAGES] + ["gf_end"]],
                on=["current_state", "season"], how="left", validate="m:1")
    if a.unit_shift:
        sh = pd.read_csv(root / a.unit_shift)
        keys = ["unit_code", "season"] + (["year"] if "year" in sh.columns else [])
        y = y.merge(sh[keys + ["shift_dekads"]], on=keys, how="left")
        k = y["shift_dekads"].fillna(0).astype(int)
        for c in [f"{s}_start" for s in STAGES] + ["gf_end"]:
            y[c] = y[c] + k
        print(f"unit-level stage shifts applied: {(k != 0).mean():.0%} of rows shifted, "
              f"range {k.min()} to {k.max()} dekads")
        y = y.drop(columns="shift_dekads")
    missing_cal = y["est_start"].isna().sum()
    if missing_cal:
        raise SystemExit(f"{missing_cal} rows have no stage calendar entry")

    rows, seqs, seq_stage_ids, dropped = [], [], [], []
    seq_len = int((cal["gf_end"] - cal["pre_start"] + 1).max())
    for _, r in y.iterrows():
        win = stage_windows(r)
        g = wd[r["unit_code"]]
        off = (r["year"] - base_year) * 36 - 1  # dekad d of season-year -> abs index off + d
        lo, hi = off + win["pre"][0], off + win["gf"][1]
        if lo not in g.index or hi not in g.index:
            dropped.append((r["unit_code"], r["season"], r["year"], "weather window out of range"))
            continue
        feat = {k: r[k] for k in ["unit_code", "unit_name", "current_state", "state_2001",
                                  "season", "year", "year_label", "area_ha", "yield_t_ha",
                                  "yield_flag"]}
        for s in STAGES:
            b = g.loc[off + win[s][0]: off + win[s][1]]
            for k, v in agg_block(b).items():
                feat[f"{s}_{k}"] = v
        season_block = g.loc[off + win["est"][0]: off + win["gf"][1]]
        for k, v in agg_block(season_block).items():
            feat[f"season_{k}"] = v
        # monsoon totals of the start year (reservoir / tank storage signal for dry season)
        sw = g.loc[off + 16: off + 27, "rain_sum"].sum()   # Jun-Sep
        ne = g.loc[off + 28: off + 36, "rain_sum"].sum()   # Oct-Dec
        # only use NE monsoon if it is complete before the end of grain filling
        feat["swm_rain"] = sw if win["gf"][1] >= 27 else np.nan
        feat["nem_rain"] = ne if win["gf"][1] >= 36 else np.nan
        # irrigation proxy: dry-season greenness (Feb-Mar NDVI of the start year, i.e. before
        # this season's crop) - sustained green cropland in the dry months implies irrigation
        feat["irr_proxy_ndvi"] = g.loc[off + 4: off + 9, "ndvi"].mean()
        feat["season_ndvi_sum"] = season_block["ndvi"].sum(min_count=1)
        rows.append(feat)

        seq = g.loc[lo:hi, SEQ_VARS].to_numpy(dtype=np.float32)
        sid = np.concatenate([np.full(win[s][1] - win[s][0] + 1, i, dtype=np.int8)
                              for i, s in enumerate(STAGES)])
        pad = seq_len - len(seq)  # left-pad shorter windows so harvest aligns at the end
        seqs.append(np.pad(seq, ((pad, 0), (0, 0)), constant_values=np.nan))
        seq_stage_ids.append(np.pad(sid, (pad, 0), constant_values=-1))

    df = pd.DataFrame(rows)
    df["unit_season"] = df["unit_code"].astype(str) + "_" + df["season"]
    df["row_id"] = np.arange(len(df))
    df = df[["row_id", "unit_season"] + [c for c in df.columns if c not in ("row_id", "unit_season")]]
    df.to_csv(out / "stage_features.csv", index=False)

    np.savez_compressed(out / "sequences.npz",
                        X=np.stack(seqs), stage_id=np.stack(seq_stage_ids),
                        row_id=df["row_id"].to_numpy(), var_names=np.array(SEQ_VARS),
                        stage_names=np.array(STAGES))

    # rolling-origin splits (expanding window)
    years = sorted(df["year"].unique())
    folds = []
    for i, t in enumerate(range(a.first_test_year, a.last_test_year + 1)):
        folds.append({"fold": i + 1, "train_first": years[0], "train_last": t - 2,
                      "val_year": t - 1, "test_year": t})
    pd.DataFrame(folds).to_csv(out / "splits.csv", index=False)

    # feature dictionary
    desc = {"rain": "rainfall total (mm)", "rainmax": "max daily rainfall (mm)",
            "rainydays": "rainy days (Step 1 definition)", "drydays": "dry days",
            "tmax": "mean Tmax (C)", "tmaxmax": "highest daily Tmax (C)",
            "tmin": "mean Tmin (C)", "tminmin": "lowest daily Tmin (C)",
            "tmean": "mean Tmean (C)", "dtr": "mean diurnal temperature range (C)",
            "gdd": "growing degree days, base 10 C", "heatdays": "days with Tmax > 35 C",
            "ndvi": "mean NDVI over cropland", "ndvimax": "max NDVI over cropland",
            "evi": "mean EVI over cropland", "evimax": "max EVI over cropland"}
    fd = [{"feature": f"{s}_{k}", "block": STAGE_NAMES.get(s, "whole season (est..gf)"),
           "description": d}
          for s in STAGES + ["season"] for k, d in desc.items()]
    fd += [{"feature": "swm_rain", "block": "start year", "description": "SW monsoon rain Jun-Sep (mm)"},
           {"feature": "nem_rain", "block": "start year",
            "description": "NE monsoon rain Oct-Dec (mm); NaN if season ends before Dec"},
           {"feature": "irr_proxy_ndvi", "block": "start year",
            "description": "mean cropland NDVI Feb-Mar of the start year (dry-season greenness, irrigation proxy)"},
           {"feature": "season_ndvi_sum", "block": "whole season (est..gf)",
            "description": "sum of dekadal NDVI over the season (greenness integral)"}]
    pd.DataFrame(fd).to_csv(out / "feature_dictionary.csv", index=False)

    if dropped:
        pd.DataFrame(dropped, columns=["unit_code", "season", "year", "reason"]).to_csv(
            out / "dropped_rows.csv", index=False)
    print(f"stage_features: {len(df)} rows, {df['unit_season'].nunique()} unit-seasons, "
          f"{len(dropped)} dropped; sequences {np.stack(seqs).shape}; {len(folds)} folds")


if __name__ == "__main__":
    main()

"""
build_imd_weather.py
====================
Download IMD gridded daily weather and build district-level weather tables
for the rice-yield study (South Indian states).

What it does
------------
1. Downloads IMD gridded daily data with imdlib, one year at a time:
     rain  : 0.25 deg grid, mm/day
     tmax  : 1.0 deg grid, deg C
     tmin  : 1.0 deg grid, deg C
   Files are cached in --data-dir, so re-running skips years already downloaded.
2. Builds area weights: the fraction of each district that falls in each grid
   cell (polygon-cell intersection in an equal-area projection). This matters
   because a 1-degree temperature cell is larger than many districts, so
   "cells whose centre falls inside the district" would leave some districts
   with no data.
3. Computes the area-weighted daily mean for every district. Missing cells on a
   given day are dropped and the remaining weights re-normalised. A district
   whose cells are all missing (e.g. a narrow coastal district on the 1-degree
   temperature grid) falls back to the nearest grid cell that has data.
4. Writes three outputs to --out-dir:
     weather_daily.parquet   one row per district per day
     weather_dekadal.csv     one row per district per dekad (10-day period)
                             - the time step used by the CNN-LSTM
     weather_qa.csv          coverage and missing-value report per district

Dekads: days 1-10, 11-20 and 21-end of each month (36 per year, IMD convention).

Usage
-----
    pip install imdlib geopandas shapely pyproj xarray pandas numpy pyarrow

    python build_imd_weather.py \
        --districts gadm41_IND_2.json \
        --state-col NAME_1 --district-col NAME_2 \
        --start 2000 --end 2023 \
        --data-dir imd_raw --out-dir weather_out

    # optional: also keep a district code column (e.g. LGD or 2001 census code)
    #   --code-col dist_code

Self-test (no download; checks the area-weighting logic on synthetic data):
    python build_imd_weather.py --selftest

District boundaries
-------------------
Use the boundary file whose districts are your *analysis units*. For this study
that should be the 2001 parent districts (so the weather matches the
boundary-harmonised yield data). If you only have current districts, run the
script on them and aggregate to parents later with an area-weighted mean.
GADM level-2 India boundaries work out of the box (columns NAME_1, NAME_2).
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

SOUTH_STATES = ["Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Kerala", "Puducherry"]
EQUAL_AREA = "+proj=aea +lat_1=12 +lat_2=28 +lat_0=20 +lon_0=78 +datum=WGS84 +units=m +no_defs"
VARS = ["rain", "tmax", "tmin"]

# Thresholds used in the dekadal features (cite or adjust in the paper)
RAIN_DAY_MM = 2.5     # IMD rainy-day definition
HEAT_TMAX_C = 35.0    # heat-stress threshold for rice at flowering
GDD_BASE_C = 10.0     # base temperature for rice growing degree days


# ----------------------------------------------------------------------------
# Boundaries and weights
# ----------------------------------------------------------------------------
def load_districts(path, state_col, district_col, code_col, states):
    import geopandas as gpd

    gdf = gpd.read_file(path)
    for c in [state_col, district_col] + ([code_col] if code_col else []):
        if c not in gdf.columns:
            sys.exit(f"Column '{c}' not in {path}. Columns found: {list(gdf.columns)}")
    if states:
        norm = lambda s: str(s).strip().lower().replace("&", "and")
        keep = {norm(s) for s in states}
        gdf = gdf[gdf[state_col].map(norm).isin(keep)]
        if gdf.empty:
            sys.exit("No districts left after the state filter. Check --state-col and state spellings.")
    gdf = gdf.to_crs(4326)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)  # repair invalid polygons
    gdf = gdf.dissolve(by=[state_col, district_col] + ([code_col] if code_col else []), as_index=False)
    gdf = gdf.rename(columns={state_col: "state", district_col: "district"})
    if code_col:
        gdf = gdf.rename(columns={code_col: "dist_code"})
    gdf["district_id"] = np.arange(len(gdf))
    print(f"[boundaries] {len(gdf)} districts in {gdf['state'].nunique()} states")
    return gdf


def cell_polygons(lats, lons, bounds, pad):
    """Square polygons for grid cells whose centres lie inside the padded bbox."""
    import geopandas as gpd
    from shapely.geometry import box

    res_lat = float(np.median(np.diff(lats)))
    res_lon = float(np.median(np.diff(lons)))
    minx, miny, maxx, maxy = bounds
    iy = np.where((lats >= miny - pad) & (lats <= maxy + pad))[0]
    ix = np.where((lons >= minx - pad) & (lons <= maxx + pad))[0]
    rows = []
    for a in iy:
        for b in ix:
            la, lo = lats[a], lons[b]
            rows.append((a, b, la, lo, box(lo - res_lon / 2, la - res_lat / 2, lo + res_lon / 2, la + res_lat / 2)))
    return gpd.GeoDataFrame(pd.DataFrame(rows, columns=["iy", "ix", "lat", "lon", "geometry"]), geometry="geometry", crs=4326)


def build_weights(districts, lats, lons):
    """Area of each district inside each grid cell -> normalised weights."""
    import geopandas as gpd

    res = float(np.median(np.diff(lats)))
    cells = cell_polygons(lats, lons, districts.total_bounds, pad=res)
    inter = gpd.overlay(
        districts[["district_id", "geometry"]].to_crs(EQUAL_AREA),
        cells.to_crs(EQUAL_AREA),
        how="intersection",
        keep_geom_type=True,
    )
    inter["area"] = inter.geometry.area
    inter = inter[inter["area"] > 0]
    inter["w"] = inter["area"] / inter.groupby("district_id")["area"].transform("sum")
    missing = set(districts["district_id"]) - set(inter["district_id"])
    if missing:
        print(f"[weights] warning: {len(missing)} districts did not intersect the grid")
    return inter[["district_id", "iy", "ix", "lat", "lon", "w"]].reset_index(drop=True), cells


def nearest_valid_cell(districts, cells, valid_mask):
    """For each district, the nearest grid cell that ever has data (fallback)."""
    from shapely.geometry import Point

    cells = cells.copy()
    cells["valid"] = valid_mask[cells["iy"].values, cells["ix"].values]
    vc = cells[cells["valid"]]
    if vc.empty:
        return {}
    cent = districts.to_crs(EQUAL_AREA).geometry.centroid
    vpts = vc.to_crs(EQUAL_AREA).geometry.centroid
    vx, vy = vpts.x.values, vpts.y.values
    out = {}
    for did, p in zip(districts["district_id"], cent):
        k = int(np.argmin((vx - p.x) ** 2 + (vy - p.y) ** 2))
        out[did] = (int(vc["iy"].iloc[k]), int(vc["ix"].iloc[k]))
    return out


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def district_daily(values, times, weights, fallback):
    """
    values : array (time, lat, lon) with NaN for missing
    weights: DataFrame district_id, iy, ix, w
    returns DataFrame district_id, date, value, n_fallback flag
    """
    out = []
    T = values.shape[0]
    for did, g in weights.groupby("district_id"):
        v = values[:, g["iy"].values, g["ix"].values]           # (T, ncell)
        w = np.broadcast_to(g["w"].values, v.shape)
        ok = ~np.isnan(v)
        wsum = np.where(ok, w, 0).sum(axis=1)
        num = np.where(ok, v * w, 0).sum(axis=1)
        series = np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1), np.nan)
        used_fb = np.zeros(T, dtype=bool)
        if np.isnan(series).any() and did in fallback:
            fy, fx = fallback[did]
            fb = values[:, fy, fx]
            fill = np.isnan(series) & ~np.isnan(fb)
            series = np.where(fill, fb, series)
            used_fb = fill
        out.append(pd.DataFrame({"district_id": did, "date": times, "value": series, "fallback": used_fb}))
    return pd.concat(out, ignore_index=True)


def load_year(var, year, data_dir, retries=3):
    import imdlib as imd

    last = None
    for attempt in range(1, retries + 1):
        try:
            obj = imd.get_data(var, year, year, fn_format="yearwise", file_dir=data_dir)
            ds = obj.get_xarray()
            da = ds[list(ds.data_vars)[0]] if hasattr(ds, "data_vars") else ds
            da = da.transpose("time", "lat", "lon").sortby("lat").sortby("lon")
            vals = da.values.astype("float64")
            # Defensive masking (older imdlib versions do not mask missing values)
            vals[vals <= -998] = np.nan
            if var in ("tmax", "tmin"):
                vals[vals >= 99] = np.nan
            if var == "rain":
                vals[vals < 0] = np.nan
            return vals, pd.to_datetime(da["time"].values), da["lat"].values, da["lon"].values
        except Exception as e:  # network hiccups on the IMD server are common
            last = e
            print(f"  [{var} {year}] attempt {attempt} failed: {e}")
            time.sleep(5 * attempt)
    print(f"  [{var} {year}] skipped after {retries} attempts ({last})")
    return None


def build_daily(districts, start, end, data_dir):
    os.makedirs(data_dir, exist_ok=True)
    frames = {}
    for var in VARS:
        weights = cells = fallback = None
        parts = []
        for year in range(start, end + 1):
            print(f"[{var}] {year}")
            got = load_year(var, year, data_dir)
            if got is None:
                continue
            vals, times, lats, lons = got
            if weights is None:
                weights, cells = build_weights(districts, lats, lons)
                print(f"[{var}] grid {len(lats)}x{len(lons)}, {len(weights)} district-cell pieces")
            if fallback is None:
                fallback = nearest_valid_cell(districts, cells, ~np.all(np.isnan(vals), axis=0))
            parts.append(district_daily(vals, times, weights, fallback))
        if not parts:
            sys.exit(f"No {var} data could be downloaded. Check your internet connection or the IMD server.")
        df = pd.concat(parts, ignore_index=True)
        frames[var] = df.rename(columns={"value": var, "fallback": f"{var}_fallback"})
    daily = frames["rain"]
    for var in ["tmax", "tmin"]:
        daily = daily.merge(frames[var], on=["district_id", "date"], how="outer")
    return daily


# ----------------------------------------------------------------------------
# Derived variables and dekads
# ----------------------------------------------------------------------------
def add_derived(daily):
    d = daily.copy()
    swap = d["tmin"] > d["tmax"]  # rare inconsistencies after spatial averaging
    d.loc[swap, ["tmax", "tmin"]] = d.loc[swap, ["tmin", "tmax"]].values
    d["tmean"] = (d["tmax"] + d["tmin"]) / 2
    d["dtr"] = d["tmax"] - d["tmin"]                       # diurnal temperature range
    d["gdd"] = (d["tmean"] - GDD_BASE_C).clip(lower=0)
    d["rainy_day"] = (d["rain"] >= RAIN_DAY_MM).astype(float).where(d["rain"].notna())
    d["heat_day"] = (d["tmax"] > HEAT_TMAX_C).astype(float).where(d["tmax"].notna())
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["dekad_in_month"] = np.select([d["date"].dt.day <= 10, d["date"].dt.day <= 20], [1, 2], 3)
    d["dekad"] = (d["month"] - 1) * 3 + d["dekad_in_month"]   # 1..36
    return d


def to_dekadal(d):
    g = d.groupby(["district_id", "year", "dekad"])
    dek = g.agg(
        start_date=("date", "min"),
        n_days=("date", "size"),
        rain_sum=("rain", "sum"),
        rain_max=("rain", "max"),
        rainy_days=("rainy_day", "sum"),
        tmax_mean=("tmax", "mean"),
        tmax_max=("tmax", "max"),
        tmin_mean=("tmin", "mean"),
        tmin_min=("tmin", "min"),
        tmean=("tmean", "mean"),
        dtr_mean=("dtr", "mean"),
        gdd_sum=("gdd", "sum"),
        heat_days=("heat_day", "sum"),
        rain_missing=("rain", lambda s: int(s.isna().sum())),
        temp_missing=("tmax", lambda s: int(s.isna().sum())),
    ).reset_index()
    dek["dry_days"] = dek["n_days"] - dek["rainy_days"] - dek["rain_missing"]
    # a dekad with no valid rain data should be NaN, not 0
    dek.loc[dek["rain_missing"] == dek["n_days"], ["rain_sum", "rainy_days", "dry_days"]] = np.nan
    return dek


def qa_report(d, districts):
    q = d.groupby("district_id").agg(
        days=("date", "size"),
        first=("date", "min"),
        last=("date", "max"),
        rain_missing_pct=("rain", lambda s: round(100 * s.isna().mean(), 2)),
        tmax_missing_pct=("tmax", lambda s: round(100 * s.isna().mean(), 2)),
        tmin_missing_pct=("tmin", lambda s: round(100 * s.isna().mean(), 2)),
        rain_fallback_pct=("rain_fallback", lambda s: round(100 * s.fillna(False).mean(), 2)),
        temp_fallback_pct=("tmax_fallback", lambda s: round(100 * s.fillna(False).mean(), 2)),
        mean_annual_rain_mm=("rain", lambda s: np.nan),
        mean_tmax=("tmax", "mean"),
    ).reset_index()
    ann = d.groupby(["district_id", "year"])["rain"].sum().groupby("district_id").mean()
    q["mean_annual_rain_mm"] = q["district_id"].map(ann).round(0)
    q["mean_tmax"] = q["mean_tmax"].round(2)
    keys = districts.drop(columns="geometry")
    return keys.merge(q, on="district_id", how="left")


def attach_keys(df, districts):
    keys = districts.drop(columns="geometry")
    return keys.merge(df, on="district_id", how="right")


# ----------------------------------------------------------------------------
# Self-test on synthetic data (no download)
# ----------------------------------------------------------------------------
def selftest():
    import geopandas as gpd
    from shapely.geometry import box

    print("Self-test: synthetic grid and districts")
    # 1-degree grid, centres 10..14 N, 76..80 E
    lats = np.arange(10.0, 15.0, 1.0)
    lons = np.arange(76.0, 81.0, 1.0)
    # District A covers exactly cell (11N,77E); B straddles two cells 50/50;
    # C is tiny and sits on a cell that is always missing -> must use fallback.
    dist = gpd.GeoDataFrame(
        {"state": ["S", "S", "S"], "district": ["A", "B", "C"]},
        geometry=[box(76.5, 10.5, 77.5, 11.5), box(78.0, 12.5, 79.0, 13.5), box(79.6, 13.6, 79.8, 13.8)],
        crs=4326,
    )
    dist["district_id"] = np.arange(3)
    T = 40
    times = pd.date_range("2001-06-01", periods=T)
    vals = np.zeros((T, len(lats), len(lons)))
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            vals[:, i, j] = la * 10 + lo  # unique value per cell
    vals[:, 4, 4] = np.nan                  # cell 14N 80E always missing (district C)
    vals[5, 3, 2] = np.nan                  # one missing day in one of B's cells

    w, cells = build_weights(dist, lats, lons)
    fb = nearest_valid_cell(dist, cells, ~np.all(np.isnan(vals), axis=0))
    out = district_daily(vals, times, w, fb)

    a = out[out.district_id == 0]["value"].unique()
    assert np.allclose(a, 11 * 10 + 77), a
    b = out[out.district_id == 1].reset_index(drop=True)
    expect_b = 0.5 * (13 * 10 + 78) + 0.5 * (13 * 10 + 79)
    assert np.isclose(b.loc[0, "value"], expect_b), b.loc[0, "value"]
    # day 5: cell (13N,78E) missing -> value equals the other cell only
    assert np.isclose(b.loc[5, "value"], 13 * 10 + 79), b.loc[5, "value"]
    c = out[out.district_id == 2]
    assert c["fallback"].all() and c["value"].notna().all(), c.head()
    print("  weights per district:", w.groupby("district_id")["w"].sum().round(6).to_dict())
    print("  A =", a[0], "| B day0 =", b.loc[0, "value"], "| B day5 =", b.loc[5, "value"],
          "| C uses fallback cell value", c["value"].iloc[0])

    # dekads + derived variables
    daily = pd.DataFrame({"district_id": 0, "date": times,
                          "rain": np.r_[np.zeros(10), np.full(10, 5.0), np.full(20, np.nan)],
                          "tmax": 36.0, "tmin": 24.0,
                          "rain_fallback": False, "tmax_fallback": False, "tmin_fallback": False})
    dek = to_dekadal(add_derived(daily))
    r = dek.set_index("dekad")
    # 2001-06-01..10 = dekad 16, 11..20 = 17, 21..30 = 18, Jul 1..10 = 19
    assert r.loc[16, "rain_sum"] == 0 and r.loc[16, "dry_days"] == 10
    assert r.loc[17, "rain_sum"] == 50 and r.loc[17, "rainy_days"] == 10
    assert np.isnan(r.loc[18, "rain_sum"])
    assert r.loc[16, "heat_days"] == 10 and np.isclose(r.loc[16, "gdd_sum"], 200)
    print("  dekads:", dek[["dekad", "rain_sum", "rainy_days", "dry_days", "heat_days", "gdd_sum"]].to_dict("records"))
    print("Self-test passed.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--districts", help="district boundary file (shp, gpkg, geojson)")
    ap.add_argument("--state-col", default="NAME_1")
    ap.add_argument("--district-col", default="NAME_2")
    ap.add_argument("--code-col", default=None, help="optional district code column to keep")
    ap.add_argument("--states", nargs="*", default=SOUTH_STATES,
                    help="states to keep (default: AP, Telangana, Karnataka, TN, Kerala, Puducherry). "
                         "Pass --states with no names to keep all.")
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2023)
    ap.add_argument("--data-dir", default="imd_raw")
    ap.add_argument("--out-dir", default="weather_out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if not a.districts:
        ap.error("--districts is required (or use --selftest)")

    os.makedirs(a.out_dir, exist_ok=True)
    districts = load_districts(a.districts, a.state_col, a.district_col, a.code_col, a.states)
    daily = add_derived(build_daily(districts, a.start, a.end, a.data_dir))

    daily_out = attach_keys(daily, districts)
    p = os.path.join(a.out_dir, "weather_daily.parquet")
    daily_out.to_parquet(p, index=False)
    print(f"[out] {p}: {len(daily_out):,} rows")

    dek = attach_keys(to_dekadal(daily), districts)
    p = os.path.join(a.out_dir, "weather_dekadal.csv")
    dek.to_csv(p, index=False)
    print(f"[out] {p}: {len(dek):,} rows")

    qa = qa_report(daily, districts)
    p = os.path.join(a.out_dir, "weather_qa.csv")
    qa.to_csv(p, index=False)
    print(f"[out] {p}")
    bad = qa[(qa["rain_missing_pct"] > 5) | (qa["tmax_missing_pct"] > 5)]
    if len(bad):
        print(f"[qa] {len(bad)} districts have >5% missing days; see weather_qa.csv")
    print("Done.")


if __name__ == "__main__":
    main()

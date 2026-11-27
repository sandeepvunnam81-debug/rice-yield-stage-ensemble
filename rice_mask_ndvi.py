r"""
rice_mask_ndvi.py
=================
Builds a rice-only pixel mask from the MODIS NDVI time series itself and recomputes
district NDVI/EVI over rice pixels instead of all cropland.

Why: the MCD12Q1 cropland class mixes rice with pulses, cotton, maize, plantations
etc., which dilutes the rice signal in the district means.

Method (phenology-based, per 1 km cropland pixel)
 1. Multi-year median NDVI profile over the 23 16-day composites of the year
    (good / marginal quality only, 2000-2023).
 2. For every rice season of the pixel's state (stage_calendar.csv) take
      trough = lowest median NDVI from pre-season to end of establishment
               (flooding / transplanting: bare or water-covered field)
      peak   = highest median NDVI from 2 dekads before the reproductive stage
               to the end of grain filling (canopy closure / heading)
    and amplitude = peak - trough.
 3. A pixel is rice if, in at least one of its state's seasons, peak >= P and
    amplitude >= A. Thresholds are chosen from a small grid by the correlation
    between rice-pixel area and DES rice area per district (mean 2013-2022);
    the full grid is written to rice_mask_validation.csv for the paper.
 4. Districts with fewer than 20 rice pixels fall back to the cropland mask.

Run from C:\RiceYield after 'appeears_ndvi.py combine' (same raw files):
    python rice_mask_ndvi.py

Outputs (ndvi_out\)
  rice_mask_validation.csv      threshold grid: rice area vs DES area, Pearson r
  rice_mask.tif                 map: 1 = cropland, 2 = rice (for a figure)
  rice_mask_units.csv           per district: cropland pixels, rice pixels, km2, DES area, source
  ndvi_rice_16day_units.csv     as ndvi_16day_units.csv, over rice pixels
  ndvi_rice_dekadal_units.csv   as ndvi_dekadal_units.csv, over rice pixels
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from appeears_ndvi import (VI, LC, CROP_CLASSES, open_product, var, to_dt, grid_transform,
                           dekad_midpoints)

AMP_GRID = [0.15, 0.20, 0.25, 0.30]
PEAK_GRID = [0.45, 0.50, 0.55, 0.60]


LAST_YEAR = None

def cropland_and_units(raw_dir, units_file):
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.warp import reproject, Resampling
    vi = open_product(VI.split(".")[0], raw_dir)
    lc = open_product(LC.split(".")[0], raw_dir)
    tr_vi, shape = grid_transform(vi)
    tr_lc, _ = grid_transform(lc)
    lct = var(lc, "LC_Type1")
    years = to_dt(lc.indexes["time"]).year
    stack = np.stack([lct.isel(time=i).values for i in range(lct.sizes["time"])
                      if 2001 <= years[i] <= (LAST_YEAR or 2022)]).astype(float)
    stack[(stack < 1) | (stack > 17)] = np.nan
    counts = np.stack([(stack == c).sum(0) for c in range(1, 18)])
    mode = np.where(np.isnan(stack).all(0), 0, counts.argmax(0) + 1)
    crop500 = np.isin(mode, CROP_CLASSES).astype(np.float32)
    frac = np.zeros(shape, np.float32)
    reproject(crop500, frac, src_transform=tr_lc, src_crs="EPSG:4326", dst_transform=tr_vi,
              dst_crs="EPSG:4326", resampling=Resampling.average)
    units = gpd.read_file(units_file).to_crs(4326)
    uid = rasterize(((g, i + 1) for i, g in enumerate(units.geometry)), out_shape=shape,
                    transform=tr_vi, fill=0, dtype="int32")
    lat = vi["lat"].values
    dx = abs(float(vi["lon"][1] - vi["lon"][0]))
    pix_km2 = (dx * 111.32) ** 2 * np.cos(np.deg2rad(lat))[:, None] * np.ones((1, shape[1]))
    return vi, units, uid, frac >= 0.5, pix_km2, tr_vi


def doy_windows(row):
    """Return (trough_doys, peak_doys) as sets of day-of-year ranges for one calendar row."""
    def dk2doy(d):  # dekad (may exceed 36) -> day of year at its start, wrapped
        return ((d - 1) % 36) * (365 / 36) + 1

    def rng(d0, d1):
        a, b = dk2doy(d0), dk2doy(d1) + 365 / 36
        return (a, b) if b > a else (a, b + 365)
    return rng(row["pre_start"], row["veg_start"] - 1), rng(row["rep_start"] - 2, row["gf_end"])


def in_window(doy, w):
    a, b = w
    return ((doy >= a) & (doy < b)) | ((doy + 365 >= a) & (doy + 365 < b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="appeears_raw")
    ap.add_argument("--out-dir", default="ndvi_out")
    ap.add_argument("--units", default=os.path.join("yield_out", "analysis_units.geojson"))
    ap.add_argument("--yield-table", default=os.path.join("yield_out", "yield_clean.csv"))
    ap.add_argument("--calendar", default="stage_calendar.csv")
    ap.add_argument("--min-rice-pixels", type=int, default=20)
    ap.add_argument("--last-year", type=int, default=None,
                    help="leak-free mask: use only NDVI, land cover and DES area up to this year "
                         "(e.g. 2012 when the first test year is 2013); default uses 2001-2022 / 2013-2022")
    ap.add_argument("--last-years", default="",
                    help="rolling masks: comma list or range, e.g. 2012-2021; reads the satellite data once and "
                         "writes one mask per year to <out-dir>_<year>, each built only from data up to that year")
    ap.add_argument("--peak-thr", type=float, default=None,
                    help="fix the peak-NDVI threshold (default: choose by best Pearson r with DES area)")
    ap.add_argument("--amp-thr", type=float, default=None,
                    help="fix the NDVI-amplitude threshold (use with --peak-thr)")
    a = ap.parse_args()
    global LAST_YEAR
    if a.last_years:
        return rolling(a)
    LAST_YEAR = a.last_year
    os.makedirs(a.out_dir, exist_ok=True)

    print("[1/5] cropland mask and district raster")
    vi, units, uid, crop, pix_km2, transform = cropland_and_units(a.raw_dir, a.units)
    codes = units["unit_code"].astype(str).tolist()
    states = units["current_state"].tolist()
    sel = crop & (uid > 0)
    pu = uid[sel] - 1                                     # unit index of each cropland pixel
    pkm2 = pix_km2[sel]
    N = int(sel.sum())
    print(f"      {N:,} cropland pixels in {len(codes)} districts")

    print("[2/5] reading NDVI/EVI for cropland pixels (the slow step)")
    nd, ev, qa = var(vi, "NDVI"), var(vi, "EVI"), var(vi, "pixel_reliability")
    dates = to_dt(vi.indexes["time"])
    T = len(dates)
    NDV = np.full((T, N), np.nan, np.float16)
    EVI = np.full((T, N), np.nan, np.float16)
    for i in range(T):
        n = nd.isel(time=i).values[sel].astype(np.float32)
        e = ev.isel(time=i).values[sel].astype(np.float32)
        q = qa.isel(time=i).values[sel]
        if np.nanmax(np.abs(n)) > 2:
            n, e = n * 1e-4, e * 1e-4
        ok = np.isfinite(n) & np.isfinite(e) & (q >= 0) & (q <= 1) & (n >= -0.2) & (n <= 1) \
            & (e >= -0.2) & (e <= 1)
        NDV[i, ok], EVI[i, ok] = n[ok], e[ok]
        if (i + 1) % 50 == 0:
            print(f"      {i + 1}/{T} composites")
    finish(a, a.out_dir, units, uid, sel, pix_km2, transform, NDV, EVI, dates)


def read_vi(vi, sel):
    nd, ev, qa = var(vi, "NDVI"), var(vi, "EVI"), var(vi, "pixel_reliability")
    dates = to_dt(vi.indexes["time"])
    T, N = len(dates), int(sel.sum())
    NDV = np.full((T, N), np.nan, np.float16)
    EVI = np.full((T, N), np.nan, np.float16)
    for i in range(T):
        n = nd.isel(time=i).values[sel].astype(np.float32)
        e = ev.isel(time=i).values[sel].astype(np.float32)
        q = qa.isel(time=i).values[sel]
        if np.nanmax(np.abs(n)) > 2:
            n, e = n * 1e-4, e * 1e-4
        ok = np.isfinite(n) & np.isfinite(e) & (q >= 0) & (q <= 1) & (n >= -0.2) & (n <= 1) \
            & (e >= -0.2) & (e <= 1)
        NDV[i, ok], EVI[i, ok] = n[ok], e[ok]
        if (i + 1) % 50 == 0:
            print(f"      {i + 1}/{T} composites")
    return NDV, EVI, dates


def rolling(a):
    """One leak-free mask per forecast year: mask for test year T uses data up to T-1 only."""
    global LAST_YEAR
    spec = a.last_years.replace(" ", "")
    if "-" in spec:
        y0, y1 = map(int, spec.split("-")); years = list(range(y0, y1 + 1))
    else:
        years = [int(x) for x in spec.split(",")]
    print(f"rolling masks for last years {years}")
    crops = {}
    for y in years:
        LAST_YEAR = y
        print(f"[1/5] cropland (land-cover mode 2001-{y})")
        vi, units, uid, crop, pix_km2, transform = cropland_and_units(a.raw_dir, a.units)
        crops[y] = crop & (uid > 0)
    union = np.zeros_like(crops[years[0]])
    for y in years:
        union |= crops[y]
    print(f"[2/5] reading NDVI/EVI once for {int(union.sum()):,} pixels (the slow step)")
    NDV_all, EVI_all, dates = read_vi(vi, union)
    pos = np.full(union.shape, -1, np.int64)
    pos[union] = np.arange(int(union.sum()))
    for y in years:
        LAST_YEAR = y
        sel = crops[y]
        cols = pos[sel]
        print(f"=== mask for forecasts after {y} ({int(sel.sum()):,} cropland pixels) ===")
        finish(a, f"{a.out_dir}_{y}", units, uid, sel, pix_km2, transform,
               NDV_all[:, cols], EVI_all[:, cols], dates)


def finish(a, out_dir, units, uid, sel, pix_km2, transform, NDV, EVI, dates):
    """Steps 3-5 for one mask (profile, thresholds, district means), using LAST_YEAR."""
    os.makedirs(out_dir, exist_ok=True)
    codes = units["unit_code"].astype(str).tolist()
    states = units["current_state"].tolist()
    pu = uid[sel] - 1
    pkm2 = pix_km2[sel]
    N = int(sel.sum())
    print("[3/5] median seasonal profile and rice phenology per pixel")
    mid_doy = (dates + pd.Timedelta(days=8)).dayofyear.to_numpy()
    slot = np.minimum((dates.dayofyear.to_numpy() - 1) // 16, 22)
    use = (dates.year.to_numpy() <= LAST_YEAR) if LAST_YEAR else np.ones(len(dates), bool)
    print(f"      profile from {dates[use].year.min()}-{dates[use].year.max()} ({use.sum()} composites)")
    prof = np.full((23, N), np.nan, np.float32)
    for s in range(23):
        k = (slot == s) & use
        if k.any():
            prof[s] = np.nanmedian(NDV[k].astype(np.float32), axis=0)
    slot_doy = np.array([np.median(mid_doy[slot == s]) for s in range(23)])
    # circular gap filling of the profile
    for j in np.where(np.isnan(prof).any(0))[0]:
        v = prof[:, j]
        good = np.isfinite(v)
        if good.sum() >= 3:
            x = np.concatenate([slot_doy[good] - 365, slot_doy[good], slot_doy[good] + 365])
            prof[:, j] = np.interp(slot_doy, x, np.tile(v[good], 3))

    cal = pd.read_csv(a.calendar)
    best_amp = np.full(N, -np.inf, np.float32)   # amplitude in the season with the higher peak
    best_peak = np.full(N, -np.inf, np.float32)
    score = np.full((len(PEAK_GRID), len(AMP_GRID), N), False)
    for st in sorted(set(states)):
        rows = cal[cal["current_state"] == st]
        pix = np.isin(pu, [i for i, s in enumerate(states) if s == st])
        if rows.empty or not pix.any():
            continue
        for _, r in rows.iterrows():
            wt, wp = doy_windows(r)
            trough = np.nanmin(prof[in_window(slot_doy, wt)][:, pix], axis=0)
            peak = np.nanmax(prof[in_window(slot_doy, wp)][:, pix], axis=0)
            amp = peak - trough
            for ip, P in enumerate(PEAK_GRID):
                for ia, A in enumerate(AMP_GRID):
                    score[ip, ia, pix] |= (peak >= P) & (amp >= A)
            better = peak > best_peak[pix]
            best_peak[pix] = np.where(better, peak, best_peak[pix])
            best_amp[pix] = np.where(better, amp, best_amp[pix])

    print("[4/5] choosing thresholds against DES rice area")
    y = pd.read_csv(a.yield_table, dtype={"unit_code": str})
    def des_area(y0, y1):
        return (y[(y["year"] >= y0) & (y["year"] <= y1)]
                .groupby(["unit_code", "year"])["area_ha"].sum().groupby("unit_code").mean() / 100.0).reindex(codes)
    cal_years = (2000, LAST_YEAR) if LAST_YEAR else (2013, 2022)
    print(f"      calibration: DES rice area {cal_years[0]}-{cal_years[1]}")
    des = des_area(*cal_years)  # km2, gross (all seasons)
    des_test = des_area(2013, 2022)
    nU = len(codes)
    crop_km2 = np.bincount(pu, weights=pkm2, minlength=nU)
    ok_u = des.notna().to_numpy()
    ok_t = des_test.notna().to_numpy()
    val = [{"peak_thr": "-", "amp_thr": "-", "mask": "cropland (MCD12Q1)",
            "pearson_r": np.corrcoef(crop_km2[ok_u], des[ok_u])[0, 1],
            "spearman_r": pd.Series(crop_km2[ok_u]).corr(pd.Series(des[ok_u].to_numpy()), method="spearman"),
            "pearson_r_2013_2022": np.corrcoef(crop_km2[ok_t], des_test[ok_t])[0, 1],
            "rice_share_of_cropland": 1.0}]
    for ip, P in enumerate(PEAK_GRID):
        for ia, A in enumerate(AMP_GRID):
            rk = np.bincount(pu[score[ip, ia]], weights=pkm2[score[ip, ia]], minlength=nU)
            val.append({"peak_thr": P, "amp_thr": A, "mask": "rice phenology",
                        "pearson_r": np.corrcoef(rk[ok_u], des[ok_u])[0, 1],
                        "spearman_r": pd.Series(rk[ok_u]).corr(pd.Series(des[ok_u].to_numpy()), method="spearman"),
                        "pearson_r_2013_2022": np.corrcoef(rk[ok_t], des_test[ok_t])[0, 1],
                        "rice_share_of_cropland": score[ip, ia].mean()})
    V = pd.DataFrame(val)
    V.round(3).to_csv(os.path.join(out_dir, "rice_mask_validation.csv"), index=False)
    cand = V[V["mask"] == "rice phenology"]
    if a.peak_thr is not None and a.amp_thr is not None:
        b = cand[(cand["peak_thr"].astype(float).round(2) == round(a.peak_thr, 2)) &
                 (cand["amp_thr"].astype(float).round(2) == round(a.amp_thr, 2))].iloc[0]
    else:
        b = cand.loc[cand["pearson_r"].idxmax()]
    ip, ia = PEAK_GRID.index(b.peak_thr), AMP_GRID.index(b.amp_thr)
    rice = score[ip, ia]
    print(V.round(3).to_string(index=False))
    print(f"      chosen: peak >= {b.peak_thr}, amplitude >= {b.amp_thr}  "
          f"(r = {b.pearson_r:.3f} vs cropland r = {V.iloc[0].pearson_r:.3f})")

    import rasterio
    m = np.zeros(uid.shape, np.uint8)
    m[sel] = np.where(rice, 2, 1)
    with rasterio.open(os.path.join(out_dir, "rice_mask.tif"), "w", driver="GTiff", height=m.shape[0],
                       width=m.shape[1], count=1, dtype="uint8", crs="EPSG:4326", transform=transform,
                       compress="deflate", nodata=0) as dst:
        dst.write(m, 1)
    n_crop = np.bincount(pu, minlength=nU)
    n_rice = np.bincount(pu[rice], minlength=nU)
    use_rice_unit = n_rice >= a.min_rice_pixels
    pd.DataFrame({"unit_code": codes, "current_state": states, "cropland_pixels": n_crop,
                  "rice_pixels": n_rice, "rice_km2": np.bincount(pu[rice], weights=pkm2[rice], minlength=nU).round(1),
                  "cropland_km2": crop_km2.round(1), "des_rice_area_km2": des.round(1).to_numpy(),
                  "source": np.where(use_rice_unit, "rice", "cropland_fallback")}
                 ).to_csv(os.path.join(out_dir, "rice_mask_units.csv"), index=False)
    fb = [c for c, u in zip(codes, use_rice_unit) if not u]
    if fb:
        print(f"      cropland fallback for {len(fb)} districts: {fb}")

    print("[5/5] district means over rice pixels")
    w = rice | ~use_rice_unit[pu]   # pixels to average: rice, or all cropland in fallback districts
    rows = []
    for i, d in enumerate(dates):
        n = NDV[i].astype(np.float32)
        e = EVI[i].astype(np.float32)
        ok = w & np.isfinite(n)
        cnt = np.bincount(pu[ok], minlength=nU)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows.append(pd.DataFrame({"unit_code": codes, "date": d,
                                      "ndvi": np.bincount(pu[ok], weights=n[ok], minlength=nU) / cnt,
                                      "evi": np.bincount(pu[ok], weights=e[ok], minlength=nU) / cnt,
                                      "n_pixels": cnt}))
    v = pd.concat(rows, ignore_index=True)
    v["mid"] = v["date"] + pd.Timedelta(days=8)
    v = v.sort_values(["unit_code", "date"])
    v["low_coverage"] = v["n_pixels"] < 0.2 * v.groupby("unit_code")["n_pixels"].transform("median")
    v.loc[v["low_coverage"], ["ndvi", "evi"]] = np.nan
    v[["ndvi", "evi"]] = v[["ndvi", "evi"]].round(4)
    v[["unit_code", "date", "ndvi", "evi", "n_pixels", "low_coverage"]].to_csv(
        os.path.join(out_dir, "ndvi_rice_16day_units.csv"), index=False)

    dk = dekad_midpoints(range(dates.year.min(), dates.year.max() + 1))
    td = dk["mid"].values.astype("datetime64[D]").astype(float)
    out = []
    for u, x in v.groupby("unit_code"):
        x = x.dropna(subset=["ndvi"])
        if len(x) < 10:
            continue
        t = x["mid"].values.astype("datetime64[D]").astype(float)
        idx = np.searchsorted(t, td).clip(1, len(t) - 1)
        gap = np.minimum(np.abs(td - t[idx - 1]), np.abs(t[idx] - td))
        out.append(pd.DataFrame({"unit_code": u, "year": dk["year"], "dekad": dk["dekad"],
                                 "ndvi": np.interp(td, t, x["ndvi"].values, left=np.nan, right=np.nan).round(4),
                                 "evi": np.interp(td, t, x["evi"].values, left=np.nan, right=np.nan).round(4),
                                 "days_to_obs": gap.astype(int)}))
    dek = pd.concat(out, ignore_index=True)
    dek.loc[dek["days_to_obs"] > 40, ["ndvi", "evi"]] = np.nan
    dek.to_csv(os.path.join(out_dir, "ndvi_rice_dekadal_units.csv"), index=False)
    print(f"Done: {int(rice.sum()):,} rice pixels ({rice.mean():.1%} of cropland); "
          f"{dek['ndvi'].isna().mean():.1%} unit-dekads missing")



if __name__ == "__main__":
    main()

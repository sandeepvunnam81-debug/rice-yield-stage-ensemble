r"""
appeears_ndvi.py
================
MODIS NDVI/EVI for the analysis units through NASA AppEEARS. It replaces the
NDVI part of gee_ndvi_soil.py, uses the same data and rules, and writes tables
with the same columns, so later steps work with either source.

Data (same choices as the GEE script)
  MOD13A2.061   1 km, 16-day NDVI and EVI, Feb 2000 onward; only pixels with
                pixel_reliability 0 or 1 (good / marginal) are used
  MCD12Q1.061   500 m land cover; cropland = IGBP class 12 or 14 (most frequent
                class 2001-2022), used as a static mask

Commands, run in order from C:\RiceYield
  python appeears_ndvi.py submit     sends one request to AppEEARS (asks for your Earthdata login)
  python appeears_ndvi.py status     shows whether it has finished (usually a few hours)
  python appeears_ndvi.py download   downloads the NetCDF files into appeears_raw\
  python appeears_ndvi.py combine    builds the tables in ndvi_out\

Outputs of 'combine' (folder ndvi_out\)
  ndvi_16day_units.csv     unit x MODIS composite: NDVI, EVI, valid pixel count, low_coverage flag
  ndvi_dekadal_units.csv   NDVI/EVI interpolated to the 36 dekads per year used in
                           weather_dekadal_units.csv (joins on unit_code, year, dekad)
  cropland_mask_units.csv  cropland pixels and cropland share per unit

Setup:  pip install requests pandas numpy xarray netCDF4 rasterio geopandas
Your password is never stored. The username can be set once with
  set EARTHDATA_USER=your_username
"""
import argparse
import getpass
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

API = "https://appeears.earthdatacloud.nasa.gov/api/"
REGION_FILE = "appeears_region.geojson"
UNITS_FILE = os.path.join("yield_out", "analysis_units.geojson")
TASK_FILE = os.path.join("appeears_raw", "task.json")
VI = "MOD13A2.061"
LC = "MCD12Q1.061"
LAYERS = [(VI, "_1_km_16_days_NDVI"), (VI, "_1_km_16_days_EVI"),
          (VI, "_1_km_16_days_pixel_reliability"), (LC, "LC_Type1")]
CROP_CLASSES = (12, 14)


# ----------------------------------------------------------------------------
def login():
    import requests
    user = os.environ.get("EARTHDATA_USER") or input("Earthdata username: ").strip()
    pw = os.environ.get("EARTHDATA_PASS") or getpass.getpass("Earthdata password (not shown, not saved): ")
    r = requests.post(API + "login", auth=(user, pw), timeout=60)
    if r.status_code != 200:
        sys.exit(f"Login failed ({r.status_code}): {r.text[:300]}")
    return {"Authorization": "Bearer " + r.json()["token"]}


def cmd_submit(a):
    import requests
    os.makedirs("appeears_raw", exist_ok=True)
    if os.path.exists(TASK_FILE) and not a.force:
        sys.exit(f"A task was already submitted ({TASK_FILE}). Use 'status', or add --force to submit again.")
    with open(REGION_FILE) as f:
        geo = json.load(f)
    geo = {"type": "FeatureCollection", "fileName": "south_india_rice_units",
           "features": [{"type": "Feature", "properties": {}, "geometry": ft["geometry"]}
                        for ft in geo["features"]]}
    task = {
        "task_type": "area",
        "task_name": "rice_yield_south_india_ndvi",
        "params": {
            "dates": [{"startDate": a.start, "endDate": a.end, "recurring": False}],
            "layers": [{"product": p, "layer": l} for p, l in LAYERS],
            "geo": geo,
            "output": {"format": {"type": "netcdf4"}, "projection": "geographic"},
        },
    }
    h = login()
    r = requests.post(API + "task", json=task, headers=h, timeout=120)
    if r.status_code not in (200, 202):
        sys.exit(f"Submit failed ({r.status_code}): {r.text[:500]}")
    info = r.json()
    with open(TASK_FILE, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Submitted. task_id = {info['task_id']}  (saved in {TASK_FILE})")
    print("AppEEARS will also e-mail you when it is done. Then run:  python appeears_ndvi.py download")


def task_id():
    if not os.path.exists(TASK_FILE):
        sys.exit("No task submitted yet. Run:  python appeears_ndvi.py submit")
    with open(TASK_FILE) as f:
        return json.load(f)["task_id"]


def cmd_status(a):
    import requests
    h = login()
    r = requests.get(API + "task/" + task_id(), headers=h, timeout=60)
    t = r.json()
    print(f"status: {t.get('status')}   created: {t.get('created')}   "
          f"size estimate: {t.get('estimate', {}).get('request_size')}")
    if t.get("status") == "error":
        print(json.dumps(t, indent=2)[:1500])


def cmd_download(a):
    import requests
    tid = task_id()
    h = login()
    t = requests.get(API + "task/" + tid, headers=h, timeout=60).json()
    if t.get("status") != "done":
        sys.exit(f"Task is '{t.get('status')}', not finished yet. Try again later.")
    files = requests.get(API + "bundle/" + tid, headers=h, timeout=60).json()["files"]
    want = [f for f in files if f["file_name"].endswith((".nc", ".csv", ".json", ".txt"))]
    total = sum(f["file_size"] for f in want) / 1e9
    print(f"{len(want)} files, {total:.2f} GB")
    for f in want:
        dest = os.path.join("appeears_raw", os.path.basename(f["file_name"]))
        if os.path.exists(dest) and os.path.getsize(dest) == f["file_size"]:
            print(f"  have  {dest}")
            continue
        for attempt in range(3):
            try:
                with requests.get(API + f"bundle/{tid}/{f['file_id']}", headers=h, stream=True,
                                  allow_redirects=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(dest + ".part", "wb") as out:
                        for chunk in r.iter_content(chunk_size=8 << 20):
                            out.write(chunk)
                os.replace(dest + ".part", dest)
                print(f"  got   {dest}  ({f['file_size'] / 1e6:.0f} MB)")
                break
            except Exception as e:  # network hiccup: retry
                print(f"  retry {dest}: {e}")
                time.sleep(10)
        else:
            sys.exit(f"Could not download {dest}; run 'download' again to resume.")
    print("Done. Now run:  python appeears_ndvi.py combine")


# ----------------------------------------------------------------------------
def open_product(prefix, raw_dir):
    import xarray as xr
    fs = sorted(glob.glob(os.path.join(raw_dir, prefix + "*.nc")))
    if not fs:
        sys.exit(f"No {prefix}*.nc file in {raw_dir}\\ - run 'download' first.")
    ds = xr.open_mfdataset(fs, combine="by_coords") if len(fs) > 1 else xr.open_dataset(fs[0])
    if ds["lat"][0] < ds["lat"][-1]:
        ds = ds.isel(lat=slice(None, None, -1))  # north-up
    return ds


def var(ds, key):
    m = [v for v in ds.data_vars if key in v]
    if not m:
        sys.exit(f"Layer containing '{key}' not found; variables are {list(ds.data_vars)}")
    return ds[m[0]]


def to_dt(index):
    if isinstance(index, pd.DatetimeIndex):
        return index
    return pd.to_datetime([t.isoformat() for t in index])


def grid_transform(ds):
    from rasterio.transform import from_origin
    lon, lat = ds["lon"].values, ds["lat"].values
    dx, dy = abs(lon[1] - lon[0]), abs(lat[0] - lat[1])
    return from_origin(lon[0] - dx / 2, lat[0] + dy / 2, dx, dy), (len(lat), len(lon))


def dekad_midpoints(years):
    rows = []
    for y in years:
        for m in range(1, 13):
            last = pd.Timestamp(year=y, month=m, day=1).days_in_month
            for k, (d0, d1) in enumerate([(1, 10), (11, 20), (21, last)], start=1):
                a0 = pd.Timestamp(year=y, month=m, day=d0)
                rows.append((y, (m - 1) * 3 + k, a0 + (pd.Timestamp(year=y, month=m, day=d1) - a0) / 2))
    return pd.DataFrame(rows, columns=["year", "dekad", "mid"])


def cmd_combine(a):
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.warp import reproject, Resampling

    os.makedirs(a.out_dir, exist_ok=True)
    vi = open_product(VI.split(".")[0], a.raw_dir)
    lc = open_product(LC.split(".")[0], a.raw_dir)
    tr_vi, shape = grid_transform(vi)
    tr_lc, shape_lc = grid_transform(lc)

    # static cropland mask: most frequent IGBP class 2001-2022, on the 1 km NDVI grid
    lct = var(lc, "LC_Type1")
    years = to_dt(lc.indexes["time"]).year
    stack = np.stack([lct.isel(time=i).values for i in range(lct.sizes["time"])
                      if 2001 <= years[i] <= 2022]).astype(float)
    stack[(stack < 1) | (stack > 17)] = np.nan
    counts = np.stack([(stack == c).sum(0) for c in range(1, 18)])
    mode = np.where(np.isnan(stack).all(0), 0, counts.argmax(0) + 1)
    crop500 = np.isin(mode, CROP_CLASSES).astype(np.float32)
    crop_frac = np.zeros(shape, np.float32)
    reproject(crop500, crop_frac, src_transform=tr_lc, src_crs="EPSG:4326",
              dst_transform=tr_vi, dst_crs="EPSG:4326", resampling=Resampling.average)
    crop = crop_frac >= 0.5

    # unit id raster on the NDVI grid
    units = gpd.read_file(a.units).to_crs(4326)
    codes = units["unit_code"].astype(str).tolist()
    uid = rasterize(((g, i + 1) for i, g in enumerate(units.geometry)), out_shape=shape,
                    transform=tr_vi, fill=0, dtype="int32")
    n_units = len(codes) + 1
    n_all = np.bincount(uid.ravel(), minlength=n_units)
    n_crop = np.bincount(uid[crop].ravel(), minlength=n_units)
    pd.DataFrame({"unit_code": codes, "pixels_1km": n_all[1:], "cropland_pixels": n_crop[1:],
                  "cropland_share": (n_crop[1:] / np.maximum(n_all[1:], 1)).round(3)}
                 ).to_csv(os.path.join(a.out_dir, "cropland_mask_units.csv"), index=False)
    few = [c for c, n in zip(codes, n_crop[1:]) if n < 20]
    if few:
        print(f"[mask] warning: units with < 20 cropland pixels: {few}")

    # per-composite zonal means over good-quality cropland pixels
    nd, ev, qa = var(vi, "NDVI"), var(vi, "EVI"), var(vi, "pixel_reliability")
    dates = to_dt(vi.indexes["time"])
    zone = np.where(crop, uid, 0).ravel()
    rows = []
    for i, d in enumerate(dates):
        n = nd.isel(time=i).values.ravel().astype(float)
        e = ev.isel(time=i).values.ravel().astype(float)
        q = qa.isel(time=i).values.ravel()
        if np.nanmax(np.abs(n)) > 2:  # values not yet scaled
            n, e = n * 1e-4, e * 1e-4
        ok = (zone > 0) & np.isfinite(n) & np.isfinite(e) & (q >= 0) & (q <= 1) \
            & (n >= -0.2) & (n <= 1) & (e >= -0.2) & (e <= 1)
        cnt = np.bincount(zone[ok], minlength=n_units)
        sn = np.bincount(zone[ok], weights=n[ok], minlength=n_units)
        se = np.bincount(zone[ok], weights=e[ok], minlength=n_units)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows.append(pd.DataFrame({"unit_code": codes, "date": d, "ndvi": sn[1:] / cnt[1:],
                                      "evi": se[1:] / cnt[1:], "n_pixels": cnt[1:]}))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(dates)} composites")
    v = pd.concat(rows, ignore_index=True)
    v["mid"] = v["date"] + pd.Timedelta(days=8)  # composite date = start of 16-day window
    v = v.sort_values(["unit_code", "date"])
    pix_med = v.groupby("unit_code")["n_pixels"].transform("median")
    v["low_coverage"] = v["n_pixels"] < 0.2 * pix_med  # cloudy monsoon composites
    v.loc[v["low_coverage"], ["ndvi", "evi"]] = np.nan
    v[["ndvi", "evi"]] = v[["ndvi", "evi"]].round(4)
    v[["unit_code", "date", "ndvi", "evi", "n_pixels", "low_coverage"]].to_csv(
        os.path.join(a.out_dir, "ndvi_16day_units.csv"), index=False)

    dk = dekad_midpoints(range(dates.year.min(), dates.year.max() + 1))
    td = dk["mid"].values.astype("datetime64[D]").astype(float)
    out = []
    for u, x in v.groupby("unit_code"):
        x = x.dropna(subset=["ndvi"])
        if len(x) < 10:
            continue
        t = x["mid"].values.astype("datetime64[D]").astype(float)
        ndi = np.interp(td, t, x["ndvi"].values, left=np.nan, right=np.nan)
        evi = np.interp(td, t, x["evi"].values, left=np.nan, right=np.nan)
        idx = np.searchsorted(t, td).clip(1, len(t) - 1)
        gap = np.minimum(np.abs(td - t[idx - 1]), np.abs(t[idx] - td))
        out.append(pd.DataFrame({"unit_code": u, "year": dk["year"], "dekad": dk["dekad"],
                                 "ndvi": ndi.round(4), "evi": evi.round(4),
                                 "days_to_obs": gap.astype(int)}))
    dek = pd.concat(out, ignore_index=True)
    dek.loc[dek["days_to_obs"] > 40, ["ndvi", "evi"]] = np.nan
    dek.to_csv(os.path.join(a.out_dir, "ndvi_dekadal_units.csv"), index=False)
    print(f"[ndvi] {v['unit_code'].nunique()} units, {len(dates)} composites "
          f"({v['low_coverage'].mean():.1%} unit-composites masked for low coverage); "
          f"{len(dek):,} unit-dekads, {dek['ndvi'].isna().mean():.1%} missing")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["submit", "status", "download", "combine"])
    ap.add_argument("--start", default="02-18-2000", help="MM-DD-YYYY")
    ap.add_argument("--end", default="06-30-2023", help="MM-DD-YYYY (dry season of 2022 ends Apr 2023)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--units", default=UNITS_FILE)
    ap.add_argument("--raw-dir", default="appeears_raw")
    ap.add_argument("--out-dir", default="ndvi_out")
    a = ap.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "download": cmd_download, "combine": cmd_combine}[a.command](a)


if __name__ == "__main__":
    main()

"""
build_yield_table.py
====================
Clean DES rice yield data and put it on the analysis units used for weather
(2001 Census districts), with harmonised seasons.

Inputs (all in the same folder by default)
  des_rice_south_india_1997_2022_raw.csv   raw DES area/production/yield
  district_mapping_des_to_2001.csv         DES district -> 2001 district
  south_india_districts_2001.geojson       2001 district boundaries
  weather_out/weather_dekadal.csv          (optional) output of build_imd_weather.py

Outputs (in --out-dir, default yield_out)
  yield_clean.csv              one row per unit x season x crop year (model target)
  yield_dropped_log.csv        every record removed, with the reason
  yield_coverage.csv           years available per unit x season
  analysis_units.geojson       unit boundaries (Ariyalur merged into Perambalur)
  weather_dekadal_units.csv    weather averaged to the same units (if --weather given)

Seasons (decided for the paper)
  Andhra Pradesh, Telangana : Kharif -> wet,  Rabi -> dry
  Karnataka                 : Kharif -> wet,  Rabi + Summer -> dry
  Kerala                    : Autumn (Virippu) + Winter (Mundakan) -> wet,  Summer (Puncha) -> dry
  Tamil Nadu, Puducherry    : all seasons summed -> annual
                              (DES reports only whole-year totals for TN before 2017-18)

Crop year: DES year 2000 means 2000-01 (kharif Jun-Nov 2000, rabi Nov 2000-Apr 2001).

Usage
  python build_yield_table.py --weather weather_out/weather_dekadal.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

SEASON_MAP = {
    "Andhra Pradesh": {"Kharif": "wet", "Rabi": "dry"},
    "Telangana": {"Kharif": "wet", "Rabi": "dry"},
    "Karnataka": {"Kharif": "wet", "Rabi": "dry", "Summer": "dry"},
    "Kerala": {"Autumn": "wet", "Winter": "wet", "Summer": "dry"},
    "Tamil Nadu": {s: "annual" for s in ["Kharif", "Rabi", "Autumn", "Winter", "Summer", "Whole Year"]},
    "Puducherry": {s: "annual" for s in ["Kharif", "Rabi", "Autumn", "Winter", "Summer", "Whole Year"]},
}
MERGE_UNITS = {"3317": "3316"}          # 2001 Ariyalur -> Perambalur analysis unit
ROW_YIELD_MIN, ROW_YIELD_MAX = 0.3, 7.0  # t/ha, plausible range for milled rice
ROBUST_Z = 4.0                           # flag threshold (MAD z on detrended log yield); flagged rows are KEPT
AREA_FRAC = 0.10                         # drop unit-season-years whose area < 10% of the unit median


def load(raw, mapping):
    d = pd.read_csv(raw)
    m = pd.read_csv(mapping, dtype={"dist_code_2001": str})
    d = d.merge(m[["state", "des_district", "unit_2001", "dist_code_2001", "relation"]],
                left_on=["state", "district"], right_on=["state", "des_district"], how="left")
    miss = d[d["unit_2001"].isna()][["state", "district"]].drop_duplicates()
    if len(miss):
        sys.exit(f"Unmapped DES districts, add them to the mapping file:\n{miss.to_string(index=False)}")
    d["unit_code"] = d["dist_code_2001"].replace(MERGE_UNITS)
    d["season_h"] = [SEASON_MAP[s].get(x) for s, x in zip(d["state"], d["season"])]
    if d["season_h"].isna().any():
        bad = d[d["season_h"].isna()][["state", "season"]].drop_duplicates()
        sys.exit(f"Season not in SEASON_MAP:\n{bad}")
    return d


def clean_rows(d, log):
    keep = pd.Series(True, index=d.index)
    reasons = [
        (d["relation"] == "drop", "district dropped (no rice / short series)"),
        (d["area_ha"].isna() | (d["area_ha"] <= 0), "area missing or zero"),
        (d["prod_t"].isna() | (d["prod_t"] <= 0), "production missing or zero"),
    ]
    y = d["prod_t"] / d["area_ha"]
    reasons.append((((y < ROW_YIELD_MIN) | (y > ROW_YIELD_MAX)) & d["prod_t"].gt(0),
                    f"yield outside {ROW_YIELD_MIN}-{ROW_YIELD_MAX} t/ha"))
    for mask, why in reasons:
        hit = mask & keep
        if hit.any():
            log.append(d.loc[hit].assign(level="des_row", reason=why))
        keep &= ~mask
    # a unit-season-year with a removed component (other than whole dropped districts) is incomplete
    bad_comp = d.loc[~keep & (d["relation"] != "drop"), ["unit_code", "season_h", "year"]].drop_duplicates()
    return d[keep], bad_comp


def aggregate(d, bad_comp, units, log):
    g = (d.groupby(["unit_code", "season_h", "year"])
           .agg(area_ha=("area_ha", "sum"), prod_t=("prod_t", "sum"),
                n_des_districts=("district", "nunique"),
                des_districts=("district", lambda s: "; ".join(sorted(set(s)))),
                des_seasons=("season", lambda s: "; ".join(sorted(set(s)))))
           .reset_index())
    # TN must not mix the pre-2017 'Kharif = whole year' rows with later seasonal rows in one year
    g["yield_t_ha"] = g["prod_t"] / g["area_ha"]
    inc = g.merge(bad_comp.assign(_bad=1), on=["unit_code", "season_h", "year"], how="left")["_bad"].eq(1)
    if inc.any():
        log.append(g[inc.values].assign(level="unit", reason="a component DES row was removed (incomplete total)"))
    g = g[~inc.values].copy()
    g = g.merge(units, on="unit_code", how="left")
    return g


def robust_outliers(g, log):
    """Flag unusual yields (kept: droughts and cyclones are real signal) and drop
    records whose area collapses below AREA_FRAC of the unit-season median,
    which indicates an incomplete DES record rather than a real harvest."""
    out = []
    for (u, s), x in g.groupby(["unit_code", "season_h"]):
        x = x.sort_values("year").copy()
        ly = np.log(x["yield_t_ha"])
        if len(x) >= 6:
            b = np.polyfit(x["year"], ly, 1)
            r = ly - np.polyval(b, x["year"])
            mad = np.median(np.abs(r - np.median(r))) * 1.4826
            z = (r - np.median(r)) / mad if mad > 0 else r * 0
        else:
            z = pd.Series(0.0, index=x.index)
        x["robust_z"] = np.round(z, 2)
        x["area_ratio"] = (x["area_ha"] / x["area_ha"].median()).round(3)
        out.append(x)
    g = pd.concat(out)
    g["yield_flag"] = np.where(g["robust_z"].abs() > ROBUST_Z, "unusual_yield", "")
    bad = g["area_ratio"] < AREA_FRAC
    if bad.any():
        log.append(g[bad].assign(level="unit", reason=f"area < {AREA_FRAC:.0%} of unit-season median (incomplete record)"))
    return g[~bad]


def coverage_filter(g, start, end, min_area, min_years, log):
    g = g[(g["year"] >= start) & (g["year"] <= end)].copy()
    stats = g.groupby(["unit_code", "season_h"]).agg(n_years=("year", "nunique"),
                                                     median_area_ha=("area_ha", "median")).reset_index()
    ok = stats[(stats["median_area_ha"] >= min_area) & (stats["n_years"] >= min_years)]
    m = g.merge(ok[["unit_code", "season_h"]].assign(_ok=1), on=["unit_code", "season_h"], how="left")["_ok"].eq(1).values
    if (~m).any():
        log.append(g[~m].assign(level="unit_season",
                                reason=f"median area < {min_area} ha or fewer than {min_years} years"))
    return g[m], stats


def build_units(geojson):
    import geopandas as gpd
    b = gpd.read_file(geojson)
    b["dist_code"] = b["dist_code"].astype(str)
    b["unit_code"] = b["dist_code"].replace(MERGE_UNITS)
    b["area_km2"] = b.to_crs("+proj=aea +lat_1=12 +lat_2=28 +lat_0=20 +lon_0=78 +datum=WGS84").area / 1e6
    parts = b[["dist_code", "unit_code", "area_km2"]].copy()
    u = b.dissolve(by="unit_code", aggfunc={"state": "first", "current_state": "first", "area_km2": "sum"}).reset_index()
    names = b[b["dist_code"] == b["unit_code"]].set_index("unit_code")["district"]
    u["unit_name"] = u["unit_code"].map(names)
    u.loc[u["unit_code"] == "3316", "unit_name"] = "Perambalur (incl. Ariyalur)"
    return u, parts


def weather_to_units(path, parts, out_path):
    w = pd.read_csv(path, dtype={"dist_code": str})
    w = w.merge(parts, on="dist_code", how="inner")
    keys = ["unit_code", "year", "dekad"]
    num = [c for c in w.columns if c not in keys + ["state", "district", "dist_code", "current_state",
                                                    "district_id", "start_date", "area_km2"]
           and pd.api.types.is_numeric_dtype(w[c])]
    w[num] = w[num].multiply(w["area_km2"], axis=0)
    agg = w.groupby(keys)[num + ["area_km2"]].sum()
    agg[num] = agg[num].div(agg["area_km2"], axis=0)
    agg = agg.drop(columns="area_km2").reset_index()
    sd = w.groupby(keys)["start_date"].first().reset_index()
    agg = agg.merge(sd, on=keys)
    agg.to_csv(out_path, index=False)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="des_rice_south_india_1997_2022_raw.csv")
    ap.add_argument("--mapping", default="district_mapping_des_to_2001.csv")
    ap.add_argument("--boundaries", default="south_india_districts_2001.geojson")
    ap.add_argument("--weather", default=None, help="weather_dekadal.csv from build_imd_weather.py")
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2022)
    ap.add_argument("--min-area", type=float, default=1000, help="min median rice area (ha) per unit-season")
    ap.add_argument("--min-years", type=int, default=15)
    ap.add_argument("--out-dir", default="yield_out")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    units, parts = build_units(a.boundaries)
    log = []
    d = load(a.raw, a.mapping)
    d, bad_comp = clean_rows(d, log)
    g = aggregate(d, bad_comp, units[["unit_code", "unit_name", "state", "current_state"]], log)
    g = robust_outliers(g, log)
    g, stats = coverage_filter(g, a.start, a.end, a.min_area, a.min_years, log)

    g["year_label"] = g["year"].astype(str) + "-" + (g["year"] + 1).astype(str).str[2:]
    g = g.rename(columns={"season_h": "season", "state": "state_2001"})
    cols = ["unit_code", "unit_name", "state_2001", "current_state", "season", "year", "year_label",
            "area_ha", "prod_t", "yield_t_ha", "n_des_districts", "des_districts", "des_seasons", "robust_z", "area_ratio", "yield_flag"]
    g = g[cols].sort_values(["current_state", "unit_name", "season", "year"])
    g["yield_t_ha"] = g["yield_t_ha"].round(3)
    g.to_csv(os.path.join(a.out_dir, "yield_clean.csv"), index=False)

    lg = pd.concat(log, ignore_index=True) if log else pd.DataFrame()
    keepc = [c for c in ["level", "reason", "state", "district", "unit_code", "season", "season_h", "year",
                         "area_ha", "prod_t", "yield_t_ha", "robust_z", "area_ratio"] if c in lg.columns]
    lg[keepc].to_csv(os.path.join(a.out_dir, "yield_dropped_log.csv"), index=False)

    cov = g.groupby(["current_state", "unit_name", "season"]).agg(
        n_years=("year", "nunique"), first=("year", "min"), last=("year", "max"),
        mean_area_ha=("area_ha", "mean"), mean_yield=("yield_t_ha", "mean")).round(2).reset_index()
    cov.to_csv(os.path.join(a.out_dir, "yield_coverage.csv"), index=False)
    units.to_file(os.path.join(a.out_dir, "analysis_units.geojson"), driver="GeoJSON")

    print(f"[yield] {len(g):,} unit-season-years, {g['unit_code'].nunique()} units, "
          f"{g.groupby(['unit_code','season']).ngroups} unit-seasons, years {g.year.min()}-{g.year.max()}")
    print(g.groupby(["current_state", "season"]).agg(units=("unit_code", "nunique"), rows=("year", "size")).to_string())
    print(f"[log] {len(lg)} records dropped:")
    if len(lg):
        print(lg.groupby(["level", "reason"]).size().to_string())

    if a.weather:
        w = weather_to_units(a.weather, parts, os.path.join(a.out_dir, "weather_dekadal_units.csv"))
        print(f"[weather] {len(w):,} unit-dekad rows for {w['unit_code'].nunique()} units")


if __name__ == "__main__":
    main()

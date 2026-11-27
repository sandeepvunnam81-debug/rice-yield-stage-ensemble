r"""
make_figures.py - paper figures (300 dpi PNG + PDF) from the saved results.

Run from C:\RiceYield:   python make_figures.py
Writes figures\Fig1_... to Fig9_... (PNG 300 dpi and vector PDF).

Needs: pandas numpy matplotlib geopandas rasterio
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

# ---- reference palette (validated categorical order, light mode) ------------
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STAGE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # ordinal, steps 250-650
NEG, POS, MID = "#e34948", "#2a78d6", "#f0efec"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "ps.fonttype": 42, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 600, "savefig.bbox": "tight"})

STATE_ORDER = ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala"]
SHORT = {"Andhra Pradesh": "AP", "Telangana": "TG", "Karnataka": "KA", "Kerala": "KL",
         "Tamil Nadu": "TN", "Puducherry": "PY"}


def save(fig, out, name):
    """Earth Science Informatics rules: no titles inside figures (captions go in the text),
    panels labelled (a), (b); EPS (vector) + 600-dpi TIFF named Fig1.eps, Fig1.tif, ...
    A PNG preview is also written."""
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
    axes = [a for a in fig.axes if a.get_visible() and a.axison]
    multi = len(axes) > 1
    for i, ax in enumerate(axes):
        if multi:
            ax.set_title(f"({'abcdefgh'[i]})", loc="left", fontsize=10, fontweight="bold")
    short = name.split("_")[0]  # Fig1
    fig.savefig(out / f"{short}.eps", format="eps", dpi=300)  # raster parts at 300 dpi
    fig.savefig(out / f"{short}.tif", dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", short, name)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


# ---------------------------------------------------------------------------
def _scalebar(ax, x0, y0, km, lat):
    deg = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([x0, x0 + deg], [y0, y0], color=INK, lw=2.2, solid_capstyle="butt", zorder=6)
    for xx in (x0, x0 + deg):
        ax.plot([xx, xx], [y0 - 0.04 * km / 100, y0 + 0.04 * km / 100], color=INK, lw=1, zorder=6)
    ax.text(x0 + deg / 2, y0 + 0.07 * max(km, 50) / 100, f"{km} km", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=6)


def _north(ax, x, y, h):
    ax.annotate("", xy=(x, y - 0.25 * h), xytext=(x, y - h), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4), zorder=6)
    ax.text(x, y - 0.2 * h, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK, zorder=6)


def fig1_map(root, out):
    import geopandas as gpd
    import rasterio
    from matplotlib.patches import Rectangle
    units = gpd.read_file(root / "yield_out" / "analysis_units.geojson").to_crs(4326)
    states = units.dissolve("current_state").reset_index()
    with rasterio.open(root / "ndvi_out" / "rice_mask.tif") as src:
        m = src.read(1)
        b = src.bounds
    rgba = np.zeros(m.shape + (4,))
    rgba[m == 1] = matplotlib.colors.to_rgba("#d9d8d3")
    rgba[m == 2] = matplotlib.colors.to_rgba(S[0])
    ext = (b.left, b.right, b.bottom, b.top)
    zoom = (80.3, 82.4, 15.6, 17.6)  # Godavari-Krishna delta, Andhra Pradesh
    fig, (ax, az) = plt.subplots(1, 2, figsize=(11.2, 6.4), gridspec_kw={"width_ratios": [1.0, 0.95], "wspace": 0.18})
    for a in (ax, az):
        a.imshow(rgba, extent=ext, interpolation="nearest", zorder=1)
        units.boundary.plot(ax=a, color="#8a8984", linewidth=0.35 if a is ax else 0.8, zorder=2)
        states.boundary.plot(ax=a, color=INK2, linewidth=0.8 if a is ax else 1.4, zorder=3)
        a.set_aspect("equal")
    ax.set_ylabel("Latitude (°N)")
    main = states["current_state"].isin(STATE_ORDER)
    for _, r in states.iterrows():
        if r["current_state"] == "Puducherry":
            continue
        p = r.geometry.representative_point()
        ax.annotate(r["current_state"], (p.x, p.y), ha="center", fontsize=8.5, color=INK,
                    fontweight="normal",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=4)
    x0, y0, x1, y1 = units.total_bounds
    ax.set_xlim(x0 - 0.3, x1 + 0.3)
    ax.set_ylim(y0 - 0.3, y1 + 0.3)
    ax.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False, ec=INK, lw=1.3, zorder=5))
    ax.text(zoom[0], zoom[3] + 0.08, "(b)", fontsize=8.5, fontweight="bold", va="bottom", zorder=5)
    for xy in [(79.8, 11.93), (79.83, 10.92)]:
        ax.annotate("Puducherry", xy=xy, xytext=(81.0, 11.4), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), zorder=5)
    _scalebar(ax, x0 + 0.2, y0 + 0.25, 200, (y0 + y1) / 2)
    _north(ax, x1 - 0.2, y1 - 0.1, 0.9)
    ax.legend(handles=[Patch(color=S[0], label="Rice-phenology proxy mask"),
                       Patch(color="#d9d8d3", label="Other cropland (MCD12Q1)")],
              loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="none")
    az.set_ylabel("Latitude (°N)")
    az.set_xlim(zoom[0], zoom[1])
    az.set_ylim(zoom[2], zoom[3])
    _scalebar(az, zoom[0] + 0.1, zoom[2] + 0.12, 50, (zoom[2] + zoom[3]) / 2)
    _north(az, zoom[1] - 0.12, zoom[3] - 0.08, 0.28)
    for a in (ax, az):
        a.set_xlabel("Longitude (°E)")
    az.set_ylabel("Latitude (°N)")
    save(fig, out, "Fig1_study_area_rice_mask")


def fig2_calendar(root, out):
    cal = pd.read_csv(root / "stage_calendar.csv")
    rows = [("AP, TG, KA wet", "Andhra Pradesh", "wet"), ("Kerala wet (Mundakan)", "Kerala", "wet"),
            ("AP, TG, KA, KL dry", "Andhra Pradesh", "dry"), ("TN, PY annual (Samba)", "Tamil Nadu", "annual")]
    names = ["Pre-season", "Establishment", "Vegetative", "Reproductive", "Grain filling"]
    keys = ["pre", "est", "veg", "rep", "gf"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, (lab, st, se) in enumerate(rows):
        r = cal[(cal.current_state == st) & (cal.season == se)].iloc[0]
        starts = [r[f"{k}_start"] for k in keys] + [r["gf_end"] + 1]
        for j in range(5):
            x0, x1 = starts[j] - 1, starts[j + 1] - 1  # dekads from 1 Jan
            ax.barh(i, (x1 - x0) - 0.15, left=x0, height=0.62, color=STAGE_RAMP[j], edgecolor="white", lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] * 2
    ax.set_xticks(np.arange(12, 48, 3), months[4:16], fontsize=8)
    ax.set_xlim(12, 47)
    for x in np.arange(12, 48, 3):
        ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    ax.axvline(36, color=MUTED, lw=1, ls="--", zorder=0)
    ax.text(36.3, -0.62, "next year →", fontsize=7.5, color=INK2, va="center")
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(STAGE_RAMP, names)], ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    ax.set_title("Growth-stage windows by state-season (dekads)", loc="left")
    save(fig, out, "FigS1_stage_calendar")


def fig3_framework(out):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec=MUTED, bold=False, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))

    box(1, 44, 21, 12, "IMD rainfall,\nTmax, Tmin\n(daily, district)", fs=7.5)
    box(1, 27, 21, 12, "MODIS NDVI / EVI\n(rice-phenology\nproxy mask)", fs=7.5)
    box(1, 8, 21, 12, "DES yield history\n2000 to T-1", fs=7.5)
    box(27, 36, 18, 16, "Stage windows\n(5 stages per\nstate-season)", fc="#cde2fb", ec=S[0])
    box(27, 8, 18, 12, "Linear trend per\nunit-season", fc=MID)
    box(52, 45, 20, 11, "Expert 2: CNN-LSTM\n16 dekads × 22 channels\n+ stage embedding", fs=7.2, fc="#ffffff", ec=S[0])
    box(52, 30, 20, 11, "Expert 1: LightGBM\n80 stage aggregates\n+ 4 season features", fc="#ffffff", ec=S[0])
    box(52, 8, 20, 12, "Expert 0: trend\n(residual = 0)", fc="#ffffff", ec=MUTED)
    box(79, 30, 19, 14, "Gating network\nsoftmax weights\n(state-season, stage\nanomalies, expert\npredictions)", fc="#cde2fb", ec=S[0])
    box(79, 6, 19, 14, "Yield estimate:\ntrend + weighted\nresiduals", fc=MID, bold=True)
    arrow(22, 50, 27, 46); arrow(22, 33, 27, 41); arrow(22, 14, 27, 14)
    arrow(45, 47, 52, 50); arrow(45, 41, 52, 36)
    arrow(45, 14, 52, 14)
    arrow(72, 50, 79, 40); arrow(72, 35, 79, 36); arrow(72, 14, 79, 32)
    arrow(88.5, 30, 88.5, 20)
    ax.text(36, 3, "residual target: y - trend", ha="center", fontsize=7.5, color=INK2)
    ax.text(88.5, 1.2, "alternatives: mean, static,\nper state-season weights", ha="center", fontsize=6.8, color=INK2)
    ax.text(62, 3, "out-of-fold predictions\n(T-5 ... T-1) train the gate", ha="center", fontsize=7.5, color=INK2)
    ax.set_title("Stage-aware ensemble: three experts combined by a gating network", loc="left")
    save(fig, out, "Fig2_framework")


def figS2_periods(out):
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(-2.2, 23.2); ax.set_ylim(-1.2, 9.6); ax.axis("off")
    for yr in range(0, 23):
        ax.text(yr + 0.5, 9.3, f"{yr:02d}", ha="center", fontsize=8, color=INK2)
    ax.text(-0.3, 9.3, "Year", ha="right", fontsize=8, color=INK2)
    def bar(x0, x1, y, c, txt=None):
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.6, color=c, lw=0))
        if txt:
            ax.text(x0 + 0.15, y + 0.3, txt, va="center", fontsize=8, color="white")
    ax.text(0, 8.5, "(a) Fixed proxy mask, used in every fold", fontsize=9, fontweight="bold", color=INK)
    bar(0, 13, 7.6, S[0], "Mask: NDVI and land cover 2001-12, DES area 2000-12")
    bar(13, 23, 7.6, S[1], "Test years 2013-2022")
    ax.text(0, 6.7, "(b) Rolling proxy masks, one per test year (three of ten shown)", fontsize=9, fontweight="bold", color=INK)
    for k, last in enumerate([2012, 2016, 2021]):
        y = 5.8 - 0.8 * k
        bar(0, last - 1999, y, S[0], f"Mask from data up to {last}")
        bar(last - 1999, last - 1998, y, S[1])
    ax.text(0, 2.9, "(c) Model fitting in the fold for test year T (example T = 2017)", fontsize=9, fontweight="bold", color=INK)
    bar(0, 16, 2.0, "#4a5466", "Trend, scaling, flagging and model fitting")
    bar(16, 17, 2.0, "#97a3b6")
    bar(17, 18, 2.0, S[1], "T")
    ax.text(16.5, 1.85, "early stopping", ha="center", va="top", fontsize=7.5, color=INK2)
    for x, c, t in [(0, S[0], "data used to build the proxy mask"), (7.6, S[1], "test year"), (11.2, "#4a5466", "training years"), (15.6, "#97a3b6", "early-stopping year")]:
        ax.add_patch(Rectangle((x, -0.9), 0.6, 0.45, color=c, lw=0))
        ax.text(x + 0.8, -0.67, t, va="center", fontsize=8, color=INK)
    fig.savefig(out / "FigS2.eps", format="eps", dpi=300, bbox_inches="tight")
    fig.savefig(out / "FigS2.tif", dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, bbox_inches="tight")
    fig.savefig(out / "FigS2_mask_periods.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_mask(root, out):
    m = pd.read_csv(root / "ndvi_out" / "rice_mask_units.csv")
    y = pd.read_csv(root / "yield_out" / "yield_clean.csv")
    des = (y[(y.year >= 2013) & (y.year <= 2022)].groupby(["unit_code", "year"]).area_ha.sum()
           .groupby("unit_code").mean() / 100.0)          # test-period area, not used to build the mask
    m["des_rice_area_km2"] = m.unit_code.map(des)
    m = m.dropna(subset=["des_rice_area_km2"])
    m = m[m.cropland_pixels > 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, col, title in [(axes[0], "cropland_km2", "MODIS cropland (MCD12Q1)"),
                           (axes[1], "rice_km2", "Rice-phenology proxy mask")]:
        x, y = m[col].clip(lower=1), m["des_rice_area_km2"]
        r = np.corrcoef(m[col], m["des_rice_area_km2"])[0, 1]
        fb = (m["source"] != "rice").to_numpy() if col == "rice_km2" else np.zeros(len(m), bool)
        ax.scatter(x[~fb], y[~fb], s=22, color=S[0], edgecolor="white", lw=0.6, zorder=3,
                   label="Proxy mask used")
        if fb.any():
            ax.scatter(x[fb], y[fb], s=22, facecolor="white", edgecolor=S[0], lw=1.2, zorder=3,
                       label="Cropland fallback (< 20 rice pixels)")
            ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.text(0.03, 0.97, f"{title}\nPearson r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK)
        ax.set_xlabel("Mask area (km², 1 km pixels)")
        ax.grid(color=GRID, lw=0.6, which="major")
    axes[0].set_ylabel("DES rice area, mean 2013-2022 (km²)")
    save(fig, out, "Fig5_rice_mask_validation")


def bootstrap_skill(P, models, ref="E0_trend", n=2000, seed=20261123):
    """Skill with 95% year-block bootstrap interval; one fixed set of year resamples
    (default_rng(20261123).integers(0, 10, (2000, 10)) over the sorted test years), as in the tables."""
    yrs = np.sort(P.year.unique())
    draws = np.random.default_rng(seed).integers(0, len(yrs), size=(n, len(yrs)))
    cnt = np.array([(P.year == y).sum() for y in yrs])
    sse = {m: np.array([((P[P.year == y][m] - P[P.year == y].yield_t_ha) ** 2).sum() for y in yrs]) for m in models + [ref]}
    base_b = np.sqrt(sse[ref][draws].sum(1) / cnt[draws].sum(1))
    base = rmse(P[ref] - P.yield_t_ha)
    out = {}
    for m in models:
        b = 100 * (1 - np.sqrt(sse[m][draws].sum(1) / cnt[draws].sum(1)) / base_b)
        out[m] = (100 * (1 - rmse(P[m] - P.yield_t_ha) / base), *np.percentile(b, [2.5, 97.5]))
    return out

def _merge_preds(root, g, b):
    G = pd.read_csv(root / g / "predictions.csv")
    B = pd.read_csv(root / b / "predictions.csv")
    return G.merge(B[["row_id", "B0_persistence", "B3_ridge_stage", "B6_ridge_ndvi_stage"]], on="row_id")


def fig5_skill(root, out, ax=None):
    P = _merge_preds(root, "model_out_gated_rice", "model_out_main_rice")
    A = _merge_preds(root, "model_out_gated_all6", "model_out_base_all6")
    models = {"B3_ridge_stage": "Ridge, stage weather", "B6_ridge_ndvi_stage": "Ridge, stage NDVI/EVI",
              "E1_lgbm": "LightGBM (Expert 1)", "E2_cnnlstm": "CNN-LSTM (Expert 2)",
              "ENS_static": "Static weights", "ENS_group": "Per state-season weights",
              "ENS_mean": "Mean ensemble", "ENS_gated": "Gated ensemble"}
    sk6 = bootstrap_skill(A, list(models))
    sk4 = bootstrap_skill(P, list(models))
    order = list(models)[::-1]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, m in enumerate(order):
        for sk, dy, col, face, lab in ((sk6, 0.17, S[0], S[0], "Six states (1,337 test cases)"),
                                       (sk4, -0.17, INK2, "white", "Four states, exploratory (1,053)")):
            v, lo, hi = sk[m]
            ax.plot([lo, hi], [i + dy, i + dy], color=col, lw=1.8, solid_capstyle="round")
            ax.plot(v, i + dy, "o", ms=6, color=col, mfc=face, mew=1.4, zorder=3, label=lab if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(order)), [models[m] for m in order])
    ax.set_xlabel("RMSE reduction against the trend (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", edgecolor="none")
    if own:
        save(fig, out, "Fig5_skill_over_trend")
    return P


def fig6_scatter(P, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw={"wspace": 0.45})
    y = P.yield_t_ha
    ax = axes[0]
    ax.scatter(P.ENS_mean, y, s=7, color=S[0], alpha=0.45, lw=0, rasterized=True)
    lim = [0.5, 6.5]
    ax.plot(lim, lim, color=MUTED, lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Predicted yield (t/ha)"); ax.set_ylabel("Observed yield (t/ha)")
    ax.text(0.04, 0.96, f"RMSE {rmse(P.ENS_mean - y):.3f} t/ha", transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_aspect("equal")
    ax = axes[1]
    obs = y - P.E0_trend
    pred = P.ENS_mean - P.E0_trend
    ax.scatter(pred, obs, s=7, color=S[0], alpha=0.45, lw=0, rasterized=True)
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
    r = np.corrcoef(pred, obs)[0, 1]
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-2, 2)
    ax.set_xlabel("Predicted departure from trend (t/ha)"); ax.set_ylabel("Observed departure from trend (t/ha)")
    ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK)
    save(fig, out, "Fig4_observed_vs_predicted")


def fig7_state(root, out):
    m = pd.read_csv(root / "model_out_gated_rice" / "metrics_by_state_season.csv")
    w = pd.read_csv(root / "model_out_gated_rice" / "gate_weights.csv")
    m = m[m.state.isin(STATE_ORDER)]
    labels, rows = [], []
    for st in STATE_ORDER:
        for se in ["wet", "dry"]:
            g = m[(m.state == st) & (m.season == se)].set_index("model")["RMSE"]
            if g.empty:
                continue
            labels.append(f"{SHORT[st]}\n{se}")
            rows.append([100 * (1 - g[k] / g["E0_trend"]) for k in ["E1_lgbm", "E2_cnnlstm", "ENS_mean", "ENS_gated"]])
    R = np.array(rows)
    names = ["LightGBM", "CNN-LSTM", "Mean", "Gated"]
    cols = [S[1], S[0], S[2], S[6]]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = np.arange(len(labels))
    wd = 0.19
    for j in range(4):
        ax.bar(x + (j - 1.5) * wd, R[:, j], width=wd - 0.03, color=cols[j], label=names[j])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("RMSE reduction against trend (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title("Skill over trend by state-season", loc="left", fontsize=9)
    ax = axes[1]
    w = w[w.current_state.isin(STATE_ORDER)]
    w["lab"] = w.current_state.map(SHORT) + "\n" + w.season
    w = w.set_index("lab").reindex(labels)
    left = np.zeros(len(w))
    for col, name, c in [("w_E0_trend", "Trend", "#c9c8c2"), ("w_E1_lgbm", "LightGBM", S[1]),
                         ("w_E2_cnnlstm", "CNN-LSTM", S[0])]:
        ax.barh(np.arange(len(w)), w[col], left=left, color=c, edgecolor="white", lw=1, height=0.7, label=name)
        left += w[col].to_numpy()
    ax.set_yticks(np.arange(len(w)), [l.replace("\n", " ") for l in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean gate weight")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title("What the gate learned", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, out, "Fig6_state_season")


def fig8_stage_corr(root, out):
    d = pd.read_csv(root / "model_in" / "stage_features.csv")
    d = d[d.yield_flag.isna() & d.current_state.isin(STATE_ORDER)].copy()
    res = []
    for _, g in d.groupby("unit_season"):
        b, a = np.polyfit(g.year, g.yield_t_ha, 1)
        res.append(g.yield_t_ha - (a + b * g.year))
    d["res"] = pd.concat(res)
    stages = ["pre", "est", "veg", "rep", "gf"]
    names = ["Pre-season", "Establishment", "Vegetative", "Reproductive", "Grain filling"]
    vars_ = [("ndvi", "NDVI", S[0]), ("evi", "EVI", S[2]), ("rain", "Rainfall", S[1]), ("tmax", "Tmax", S[6])]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    nudge = {"ndvi": -0.009, "evi": 0.009}
    for v, lab, c in vars_:
        cols = [f"{s}_{v}" for s in stages]
        an = d.groupby("unit_season")[cols].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
        r = [np.corrcoef(an[c_].fillna(0), d.res)[0, 1] for c_ in cols]
        ax.plot(range(5), r, color=c, lw=2, marker="o", ms=5, mec="white", mew=1)
        ax.text(4.12, r[-1] + nudge.get(v, 0), lab, va="center", fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(5), names)
    ax.set_xlim(-0.2, 4.7)
    ax.set_ylabel("Correlation with trend residual")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("Where in the season the signal lies (main set, pooled)", loc="left")
    save(fig, out, "Fig7_stage_correlation")


def fig9_tn(root, out):
    P = pd.read_csv(root / "model_out_gated_tnpy" / "predictions.csv")
    P = P[P.current_state == "Tamil Nadu"]
    e = (P.yield_t_ha - P.E0_trend).groupby(P.year).mean()
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar(e.index, e.values, color=[POS if v >= 0 else NEG for v in e.values], width=0.7)
    for x, v in e.items():
        ax.text(x, v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}".replace("-", "\u2212"), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(e.index)
    ax.set_ylim(-1.35, 1.25)
    ax.set_ylabel("Mean departure from trend (t/ha)")
    ax.set_title("Tamil Nadu: state-wide shifts the trend cannot follow", loc="left")
    save(fig, out, "FigS3_tamil_nadu_departures")


def fig10_early(root, out, ax=None):
    E = pd.read_csv(root / "early.csv")
    names = {"E1_lgbm": "LightGBM", "E2_cnnlstm": "CNN-LSTM", "ENS_mean": "Mean ensemble", "ENS_gated": "Gated ensemble"}
    stage_lab = {"est": "Establishment", "veg": "Vegetative", "rep": "Reproductive", "gf": "Grain filling"}
    order = ["est", "veg", "rep", "gf"]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
    off = {"E1_lgbm": -0.18, "E2_cnnlstm": -0.06, "ENS_mean": 0.06, "ENS_gated": 0.18}
    cols = {"E1_lgbm": S[1], "E2_cnnlstm": S[0], "ENS_mean": S[2], "ENS_gated": S[6]}
    for m, lab in names.items():
        d = E[E.model == m].set_index("cutoff").loc[order]
        x = np.arange(4) + off[m]
        ax.vlines(x, d.lo, d.hi, color=cols[m], lw=1.6)
        ax.plot(x, d.skill, "o-", color=cols[m], ms=5, mec="white", mew=1, lw=1.2, label=lab)
    lead = E.drop_duplicates("cutoff").set_index("cutoff").loc[order, "lead_days"]
    ax.set_xticks(range(4), [f"{stage_lab[c]}\n({int(l)} days before end\nof grain filling)" if l > 0 else f"{stage_lab[c]}\n(all stages)"
                             for c, l in zip(order, lead)], fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("RMSE reduction against trend (%)")
    ax.set_xlabel("Data available up to the end of")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=False)
    if own:
        save(fig, out, "Fig10_early_season")


def fig_skill_combined(root, out):
    """Fig. 3: (a) skill of each model over the trend; (b) skill when inputs end at each stage."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"wspace": 0.38, "width_ratios": [1.05, 1]})
    P = fig5_skill(root, out, ax=a1)
    a1.set_xlabel("RMSE reduction against the trend (%)")
    fig10_early(root, out, ax=a2)
    save(fig, out, "Fig3_skill_over_trend")
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    fig1_map(root, out)
    fig2_calendar(root, out)
    fig3_framework(out)
    fig4_mask(root, out)
    P = fig_skill_combined(root, out)
    fig6_scatter(P, out)
    fig7_state(root, out)
    fig8_stage_corr(root, out)
    fig9_tn(root, out)
    figS2_periods(out)


if __name__ == "__main__":
    main()

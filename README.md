# Growth-stage-aware ensembles for district rice yield prediction in South India

Code for the paper *"Growth-Stage-Aware Machine Learning with Rice-Masked MODIS NDVI for District-Level Rice Yield Prediction in South India"* (Vunnam Sandeep Varma et al., submitted to *Earth Science Informatics*).

The pipeline builds district-level rice yields (DES), IMD gridded weather and rice-masked MODIS NDVI for 90 Census-2001 districts (2000–2022). It then evaluates a trend model, Ridge and LightGBM baselines, a stage-aware CNN-LSTM and several ensembles, including a gating network, with a rolling-origin test (test years 2013–2022).

## Requirements

Two environments were used for the paper; their exact package versions are listed here:

| Step | Environment | Files |
|---|---|---|
| Data download, rice masks, NDVI extraction (steps 1–4) | Windows, Python 3.15.2 | `requirements_windows.txt`, `environment_windows.txt` |
| Model inputs, models, evaluation, figures (steps 5–9) | Linux, Python 3.13.18, PyTorch 2.15.0 on CPU | `requirements_models.txt`, `environment_models.txt` |

    pip install -r requirements_models.txt     # or requirements_windows.txt for steps 1-4

`requirements.txt` is a short, unpinned list that is enough to run every step. `scripts\export_environment.bat` regenerates the Windows lists.

A free NASA Earthdata account is needed for the NDVI step (https://urs.earthdata.nasa.gov).

## Input data (not included)

| File | Source |
|---|---|
| `des_rice_south_india_1997_2022_raw.csv` | District-wise rice area, production and yield, Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare (https://data.desagri.gov.in) |
| `south_india_districts_2001.geojson` | Census 2001 district boundaries for AP (incl. Telangana), Karnataka, Kerala, Tamil Nadu and Puducherry |
| IMD rainfall (0.25°) and temperature (1°) | Downloaded automatically by `build_imd_weather.py` through `imdlib` |
| MODIS MOD13A2 v061, MCD12Q1 v061 | Requested automatically from NASA AppEEARS by `appeears_ndvi.py` |

Included configuration: `district_mapping_des_to_2001.csv` (DES district → 2001 parent district), `stage_calendar.csv` (growth-stage windows per state-season, in dekads), `appeears_region.geojson` (AppEEARS request area).

The processed tables (yields, weather, NDVI, rice mask, model inputs and predictions) are archived on Zenodo: [DOI to be added].

## Run order

All commands run from this folder.

    # 1. District weather (IMD, cached in imd_raw/)
    python build_imd_weather.py --districts south_india_districts_2001.geojson --state-col <state column> --district-col <district column> --start 2000 --end 2023
    # 2. Yield table and analysis units (yield_out/)
    python build_yield_table.py --weather weather_out/weather_dekadal.csv
    # 3. MODIS NDVI/EVI and land cover from AppEEARS (ndvi_out/)
    python appeears_ndvi.py submit          # or scripts\ndvi_submit.bat on Windows
    python appeears_ndvi.py status          # repeat until the task is done (hours)
    python appeears_ndvi.py download
    python appeears_ndvi.py combine         # or scripts\ndvi_download.bat for both
    # 4. Rice-phenology mask and rice-only NDVI
    python rice_mask_ndvi.py --last-year 2012 --out-dir ndvi_out_leakfree   # leak-free mask: 2001-2012 data only
    # 4b. Rolling masks (sensitivity): one mask per test year, from data up to the year before
    python rice_mask_ndvi.py --last-years 2012-2021 --out-dir ndvi_out_rolling  # writes ndvi_out_rolling_2012 ... _2021
    # 5. Model inputs (stage features, dekadal sequences, rolling splits)
    python build_model_inputs.py --root . --ndvi ndvi_out_leakfree/ndvi_rice_dekadal_units.csv
    # 6. Baselines and experts: main set, then Tamil Nadu/Puducherry
    python run_baselines.py --root . --exclude_states "Tamil Nadu,Puducherry" --out model_out_main_rice
    python run_baselines.py --root . --exclude_states "" --only_states "Tamil Nadu,Puducherry" --out model_out_tnpy_baselines
    # 7. Ensembles and ablations
    python gated_ensemble.py --root . --out model_out_gated_rice
    python gated_ensemble.py --root . --ablation nostage --out model_out_gated_rice_nostage
    python gated_ensemble.py --root . --ablation nostage_label --out model_out_nostage_label   # stage labels removed from the CNN-LSTM only
    python gated_ensemble.py --root . --ablation nostage_agg --out model_out_nostage_agg       # whole-season aggregates in LightGBM only
    python gated_ensemble.py --root . --ablation nostage_gate --out model_out_nostage_gate     # whole-season gate inputs only
    python gated_ensemble.py --root . --asym 3 --out model_out_asym3                          # over-predictions weighted x3 in the loss
    python gated_ensemble.py --root . --exclude_states "" --only_states "Tamil Nadu,Puducherry" --out model_out_gated_tnpy
    # 7b. Early-season forecasts (data up to the end of a stage)
    python gated_ensemble.py --root . --cutoff rep --out model_out_cut_rep      # also: veg, est
    # 7c. Combined six-state run
    python gated_ensemble.py --root . --exclude_states "" --out model_out_all6
    # 7d. Rolling masks: for fold k (test year 2012+k), rebuild the model inputs (step 5) from
    #     ndvi_out_rolling_<2011+k>/ndvi_rice_dekadal_units.csv and run
    python gated_ensemble.py --root <inputs for fold k> --folds k --out out_roll
    # 8. Figures (EPS, 600-dpi TIFF and PNG in figures/)
    python make_figures.py --root .
    # 9. Evaluation: skill with year-block bootstrap, per-year skill, each year left out,
    #    error groups, and paired comparison with a variant
    python evaluate.py --pred model_out_gated_rice/predictions.csv --out eval_main
    python evaluate.py --pred model_out_gated_rice/predictions.csv --compare model_out_nostage_label/predictions.csv --out eval_nostage_label
    python complexity.py --root .     # size and run time of Ridge, LightGBM and the CNN-LSTM on the 2022 fold
    python stress_groups.py .         # bias by dry / hot / wet-grain-filling seasons and by departure from trend
    # 10. Stage-timing sensitivity: district-specific (unit_shift.csv: unit_code, season, shift_dekads) or
    #     year-specific (year_shift.csv with an extra 'year' column) window shifts
    python build_model_inputs.py --root . --ndvi ndvi_out_leakfree/ndvi_rice_dekadal_units.csv --unit_shift year_shift.csv
    # 11. Karnataka harvest alignment: windows moved earlier (kar_shift_*.csv) or truncated at the reported harvest
    python karnataka_windows.py --root .

## Which script produces which table and figure

| Paper item | Command |
|---|---|
| Table 5, Supplementary Tables S4–S6, S12 | `evaluate.py` on the gated and baseline predictions (four-state and six-state runs) |
| Table 6 | `evaluate.py --compare` with each ablation or sensitivity run (Karnataka rows: inputs from `karnataka_windows.py`) |
| Table 8 | `stress_groups.py` |
| Supplementary Tables S7–S11 | `evaluate.py` (by group) and `run_baselines.py` outputs |
| Section 6.1 cost figures | `complexity.py` |
| Figs. 1–7 and S1–S3 | `make_figures.py` |

The mask uses only NDVI, land cover and DES rice area up to --last-year, so no test-year information enters it; the thresholds are chosen by correlation with DES rice area over the same years.

Credentials are read from the `EARTHDATA_USER` and `EARTHDATA_PASS` environment variables or typed at a prompt; they are never written to disk.

The cropland-mask comparison (Table 5 of the paper) reruns steps 5–7 with `--ndvi ndvi_out/ndvi_dekadal_units.csv`.

## Main settings

* Target: departure of yield from a per-district-season linear trend fitted on training years only.
* Evaluation: expanding window; for test year T, train ≤ T−2, validate T−1. Ten folds, T = 2013–2022.
* Gate: one-hidden-layer MLP (16 tanh units, softmax over three experts) trained on inner out-of-fold predictions from T−5 … T−1; three seeds.
* Unusual yields: robust z > 4 on detrended log yield, computed in each fold from training years only (--flag_mode fold, default); flagged rows are dropped from training and all test rows are evaluated.
* Sensitivity options: --ablation {nostage,nostage_label,nostage_agg,nostage_gate}, --asym 3, --cutoff {est,veg,rep}, rolling masks (rice_mask_ndvi.py --last-years), build_model_inputs.py --ndvi none.csv (weather only) and --unit_shift (district-specific stage timing).
* Seeds: 42, 43, 44. Exact package versions are in the requirements files above.
* Uncertainty: year-block bootstrap (2,000 resamples).

## Licence and citation

MIT licence (see `LICENSE`). If you use this code, please cite the paper and the Zenodo archive (see `CITATION.cff`).

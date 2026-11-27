"""Karnataka harvest-alignment sensitivity analyses (Section 6.2, Table 6).

Writes, in the run folder given by --root:
  kar_shift_wet.csv   Karnataka wet-season windows 40 days (4 dekads) earlier
  kar_shift_both.csv  as above, plus Karnataka dry-season windows 70 days (7 dekads) earlier
  stage_calendar_kar_trunc.csv  original windows with the Karnataka wet season truncated
                                at the end of the reported harvest (dekad 30 = 21-31 Oct)

Usage (each variant in its own run folder, then gated_ensemble.py and evaluate.py --compare):
  python karnataka_windows.py --root .
  python build_model_inputs.py --root . --ndvi ndvi_out_leakfree/ndvi_rice_dekadal_units.csv --unit_shift kar_shift_wet.csv
  # truncation: copy stage_calendar_kar_trunc.csv to stage_calendar.csv in a separate run folder, then build as usual
"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
a = ap.parse_args()
root = Path(a.root)
y = pd.read_csv(root / "yield_out" / "yield_clean.csv")
k = y[y.current_state == "Karnataka"][["unit_code", "season"]].drop_duplicates()
for name, sh in [("kar_shift_wet.csv", {"wet": -4}), ("kar_shift_both.csv", {"wet": -4, "dry": -7})]:
    s = k[k.season.isin(sh)].copy()
    s["shift_dekads"] = s.season.map(sh)
    s.to_csv(root / name, index=False)
c = pd.read_csv(root / "stage_calendar.csv")
m = (c.current_state == "Karnataka") & (c.season == "wet")
c.loc[m, "gf_end"] = 30
c.loc[m, "note"] = "Truncated at end of reported harvest (31 Oct)"
c.to_csv(root / "stage_calendar_kar_trunc.csv", index=False)
print("written:", "kar_shift_wet.csv, kar_shift_both.csv, stage_calendar_kar_trunc.csv")

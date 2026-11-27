"""Evaluation of test-set predictions (Tables 7, 8, 12 and 14 of the paper).

  python evaluate.py --pred model_out_gated_rice/predictions.csv --out eval_main
  python evaluate.py --pred model_out_gated_rice/predictions.csv --compare model_out_gated_rice_nostage/predictions.csv --out eval_nostage

Writes skill.csv (skill vs trend with year-block bootstrap), per_year.csv, year_level.csv
(years better than the trend and Wilcoxon signed-rank test on annual RMSE differences),
loyo.csv (each test year left out), error_groups.csv (poorest 10%, middle 80%,
best 10% by departure from trend) and, with --compare, paired.csv
(RMSE of --pred minus RMSE of --compare, matched rows, year-block bootstrap).
"""
import argparse, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon

Y = 'yield_t_ha'
rng = np.random.default_rng(1)
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))

def skill_table(P, models, ref, B):
    yrs = np.sort(P.year.unique()); g = dict(tuple(P.groupby('year')))
    boot = {m: [] for m in models if m != ref}
    for _ in range(B):
        s = pd.concat([g[k] for k in rng.choice(yrs, len(yrs))]); t = rmse(s[Y] - s[ref])
        for m in boot: boot[m].append(100 * (1 - rmse(s[Y] - s[m]) / t))
    t = rmse(P[Y] - P[ref]); res = P[Y] - P[ref]; rows = []
    for m in models:
        e = P[Y] - P[m]
        r = dict(model=m, n=len(P), RMSE=rmse(e), MAE=float(np.mean(np.abs(e))),
                 R2=1 - np.sum(e**2) / np.sum((P[Y] - P[Y].mean())**2),
                 anomaly_R2=1 - np.sum(e**2) / np.sum((res - res.mean())**2), skill=100 * (1 - rmse(e) / t))
        if m in boot:
            v = np.array(boot[m]); r.update(lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), p_better=np.mean(v > 0))
        rows.append(r)
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True); ap.add_argument('--compare')
    ap.add_argument('--models', default='E0_trend,E1_lgbm,E2_cnnlstm,ENS_mean,ENS_static,ENS_gated')
    ap.add_argument('--ref', default='E0_trend'); ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--out', default='eval_out')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    P = pd.read_csv(a.pred); models = [m for m in a.models.split(',') if m in P.columns]
    skill_table(P, models, a.ref, a.B).round(4).to_csv(f'{a.out}/skill.csv', index=False)
    pm = [m for m in models if m != a.ref]
    py, lo = [], []
    for yr, s in P.groupby('year'):
        t = rmse(s[Y] - s[a.ref]); py.append(dict(year=yr, n=len(s), trend_RMSE=t, **{m: 100 * (1 - rmse(s[Y] - s[m]) / t) for m in pm}))
        r = P[P.year != yr]; t = rmse(r[Y] - r[a.ref]); lo.append(dict(left_out=yr, n=len(r), trend_RMSE=t, **{m: 100 * (1 - rmse(r[Y] - r[m]) / t) for m in pm}))
    pd.DataFrame(py).round(3).to_csv(f'{a.out}/per_year.csv', index=False)
    yl = []
    for m in pm:
        d = np.array([rmse(s[Y] - s[m]) - rmse(s[Y] - s[a.ref]) for _, s in P.groupby('year')])
        yl.append(dict(model=m, years_better=int((d < 0).sum()), n_years=len(d), median_annual_dRMSE=float(np.median(d)),
                       wilcoxon_p=float(wilcoxon(d).pvalue)))
    pd.DataFrame(yl).round(4).to_csv(f'{a.out}/year_level.csv', index=False)
    pd.DataFrame(lo).round(3).to_csv(f'{a.out}/loyo.csv', index=False)
    dep = P[Y] / P[a.ref] - 1; q1, q9 = dep.quantile(0.1), dep.quantile(0.9)
    grp = np.where(dep <= q1, 'poorest10', np.where(dep >= q9, 'best10', 'middle80')); rows = []
    for gname in ['poorest10', 'middle80', 'best10']:
        s = P[grp == gname]
        for m in models: rows.append(dict(group=gname, n=len(s), model=m, mean_error=float((s[Y] - s[m]).mean()), RMSE=rmse(s[Y] - s[m])))
    pd.DataFrame(rows).round(4).to_csv(f'{a.out}/error_groups.csv', index=False)
    print(f'groups: poorest <= {100*q1:.1f}% , best >= {100*q9:.1f}% of trend')
    if a.compare:
        Q = pd.read_csv(a.compare); rows = []
        for m in pm:
            if m not in Q.columns: continue
            M = P[['row_id', 'year', Y, m]].merge(Q[['row_id', m]].rename(columns={m: 'b'}), on='row_id')
            yrs = np.sort(M.year.unique()); g = dict(tuple(M.groupby('year'))); d = []
            for _ in range(a.B):
                s = pd.concat([g[k] for k in rng.choice(yrs, len(yrs))]); d.append(rmse(s[Y] - s[m]) - rmse(s[Y] - s['b']))
            d = np.array(d); rows.append(dict(model=m, RMSE_pred=rmse(M[Y] - M[m]), RMSE_compare=rmse(M[Y] - M['b']),
                 dRMSE=rmse(M[Y] - M[m]) - rmse(M[Y] - M['b']), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), pred_better=np.mean(d < 0)))
        pd.DataFrame(rows).round(5).to_csv(f'{a.out}/paired.csv', index=False)
    print('written to', a.out)

if __name__ == '__main__':
    main()

import pandas as pd, numpy as np, glob
from scipy.stats import wilcoxon
R='/home/claude/run_lf/'; Y='yield_t_ha'
rmse=lambda e: float(np.sqrt(np.mean(np.square(e))))
YEARS=np.arange(2013,2023)
DRAWS=np.random.default_rng(20261123).integers(0,10,size=(2000,10))   # one fixed set of year resamples
def stats(P):
    """per-year sums of squared error for fast bootstrap"""
    return P
def boot_rmse(P,cols):
    g={y:P[P.year==y] for y in YEARS}
    sse={c:np.array([((g[y][Y]-g[y][c])**2).sum() for y in YEARS]) for c in cols}
    n=np.array([len(g[y]) for y in YEARS])
    out={}
    for c in cols:
        out[c]=np.sqrt(sse[c][DRAWS].sum(1)/n[DRAWS].sum(1))
    return out, {c:np.array([np.sqrt(sse[c][i]/n[i]) for i in range(10)]) for c in cols}
def skill_table(P,models):
    b,ann=boot_rmse(P,['E0_trend']+models); t=rmse(P[Y]-P.E0_trend); res=P[Y]-P.E0_trend; rows={}
    for m in ['E0_trend']+models:
        e=P[Y]-P[m]; d=dict(RMSE=rmse(e),MAE=np.mean(np.abs(e)),MAPE=100*np.mean(np.abs(e)/P[Y]),R2=1-np.sum(e**2)/np.sum((P[Y]-P[Y].mean())**2),aR2=1-np.sum(e**2)/np.sum((res-res.mean())**2),sk=100*(1-rmse(e)/t))
        if m!='E0_trend':
            s=100*(1-b[m]/b['E0_trend']); dd=ann[m]-ann['E0_trend']
            d.update(lo=np.percentile(s,2.5),hi=np.percentile(s,97.5),p_boot=np.mean(s>0),yb=int((dd<0).sum()),wp=wilcoxon(dd).pvalue)
        rows[m]=d
    return rows
def paired(F,V,m):
    M=F[['row_id','year',Y,m]].merge(V[['row_id',m]].rename(columns={m:'v'}),on='row_id')
    b,ann=boot_rmse(M,[m,'v']); d=b[m]-b['v']; dd=ann[m]-ann['v']
    return dict(full=rmse(M[Y]-M[m]),var=rmse(M[Y]-M['v']),d=rmse(M[Y]-M[m])-rmse(M[Y]-M['v']),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5),pb=np.mean(d<0),yb=int((dd<0).sum()),wp=(wilcoxon(dd).pvalue if np.any(dd!=0) else np.nan))
def load(g,b=None):
    G=pd.read_csv(g)
    if b: G=G.merge(pd.read_csv(b)[['row_id','B0_persistence','B2_ridge_season','B3_ridge_stage','B4_lgbm_season','B5_lgbm_stage','B6_ridge_ndvi_stage','B7_lgbm_ndvi_stage','B8_ridge_season_ndvi','B9_lgbm_season_ndvi','B10_ridge_stage_ndvi','B11_lgbm_stage_ndvi']],on='row_id')
    return G

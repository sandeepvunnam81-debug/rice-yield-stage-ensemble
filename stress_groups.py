"""Bias and skill by stress condition (dry season, hot reproductive stage, wet grain filling) and by
departure from trend (Table 8 of the paper). Usage: python stress_groups.py <root>"""
import pandas as pd, numpy as np
import sys
R=(sys.argv[1] if len(sys.argv)>1 else '.')+'/'; Y='yield_t_ha'
rmse=lambda e: float(np.sqrt(np.mean(np.square(e))))
SF=pd.read_csv(R+'model_in/stage_features.csv')
st=['pre','est','veg','rep','gf']
SF['season_rain']=SF[[f'{s}_rain' for s in st]].sum(axis=1)
SF['rep_gf_tmax']=SF[['rep_tmax','gf_tmax']].mean(axis=1)
pre=SF[SF.year<=2012].groupby('unit_season')
for v in ['season_rain','rep_tmax','rep_heatdays','gf_rain']:
    mu=pre[v].transform('mean') if False else SF.unit_season.map(pre[v].mean()); sd=SF.unit_season.map(pre[v].std())
    SF[v+'_z']=(SF[v]-mu)/sd
G=pd.read_csv(R+'model_out_gated_rice/predictions.csv'); B=pd.read_csv(R+'model_out_main_rice/predictions.csv')
M=G.merge(B[['row_id','B6_ridge_ndvi_stage']],on='row_id').merge(SF[['row_id','season_rain_z','rep_tmax_z','rep_heatdays_z','gf_rain_z']],on='row_id')
dep=M[Y]/M.E0_trend-1; M['poor']=dep<=dep.quantile(0.1)
groups={'dry (seasonal rainfall z <= -1)':M.season_rain_z<=-1,'wet (seasonal rainfall z >= 1)':M.season_rain_z>=1,
 'hot (reproductive Tmax z >= 1)':M.rep_tmax_z>=1,'heavy grain-filling rain (z >= 1)':M.gf_rain_z>=1,
 'normal (|rain z|<1 and Tmax z<1)':(M.season_rain_z.abs()<1)&(M.rep_tmax_z<1)}
rows=[]
for g,mask in groups.items():
    s=M[mask]; t=rmse(s[Y]-s.E0_trend); r=dict(group=g,n=len(s),share_poor=100*s.poor.mean(),trend_ME=(s[Y]-s.E0_trend).mean(),trend_RMSE=t)
    for m in ['B6_ridge_ndvi_stage','E2_cnnlstm','ENS_mean']:
        r[m+'_ME']=(s[Y]-s[m]).mean(); r[m+'_skill']=100*(1-rmse(s[Y]-s[m])/t)
    rows.append(r)
T=pd.DataFrame(rows); T.to_csv('extremes.csv',index=False); print(T.round(3).to_string())
p=M[M.poor]; print('poorest 10%: share dry',(p.season_rain_z<=-1).mean(),'hot',(p.rep_tmax_z>=1).mean(),'heavy gf rain',(p.gf_rain_z>=1).mean(),'none of these',((p.season_rain_z>-1)&(p.rep_tmax_z<1)&(p.gf_rain_z<1)).mean())
print('all rows share dry',(M.season_rain_z<=-1).mean(),'hot',(M.rep_tmax_z>=1).mean(),'gf rain',(M.gf_rain_z>=1).mean())

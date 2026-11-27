"""Training/inference time and size of Ridge, LightGBM and CNN-LSTM on one fold (test 2022), one CPU thread."""
import sys, time, io, pickle, numpy as np, pandas as pd, torch
import os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_ap = argparse.ArgumentParser(); _ap.add_argument('--root', default='.'); _A = _ap.parse_args()
torch.set_num_threads(1)
import gated_ensemble as G, lightgbm as lgb
G.LGB_PARAMS['n_jobs'] = 1
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
root = os.path.join(_A.root, 'model_in') + '/'
df = pd.read_csv(root + 'stage_features.csv'); Z = np.load(root + 'sequences.npz')
keep = ~df.current_state.isin(['Tamil Nadu', 'Puducherry'])
df = df[keep].copy(); S = {'X': Z['X'][keep.to_numpy()], 'stage_id': Z['stage_id'][keep.to_numpy()]}
df['stseason'] = (df.current_state + '|' + df.season).astype('category')
fl = G.fold_flags(df, 2021)
idx_tr = ((df.year <= 2021) & ~fl).to_numpy(); idx_te = (df.year == 2022).to_numpy()
# sequence arrays are indexed by position in df; experts expect row-aligned frames
tr, te = df[idx_tr].copy(), df[idx_te].copy()
S_tr = {'X': Z['X'], 'stage_id': Z['stage_id']}
r_tr, trend_te = G.residualise(tr, te)
feats = [f"{s}_{k}" for s in G.STAGES for k in G.KEYS + G.VKEYS] + ["swm_rain", "nem_rain", "irr_proxy_ndvi", "season_ndvi_sum"]
vi = [f"{s}_{k}" for s in G.STAGES for k in G.VKEYS] + ["irr_proxy_ndvi"]
out = []
# Ridge (stage NDVI/EVI): alpha search on last training year + refit, as in the paper
t0 = time.perf_counter()
last = tr.year.max(); a_fit, a_val = tr[tr.year < last], tr[tr.year == last]
r_fit, r_val = r_tr[(tr.year < last).to_numpy()], r_tr[(tr.year == last).to_numpy()]
best = None
for alpha in [0.1, 1, 3, 10, 30, 100, 300, 1000]:
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)).fit(a_fit[vi], r_fit)
    rm = np.sqrt(np.mean((m.predict(a_val[vi]) - r_val) ** 2)); best = best or (rm, alpha); best = min(best, (rm, alpha))
m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best[1])).fit(tr[vi], r_tr)
t_train = time.perf_counter() - t0
t0 = time.perf_counter(); [m.predict(te[vi]) for _ in range(100)]; t_pred = (time.perf_counter() - t0) / 100
out.append(dict(model='Ridge, stage NDVI/EVI', parameters=len(vi) + 1, size_kB=len(pickle.dumps(m)) / 1024, train_s=t_train, predict_ms=1000 * t_pred))
# LightGBM: capture the final model
caught = {}
orig = lgb.LGBMRegressor.fit
def fit_spy(self, *a, **k):
    r = orig(self, *a, **k); caught['m'] = self; return r
lgb.LGBMRegressor.fit = fit_spy
t0 = time.perf_counter(); G.lgbm_expert(tr, r_tr, te, feats, 42); t_train = time.perf_counter() - t0
lm = caught['m']; lgb.LGBMRegressor.fit = orig
t0 = time.perf_counter(); [lm.predict(te[feats + ['stseason']]) for _ in range(20)]; t_pred = (time.perf_counter() - t0) / 20
bs = lm.booster_.model_to_string()
out.append(dict(model='LightGBM (Expert 1)', parameters=int(lm.booster_.num_trees()), size_kB=len(bs.encode()) / 1024, train_s=t_train, predict_ms=1000 * t_pred))
# CNN-LSTM: capture the model instance
holder = {}
Base = G.CNNLSTM
class Spy(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); holder['m'] = self
G.CNNLSTM = Spy
t0 = time.perf_counter(); p = G.cnnlstm_expert(tr, r_tr, te, S_tr, 42); t_train = time.perf_counter() - t0
cm = holder['m']; G.CNNLSTM = Base
it, ip = tr.row_id.to_numpy(), te.row_id.to_numpy()
t0 = time.perf_counter()
for _ in range(20):
    Xa, Xp = G.seq_inputs(Z['X'], it, ip, tr.unit_season.to_numpy(), te.unit_season.to_numpy())
    st_p = torch.tensor(np.where(Z['stage_id'][ip] < 0, 5, Z['stage_id'][ip]), dtype=torch.long)
    ss_p = torch.tensor(te.stseason.cat.codes.to_numpy(), dtype=torch.long)
    with torch.no_grad(): cm(torch.tensor(Xp), st_p, ss_p)
t_pred = (time.perf_counter() - t0) / 20
npar = sum(q.numel() for q in cm.parameters()); buf = io.BytesIO(); torch.save(cm.state_dict(), buf)
out.append(dict(model='CNN-LSTM (Expert 2)', parameters=npar, size_kB=buf.tell() / 1024, train_s=t_train, predict_ms=1000 * t_pred))
R = pd.DataFrame(out); print(R.round(3).to_string(index=False)); R.to_csv('complexity.csv', index=False)
print('train rows', len(tr), 'test rows', len(te))

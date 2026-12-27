import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf, statsmodels.api as sm
pd.set_option('display.width',200)
l=pd.read_csv('e3_leakage.csv'); print(l.groupby(['model','workflow','where'])[['auc','acc','sens','prec','mean_pred']].mean().round(3)); print(l.groupby(['model','workflow','where']).auc.std().max())
v=pd.read_csv('e2_validation.csv'); print(v.groupby(['model','split'])[['auc','mean_pred','rate','overlap']].agg(['mean']).round(4)); w=v[v.split!='later_patients'].pivot(index=['model','seed'],columns='split',values='auc'); w['d']=w.by_stay-w.by_patient; print(w.groupby('model').d.agg(['mean','std']).round(4))
print(pd.read_csv('e4_later.csv').round(3).to_string())
m=pd.read_csv('e1_multiverse.csv'); m['outcome']=m.outcome.astype(str); print(len(m),m.auc.min(),m.auc.max()); print(m.loc[[m.auc.idxmin(),m.auc.idxmax()]].T)
print(m.groupby('outcome').auc.agg(['min','median','max']).round(3)); print(m.groupby('outcome')[['rate','top10','brier']].mean().round(3))
def eta(m,cols):
    f=smf.ols('auc~'+'+'.join(f'C({c})' for c in cols),m).fit(); a=sm.stats.anova_lm(f,typ=2); t=((m.auc-m.auc.mean())**2).sum(); return (a.sum_sq/t*100).round(1)
VV=['outcome','unit','deaths','transfers','coding','model']; print(eta(m,VV)); 
for c in VV: print(m.groupby(c).auc.mean().round(4).to_dict())
e=m[m.outcome=='early_vs_rest']; print('EvR',e.auc.min(),e.auc.max(),eta(e,VV[1:])); 
g=e[e.model=='logistic']
print('prior4 all',m.prior4_or.min(),m.prior4_or.median(),m.prior4_or.max(),'lo min',m.prior4_lo.min()); print(m[m.model=='logistic'].groupby(['outcome','unit']).prior4_or.agg(['min','max']).round(2))
f=m[m.facility_or.notna()]; print('fac',f.facility_or.min(),f.facility_or.max(),f.facility_lo.min()); print(f.groupby(['outcome','coding','transfers','unit']).facility_or.mean().unstack().round(2)); print(eta(f.assign(auc=np.log(f.facility_or)),['outcome','unit','deaths','transfers','coding'])); q=m[m.model=='logistic']; print(eta(q.assign(auc=np.log(q.prior4_or)),['outcome','unit','deaths','transfers','coding']))
o=np.load('e1_oof.npz',allow_pickle=True); y=o['y']; ks=[k for k in o.files if k not in('y','code')]; n=len(y); top={k:set(np.argsort(-o[k])[:n//10]) for k in ks}
J=pd.DataFrame({a:{b:len(top[a]&top[b])/(n//10) for b in ks} for a in ks}).round(2); print(J)
print(pd.read_csv('e5_codes_first.csv').round(3).to_string()); print(pd.read_csv('e5_codes_all.csv').round(3).to_string())

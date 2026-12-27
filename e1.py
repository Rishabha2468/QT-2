import itertools,time,json,warnings; warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
import lightgbm as lgb
D=load(); rows=[]; oof={}
LR=lambda: LogisticRegression(C=1e4,solver="newton-cholesky",max_iter=100)
GB=lambda: lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=15,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=2,verbose=-1,random_state=1)
def ors(X,y,g):
    m=LR().fit(X,y); A=np.c_[np.ones(len(X)),X.values.astype(float)]; b=np.r_[m.intercept_,m.coef_[0]]; p=1/(1+np.exp(-A@b))
    H=np.linalg.pinv((A*(p*(1-p))[:,None]).T@A); s=A*(y.values-p)[:,None]; gi=pd.factorize(g)[0]; S=np.zeros((gi.max()+1,A.shape[1])); np.add.at(S,gi,s); V=H@(S.T@S)@H; se=np.sqrt(np.diag(V))
    out={}
    for nm,col in (("prior4","inp_4+"),("facility","disch_facility"),("rehab","disch_rehab")):
        if col in X: j=list(X.columns).index(col)+1; out|={f"{nm}_or":np.exp(b[j]),f"{nm}_lo":np.exp(b[j]-1.96*se[j]),f"{nm}_hi":np.exp(b[j]+1.96*se[j])}
    return out
t0=time.time()
for u,de,tr,o in itertools.product(["first","all"],["excluded","kept"],["kept","removed"],["early_vs_rest","early_vs_none","any_vs_none"]):
    d,y=outcome(cohort(D,u,de,tr),o); g=d.patient_nbr.values; F=list(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(d,y,g))
    for c in ["omitted","binary","pooled","split","raw"]:
        X=features(d,c); eff=ors(X,y,g)
        for mn,M in (("logistic",LR),("boosting",GB)):
            p=np.zeros(len(y)); 
            for a,b in F: p[b]=M().fit(X.iloc[a],y.iloc[a]).predict_proba(X.iloc[b])[:,1]
            fa=[roc_auc_score(y.iloc[b],p[b]) for _,b in F]; q=np.argsort(-p)[:len(p)//10]
            rows.append(dict(unit=u,deaths=de,transfers=tr,outcome=o,coding=c,model=mn,n=len(y),rate=y.mean(),auc=roc_auc_score(y,p),auc_sd=np.std(fa,ddof=1),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),top10=y.values[q].mean(),**(eff if mn=="logistic" else {})))
            if (u,de,tr,o)==("first","excluded","kept","early_vs_rest"): oof[f"{mn}_{c}"]=p; oof["y"]=y.values; oof["code"]=d.discharge_disposition_id.values
    pd.DataFrame(rows).to_csv("e1_multiverse.csv",index=False); np.savez("e1_oof.npz",**oof); print(u,de,tr,o,round(time.time()-t0),flush=True)
print("DONE")

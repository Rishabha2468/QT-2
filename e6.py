"""E6 who gets flagged: overlap of the top-risk tenth across discharge codings, against a same-model noise floor"""
import warnings; warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
d,y=outcome(cohort(load()),"early_vs_rest"); g=d.patient_nbr.values; C=["omitted","binary","pooled","split","raw"]; P={}
for c in C:
    X=features(d,c)
    for s in range(3):
        p=np.zeros(len(y))
        for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,y,g): p[b]=LogisticRegression(C=1e4,solver="newton-cholesky").fit(X.iloc[a],y.iloc[a]).predict_proba(X.iloc[b])[:,1]
        P[c,s]=p
k=len(y)//10; T={q:set(np.argsort(-P[q])[:k]) for q in P}; R=[]
for a in C:
    for b in C:
        o=[len(T[a,s]&T[b,t])/k for s in range(3) for t in range(3) if (s!=t)]; R.append((a,b,np.mean(o)))
r=pd.DataFrame(R,columns=["a","b","overlap"]); r.to_csv("e6_overlap.csv",index=False); print(r.pivot(index="a",columns="b",values="overlap").loc[C,C].round(3))
code=d.discharge_disposition_id.values; inp=np.isin(code,INPT); Y=y.values; S=[]
for c in C:
    p=P[c,0]; i=list(T[c,0]); S.append(dict(coding=c,auc=roc_auc_score(Y,p),auc_no_transfers=roc_auc_score(Y[~inp],p[~inp]),auc_home=roc_auc_score(Y[code==1],p[code==1]),flag_rate=Y[i].mean(),flag_transfer_share=inp[i].mean(),flag_facility_share=np.isin(code[i],INPT+[3,4,24]).mean()))
S=pd.DataFrame(S); S.to_csv("e6_who.csv",index=False); print(S.round(3).to_string(),inp.mean(),Y[inp].sum()/Y.sum())

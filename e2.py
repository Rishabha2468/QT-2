"""E2 validation design, E3 leakage from oversampling, E4 later patients, E5 rate by code"""
import time,warnings,sys; warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.metrics import roc_auc_score,accuracy_score,recall_score,precision_score,f1_score
from imblearn.over_sampling import SMOTE,RandomOverSampler
import lightgbm as lgb
D=load(); t0=time.time()
LR=lambda s=1: LogisticRegression(C=1e4,solver="newton-cholesky",max_iter=100)
GB=lambda s=1: lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=15,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=2,verbose=-1,random_state=s)
RF=lambda s=1: RandomForestClassifier(100,n_jobs=2,random_state=s)
MOD=dict(logistic=LR,boosting=GB,forest=RF)
def met(y,p,t=.5): h=p>=t; return dict(auc=roc_auc_score(y,p),acc=accuracy_score(y,h),sens=recall_score(y,h),prec=precision_score(y,h,zero_division=0),f1=f1_score(y,h),pos=y.mean())
A=cohort(D,"all"); y=(A.readmitted=="<30").astype(int); X=features(A,"split"); g=A.patient_nbr.values
# E3: a clean set of patients is set aside first; the published-style workflow runs on the rest
R=[]
for seed in range(5):
    dv,cl=next(GroupShuffleSplit(1,test_size=.2,random_state=seed).split(X,y,g)); Xd,yd,Xc,yc=X.iloc[dv],y.iloc[dv],X.iloc[cl],y.iloc[cl]
    for wf in ["none","ros_before","smote_before","ros_inside","smote_inside"]:
        S={"ros":RandomOverSampler,"smote":SMOTE}.get(wf.split("_")[0])
        if wf.endswith("before"): Xa,ya=S(random_state=seed).fit_resample(Xd,yd); a,b,ya,yb=train_test_split(Xa,ya,test_size=.2,random_state=seed,stratify=ya)
        else:
            a,b,ya,yb=train_test_split(Xd,yd,test_size=.2,random_state=seed,stratify=yd)
            if S: a,ya=S(random_state=seed).fit_resample(a,ya)
        for mn,M in MOD.items():
            m=M(seed).fit(a,ya); R.append(dict(seed=seed,workflow=wf,model=mn,where="reported",**met(yb.values,m.predict_proba(b)[:,1]))); pc=m.predict_proba(Xc)[:,1]; r=dict(seed=seed,workflow=wf,model=mn,where="new_patients",**met(yc.values,pc)); r["mean_pred"]=pc.mean(); R.append(r)
        pd.DataFrame(R).to_csv("e3_leakage.csv",index=False); print("E3",seed,wf,round(time.time()-t0),flush=True)
# E2: same stays, three ways to split
R=[]; order=np.arange(len(X)); first=A.groupby("patient_nbr").encounter_id.transform("min").values
for seed in range(10):
    for sp in ["by_stay","by_patient"]:
        a,b=(train_test_split(order,test_size=.3,random_state=seed,stratify=y) if sp=="by_stay" else next(GroupShuffleSplit(1,test_size=.3,random_state=seed).split(X,y,g)))
        for mn,M in MOD.items():
            p=M(seed).fit(X.iloc[a],y.iloc[a]).predict_proba(X.iloc[b])[:,1]; R.append(dict(seed=seed,split=sp,model=mn,auc=roc_auc_score(y.iloc[b],p),mean_pred=p.mean(),rate=y.iloc[b].mean(),overlap=np.isin(g[b],g[a]).mean()))
cut=np.quantile(first,.7); a=np.where(first<=cut)[0]; b=np.where(first>cut)[0]
for mn,M in MOD.items():
    p=M(1).fit(X.iloc[a],y.iloc[a]).predict_proba(X.iloc[b])[:,1]; R.append(dict(seed=0,split="later_patients",model=mn,auc=roc_auc_score(y.iloc[b],p),mean_pred=p.mean(),rate=y.iloc[b].mean(),overlap=0))
pd.DataFrame(R).to_csv("e2_validation.csv",index=False); print("E2",round(time.time()-t0),flush=True)
# E4: first-stay cohort in ten equal blocks of encounter number; train on blocks 1-5, test on 6-10, update the intercept with the block before
F=cohort(D,"first").reset_index(drop=True); y=(F.readmitted=="<30").astype(int).values; X=features(F,"split"); k=np.minimum(np.arange(len(F))*10//len(F),9)+1; m=LR().fit(X[k<=5],y[k<=5]); lp=m.decision_function(X); R=[]
sg=lambda z:1/(1+np.exp(-z)); rng=np.random.default_rng(1)
def shift(l,t):
    a=0
    for _ in range(50): p=sg(l+a); a+=(t.sum()-p.sum())/(p*(1-p)).sum()
    return a
for q in range(1,11):
    i=k==q; r=dict(block=q,rate=y[i].mean(),pred=sg(lp[i]).mean(),auc=roc_auc_score(y[i],lp[i]) if q>5 else np.nan,unknown_disch=F.discharge_disposition_id[i].isin([18,25,26]).mean(),n_dx=F.number_diagnoses[i].mean(),a1c_tested=F.A1Cresult[i].isin(["None"]).mul(-1).add(1).mean(),rehab=(F.discharge_disposition_id[i]==22).mean())
    if q>5: r["pred_updated"]=sg(lp[i]+shift(lp[k==q-1],y[k==q-1])).mean(); bs=[roc_auc_score(y[i][j],lp[i][j]) for j in (rng.integers(0,i.sum(),i.sum()) for _ in range(300))]; r["lo"],r["hi"]=np.percentile(bs,[2.5,97.5])
    R.append(r)
pd.DataFrame(R).to_csv("e4_later.csv",index=False)
# E5: rate by discharge code, first stays and all stays
for u in ["first","all"]:
    c=cohort(D,u); c=c.assign(y=(c.readmitted=="<30").astype(int)).groupby("discharge_disposition_id").y.agg(["size","sum","mean"]); c.to_csv(f"e5_codes_{u}.csv")
print("DONE",round(time.time()-t0))

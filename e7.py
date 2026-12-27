"""E7 coin-flip labels, E8 learning curve, E9 predictor sets, E10 follow-up list for patients sent home"""
import warnings,time; warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,StratifiedGroupKFold,GroupShuffleSplit
from sklearn.metrics import roc_auc_score,accuracy_score
from imblearn.over_sampling import SMOTE,RandomOverSampler
import lightgbm as lgb
LR=lambda s=1: LogisticRegression(C=1e4,solver="newton-cholesky"); GB=lambda s=1: lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=15,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.5,n_jobs=2,verbose=-1,random_state=s); RF=lambda s=1: RandomForestClassifier(100,n_jobs=2,random_state=s)
MOD=dict(logistic=LR,boosting=GB,forest=RF); D=load(); A=cohort(D,"all"); y=(A.readmitted=="<30").astype(int); X=features(A,"split"); g=A.patient_nbr.values; t0=time.time()
R=[]
for s in range(5):
    z=pd.Series(np.random.default_rng(100+s).permutation(y.values),index=y.index); dv,cl=next(GroupShuffleSplit(1,test_size=.2,random_state=s).split(X,z,g))
    for wf,S in (("smote_before",SMOTE),("ros_before",RandomOverSampler),("smote_inside",SMOTE)):
        if wf=="smote_inside": a,b,ya,yb=train_test_split(X.iloc[dv],z.iloc[dv],test_size=.2,random_state=s,stratify=z.iloc[dv]); a,ya=S(random_state=s).fit_resample(a,ya)
        else: Xa,ya=S(random_state=s).fit_resample(X.iloc[dv],z.iloc[dv]); a,b,ya,yb=train_test_split(Xa,ya,test_size=.2,random_state=s,stratify=ya)
        for k,M in MOD.items(): m=M(s).fit(a,ya); p=m.predict_proba(b)[:,1]; R.append(dict(seed=s,workflow=wf,model=k,reported=roc_auc_score(yb,p),acc=accuracy_score(yb,p>=.5),new=roc_auc_score(z.iloc[cl],m.predict_proba(X.iloc[cl])[:,1])))
R=pd.DataFrame(R); R.to_csv("e7_coinflip.csv",index=False); print(R.groupby(["model","workflow"])[["reported","acc","new"]].mean().round(3),round(time.time()-t0),flush=True)
F=cohort(D,"first").reset_index(drop=True); yf=(F.readmitted=="<30").astype(int); Xf=features(F,"split"); L=[]
for s in range(10):
    tr,te=train_test_split(np.arange(len(F)),test_size=.3,random_state=s,stratify=yf)
    for n in (1000,2000,4000,8000,16000,32000,len(tr)):
        i=np.random.default_rng(s).permutation(tr)[:n]
        for k in ("logistic","boosting"): m=(LogisticRegression(C=1,solver="newton-cholesky") if k=="logistic" else GB(s)).fit(Xf.iloc[i],yf.iloc[i]); L.append(dict(seed=s,n=n,model=k,auc=roc_auc_score(yf.iloc[te],m.predict_proba(Xf.iloc[te])[:,1])))
L=pd.DataFrame(L); L.to_csv("e8_learning.csv",index=False); print(L.groupby(["model","n"]).auc.agg(["mean","std"]).round(4),round(time.time()-t0),flush=True)
def rich(d,X):
    c=pd.DataFrame(index=d.index); c["d2"]=diag(d.diag_2); c["d3"]=diag(d.diag_3)
    for v,k in (("medical_specialty",20),("payer_code",12)): s=d[v].fillna("missing"); c[v]=s.where(s.isin(s.value_counts().index[:k]),"other")
    dr=[q for q in d.columns[list(d.columns).index("metformin"):list(d.columns).index("change")] if (d[q]!="No").mean()>.005 and q not in("insulin","metformin")]
    for q in dr: c[q]=d[q]
    c["adm_raw"]=d.admission_type_id.astype(str); c["src_raw"]=d.admission_source_id.astype(str); Z=pd.get_dummies(c,drop_first=True,dtype=np.float32); Z.columns=[re.sub(r'[^A-Za-z0-9_+]','_',q) for q in Z.columns]; Z=Z.loc[:,~Z.columns.duplicated()]; Z["visits"]=np.log1p(d.number_inpatient).astype(np.float32); Z["emerg"]=np.log1p(d.number_emergency).astype(np.float32); Z["los"]=(d.time_in_hospital/3).astype(np.float32)
    return pd.concat([X,Z],axis=1)
Q=[]
for u in ("first","all"):
    d=cohort(D,u); yy=(d.readmitted=="<30").astype(int); X0=features(d,"split"); few=[q for q in X0 if q.startswith(("inp_","disch_","age_"))]
    for nm,Z in (("three",X0[few]),("standard",X0),("rich",rich(d,X0))):
        for k in ("logistic","boosting"):
            p=np.zeros(len(yy))
            for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(Z,yy,d.patient_nbr): p[b]=(LogisticRegression(C=1,solver="newton-cholesky") if k=="logistic" else GB()).fit(Z.iloc[a],yy.iloc[a]).predict_proba(Z.iloc[b])[:,1]
            Q.append(dict(unit=u,predictors=nm,columns=Z.shape[1],model=k,auc=roc_auc_score(yy,p)))
Q=pd.DataFrame(Q); Q.to_csv("e9_predictors.csv",index=False); print(Q.round(4).to_string(),round(time.time()-t0),flush=True)
p=np.zeros(len(yf))
for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(Xf,yf,F.patient_nbr): p[b]=LR().fit(Xf.iloc[a],yf.iloc[a]).predict_proba(Xf.iloc[b])[:,1]
co=F.discharge_disposition_id.values; home=np.isin(co,[1,6,8,16,17]); inp=np.isin(co,INPT); W=[]; k=len(p)//10; Y=yf.values
for nm,el in (("everyone",np.ones(len(p),bool)),("no rehab/transfer",~inp),("home or home health",home)):
    i=np.where(el)[0]; i=i[np.argsort(-p[i])][:k]; W.append(dict(eligible=nm,calls=k,readmitted=Y[i].sum(),rate=Y[i].mean(),home_readmitted=Y[i][home[i]].sum(),share_home=home[i].mean()))
W=pd.DataFrame(W); W.to_csv("e10_list.csv",index=False); print(W.round(3).to_string(),"home n",home.sum(),"home readm",Y[home].sum(),"rate",Y[home].mean())
m=pd.read_csv("e1_multiverse.csv")
import statsmodels.api as sm, statsmodels.formula.api as smf
V=["outcome","unit","deaths","transfers","coding","model"]
def eta(q,fm=None):
    f=smf.ols("auc~"+(fm or "+".join(f"C({v})" for v in V)),q).fit(); a=sm.stats.anova_lm(f,typ=2); return (a.sum_sq/((q.auc-q.auc.mean())**2).sum()*100).round(1).to_dict()
print("no 'omitted':",eta(m[m.coding!="omitted"])); print("all pairs:",eta(m,"("+"+".join(f"C({v})" for v in V)+")**2"))

"""Shared data preparation. Every analysis choice that the paper varies is an argument here."""
import re, numpy as np, pandas as pd
DEAD=[11,13,14,19,20,21]; INPT=[2,5,9,10,12,15,22,23,27,28]
def load(path="diabetic_data.csv"):
    d=pd.read_csv(path,na_values="?",keep_default_na=False,low_memory=False)
    d=d[d.gender!="Unknown/Invalid"].sort_values("encounter_id").reset_index(drop=True)
    return d
def diag(s):
    n=pd.to_numeric(s,errors="coerce"); f=np.floor(n); o=pd.Series("Other",index=s.index)
    o[(n>=390)&(n<460)|(f==785)]="Circulatory"; o[(n>=460)&(n<520)|(f==786)]="Respiratory"
    o[(n>=520)&(n<580)|(f==787)]="Digestive"; o[f==250]="Diabetes"; o[(n>=800)&(n<1000)]="Injury"
    o[(n>=710)&(n<740)]="Musculoskeletal"; o[(n>=580)&(n<630)|(f==788)]="Genitourinary"; o[(n>=140)&(n<240)]="Neoplasms"
    return o
def disch(c,coding):
    c=c.astype(int)
    if coding=="omitted": return pd.Series("x",index=c.index)
    if coding=="binary": return pd.Series(np.where(c==1,"0home","facility"),index=c.index)       # Strack et al. (2014)
    if coding=="raw": return "c"+c.astype(str).where(c!=1,"0home")
    home=[1] if coding=="pooled" else [1,16,17]
    o=pd.Series("facility" if coding=="pooled" else "zother",index=c.index)
    o[c.isin(home)]="0home"; o[c.isin([6,8])]="homehealth"; o[c==7]="ama"; o[c.isin([18,25,26])]="unknown"; o[c.isin(DEAD)]="died_hospice"
    if coding=="split":
        o[c.isin([3,4,24])]="facility"; o[c==22]="rehab"; o[c.isin([2,5,9,10,12,15,23,27,28])]="hospital"
    return o
def cap(x,k): return np.where(x>=k,f"{k}+",x.astype(str))
def features(d,coding):
    c=pd.DataFrame(index=d.index)
    c["age"]=d.age; c["gender"]=d.gender; c["race"]=d.race.fillna("Unknown")
    c["adm"]=d.admission_type_id.map({1:"0em",2:"urg",3:"elec"}).fillna("oth")
    c["src"]=np.select([d.admission_source_id==7,d.admission_source_id.isin([1,2,3]),d.admission_source_id.isin([4,5,6,10,18,22,25,26])],["0er","ref","transfer"],"unk")
    c["inp"]=cap(d.number_inpatient,4); c["emer"]=cap(d.number_emergency,2); c["out"]=cap(d.number_outpatient,1)
    c["dx"]=diag(d.diag_1); c["a1c"]=d.A1Cresult; c["glu"]=d.max_glu_serum; c["ins"]=d.insulin; c["chg"]=d.change; c["dm"]=d.diabetesMed; c["metf"]=(d.metformin!="No").astype(int).astype(str)
    c["stay"]=pd.cut(d.time_in_hospital,[0,2,4,7,14],labels=["0a","b","c","d"]).astype(str)
    c["disch"]=disch(d.discharge_disposition_id,coding)
    X=pd.get_dummies(c,drop_first=True,dtype=np.float32)
    X.columns=[re.sub(r'[^A-Za-z0-9_+]','_',k) for k in X.columns]
    for v,s in dict(num_lab_procedures=20,num_procedures=2,num_medications=8,number_diagnoses=2).items(): X[v]=((d[v]-d[v].mean())/s).astype(np.float32)
    return X
def cohort(d,unit="first",deaths="excluded",transfers="kept"):
    if deaths=="excluded": d=d[~d.discharge_disposition_id.isin(DEAD)]
    if unit=="first": d=d.drop_duplicates("patient_nbr")
    if transfers=="removed": d=d[~d.discharge_disposition_id.isin(INPT)]
    return d
def outcome(d,o):
    y=(d.readmitted=="<30").astype(int)
    if o=="early_vs_rest": return d,y
    if o=="early_vs_none": k=d.readmitted!=">30"; return d[k],y[k]
    return d,(d.readmitted!="NO").astype(int)

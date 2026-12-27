import pandas as pd,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T,O,G,I="#0089A0","#E8622A","#8A9499","#103A4C"
plt.rcParams.update({"font.family":["Liberation Sans","DejaVu Sans"],"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B8C2C6","axes.titleweight":"bold","axes.titlesize":10.5,"axes.titlelocation":"left","axes.titlecolor":I,"xtick.color":"#46545B","ytick.color":"#2B3940","axes.labelcolor":"#46545B","grid.color":"#E6EAEC","axes.axisbelow":True,"savefig.dpi":220,"savefig.bbox":"tight","savefig.facecolor":"white","legend.frameon":False})
m=pd.read_csv("e1_multiverse.csv"); e=m[m.outcome=="early_vs_rest"]
# F1 published AUCs
P=[("Goudjerkan & Jayabalan 2019: neural network",.95,"nr"),("   same paper: logistic regression",.622,"nr"),("Albahli 2025: random forest",.96,"nr"),("   same paper: logistic regression",.60,"nr"),("Boatemaa et al. 2026: before correction",.957,"before"),("   same paper: after correction",.661,"inside"),
("Sanchez et al. 2026: XGBoost",.72,"none"),("Emi-Johnson & Nkrumah 2025: XGBoost",.667,"none"),("Salim & Ibrahim 2026: stacking",.665,"none"),("Shang et al. 2021: random forest",.661,"inside"),("Patro et al. 2026: tabular baseline",.648,"none"),("Liu et al. 2024: XGBoost",.64,"inside"),("Gupta & Choudhary 2026: LightGBM",.608,"inside")]
col={"nr":O,"before":O,"inside":T,"none":T}; mk={"nr":"D","before":"X","inside":"o","none":"o"}
f,a=plt.subplots(figsize=(7,3.9)); a.axvspan(e.auc.min(),e.auc.max(),color=T,alpha=.13,lw=0)
for i,(n,v,k) in enumerate(P): a.plot(v,-i,mk[k],color=col[k],ms=8,mec="white"); a.text(v+.012,-i,f"{v:.3f}".rstrip("0"),va="center",fontsize=8.5,color="#2B3940")
a.set_yticks([-i for i in range(len(P))],[p[0] for p in P]); a.set_xlim(.5,1.02); a.set_xlabel("Reported AUC, 30-day readmission"); a.grid(axis="x"); a.tick_params(length=0)
from matplotlib.lines import Line2D as L
a.legend(handles=[L([],[],marker="X",color=O,ls="",ms=8,label="Oversampled before splitting"),L([],[],marker="D",color=O,ls="",ms=7,label="Oversampling timing not stated"),L([],[],marker="o",color=T,ls="",ms=7,label="No oversampling, or training data only"),plt.Rectangle((0,0),1,1,color=T,alpha=.13,label="Our 80 analyses, same outcome")],loc="lower right",bbox_to_anchor=(1.0,.02),fontsize=8.2)
f.savefig("figures/fig2_published.png"); plt.close()
# F2 specification curve
s=m.sort_values("auc").reset_index(drop=True); f,(a,b)=plt.subplots(2,1,figsize=(7,6.4),height_ratios=[1,1.75],sharex=True,gridspec_kw=dict(hspace=.05))
oc={"early_vs_rest":(T,"<30 days vs everyone else"),"early_vs_none":(O,"<30 days vs never"),"any_vs_none":(G,"any readmission vs never")}
for k,(c,l) in oc.items(): i=s.index[s.outcome==k]; a.scatter(i,s.auc[i],s=9,color=c,label=l)
a.set_ylabel("Cross-validated AUC"); a.grid(axis="y"); a.legend(fontsize=8.2,loc="upper left",handletextpad=.1); a.set_title("240 defensible analyses of one dataset"); a.tick_params(length=0)
D=[("Outcome","outcome",[("early_vs_rest","<30 d vs rest"),("early_vs_none","<30 d vs never"),("any_vs_none","any vs never")]),("Stays","unit",[("first","first per patient"),("all","all stays")]),("Deaths, hospice","deaths",[("excluded","excluded"),("kept","kept")]),("Transfers","transfers",[("kept","kept"),("removed","removed")]),("Discharge","coding",[("omitted","left out"),("binary","home / not"),("pooled","pooled groups"),("split","split groups"),("raw","raw codes")]),("Model","model",[("logistic","logistic"),("boosting","boosting")])]
y=0;tk=[];tl=[]
for h,c,ls in D:
    for v,l in ls:
        i=s.index[s[c]==v]; b.scatter(i,[y]*len(i),s=11,marker="|",color=[oc[q][0] for q in s.outcome[i]],lw=1); tk.append(y); tl.append(l); y-=1
    b.text(-.235,(tk[-len(ls)]+tk[-1])/2,h,transform=b.get_yaxis_transform(),ha="right",va="center",fontsize=9,fontweight="bold",color=I); y-=.6
b.set_yticks(tk,tl,fontsize=8.5); b.tick_params(length=0); b.set_xlabel("Analyses, ordered from lowest to highest AUC"); b.spines["left"].set_visible(False); f.savefig("figures/fig3_multiverse.png"); plt.close()
# F3 leakage: real outcome (top), coin-flip outcome (bottom)
l=pd.read_csv("e3_leakage.csv").groupby(["model","workflow","where"]).auc.mean().unstack(); z=pd.read_csv("e7_coinflip.csv").groupby(["model","workflow"])[["reported","new"]].mean().rename(columns={"new":"new_patients"})
W1=[("none","No resampling"),("ros_inside","Duplicate, after split"),("smote_inside","SMOTE, after split"),("ros_before","Duplicate, before split"),("smote_before","SMOTE, before split")]; W2=[W1[2],W1[3],W1[4]]
f,ax=plt.subplots(2,3,figsize=(7,4.3),height_ratios=[5,3],sharex=True)
for r,(tab,W) in enumerate(((l,W1),(z,W2))):
    for a,(k,t) in zip(ax[r],[("logistic","Logistic regression"),("boosting","Gradient boosting"),("forest","Random forest")]):
        for i,(w,n) in enumerate(W):
            u,q=tab.loc[(k,w)][["reported","new_patients"]]; a.plot([q,u],[-i,-i],color="#D3DADD",lw=3,zorder=1); a.plot(q,-i,"o",color=T,ms=6.5,mec="white"); a.plot(u,-i,"D",color=O,ms=5.5,mec="white")
            if u-q>.1: a.text(u,-i+.27,f"{u:.2f}",ha="center" if u<.97 else "right",fontsize=8.3); a.text(q,-i-.5,f"{q:.2f}",ha="center",fontsize=8.3)
        if r==0: a.set_title(t,fontsize=9.5)
        a.set_xlim(.45,1.04); a.set_ylim(-len(W)+.3,.55); a.grid(axis="x"); a.tick_params(length=0); a.set_xticks([.5,.6,.7,.8,.9,1])
    ax[r][0].set_yticks([-i for i in range(len(W))],[n for _,n in W]); [a.set_yticklabels([]) or a.set_yticks([-i for i in range(len(W))],[""]*len(W)) for a in ax[r][1:]]
ax[1][1].set_xlabel("AUC"); f.text(-.17,.70,"Real\noutcome",fontweight="bold",color=I,fontsize=9.5,ha="center"); f.text(-.17,.24,"Coin-flip\noutcome",fontweight="bold",color=I,fontsize=9.5,ha="center")
f.legend(handles=[L([],[],marker="D",color=O,ls="",label="What the workflow reports"),L([],[],marker="o",color=T,ls="",label="Same model, patients never seen")],loc="upper center",ncol=2,bbox_to_anchor=(.5,1.0),fontsize=9); f.subplots_adjust(top=.88,hspace=.12,wspace=.12); f.savefig("figures/fig4_leakage.png"); plt.close()
# F4 effect estimates
f,ax=plt.subplots(1,2,figsize=(7,2.6),sharey=True); g=m[m.model=="logistic"]; rng=np.random.default_rng(0)
for a,c,t in ((ax[0],"prior4_or","(a) Four or more past stays"),(ax[1],"facility_or","(b) Sent to a facility")):
    for i,k in enumerate(["early_vs_rest","early_vs_none","any_vs_none"]):
        q=g[(g.outcome==k)&g[c].notna()]; a.scatter(q[c],-i+rng.uniform(-.2,.2,len(q)),s=20,color=np.where(q.unit=="first",T,O),alpha=.75,lw=0)
    a.axvline(1,color=G,lw=1,ls="--"); a.set_xscale("log"); a.set_title(t); a.grid(axis="x"); a.tick_params(length=0); a.minorticks_off(); a.set_xlabel("Odds ratio (log scale)")
ax[0].set_xticks([1,2,4,8],["1","2","4","8"]); ax[0].set_xlim(.85,11); ax[1].set_xticks([.8,1,1.5,2],["0.8","1","1.5","2"]); ax[1].set_xlim(.78,2.4); ax[0].set_yticks([0,-1,-2],["<30 d vs rest","<30 d vs never","any vs never"]); ax[0].set_ylim(-2.5,.5)
ax[0].legend(handles=[L([],[],marker="o",color=T,ls="",label="first stay"),L([],[],marker="o",color=O,ls="",label="all stays")],loc="lower left",fontsize=8.2,handletextpad=.1); f.tight_layout(); f.savefig("figures/fig5_effects.png"); plt.close()
# F5 who gets flagged
S=pd.read_csv("e6_who.csv"); V=pd.read_csv("e6_overlap.csv").pivot(index="a",columns="b",values="overlap"); C=["omitted","binary","pooled","split","raw"]; N=["Left out","Home / not","Pooled","Split","Raw codes"]; V=V.loc[C,C].values
f,ax=plt.subplots(1,3,figsize=(7.2,2.6),width_ratios=[1.25,1,1]); a=ax[0]
from matplotlib.colors import LinearSegmentedColormap as LC
a.imshow(V,cmap=LC.from_list("t",["#F1F6F7","#00606A"]),vmin=.45,vmax=1)
for i in range(5):
    for j in range(5): a.text(j,i,f"{100*V[i,j]:.0f}",ha="center",va="center",fontsize=8.5,color="white" if V[i,j]>.72 else "#2B3940")
a.set_xticks(range(5),N,rotation=40,ha="right",fontsize=8); a.set_yticks(range(5),N,fontsize=8); a.set_title("(a) Same patients flagged (%)",fontsize=9.5); [sp.set_visible(False) for sp in a.spines.values()]; a.tick_params(length=0)
a=ax[1]; a.barh(range(5),100*S.flag_transfer_share,color=[G,G,G,O,O],height=.6); [a.text(100*v+1,i,f"{100*v:.0f}%",va="center",fontsize=8.5) for i,v in enumerate(S.flag_transfer_share)]; a.axvline(6.1,color=I,lw=1,ls="--"); a.set_yticks(range(5),N,fontsize=8); a.invert_yaxis(); a.set_xlim(0,56); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.set_title("(b) Flagged who were\nrehab or transfer",fontsize=9.5); a.tick_params(length=0)
a=ax[2]
for i in range(5): a.plot([S.auc_home[i],S.auc[i]],[i,i],color="#D3DADD",lw=3,zorder=1); a.plot(S.auc_home[i],i,"o",color=T,ms=6.5,mec="white"); a.plot(S.auc[i],i,"D",color=O,ms=6,mec="white")
a.set_yticks(range(5),N,fontsize=8); a.invert_yaxis(); a.set_xlim(.6,.655); a.set_xticks([.61,.63,.65]); a.grid(axis="x"); a.set_title("(c) AUC: everyone\nvs sent home only",fontsize=9.5); a.tick_params(length=0); a.text(S.auc[0]+.003,-.02,"everyone",fontsize=8,va="center",color="#2B3940"); a.text(S.auc_home[4]+.003,4.38,"home only",fontsize=8,va="center",color="#2B3940"); a.set_ylim(4.6,-.5)
f.tight_layout(w_pad=1.2); f.savefig("figures/fig6_flagged.png"); plt.close()
# F6 later patients
r=pd.read_csv("e4_later.csv"); f,ax=plt.subplots(1,2,figsize=(7,2.6)); a=ax[0]; a.axvspan(.5,5.5,color="#F1F3F4",lw=0); a.plot(r.block,100*r.rate,"-o",color=I,ms=5,label="actual"); a.plot(r.block,100*r.pred,"-D",color=O,ms=4.5,label="predicted"); q=r[r.block>5]; a.plot(q.block,100*q.pred_updated,"--s",color=T,ms=4.5,label="predicted, updated each block")
a.set_ylim(4,12.6); a.set_xticks(range(1,11)); a.grid(axis="y"); a.set_xlabel("Block of patients by encounter number"); a.set_ylabel("Readmitted <30 days (%)"); a.legend(fontsize=8,loc="lower left"); a.text(3,12.1,"training",ha="center",fontsize=8.5,color="#5F6B73"); a.set_title("(a) Risk is overstated later"); a.tick_params(length=0)
a=ax[1]; a.errorbar(q.block,q.auc,yerr=[q.auc-q.lo,q.hi-q.auc],fmt="o",color=T,ms=6,capsize=0,lw=2); a.set_ylim(.55,.7); a.set_xticks(range(6,11)); a.grid(axis="y"); a.set_title("(b) Ranking holds up"); a.set_xlabel("Block"); a.set_ylabel("AUC (95% CI)"); a.tick_params(length=0); f.tight_layout(); f.savefig("figures/fig7_later.png"); plt.close()

# F1 classical ladder
b=pd.read_csv("s1_nested.csv").iloc[1:]; N=["Age, gender,\nrace","+ past\nhospital use","+ stay and\ntreatment","+ discharge,\npooled","+ discharge,\nsplit","+ facility x\ndiagnosis"]
f,ax=plt.subplots(1,2,figsize=(7.2,2.7)); a=ax[0]; x=np.arange(6); a.bar(x,b.dG,color=T,width=.62); [a.text(i,v+9,f"{v:.0f}",ha="center",fontsize=8.5) for i,v in enumerate(b.dG)]; a.set_ylabel("Improvement in fit (G)"); a.set_ylim(0,600); a.set_title("(a) Every step: p < 0.001")
a=ax[1]; a.axhline(.5,color=G,ls="--",lw=1); a.plot(x,b.AUC,"-o",color=O,ms=5.5); [a.text(i,v+.025,f"{v:.2f}",ha="center",fontsize=8.5) for i,v in enumerate(b.AUC)]; a.set_ylim(.45,1.0); a.set_ylabel("AUC"); a.text(5.3,.515,"coin toss",ha="right",fontsize=8.3,color="#5F6B73"); a.set_title("(b) The model stays weak")
for a in ax: a.set_xticks(x,N,fontsize=7.2,rotation=35,ha="right",rotation_mode="anchor"); a.grid(axis="y"); a.tick_params(length=0)
f.tight_layout(w_pad=2); f.savefig("figures/fig1_ladder.png"); plt.close()
# F8 ceiling
q=pd.read_csv("e8_learning.csv").groupby(["model","n"]).auc.agg(["mean","std"]).reset_index(); u=pd.read_csv("e9_predictors.csv"); f,ax=plt.subplots(1,2,figsize=(7.2,2.6),width_ratios=[1.3,1]); a=ax[0]
for k,c,n in (("logistic",T,"logistic regression"),("boosting",O,"gradient boosting")): v=q[q.model==k]; a.plot(v.n,v["mean"],"-o",color=c,ms=5,label=n); a.fill_between(v.n,v["mean"]-v["std"],v["mean"]+v["std"],color=c,alpha=.15,lw=0)
a.set_xscale("log"); a.set_xticks([1000,4000,16000,49000],["1k","4k","16k","49k"]); a.minorticks_off(); a.set_ylim(.52,.7); a.grid(axis="y"); a.legend(fontsize=8.2,loc="lower right"); a.set_xlabel("Training patients"); a.set_ylabel("AUC on test patients"); a.set_title("(a) More patients: levelling off")
a=ax[1]; v=u[u.unit=="first"]
for k,c,o in (("logistic",T,.12),("boosting",O,-.12)): w=v[v.model==k]; a.plot(w.auc,[-i+o for i in range(3)],"o",color=c,ms=7,mec="white"); [a.text(r+.004,-i+o,f"{r:.3f}",va="center",fontsize=8.3) for i,r in enumerate(w.auc)]
a.set_yticks([0,-1,-2],["3 variables","21 variables","all usable\nvariables"]); a.set_xlim(.6,.7); a.set_ylim(-2.5,.5); a.grid(axis="x"); a.set_xlabel("Cross-validated AUC"); a.set_title("(b) More variables: small gains")
for a in ax: a.tick_params(length=0)
f.tight_layout(w_pad=1.5); f.savefig("figures/fig8_ceiling.png"); plt.close()

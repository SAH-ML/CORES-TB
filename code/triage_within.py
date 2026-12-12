import sys; sys.path.insert(0,".")
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import extend_fairbench as E
p1=E.p1
X,lab=p1.load("expr_v4.parquet","labels_v4.csv"); X=X.drop(index=[g for g in p1.SEX_GENES if g in X.index])
d=lab[(lab.set_role=="compendium")&(lab.hiv!="positive")]; d=d[d.stage.isin(["active","other_disease"])].copy(); d["y"]=(d.stage=="active").astype(int)
cov=pd.read_csv("sample_covariates.csv").set_index("gsm")
both=["GSE19491","GSE37250"]
NEWLY=['PDK4','CACNA2D3','CRISP2','ARHGAP18','CLU','ORM1','AP1M2','B3GNT5','EPHB1','STRBP','ACKR1','CACNA1E','CYP2S1','FAM76A','EBI3']
PANELS={"Newly15":NEWLY,"Sweeney3":p1.BENCHMARKS["Sweeney3"],"RISK6":p1.BENCHMARKS["RISK6"],
        "RISK11":p1.BENCHMARKS["RISK11"],"Asif4":p1.BENCHMARKS["Asif4"]}
def covmat(gsms):
    cols=[]
    for col in ["age","log10_depth"]:
        v=cov[col].reindex(gsms).values.astype(float)
        if np.isfinite(v).sum()>=10: cols.append(np.where(np.isfinite(v),v,np.nanmean(v[np.isfinite(v)])))
    sx=cov["sex"].reindex(gsms).astype(str).str.lower().map({"male":1,"m":1,"female":0,"f":0}).values.astype(float)
    if np.isfinite(sx).sum()>=10: cols.append(np.where(np.isfinite(sx),sx,np.nanmean(sx[np.isfinite(sx)])))
    return np.column_stack(cols) if cols else None

def oof_percohort(panel, mode, seed=0):
    """returns dict cohort-> (y, oof)"""
    res={}
    for c in both:
        s=d[d.cohort==c]; gsms=s.gsm.tolist(); y=s.y.values
        cell=E.cell_scores(X,gsms); C=np.column_stack([cell[k] for k in sorted(cell)]); CV=covmat(gsms)
        B=np.hstack([C,CV]) if CV is not None else C
        g=[x for x in panel if x in X.index]; G=X.loc[g,gsms].T.values.astype(float)
        k=min(5,int(np.min(np.bincount(y)))); oof=np.full(len(y),np.nan)
        for tr,te in StratifiedKFold(k,shuffle=True,random_state=seed).split(G,y):
            if mode=="raw":
                mu,sd=G[tr].mean(0),G[tr].std(0)+1e-9; Ztr=(G[tr]-mu)/sd; Zte=(G[te]-mu)/sd
            elif mode=="baseline":
                mu,sd=B[tr].mean(0),B[tr].std(0)+1e-9; Ztr=(B[tr]-mu)/sd; Zte=(B[te]-mu)/sd
            else: # adjusted: panel residualized on baseline(cells+cov)
                A=np.column_stack([np.ones(len(tr)),B[tr]]); coef,_,_,_=np.linalg.lstsq(A,G[tr],rcond=None)
                Rtr=G[tr]-A@coef; Ate=np.column_stack([np.ones(len(te)),B[te]]); Rte=G[te]-Ate@coef
                mu,sd=Rtr.mean(0),Rtr.std(0)+1e-9; Ztr=(Rtr-mu)/sd; Zte=(Rte-mu)/sd
            m=LogisticRegression(max_iter=2000).fit(Ztr,y[tr]); oof[te]=m.predict_proba(Zte)[:,1]
        res[c]=(y,oof)
    return res

def cohort_mean_metric(res, metric):
    return float(np.mean([metric(y,o) for y,(_,) in [(c,(0,)) for c in []]])) if False else float(np.mean([metric(y,o) for (y,o) in res.values()]))

def boot_ci(res, metric, nb=2000, seed=0):
    rng=np.random.default_rng(seed); vals=[]
    items=list(res.values())
    for _ in range(nb):
        per=[]
        for (y,o) in items:
            idx=rng.integers(0,len(y),len(y))
            if len(set(y[idx]))<2: per=None; break
            per.append(metric(y[idx],o[idx]))
        if per is not None: vals.append(np.mean(per))
    return [float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))]

OUT={}
# baseline (shared)
rb=oof_percohort(NEWLY,"baseline")
OUT["_baseline"]={"auroc":cohort_mean_metric(rb,roc_auc_score),"auroc_ci":boot_ci(rb,roc_auc_score),
                  "auprc":cohort_mean_metric(rb,average_precision_score),
                  "prevalence":float(d.y.mean())}
for name,panel in PANELS.items():
    rr=oof_percohort(panel,"raw"); ra=oof_percohort(panel,"adjusted")
    OUT[name]={"raw_auroc":cohort_mean_metric(rr,roc_auc_score),"raw_auroc_ci":boot_ci(rr,roc_auc_score),
               "adjusted_auroc":cohort_mean_metric(ra,roc_auc_score),"adjusted_auroc_ci":boot_ci(ra,roc_auc_score),
               "raw_auprc":cohort_mean_metric(rr,average_precision_score),
               "gain_over_baseline":cohort_mean_metric(ra,roc_auc_score)-OUT["_baseline"]["auroc"]}
json.dump(OUT,open("results/triage_within.json","w"),indent=1)
print(f"baseline AUROC={OUT['_baseline']['auroc']:.3f} CI{[round(x,3) for x in OUT['_baseline']['auroc_ci']]} AUPRC={OUT['_baseline']['auprc']:.3f} prev={OUT['_baseline']['prevalence']:.3f}")
for n,v in OUT.items():
    if n=="_baseline": continue
    print(f"{n:9s} raw={v['raw_auroc']:.3f}{[round(x,3) for x in v['raw_auroc_ci']]} adj={v['adjusted_auroc']:.3f}{[round(x,3) for x in v['adjusted_auroc_ci']]} gain={v['gain_over_baseline']:+.3f} rawAUPRC={v['raw_auprc']:.3f}")

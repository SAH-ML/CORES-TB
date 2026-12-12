import sys; sys.path.insert(0,".")
import importlib.util, numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
spec=importlib.util.spec_from_file_location("p1b","phase1_pipeline_v7.py"); p1b=importlib.util.module_from_spec(spec); spec.loader.exec_module(p1b)
X,lab=p1b.load("expr_v4.parquet","labels_v4.csv"); X=X.drop(index=[g for g in p1b.SEX_GENES if g in X.index])
NEWLY=['PDK4','CACNA2D3','CRISP2','ARHGAP18','CLU','ORM1','AP1M2','B3GNT5','EPHB1','STRBP','ACKR1','CACNA1E','CYP2S1','FAM76A','EBI3']
PANELS={"Newly15":NEWLY,"Sweeney3":p1b.BENCHMARKS["Sweeney3"],"RISK6":p1b.BENCHMARKS["RISK6"],"RISK11":p1b.BENCHMARKS["RISK11"],"Asif4":p1b.BENCHMARKS["Asif4"]}
gsms,y,folds,groups=p1b.contrast(lab,"triage"); y=np.asarray(y); gsms=list(gsms)
cohorts_raw=np.asarray(lab.set_index("gsm").loc[gsms,"cohort"].values)
both=[c for c in np.unique(cohorts_raw) if y[cohorts_raw==c].sum()>=10 and (y[cohorts_raw==c]==0).sum()>=10]

def oof_cohort(c, genes, mode):
    idx=np.where(cohorts_raw==c)[0]; yi=y[idx]; gsms_i=[gsms[j] for j in idx]
    Z,_=p1b._confounder_matrix(X,gsms_i,"sample_covariates.csv","MCP_genes.txt")
    g=[x for x in genes if x in X.index]; G=X.loc[g,gsms_i].T.values.astype(float)
    k=min(4,int(np.min(np.bincount(yi)))); oof=np.full(len(yi),np.nan)
    for tr,te in StratifiedKFold(k,shuffle=True,random_state=0).split(np.zeros((len(yi),1)),yi):
        if mode=="baseline": Ftr,Fte=Z[tr],Z[te]
        elif mode=="raw": Ftr,Fte=G[tr],G[te]
        else: Ftr,Fte=p1b._residualize(G[tr],Z[tr],G[te],Z[te])
        mu,sd=Ftr.mean(0),Ftr.std(0)+1e-9
        m=LogisticRegression(max_iter=2000).fit((Ftr-mu)/sd,yi[tr]); oof[te]=m.predict_proba((Fte-mu)/sd)[:,1]
    return yi,oof

def point_and_ci(genes, mode, nb=2000, seed=0):
    per=[(c,)+oof_cohort(c,genes,mode) for c in both]
    pt=float(np.mean([roc_auc_score(yi,o) for _,yi,o in per]))
    ap=float(np.mean([average_precision_score(yi,o) for _,yi,o in per]))
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(nb):
        rep=[]
        for _,yi,o in per:
            i=rng.integers(0,len(yi),len(yi))
            if len(set(yi[i]))<2: rep=None; break
            rep.append(roc_auc_score(yi[i],o[i]))
        if rep is not None: vals.append(np.mean(rep))
    return pt,[float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))],ap

OUT={}
pb,cb,apb=point_and_ci(NEWLY,"baseline")
OUT["_baseline"]={"auroc":pb,"auroc_ci":cb,"auprc":apb,"prevalence":float(y.mean())}
for n,genes in PANELS.items():
    pr,cr,apr=point_and_ci(genes,"raw"); pa,ca,_=point_and_ci(genes,"adjusted")
    OUT[n]={"raw_auroc":pr,"raw_auroc_ci":cr,"adjusted_auroc":pa,"adjusted_auroc_ci":ca,"raw_auprc":apr,"gain":pa-pb}
json.dump(OUT,open("results/triage_within_exact.json","w"),indent=1)
print(f"baseline={pb:.3f} CI{[round(x,3) for x in cb]} AUPRC={apb:.3f} prev={OUT['_baseline']['prevalence']:.3f}")
for n,v in OUT.items():
    if n=="_baseline": continue
    print(f"{n:9s} raw={v['raw_auroc']:.3f}{[round(x,3) for x in v['raw_auroc_ci']]} adj={v['adjusted_auroc']:.3f}{[round(x,3) for x in v['adjusted_auroc_ci']]} gain={v['gain']:+.3f}")

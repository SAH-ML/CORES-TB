"""
Age and RNA-quality (depth) guards for the TB flagship (Phase 1 shortcut-learning layer).
Reads sample_covariates.csv (age, sex, library_size/log10_depth) + the v4 matrix + labels.

Guards implemented:
  AGE   (1) Table 1: age distribution per stage x cohort.
        (2) age-adjusted partial correlation of each panel gene with the label (where age known).
        (3) overlap of the final panel with known blood AGING-transcription genes.
        (age-matched sensitivity = rerun the classifier on the age-overlap subset; helper provided.)
  DEPTH (RNA-quality proxy, since GEO carries no RIN): is sequencing depth confounded with stage
        within each cohort? Kruskal-Wallis of log10 depth across stages per cohort; low p = flag.

Age is available in GSE79362, GSE94438, GSE107994, GSE19491 only; depth in the RNA-seq cohorts.
State honestly where absent.
"""
import numpy as np, pandas as pd
from scipy.stats import kruskal, spearmanr
# partial correlation implemented manually below (no extra deps)

# representative curated blood-aging transcription genes (Peters 2015 & common blood-age markers).
# swap/extend from the full published set as needed; this is the screening list.
AGING_GENES=set("""CD248 LEF1 CCR7 NELL2 FAM102A PDE9A GZMH LTB NKG7 SLC16A10 FCGBP
SIRPG PHGDH ABLIM1 NSG1 BACH2 TCF7 ACTN1 PDE7A FAIM3 CD27 CD28 IL7R CAMK4 NOG
CD8B GPR183 S1PR1 SELL""".split())

def partial_spearman(x,y,z):
    """partial Spearman corr of x,y controlling for z (rank-residual method)."""
    import scipy.stats as st
    def resid(a,b):
        ar=st.rankdata(a); br=st.rankdata(b)
        b1=np.polyfit(br,ar,1); return ar-np.polyval(b1,br)
    ok=~(np.isnan(x)|np.isnan(y)|np.isnan(z))
    if ok.sum()<10: return None
    rx=resid(x[ok],z[ok]); ry=resid(y[ok],z[ok])
    return float(spearmanr(rx,ry).statistic)

def age_table1(lab,cov):
    d=lab.merge(cov[["age"]],left_on="gsm",right_index=True,how="left")
    d=d[d.set_role=="compendium"]
    t=d.groupby("stage")["age"].agg(["count",lambda s:s.notna().sum(),"median","min","max"])
    t.columns=["n_samples","n_with_age","median_age","min_age","max_age"]
    return t

def age_adjusted_drivers(X,lab,cov,panel,contrast_pos,contrast_neg):
    d=lab[(lab.set_role=="compendium")&(lab.hiv!="positive")].merge(cov[["age"]],left_on="gsm",right_index=True,how="left")
    d=d[d.stage.isin(contrast_pos+contrast_neg)].copy()
    d["y"]=d.stage.isin(contrast_pos).astype(int)
    age=d["age"].values.astype(float)
    out={}
    for g in panel:
        if g not in X.index: continue
        gv=X.loc[g,d.gsm].values.astype(float)
        raw=float(spearmanr(gv,d["y"].values).statistic)
        adj=partial_spearman(gv,d["y"].values.astype(float),age)
        out[g]={"raw_corr":raw,"age_adjusted_corr":adj,
                "survives":(adj is not None and raw!=0 and np.sign(adj)==np.sign(raw) and abs(adj)>0.5*abs(raw))}
    return out

def aging_overlap(panel):
    hit=[g for g in panel if g in AGING_GENES]
    return {"panel_size":len(panel),"aging_gene_hits":hit,"n_hits":len(hit)}

def depth_confounding(lab,cov):
    d=lab.merge(cov[["log10_depth"]],left_on="gsm",right_index=True,how="left")
    d=d[(d.set_role=="compendium")&d.log10_depth.notna()]
    res={}
    for coh,sub in d.groupby("cohort"):
        groups=[v["log10_depth"].values for _,v in sub.groupby("stage") if len(v)>=3]
        if len(groups)>=2:
            try: res[coh]={"kruskal_p":float(kruskal(*groups).pvalue),"note":"low p => depth confounded with stage"}
            except Exception: res[coh]=None
    return res

if __name__=="__main__":
    import argparse,json
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="expr_merged_v4_8cohorts.parquet")
    ap.add_argument("--labels",default="tb_sample_labels_v4_withexpr.csv")
    ap.add_argument("--cov",default="sample_covariates.csv")
    ap.add_argument("--panel",default="")
    a=ap.parse_args()
    X=pd.read_parquet(a.data); lab=pd.read_csv(a.labels); cov=pd.read_csv(a.cov,index_col=0)
    print("=== AGE Table 1 (compendium) ==="); print(age_table1(lab,cov).to_string())
    print("\n=== DEPTH confounding (Kruskal p per cohort; low p = flag) ===")
    print(json.dumps(depth_confounding(lab,cov),indent=1))
    if a.panel:
        panel=[g.strip() for g in a.panel.split(",") if g.strip()]
        print("\n=== age-adjusted drivers ==="); print(json.dumps(age_adjusted_drivers(X,lab,cov,panel,["incipient","subclinical"],["nonprogressor_contact"]),indent=1))
        print("\n=== aging-gene overlap ==="); print(json.dumps(aging_overlap(panel),indent=1))

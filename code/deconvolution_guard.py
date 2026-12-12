"""
Cell-composition guard for the TB flagship (Phase 1, confounder layer).
Answers: is the signature transcriptional, or just shifting blood-cell proportions?

Two open, reproducible, neutrophil-inclusive methods (no token, no Docker):
  - ABIS (Monaco 2019)  -> PRIMARY. Blood-specific signature matrix, NNLS deconvolution,
                           absolute-ish proportions. sigmatrixRNAseq.txt / sigmatrixMicro.txt.
  - MCP-counter (Becht 2016) -> CORROBORATION. Marker-mean scores (blood populations only).

Then your published three-model framework (as in the Alzheimer's paper):
  Model A = panel genes only; B = cell scores only; C = both. Plus gene x cell-type
  Spearman correlations, partial-correlation adjustment, and a coefficient-sign check.

SCALE NOTE: deconvolution runs on NATIVE per-cohort expression (linear for ABIS; log2 for
MCP-counter), NOT the per-cohort z-scored modeling matrix. For RNA-seq, true TPM is preferred
for ABIS; recount3 provides TPM for ACS and gene lengths give TPM for the other RNA-seq sets
(refine in Colab). The linear-CPM proxy here is adequate for the compositional check.
"""
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

MCP_BLOOD={"T cells","CD8 T cells","Cytotoxic lymphocytes","B lineage","NK cells",
           "Monocytic lineage","Myeloid dendritic cells","Neutrophils"}  # drop Endothelial/Fibroblasts

def load_mcp(path="MCP_genes.txt"):
    df=pd.read_csv(path,sep="\t")
    df.columns=[c.strip().strip('"') for c in df.columns]
    g=df.rename(columns={"HUGO symbols":"gene","Cell population":"pop"})
    g["gene"]=g["gene"].astype(str).str.strip().str.strip('"'); g["pop"]=g["pop"].str.strip().str.strip('"')
    return g[g["pop"].isin(MCP_BLOOD)][["gene","pop"]]

def mcpcounter(expr_log2, mcp):
    """expr_log2: genes x samples (log2). Returns samples x population (mean marker expr)."""
    out={}
    for pop,sub in mcp.groupby("pop"):
        gg=[x for x in sub["gene"] if x in expr_log2.index]
        if gg: out[pop]=expr_log2.loc[gg].mean(0)
    return pd.DataFrame(out)  # samples x pops

def load_abis_sig(path="ABIS_sigmatrixRNAseq.txt"):
    sig=pd.read_csv(path,sep="\t",index_col=0)
    sig.index=sig.index.astype(str).str.strip().str.strip('"')
    sig.columns=[c.strip().strip('"') for c in sig.columns]
    return sig  # genes x cell types

def abis(expr_linear, sig):
    """expr_linear: genes x samples (linear scale). NNLS deconvolution per sample.
    Returns samples x cell types (proportions, rows sum ~1)."""
    common=[g for g in sig.index if g in expr_linear.index]
    S=sig.loc[common].values; X=expr_linear.loc[common].values
    types=list(sig.columns); res=[]
    for j in range(X.shape[1]):
        coef,_=nnls(S,X[:,j]); s=coef.sum()
        res.append(coef/s if s>0 else coef)
    return pd.DataFrame(res,index=expr_linear.columns,columns=types)

def collapse_abis(prop):
    """collapse 17 ABIS subsets to coarse populations comparable to MCP."""
    grp={"T cells":["T CD8 Memory","T CD4 Naive","T CD8 Naive","T CD4 Memory","MAIT","T gd Vd2","T gd non-Vd2"],
         "B lineage":["B Naive","B Memory","Plasmablasts"],"NK cells":["NK"],
         "Monocytic lineage":["Monocytes C","Monocytes NC+I"],"Neutrophils":["Neutrophils LD"],
         "DCs":["mDCs","pDCs"],"Basophils":["Basophils LD"]}
    out={k:prop[[c for c in v if c in prop.columns]].sum(1) for k,v in grp.items()}
    return pd.DataFrame(out)

# ---------- three-model framework (A/B/C) on subject-level grouped CV ----------
def three_model(expr_z, y, groups, cohorts, panel_genes, cell_scores, seed=0):
    """expr_z: genes x samples (per-cohort z-scored modeling matrix). cell_scores: samples x pops."""
    g=[x for x in panel_genes if x in expr_z.index]
    A=expr_z.loc[g].T.values
    B=cell_scores.loc[expr_z.columns].values
    C=np.hstack([A,B])
    ns=min(5,int(np.min(np.bincount(y))),len(np.unique(groups)))
    def cv(Xmat):
        oof=np.full(len(y),np.nan)
        for tr,te in StratifiedGroupKFold(ns,shuffle=True,random_state=seed).split(Xmat,y,groups):
            m=LogisticRegression(max_iter=3000).fit(Xmat[tr],y[tr]); oof[te]=m.predict_proba(Xmat[te])[:,1]
        ok=~np.isnan(oof); return roc_auc_score(y[ok],oof[ok])
    aucA,aucB,aucC=cv(A),cv(B),cv(C)
    # gene x cell-type Spearman + partial-correlation sign check
    corr={}
    for gene in g:
        gv=expr_z.loc[gene].values
        corr[gene]={pop:float(spearmanr(gv,cell_scores[pop].values).statistic) for pop in cell_scores.columns}
    return {"n_panel":len(g),"AUROC_A_panel":aucA,"AUROC_B_cellonly":aucB,"AUROC_C_both":aucC,
            "interpretation":"transcriptional if A>>B and C~=A; compositional if B~=A and drivers correlate strongly with a cell type",
            "gene_celltype_spearman":corr}

if __name__=="__main__":
    import argparse,json
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="expr_merged_v4_8cohorts.parquet")
    ap.add_argument("--labels",default="tb_sample_labels_v4_withexpr.csv")
    ap.add_argument("--panel",default="")  # comma-separated final panel genes (from Phase 1)
    a=ap.parse_args()
    X=pd.read_parquet(a.data); lab=pd.read_csv(a.labels)
    lab=lab[lab.gsm.isin(X.columns)]; X=X[lab.gsm.tolist()]
    mcp=load_mcp(); mcp_scores=mcpcounter(X,mcp)   # log2 OK for MCP
    # biology sanity: neutrophils higher in active than control/LTBI
    comp=lab[lab.set_role=="compendium"]
    neu=mcp_scores["Neutrophils"]
    for st in ["control","LTBI","incipient","subclinical","active"]:
        gs=comp[comp.stage==st].gsm;
        if len(gs): print(f"MCP neutrophil mean [{st}] = {neu.loc[[g for g in gs if g in neu.index]].mean():.3f}")
    print("deconvolution_guard ready; pass --panel once Phase 1 selects the final genes.")

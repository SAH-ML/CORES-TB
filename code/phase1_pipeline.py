"""
Phase 1 pipeline — TB incipient flagship (Paper 1).
Leakage-free, subject-level, leave-one-cohort-out. Locked decisions baked in:
  - headline progression label = incipient + subclinical pooled
  - panel size data-driven (Pareto), capped <=15 genes
  - sex-marker genes dropped at modeling time
  - HIV-negative/unknown primary; pediatric held out (external test only)
Heavy deps (pyimpetus, xgboost, lightgbm, catboost, tabpfn, shap) are OPTIONAL;
the script degrades to an Elastic Net baseline so it runs anywhere. Run in Colab
for the full version; checkpoint RESULTS dict to Drive after each stage.

Usage:
  python phase1_pipeline.py --data expr_merged_v4_8cohorts.parquet \
                            --labels tb_sample_labels_v4_withexpr.csv --out results/
"""
import argparse, json, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from scipy import stats

# ---------- optional deps ----------
def _try(name):
    try: return __import__(name)
    except Exception: return None
xgb=_try("xgboost"); lgb=_try("lightgbm"); catboost=_try("catboost"); shap=_try("shap")
HAS_PYIMPETUS=_try("PyImpetus") is not None

SEX_GENES=["XIST","RPS4Y1","DDX3Y","KDM5D","UTY","USP9Y","EIF1AY","NLGN4Y","ZFY"]
BENCHMARKS={
 "Sweeney3":["GBP5","DUSP3","KLF2"],
 "RISK6":["GBP2","FCGR1A","SERPING1","TUBGCP6","TRMT2A","SDR39U1"],
 "Asif4":["TAP2","SORT1","WARS1","ANKRD22"],
 # Secondary device-feasibility subsets of Asif4 (readout-split sub-analysis):
 # secreted-protein pair vs intracellular pair. Scored with the same CV/folds as
 # the full panel; informs cheap-strip-first cascade vs single all-RNA cartridge.
 "Asif4_secreted_SORT1_WARS1":["SORT1","WARS1"],
 "Asif4_intracellular_TAP2_ANKRD22":["TAP2","ANKRD22"],
 # RISK11 genes (Darboe/Scriba 2018); fill/adjust to those present in the matrix
 "RISK11":["GBP2","GBP5","SERPING1","FCGR1A","FCGR1B","STAT1","TAP1","BATF2","ANKRD22","SCARF1","TRAFD1"],
}
# Berry London appears on two platforms with shared subjects -> one fold, no leakage
FOLD_GROUP={"GSE107991":"BerryLondon","GSE19491":"BerryLondon"}

def fold_of(cohort): return FOLD_GROUP.get(cohort,cohort)

# ---------- data ----------
def load(data_path,label_path):
    X=pd.read_parquet(data_path)            # genes x samples
    lab=pd.read_csv(label_path)
    lab=lab[lab["gsm"].isin(X.columns)].copy()
    X=X[lab["gsm"].tolist()]
    return X, lab

def contrast(lab, kind):
    """Return (gsm list, y 0/1, pos/neg names) for a binary contrast, compendium + HIV-primary only."""
    d=lab[(lab["set_role"]=="compendium") & (lab["hiv"]!="positive")].copy()
    if kind=="triage":                       # active TB vs other disease
        pos=d[d.stage=="active"]; neg=d[d.stage=="other_disease"]
    elif kind=="progression_vs_contact":     # pooled progression vs non-progressor contact
        pos=d[d.progression_label=="progression"]; neg=d[d.stage=="nonprogressor_contact"]
    elif kind=="progression_vs_latent":      # pooled progression vs LTBI+control
        pos=d[d.progression_label=="progression"]; neg=d[d.stage.isin(["LTBI","control"])]
    else: raise ValueError(kind)
    sub=pd.concat([pos,neg])
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))].astype(int)
    folds=sub["cohort"].map(fold_of).values
    # subject-level group: Berry pair forced together; else subject_id; else the sample itself
    def grp(r):
        if r["cohort"] in FOLD_GROUP: return "BERRY_PAIR"
        s=str(r.get("subject_id","") or "")
        return "SUBJ:"+s if s and s!="nan" else "GSM:"+r["gsm"]
    groups=sub.apply(grp,axis=1).values
    return sub["gsm"].tolist(), y, folds, groups

# ---------- leakage-free preprocessing (fit on TRAIN only, except per-cohort z-score) ----------
def zscore_per_cohort(Xs, cohorts):
    """standardize each cohort to its own mean/sd (uses only expression, legitimate across platforms)"""
    Z=Xs.copy().astype(float)
    for c in np.unique(cohorts):
        m=cohorts==c
        mu=Z[m].mean(0); sd=Z[m].std(0); sd[sd==0]=1.0
        Z[m]=(Z[m]-mu)/sd
    return Z

def screen_genes(Xraw, cohorts, y, k_var, mode):
    """Batch-robust initial screen on RAW (log) training data.
      'unsup' (HEADLINE): mean within-cohort variance — biological variability, ignores between-cohort shifts.
      'sup' (SENSITIVITY): mean within-cohort |Welch t| with the label (fold-internal, so leakage-free)."""
    uniq=np.unique(cohorts); p=Xraw.shape[1]; score=np.zeros(p); n=0
    for c in uniq:
        m=cohorts==c
        if mode=="unsup":
            if m.sum()<2: continue
            score+=Xraw[m].var(0); n+=1
        else:
            yc=y[m]; a=Xraw[m][yc==1]; b=Xraw[m][yc==0]
            if len(a)<2 or len(b)<2: continue
            t=(a.mean(0)-b.mean(0))/np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)+1e-9)
            score+=np.abs(t); n+=1
    score/=max(n,1)
    return np.argsort(score)[::-1][:min(k_var,p)]

# PyImpetus Markov-blanket config (tuned; same for both base models so the comparison is fair)
PPI_PARAMS=dict(p_val_thresh=0.05, num_simul=30, simul_size=0.2, simul_type=1,
                sig_test_type="non-parametric", cv=5, random_state=0, n_jobs=-1, verbose=0)

def _pyimpetus_base(base):
    """The internal 'judge' model PyImpetus uses to test conditional dependence.
       'tree'  = DecisionTree(max_depth=5): sparser blanket, faster, can latch onto a cohort's quirks.
       'logit' = LogisticRegression: larger blanket, slower, often travels better across platforms."""
    if base=="logit":
        return LogisticRegression(max_iter=2000)
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=5, random_state=0)

def select_features(Xraw_tr, cohorts_tr, ytr, screen="unsup", k_var=2000, panel=15, base="tree"):
    """two-stage, fold-internal: batch-robust screen (raw, top k_var) -> PyImpetus Markov blanket
       (base='tree' or 'logit') on the z-scored reduced set. L1-logistic fallback if PyImpetus absent."""
    idx=screen_genes(Xraw_tr, cohorts_tr, ytr, k_var, screen)
    Xv=zscore_per_cohort(Xraw_tr[:,idx], cohorts_tr)
    if HAS_PYIMPETUS:
        from PyImpetus import PPIMBC
        mb=PPIMBC(model=_pyimpetus_base(base), **PPI_PARAMS)
        mb.fit(pd.DataFrame(Xv),ytr); sel=np.array(mb.MB) if len(mb.MB) else np.arange(min(panel,Xv.shape[1]))
        sel=sel[:panel] if len(sel)>panel else sel
    else:
        l1=LogisticRegression(penalty="l1",solver="liblinear",C=0.1,max_iter=2000).fit(Xv,ytr)
        sel=np.argsort(np.abs(l1.coef_[0]))[::-1][:panel]
    return idx[sel]

def make_model(kind="enet"):
    if kind=="xgb" and xgb: return xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,
        subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",random_state=0)
    if kind=="lgb" and lgb: return lgb.LGBMClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,random_state=0,verbose=-1)
    if kind=="cat" and catboost: return catboost.CatBoostClassifier(iterations=300,depth=3,learning_rate=0.05,verbose=0,random_state=0)
    return LogisticRegression(penalty="elasticnet",solver="saga",l1_ratio=0.5,C=0.1,max_iter=5000)

# ---------- subject-level leave-one-cohort-out ----------
def loco(X, gsms, y, folds, model_kind="enet", panel=15, screen="unsup", base="tree"):
    """X genes x samples df; returns per-fold AUROC + pooled OOF preds/labels."""
    Xs=X[gsms].T.values.astype(float)        # samples x genes
    genes=np.array(X.index)
    oof=np.full(len(y),np.nan); perfold={}
    for c in np.unique(folds):
        te=folds==c; tr=~te
        if y[tr].sum()<3 or (y[tr]==0).sum()<3 or te.sum()<3: continue
        sel=select_features(Xs[tr], folds[tr], y[tr], screen=screen, panel=panel, base=base)
        Ztr=zscore_per_cohort(Xs[tr],folds[tr])[:,sel]
        Zte=zscore_per_cohort(Xs[te],folds[te])[:,sel]
        m=make_model(model_kind).fit(Ztr,y[tr])
        p=m.predict_proba(Zte)[:,1]; oof[te]=p
        try:
            a=roc_auc_score(y[te],p); perfold[str(c)]=float(a) if np.isfinite(a) else None
        except ValueError: perfold[str(c)]=None
    valid={k:v for k,v in perfold.items() if v is not None and np.isfinite(v)}
    return {"per_fold_auroc":perfold,
            "mean_cohort_auroc":float(np.mean(list(valid.values()))) if valid else None,
            "n_valid_cohort_folds":len(valid)}

def grouped_cv(X, gsms, y, groups, cohorts, model_kind="enet", panel=15, n_splits=5, seed=0, screen="unsup", base="tree"):
    """PRIMARY estimate: subject-level StratifiedGroupKFold (no subject leakage, class-balanced,
    cohort-mixed so OOF probabilities are comparable). cohorts used only for per-cohort z-score."""
    Xs=X[gsms].T.values.astype(float); genes=np.array(X.index)
    oof=np.full(len(y),np.nan)
    ns=min(n_splits,int(np.min(np.bincount(y))), len(np.unique(groups)))
    if ns<2: return {"pooled_oof_auroc":None,"note":"too few groups/classes"}
    sgkf=StratifiedGroupKFold(n_splits=ns,shuffle=True,random_state=seed)
    for tr,te in sgkf.split(Xs,y,groups):
        sel=select_features(Xs[tr], cohorts[tr], y[tr], screen=screen, panel=panel, base=base)
        Ztr=zscore_per_cohort(Xs[tr],cohorts[tr])[:,sel]
        Zte=zscore_per_cohort(Xs[te],cohorts[te])[:,sel]
        m=make_model(model_kind).fit(Ztr,y[tr]); oof[te]=m.predict_proba(Zte)[:,1]
    ok=~np.isnan(oof)
    return {"pooled_oof_auroc":roc_auc_score(y[ok],oof[ok]) if ok.sum()>5 else None,
            "n_splits":ns,"oof":oof.tolist(),"y":y.tolist(),"genes":genes.tolist()}

# ---------- stats ----------
def bootstrap_ci(y,p,n=1000,seed=0):
    y=np.asarray(y); p=np.asarray(p); ok=~np.isnan(p); y,p=y[ok],p[ok]
    rng=np.random.default_rng(seed); aucs=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if len(np.unique(y[i]))<2: continue
        aucs.append(roc_auc_score(y[i],p[i]))
    return (float(np.percentile(aucs,2.5)),float(np.percentile(aucs,97.5))) if aucs else (None,None)

def permutation_p(y,p,n=1000,seed=0):
    y=np.asarray(y); p=np.asarray(p); ok=~np.isnan(p); y,p=y[ok],p[ok]
    obs=roc_auc_score(y,p); rng=np.random.default_rng(seed)
    null=[roc_auc_score(rng.permutation(y),p) for _ in range(n)]
    return float((np.sum(np.array(null)>=obs)+1)/(n+1)), obs

def score_benchmark(X,gsms,y,folds,genes):
    g=[x for x in genes if x in X.index]
    if len(g)<2: return None
    Xs=X.loc[g,gsms].T.values.astype(float)
    oof=np.full(len(y),np.nan)
    for c in np.unique(folds):
        te=folds==c; tr=~te
        if y[tr].sum()<3 or (y[tr]==0).sum()<3: continue
        Ztr=zscore_per_cohort(Xs[tr],folds[tr]); Zte=zscore_per_cohort(Xs[te],folds[te])
        m=LogisticRegression(max_iter=2000).fit(Ztr,y[tr]); oof[te]=m.predict_proba(Zte)[:,1]
    ok=~np.isnan(oof)
    return {"genes_used":g,"pooled_oof_auroc":roc_auc_score(y[ok],oof[ok]) if ok.sum()>5 else None,
            "ci":bootstrap_ci(y[ok],oof[ok])}

# ---------- main ----------
def pareto_curve(X,gsms,y,groups,cohorts,sizes,model_kind="enet",screen="unsup",base="tree"):
    """AUROC vs panel size -> pick the knee (locked rule: <=15 genes, ~6-10 preferred)."""
    out={}
    for p in sizes:
        r=grouped_cv(X,gsms,y,groups,cohorts,model_kind=model_kind,panel=p,screen=screen,base=base)
        out[int(p)]=r.get("pooled_oof_auroc")
        print(f"      panel={p:2d}  AUROC={out[int(p)]}")
    return out

def fs_base_headtohead(X, gsms, y, folds, panel=15, screen="unsup", model_kind="enet"):
    """Decide the PyImpetus judge (tree vs logit) from THIS data, not from past projects.
    For one contrast, run selection with both bases and report side by side: the full-data
    panel (genes + size), the HONEST cross-cohort leave-one-cohort-out AUROC (fold-internal
    selection), and runtime. Recommend by cross-cohort AUROC; tie-break smaller panel, then faster."""
    import time
    if not HAS_PYIMPETUS:
        print("   WARNING: PyImpetus not installed; both bases fall back to L1 and will be identical. "
              "Run this on Colab with PyImpetus for a real tree-vs-logit comparison.")
    Xfull=X[gsms].T.values.astype(float)          # samples x genes
    res={}
    for base in ["tree","logit"]:
        print(f"   [head-to-head] base={base} ...")
        t0=time.time()
        sel=select_features(Xfull, folds, y, screen=screen, panel=panel, base=base)   # full-data panel (identity only)
        genes=[str(g) for g in X.index[sel]]
        lo=loco(X, gsms, y, folds, model_kind=model_kind, panel=panel, screen=screen, base=base)  # honest metric
        res[base]={"panel_size":len(genes),"genes":genes,
                   "loco_mean_auroc":lo.get("mean_cohort_auroc"),
                   "loco_per_fold":lo.get("per_fold_auroc"),
                   "loco_n_folds":lo.get("n_valid_cohort_folds"),
                   "runtime_sec":round(time.time()-t0,1)}
        print(f"      base={base}: panel={res[base]['panel_size']} genes, "
              f"cross-cohort AUROC={res[base]['loco_mean_auroc']}, {res[base]['runtime_sec']}s")
    def rank(b):
        a=res[b]["loco_mean_auroc"]; a=a if a is not None else -1.0
        return (-a, res[b]["panel_size"], res[b]["runtime_sec"])
    res["recommended_base"]=sorted(["tree","logit"], key=rank)[0]
    res["decided_by"]="cross-cohort LOCO AUROC (tie-break: smaller panel, then faster)"
    print(f"   RECOMMENDED base = {res['recommended_base']}")
    return res

def shap_by_state(X, lab, gsms_contrast, y, cohorts_contrast, panel, model_kind="xgb"):
    """State-resolved SHAP (DESCRIPTIVE trajectory layer).
    Fit the binary model on the contrast's panel, then compute SHAP for ALL compendium samples
    and summarise mean|SHAP| per gene WITHIN each true stage -> the control->...->active trajectory.
    Requires the `shap` package (Colab). Returns {gene: {stage: mean_abs_shap}} + per-stage n."""
    if shap is None: return {"note":"shap not installed; run in Colab"}
    # train on the contrast (z-scored per cohort, panel genes)
    Xc=X.loc[panel, gsms_contrast].T.values.astype(float)
    Zc=zscore_per_cohort(Xc, cohorts_contrast)
    model=make_model(model_kind).fit(Zc, y)
    # explain across ALL compendium samples, grouped by their true 5-state stage
    comp=lab[(lab.set_role=="compendium") & (lab.hiv!="positive")]
    stages=["control","LTBI","incipient","subclinical","active"]
    comp=comp[comp.stage.isin(stages)]
    Xall=X.loc[panel, comp.gsm].T.values.astype(float)
    Zall=zscore_per_cohort(Xall, comp["cohort"].map(fold_of).values)
    try: expl=shap.TreeExplainer(model); sv=expl.shap_values(Zall)
    except Exception: expl=shap.LinearExplainer(model,Zc); sv=expl.shap_values(Zall)
    sv=sv[1] if isinstance(sv,list) else sv
    sdf=pd.DataFrame(np.abs(sv),columns=panel); sdf["stage"]=comp["stage"].values
    traj={g:{st:float(sdf[sdf.stage==st][g].mean()) for st in stages} for g in panel}
    return {"trajectory_mean_abs_shap":traj,"n_per_stage":{st:int((comp.stage==st).sum()) for st in stages}}

def score_benchmark_cv(X,gsms,y,groups,cohorts,genes,n_splits=5,seed=0):
    g=[x for x in genes if x in X.index]
    if len(g)<2: return None
    Xs=X.loc[g,gsms].T.values.astype(float)
    ns=min(n_splits,int(np.min(np.bincount(y))),len(np.unique(groups)))
    if ns<2: return None
    oof=np.full(len(y),np.nan)
    sgkf=StratifiedGroupKFold(n_splits=ns,shuffle=True,random_state=seed)
    for tr,te in sgkf.split(Xs,y,groups):
        Ztr=zscore_per_cohort(Xs[tr],cohorts[tr]); Zte=zscore_per_cohort(Xs[te],cohorts[te])
        m=LogisticRegression(max_iter=2000).fit(Ztr,y[tr]); oof[te]=m.predict_proba(Zte)[:,1]
    ok=~np.isnan(oof)
    return {"genes_used":g,"auroc":roc_auc_score(y[ok],oof[ok]) if ok.sum()>5 else None,
            "ci":bootstrap_ci(y[ok],oof[ok])}

def univariate_gene_check(X,gsms,y,cohorts_raw,genes,min_per_class=3):
    """Per-gene authenticity, WITHIN each real cohort (never across platforms):
    direction-aware within-cohort AUROC (raw expression as the score, so AUROC>0.5 means
    higher-in-positives), the per-cohort direction sign, and whether the sign is consistent
    across both-class cohorts. Only cohorts with >=min_per_class of each class are scored."""
    out={}; gsms=list(gsms); y=np.asarray(y); cohorts_raw=np.asarray(cohorts_raw)
    for gene in genes:
        if gene not in X.index: out[gene]={"present":False}; continue
        xg=np.asarray(X.loc[gene,gsms].values,dtype=float)
        wc={}; signs={}
        for c in np.unique(cohorts_raw):
            m=cohorts_raw==c
            if y[m].sum()>=min_per_class and (y[m]==0).sum()>=min_per_class:
                try: wc[str(c)]=float(roc_auc_score(y[m],xg[m]))   # raw score -> direction-aware
                except ValueError: pass
                signs[str(c)]=int(np.sign(xg[m][y[m]==1].mean()-xg[m][y[m]==0].mean()))
        sgn=[s for s in signs.values() if s!=0]
        out[gene]={"present":True,"within_cohort_auroc":wc,
                   "mean_within_cohort_auroc":float(np.mean(list(wc.values()))) if wc else None,
                   "per_cohort_direction":signs,
                   "direction_consistent":(len(set(sgn))==1) if sgn else None,
                   "n_bothclass_cohorts":len(wc)}
    return out

def panel_bothclass_eval(X,gsms,y,cohorts_raw,genes,min_per_class=5,seed=0,training_overlap=()):
    """Panel scored honestly for a compendium where most cohorts are single-class:
    (a) within-cohort internal CV on each both-class cohort (best case), and
    (b) cross-cohort leave-one-cohort-out AMONG both-class cohorts only (generalization).
    Pooled grouped-CV over single-class cohorts is intentionally avoided (it is misleading
    under per-cohort z-scoring, the trap this project already hit).
    training_overlap = cohorts whose samples overlap the REFERENCE panel's own training set
    (e.g. GSE19491 contains Berry London GSE19439/GSE19444, on which Asif4 was derived). Those
    cohorts are scored but EXCLUDED from the independent-only headline, because a panel tested
    on its own training data is optimistically biased."""
    from sklearn.model_selection import StratifiedKFold
    g=[x for x in genes if x in X.index]
    if len(g)<2: return {"genes_used":g,"note":"<2 genes present"}
    gsms=list(gsms); y=np.asarray(y); cohorts_raw=np.asarray(cohorts_raw); ov=set(training_overlap)
    Xs=X.loc[g,gsms].T.values.astype(float)
    both=[c for c in np.unique(cohorts_raw)
          if y[cohorts_raw==c].sum()>=min_per_class and (y[cohorts_raw==c]==0).sum()>=min_per_class]
    wc={}
    for c in both:
        m=cohorts_raw==c; Xi=Xs[m]; yi=y[m]; k=min(5,int(np.min(np.bincount(yi))))
        if k<2: continue
        oof=np.full(len(yi),np.nan)
        for tr,te in StratifiedKFold(n_splits=k,shuffle=True,random_state=seed).split(Xi,yi):
            sc=Xi[tr].mean(0); sd=Xi[tr].std(0)+1e-9
            mdl=LogisticRegression(max_iter=2000).fit((Xi[tr]-sc)/sd,yi[tr])
            oof[te]=mdl.predict_proba((Xi[te]-sc)/sd)[:,1]
        ok=~np.isnan(oof)
        if ok.sum()>5: wc[str(c)]=float(roc_auc_score(yi[ok],oof[ok]))
    cc={}
    for c in both:
        te=cohorts_raw==c; tr=(~te)&np.isin(cohorts_raw,both)
        if tr.sum()<10 or y[tr].sum()<3 or (y[tr]==0).sum()<3: continue
        Ztr=zscore_per_cohort(Xs[tr],cohorts_raw[tr]); Zte=zscore_per_cohort(Xs[te],cohorts_raw[te])
        mdl=LogisticRegression(max_iter=2000).fit(Ztr,y[tr]); p=mdl.predict_proba(Zte)[:,1]
        try: cc[str(c)]=float(roc_auc_score(y[te],p))
        except ValueError: pass
    ind_wc=[v for c,v in wc.items() if c not in ov]; ind_cc=[v for c,v in cc.items() if c not in ov]
    return {"genes_used":g,"both_class_cohorts":[str(c) for c in both],
            "training_overlap_cohorts":sorted(ov),
            "within_cohort_auroc":wc,
            "cross_cohort_loco_auroc":cc,
            "mean_within_cohort_auroc_ALL":float(np.mean(list(wc.values()))) if wc else None,
            "mean_within_cohort_auroc_INDEPENDENT":float(np.mean(ind_wc)) if ind_wc else None,
            "mean_cross_cohort_auroc_INDEPENDENT":float(np.mean(ind_cc)) if ind_cc else None,
            "note":"INDEPENDENT means exclude training-overlap cohorts; that is the honest number"}

def confounder_corr(X,gsms,genes,cov_path="sample_covariates.csv"):
    """Per-gene Spearman of expression vs age and vs sequencing depth (if covariates present)."""
    if not os.path.exists(cov_path): return {"note":f"{cov_path} not found; confounder corr skipped"}
    cov=pd.read_csv(cov_path); key='gsm' if 'gsm' in cov.columns else cov.columns[0]
    cov=cov.set_index(key); gl=list(gsms); res={}
    for gene in genes:
        if gene not in X.index: continue
        xg=np.asarray(X.loc[gene,gl].values,dtype=float); r={}
        for col in ['age','log10_depth']:
            if col in cov.columns:
                c=cov[col].reindex(gl).values.astype(float); ok=np.isfinite(c)&np.isfinite(xg)
                if ok.sum()>10:
                    rho,p=stats.spearmanr(xg[ok],c[ok])
                    r[col]={"spearman_rho":float(rho),"p":float(p),"n":int(ok.sum())}
        res[gene]=r
    return res

def panel_authenticity(X,gsms,y,cohorts_raw,genes,cov_path="sample_covariates.csv",training_overlap=()):
    """Validate a reference panel on THIS compendium before citing it (answers circularity):
    identity (all genes present under correct HGNC names), per-gene within-cohort AUROC +
    direction consistency, the panel within-cohort and cross-cohort (both-class cohorts only),
    and whether age/depth confound the genes. All within-cohort so platforms never mix.
    training_overlap names cohorts that contain the reference panel's own training samples
    (Asif4 was derived on Berry London GSE19439/GSE19444, both inside our GSE19491), so those
    are excluded from the independent headline."""
    present=[g for g in genes if g in X.index]; missing=[g for g in genes if g not in X.index]
    return {"identity":{"present":present,"missing":missing,"all_present":len(missing)==0},
            "caveat":("GSE19491 contains Berry London GSE19439 (Asif4 training) and GSE19444 "
                      "(Asif4 validation); it is NOT independent for Asif4. GSE37250 is the "
                      "independent cohort."),
            "panel":panel_bothclass_eval(X,gsms,y,cohorts_raw,genes,training_overlap=training_overlap),
            "per_gene":univariate_gene_check(X,gsms,y,cohorts_raw,present),
            "confounder_spearman":confounder_corr(X,gsms,present,cov_path)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="expr_merged_v4_8cohorts.parquet")
    ap.add_argument("--labels",default="tb_sample_labels_v4_withexpr.csv")
    ap.add_argument("--out",default="results")
    ap.add_argument("--panel",type=int,default=15)
    ap.add_argument("--model",default="enet",choices=["enet","xgb","lgb","cat"])
    ap.add_argument("--base",default="tree",choices=["tree","logit"],
                    help="PyImpetus internal judge model for feature selection")
    ap.add_argument("--headtohead",default="",
                    help="if set to a contrast name (e.g. progression_vs_contact), run ONLY the "
                         "tree-vs-logit selection comparison on that contrast and exit")
    a=ap.parse_args()
    os.makedirs(a.out,exist_ok=True)
    X,lab=load(a.data,a.labels)
    # drop sex-marker genes (reversible, modeling-time only)
    X=X.drop(index=[g for g in SEX_GENES if g in X.index])
    # ---- optional: decide the FS base model from this data, then stop ----
    if a.headtohead:
        gsms,y,folds,groups=contrast(lab,a.headtohead)
        print(f"[head-to-head on {a.headtohead}] n={len(y)} pos={int(y.sum())} neg={int((y==0).sum())}")
        htt=fs_base_headtohead(X,gsms,y,folds,panel=a.panel,screen="unsup",model_kind=a.model)
        json.dump(htt,open(os.path.join(a.out,"fs_base_headtohead.json"),"w"),indent=1)
        print("saved",os.path.join(a.out,"fs_base_headtohead.json")); return
    RESULTS={"config":{"panel":a.panel,"model":a.model,"base":a.base,"pyimpetus":HAS_PYIMPETUS}}
    for kind in ["triage","progression_vs_contact","progression_vs_latent"]:
        gsms,y,folds,groups=contrast(lab,kind)
        print(f"[{kind}] n={len(y)} pos={int(y.sum())} neg={int((y==0).sum())} cohorts={sorted(set(folds))}")
        # PRIMARY: subject-level grouped CV, UNSUPERVISED screen (headline)
        g=grouped_cv(X,gsms,y,groups,folds,model_kind=a.model,panel=a.panel,screen="unsup",base=a.base)
        oof=np.array(g["oof"]); yy=np.array(g["y"]); ok=~np.isnan(oof)
        g["ci"]=bootstrap_ci(yy[ok],oof[ok]); g["perm_p"],g["obs_auroc"]=permutation_p(yy[ok],oof[ok])
        g["benchmarks"]={n:score_benchmark_cv(X,gsms,y,groups,folds,gg) for n,gg in BENCHMARKS.items()}
        # Benchmark-authenticity pass: validate Asif's own 4-gene panel on THIS compendium
        # before citing it as a reference (answers the circularity concern). Triage is the
        # 4-gene panel's natural home (active-TB diagnostic signature).
        if kind=="triage":
            cohorts_raw=lab.set_index("gsm").loc[gsms,"cohort"].values   # REAL cohort (no Berry merge)
            # GSE19491 overlaps Asif4's own training (Berry London GSE19439/GSE19444) -> not independent
            RESULTS["asif4_reference_authenticity"]=panel_authenticity(
                X,gsms,y,cohorts_raw,BENCHMARKS["Asif4"],training_overlap={"GSE19491"})
            auth=RESULTS["asif4_reference_authenticity"]; pn=auth["panel"]
            print(f"   Asif4 authenticity: all_present={auth['identity']['all_present']} "
                  f"within-cohort INDEPENDENT AUROC={pn.get('mean_within_cohort_auroc_INDEPENDENT')} "
                  f"cross-cohort INDEPENDENT AUROC={pn.get('mean_cross_cohort_auroc_INDEPENDENT')} "
                  f"(all per-cohort: {pn.get('within_cohort_auroc')}; overlap excluded: {pn.get('training_overlap_cohorts')})")
        # SENSITIVITY: same grouped CV with the SUPERVISED screen (must stay fold-internal)
        gs=grouped_cv(X,gsms,y,groups,folds,model_kind=a.model,panel=a.panel,screen="sup",base=a.base)
        # SECONDARY: cross-cohort generalization among both-class cohorts
        loco_r=loco(X,gsms,y,folds,model_kind=a.model,panel=a.panel,screen="unsup",base=a.base)
        RESULTS[kind]={"primary_grouped_cv_unsup":{k:v for k,v in g.items() if k not in ("oof","y","genes")},
                       "sensitivity_grouped_cv_sup":{"pooled_oof_auroc":gs.get("pooled_oof_auroc")},
                       "secondary_leave_one_cohort_out":loco_r}
        print(f"   PRIMARY (unsup screen) grouped-CV AUROC={g['pooled_oof_auroc']} CI={g['ci']} perm_p={g['perm_p']}")
        print(f"   SENSITIVITY (sup screen) grouped-CV AUROC={gs.get('pooled_oof_auroc')}")
        print(f"   cross-cohort mean AUROC={loco_r['mean_cohort_auroc']} ({loco_r['n_valid_cohort_folds']} both-class cohorts)")
        # Pareto curve (panel size vs AUROC) + state-resolved SHAP on the HEADLINE progression contrast
        if kind=="progression_vs_contact":
            print("   Pareto curve (AUROC vs panel size):")
            RESULTS[kind]["pareto"]=pareto_curve(X,gsms,y,groups,folds,[2,4,6,8,10,12,15],model_kind=a.model,base=a.base)
            panel_genes=X.index[np.argsort(X[gsms].T.values.var(0))[::-1][:a.panel]].tolist()  # placeholder panel for SHAP demo
            try:
                sel=select_features(X[gsms].T.values.astype(float), folds, y, screen="unsup", panel=a.panel, base=a.base)
                panel_genes=X.index[sel].tolist()
            except Exception: pass
            RESULTS[kind]["final_panel"]=panel_genes
            RESULTS[kind]["state_resolved_shap"]=shap_by_state(X,lab,gsms,y,folds,panel_genes,model_kind=a.model)
        json.dump(RESULTS,open(os.path.join(a.out,"phase1_results.json"),"w"),indent=1)
    print("saved",os.path.join(a.out,"phase1_results.json"))

if __name__=="__main__":
    main()

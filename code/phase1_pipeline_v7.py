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

# Pre-screen width before PyImpetus. PyImpetus scales terribly with feature count
# (2000 genes took 1-2 h PER selection), so screen hard to a few hundred first.
# 500 chosen from data: cross-cohort signal is flat from 500 to 2000 (progression proxy
# 0.66 at 500 vs 0.68 at 2000, noise-level), so the 500-2000 band adds no real signal.
K_VAR_DEFAULT=500
# PyImpetus Markov-blanket config (tuned; same for both base models so the comparison is fair)
PPI_PARAMS=dict(p_val_thresh=0.05, num_simul=20, simul_size=0.2, simul_type=1,
                sig_test_type="non-parametric", cv=5, random_state=0, n_jobs=-1, verbose=0)

def _pyimpetus_base(base):
    """The internal 'judge' model PyImpetus uses to test conditional dependence.
       'tree'  = DecisionTree(max_depth=5): sparser blanket, faster, can latch onto a cohort's quirks.
       'logit' = LogisticRegression: larger blanket, slower, often travels better across platforms."""
    if base=="logit":
        return LogisticRegression(max_iter=2000)
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=5, random_state=0)

def select_features(Xraw_tr, cohorts_tr, ytr, screen="unsup", k_var=None, panel=15, base="tree"):
    """two-stage, fold-internal: batch-robust screen (raw, top k_var) -> PyImpetus Markov blanket
       (base='tree' or 'logit') on the z-scored reduced set. L1-logistic fallback if PyImpetus absent."""
    if k_var is None: k_var=K_VAR_DEFAULT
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
def pareto_curve(X,gsms,y,groups,cohorts,sizes,model_kind="enet",screen="unsup",base="tree",seed=0):
    """AUROC vs panel size -> pick the knee (locked rule: <=15 genes, ~6-10 preferred).
    FAST nested version: select the full blanket ONCE per fold (up to max size), rank the
    chosen genes by |logistic coef| on the TRAINING fold (leakage-free), then score nested
    top-k subsets. Turns 7x5 PyImpetus selections into 5 with no loss of rigour; the curve is
    nested and monotone. Final panel still comes from the separate full selection, not this curve."""
    Xs=X[gsms].T.values.astype(float)
    ns=min(5,int(np.min(np.bincount(y))),len(np.unique(groups)))
    if ns<2: return {int(p):None for p in sizes}
    maxp=max(sizes); sgkf=StratifiedGroupKFold(n_splits=ns,shuffle=True,random_state=seed)
    oof={int(p):np.full(len(y),np.nan) for p in sizes}
    for tr,te in sgkf.split(Xs,y,groups):
        sel=select_features(Xs[tr], cohorts[tr], y[tr], screen=screen, panel=maxp, base=base)  # ONE selection
        if len(sel)==0: continue
        Ztr=zscore_per_cohort(Xs[tr],cohorts[tr]); Zte=zscore_per_cohort(Xs[te],cohorts[te])
        lr=LogisticRegression(max_iter=2000).fit(Ztr[:,sel],y[tr])        # rank selected genes (train only)
        order=sel[np.argsort(np.abs(lr.coef_[0]))[::-1]]
        for p in sizes:
            s=order[:p]
            if len(s)<1: continue
            m=make_model(model_kind).fit(Ztr[:,s],y[tr]); oof[int(p)][te]=m.predict_proba(Zte[:,s])[:,1]
    out={}
    for p in sizes:
        o=oof[int(p)]; ok=~np.isnan(o)
        try: out[int(p)]=float(roc_auc_score(y[ok],o[ok])) if ok.sum()>5 else None
        except ValueError: out[int(p)]=None
        print(f"      panel={p:2d}  AUROC={out[int(p)]}")
    return out

def fs_base_headtohead(X, gsms, y, folds, panel=15, screen="unsup", model_kind="enet", out_json=None):
    """Decide the PyImpetus judge (tree vs logit) from THIS data, not from past projects.
    For one contrast, run selection with both bases and report side by side: the full-data
    panel (genes + size), the HONEST cross-cohort leave-one-cohort-out AUROC (fold-internal
    selection), and runtime. Recommend by cross-cohort AUROC; tie-break smaller panel, then faster.
    Checkpoints to out_json after EACH base, so a disconnect mid-run still leaves the first result."""
    import time
    if not HAS_PYIMPETUS:
        print("   WARNING: PyImpetus not installed; both bases fall back to L1 and will be identical. "
              "Run this on Colab with PyImpetus for a real tree-vs-logit comparison.")
    Xfull=X[gsms].T.values.astype(float)          # samples x genes
    res={}
    if out_json and os.path.exists(out_json):     # RESUME: reuse any base already checkpointed to Drive
        try:
            prev=json.load(open(out_json)); res={k:v for k,v in prev.items() if k in ("tree","logit")}
            if res: print(f"   resuming; already have: {list(res)} (will not recompute)",flush=True)
        except Exception: res={}
    for base in ["tree","logit"]:
        if res.get(base,{}).get("loco_mean_auroc") is not None:
            print(f"   [head-to-head] base={base} already done, skipping",flush=True); continue
        print(f"   [head-to-head] base={base} ...",flush=True)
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
              f"cross-cohort AUROC={res[base]['loco_mean_auroc']}, {res[base]['runtime_sec']}s",flush=True)
        if out_json:                               # checkpoint after each base
            json.dump(res,open(out_json,"w"),indent=1); print(f"      checkpointed -> {out_json}",flush=True)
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

def _sex01(cov,gl):
    """Map a messy sex column (female/f/male/m/na) to 0.0=female, 1.0=male, nan otherwise."""
    if 'sex' not in cov.columns: return None
    s=cov['sex'].reindex(gl).astype(str).str.strip().str.lower().str[0]
    return s.map({'f':0.0,'m':1.0}).values.astype(float)

# Major blood cell populations for the MCP-counter composition proxy (skip Endothelial/Fibroblasts: not blood)
_BLOOD_CELLS=["T cells","CD8 T cells","Cytotoxic lymphocytes","B lineage","NK cells",
              "Monocytic lineage","Myeloid dendritic cells","Neutrophils"]

def cell_scores(X, gsms, mcp_path="MCP_genes.txt"):
    """Fast MCP-counter-style blood-composition proxy: per cell type, the mean of its z-scored marker
    genes, then standardized across samples. A panel gene that strongly tracks one of these is largely
    a cell-proportion marker, not a cell-intrinsic signal. Returns {cell_type: standardized score array}."""
    if not os.path.exists(mcp_path): return {}
    try:
        mcp=pd.read_csv(mcp_path, sep="\t")
    except Exception: return {}
    mcp.columns=[str(c).strip().strip('"') for c in mcp.columns]
    hug,pop="HUGO symbols","Cell population"
    if hug not in mcp.columns or pop not in mcp.columns: return {}
    mcp[hug]=mcp[hug].astype(str).str.strip().str.strip('"'); mcp[pop]=mcp[pop].astype(str).str.strip().str.strip('"')
    gl=list(gsms); out={}
    for ct in _BLOOD_CELLS:
        markers=[g for g in mcp.loc[mcp[pop]==ct,hug].tolist() if g in X.index]
        if len(markers)<3: continue
        M=X.loc[markers,gl].T.values.astype(float)
        Mz=(M-np.nanmean(M,0))/(np.nanstd(M,0)+1e-9)
        s=np.nanmean(Mz,1); s=(s-np.nanmean(s))/(np.nanstd(s)+1e-9)
        out[ct]=s
    return out

def confounder_corr(X,gsms,genes,cov_path="sample_covariates.csv",cell=None):
    """Per-gene Spearman of expression vs age, depth, SEX, and (if `cell` given) each blood CELL-TYPE
    score. A strong rho vs a cell type means the gene is largely a cell-proportion marker."""
    if not os.path.exists(cov_path) and not cell: return {"note":f"{cov_path} not found; confounder corr skipped"}
    gl=list(gsms); res={}; sx=None; cov=None
    if os.path.exists(cov_path):
        cov=pd.read_csv(cov_path); key='gsm' if 'gsm' in cov.columns else cov.columns[0]
        cov=cov.set_index(key); sx=_sex01(cov,gl)
    for gene in genes:
        if gene not in X.index: continue
        xg=np.asarray(X.loc[gene,gl].values,dtype=float); r={}
        if cov is not None:
            for col in ['age','log10_depth']:
                if col in cov.columns:
                    c=cov[col].reindex(gl).values.astype(float); ok=np.isfinite(c)&np.isfinite(xg)
                    if ok.sum()>10:
                        rho,p=stats.spearmanr(xg[ok],c[ok])
                        r[col]={"spearman_rho":float(rho),"p":float(p),"n":int(ok.sum())}
            if sx is not None:
                ok=np.isfinite(sx)&np.isfinite(xg)
                if ok.sum()>10:
                    rho,p=stats.spearmanr(xg[ok],sx[ok])
                    r["sex"]={"spearman_rho":float(rho),"p":float(p),"n":int(ok.sum())}
        if cell:
            for ct,s in cell.items():
                ok=np.isfinite(s)&np.isfinite(xg)
                if ok.sum()>10:
                    rho,p=stats.spearmanr(xg[ok],s[ok])
                    r[f"cell:{ct}"]={"spearman_rho":float(rho),"p":float(p),"n":int(ok.sum())}
        res[gene]=r
    return res

def class_balance(lab, kind, cov_path="sample_covariates.csv", X=None, mcp_path="MCP_genes.txt"):
    """Is a confounder imbalanced between the two classes? Compares age, depth, sex, and (if X given)
    each blood CELL-TYPE score between pos and neg. A big gap means it could masquerade as signal."""
    gsms,y,folds,groups=contrast(lab,kind); y=np.asarray(y); out={}
    if os.path.exists(cov_path):
        cov=pd.read_csv(cov_path); key='gsm' if 'gsm' in cov.columns else cov.columns[0]; cov=cov.set_index(key)
        for col in ['age','log10_depth']:
            if col in cov.columns:
                v=cov[col].reindex(gsms).values.astype(float)
                pos=v[(y==1)&np.isfinite(v)]; neg=v[(y==0)&np.isfinite(v)]
                if len(pos)>3 and len(neg)>3:
                    try: p=float(stats.mannwhitneyu(pos,neg).pvalue)
                    except Exception: p=None
                    out[col]={"pos_mean":float(np.mean(pos)),"neg_mean":float(np.mean(neg)),
                              "mannwhitney_p":p,"n_pos":int(len(pos)),"n_neg":int(len(neg))}
        sx=_sex01(cov,gsms)
        if sx is not None:
            pm=sx[(y==1)&np.isfinite(sx)]; nm=sx[(y==0)&np.isfinite(sx)]
            if len(pm)>3 and len(nm)>3:
                out["sex_fraction_male"]={"pos":float(np.mean(pm)),"neg":float(np.mean(nm)),
                                          "n_pos":int(len(pm)),"n_neg":int(len(nm))}
    if X is not None:
        for ct,s in cell_scores(X,gsms,mcp_path).items():
            pos=s[(y==1)&np.isfinite(s)]; neg=s[(y==0)&np.isfinite(s)]
            if len(pos)>3 and len(neg)>3:
                out[f"cell:{ct}"]={"pos_mean":float(np.mean(pos)),"neg_mean":float(np.mean(neg)),
                                   "n_pos":int(len(pos)),"n_neg":int(len(neg))}
    return out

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

def _gene_cross_loco(X,gsms,y,folds,gene):
    """Single-gene cross-cohort (leave-one-cohort-out, pooled) AUROC via a 1-feature logistic.
    score_benchmark needs >=2 genes, so per-gene cross-cohort gets its own tiny scorer."""
    if gene not in X.index: return None
    xs=np.asarray(X.loc[gene,gsms].values,dtype=float).reshape(-1,1)
    oof=np.full(len(y),np.nan)
    for c in np.unique(folds):
        te=folds==c; tr=~te
        if y[tr].sum()<3 or (y[tr]==0).sum()<3: continue
        ztr=zscore_per_cohort(xs[tr],folds[tr]); zte=zscore_per_cohort(xs[te],folds[te])
        m=LogisticRegression(max_iter=2000).fit(ztr,y[tr]); oof[te]=m.predict_proba(zte)[:,1]
    ok=~np.isnan(oof)
    return float(roc_auc_score(y[ok],oof[ok])) if ok.sum()>5 else None

def _residualize(G_tr, C_tr, G_te, C_te):
    """Remove the part of each gene explained by cell composition: fit gene ~ cells on TRAIN (OLS with
    intercept), subtract the fitted part on both train and test using TRAIN coefficients (leakage-free)."""
    A_tr=np.column_stack([np.ones(len(C_tr)),C_tr]); A_te=np.column_stack([np.ones(len(C_te)),C_te])
    coef,_,_,_=np.linalg.lstsq(A_tr,G_tr,rcond=None)
    return G_tr-A_tr@coef, G_te-A_te@coef

def fair_benchmark(X, lab, kind, panels, n_splits=5, seed=0, n_boot=2000):
    """Hold EVERY panel to the same stick, WITH significance. Subject-grouped CV OOF for:
      raw_auroc            = panel genes alone
      cells_plus_panel     = blood count (cell composition) + panel genes  -> the deployable model
      incremental_gain     = cells_plus_panel - cells_only, with subject-level bootstrap 95% CI and p(<=0)
      beyond_cells_auroc   = panel residualized against composition (strict composition-independent view)
    Plus the cells-only baseline. The honest winner: largest, significant incremental gain over a blood count."""
    gsms,y,folds,groups=contrast(lab,kind); y=np.asarray(y); groups=np.asarray(groups)
    cell=cell_scores(X,gsms); cts=sorted(cell)
    C=np.column_stack([cell[ct] for ct in cts]) if cts else None
    ns=min(n_splits,int(np.min(np.bincount(y))),len(np.unique(groups)))
    if ns<2: return {"note":"too few groups"}
    splits=list(StratifiedGroupKFold(n_splits=ns,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,groups))
    def oof(getF):
        p=np.full(len(y),np.nan)
        for tr,te in splits:
            Ftr,Fte=getF(tr,te)
            Ztr=zscore_per_cohort(Ftr,folds[tr]); Zte=zscore_per_cohort(Fte,folds[te])
            m=LogisticRegression(max_iter=2000).fit(Ztr,y[tr]); p[te]=m.predict_proba(Zte)[:,1]
        return p
    def auc(p): ok=~np.isnan(p); return float(roc_auc_score(y[ok],p[ok])) if ok.sum()>5 else None
    out={}; pc=oof(lambda tr,te:(C[tr],C[te])) if C is not None else None
    if pc is not None: out["_cells_only_baseline"]={"auroc":auc(pc),"n_cell_types":len(cts)}
    rng=np.random.default_rng(seed)
    for name,genes in panels.items():
        g=[x for x in genes if x in X.index]
        if len(g)<2: out[name]={"note":"<2 genes present"}; continue
        G=X.loc[g,gsms].T.values.astype(float)
        raw=auc(oof(lambda tr,te:(G[tr],G[te])))
        rec={"n_genes":len(g),"raw_auroc":raw}
        if C is not None:
            pf=oof(lambda tr,te:(np.column_stack([C[tr],G[tr]]),np.column_stack([C[te],G[te]])))
            pr=oof(lambda tr,te:_residualize(G[tr],C[tr],G[te],C[te]))
            rec["cells_plus_panel_auroc"]=auc(pf); rec["beyond_cells_auroc"]=auc(pr)
            ok=~(np.isnan(pf)|np.isnan(pc)); yy=y[ok]; a=pc[ok]; b=pf[ok]; gg=groups[ok]; uniq=np.unique(gg)
            rec["incremental_gain"]=auc(pf)-auc(pc)
            bs=[]
            for _ in range(n_boot):
                s=rng.choice(uniq,len(uniq),replace=True); idx=np.concatenate([np.where(gg==u)[0] for u in s])
                if len(np.unique(yy[idx]))<2: continue
                bs.append(roc_auc_score(yy[idx],b[idx])-roc_auc_score(yy[idx],a[idx]))
            bs=np.array(bs)
            rec["gain_ci95"]=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
            rec["gain_p_le_0"]=float((bs<=0).mean())
        out[name]=rec
    return out

def _confounder_matrix(X, gsms, cov_path, mcp_path="MCP_genes.txt"):
    """Build a per-sample confounder matrix: age, depth, sex, and each blood cell-type score (those
    available). NaNs imputed to column mean; all-NaN columns dropped. Returns (Z, names)."""
    cols=[]; names=[]
    if os.path.exists(cov_path):
        cov=pd.read_csv(cov_path); key='gsm' if 'gsm' in cov.columns else cov.columns[0]; cov=cov.set_index(key)
        for c in ['age','log10_depth']:
            if c in cov.columns:
                v=cov[c].reindex(gsms).values.astype(float)
                if np.isfinite(v).sum()>=10: cols.append(v); names.append(c)
        sx=_sex01(cov,gsms)
        if sx is not None and np.isfinite(sx).sum()>=10: cols.append(sx); names.append("sex")
    for ct,s in cell_scores(X,gsms,mcp_path).items():
        cols.append(s); names.append("cell:"+ct)
    if not cols: return None,[]
    Z=np.column_stack(cols).astype(float)
    for j in range(Z.shape[1]):   # impute NaN -> column mean
        col=Z[:,j]; mu=np.nanmean(col); col[~np.isfinite(col)]=mu if np.isfinite(mu) else 0.0; Z[:,j]=col
    return Z,names

def within_cohort_fairbench(X, lab, kind, panels, cov_path="sample_covariates.csv",
                            mcp_path="MCP_genes.txt", min_per_class=10, n_splits=4, seed=0):
    """Honest cross-platform comparison: score EACH real cohort separately (no platform pooling), raw and
    AFTER adjusting out age/sex/depth/cell-composition (leakage-free residualization), for every panel plus
    a confounder-only baseline. Average per-cohort AUROCs. This is the fair triage comparison."""
    from sklearn.model_selection import StratifiedKFold
    gsms,y,folds,groups=contrast(lab,kind); y=np.asarray(y); gsms=list(gsms)
    cohorts_raw=np.asarray(lab.set_index("gsm").loc[gsms,"cohort"].values)
    per_cohort={}
    for c in np.unique(cohorts_raw):
        idx=np.where(cohorts_raw==c)[0]; yi=y[idx]
        if yi.sum()<min_per_class or (yi==0).sum()<min_per_class: continue
        gsms_i=[gsms[j] for j in idx]
        Z,znames=_confounder_matrix(X,gsms_i,cov_path,mcp_path)
        k=min(n_splits,int(np.min(np.bincount(yi))))
        if k<2: continue
        splits=list(StratifiedKFold(n_splits=k,shuffle=True,random_state=seed).split(np.zeros((len(yi),1)),yi))
        def cv(getF):
            oof=np.full(len(yi),np.nan)
            for tr,te in splits:
                Ftr,Fte=getF(tr,te)
                mu=Ftr.mean(0); sd=Ftr.std(0)+1e-9
                m=LogisticRegression(max_iter=2000).fit((Ftr-mu)/sd,yi[tr]); oof[te]=m.predict_proba((Fte-mu)/sd)[:,1]
            ok=~np.isnan(oof)
            return float(roc_auc_score(yi[ok],oof[ok])) if ok.sum()>5 and len(np.unique(yi[ok]))>1 else None
        cr={"n_pos":int(yi.sum()),"n_neg":int((yi==0).sum())}
        if Z is not None: cr["_baseline_confounders_only"]=cv(lambda tr,te:(Z[tr],Z[te]))
        for name,genes in panels.items():
            g=[x for x in genes if x in X.index]
            if len(g)<2: continue
            G=X.loc[g,gsms_i].T.values.astype(float)
            raw=cv(lambda tr,te:(G[tr],G[te]))
            adj=cv(lambda tr,te:_residualize(G[tr],Z[tr],G[te],Z[te])) if Z is not None else None
            cr[name]={"raw":raw,"adjusted":adj,"n_genes":len(g)}
        per_cohort[str(c)]=cr
    # average across cohorts
    avg={}
    names=set()
    for c,cr in per_cohort.items():
        for k2,v in cr.items():
            if isinstance(v,dict) and "raw" in v: names.add(k2)
    def meanof(key,sub):
        vals=[cr[key][sub] for cr in per_cohort.values() if key in cr and cr[key].get(sub) is not None]
        return float(np.mean(vals)) if vals else None
    base=[cr["_baseline_confounders_only"] for cr in per_cohort.values() if cr.get("_baseline_confounders_only") is not None]
    avg["_baseline_confounders_only"]=float(np.mean(base)) if base else None
    for nm in names: avg[nm]={"raw_mean":meanof(nm,"raw"),"adjusted_mean":meanof(nm,"adjusted")}
    return {"per_cohort":per_cohort,"cohort_mean":avg,"confounders_adjusted_for":znames if 'znames' in dir() else []}

def _rank_by_fulldata_coef(X,gsms,y,folds,genes):
    """Order a gene list by |logistic coefficient| fit on ALL data (z-scored per cohort)."""
    g=[x for x in genes if x in X.index]
    if len(g)<2: return g
    Xs=X.loc[g,gsms].T.values.astype(float); Z=zscore_per_cohort(Xs,folds)
    lr=LogisticRegression(max_iter=2000).fit(Z,y)
    return [g[i] for i in np.argsort(np.abs(lr.coef_[0]))[::-1]]

def _nested_fixed_curve(X,gsms,y,groups,folds,ranked,sizes):
    """Quick size curve: score nested top-k of an already-ranked list as FIXED panels,
    within-study (grouped CV) and across-cohort (pooled LOCO). Full-data ranking, so mildly
    optimistic vs the per-fold nested curve, but needs no extra PyImpetus selection."""
    within={}; across={}
    for s in sizes:
        sub=ranked[:s]
        if len(sub)<2: within[s]=None; across[s]=None; continue
        cv=score_benchmark_cv(X,gsms,y,groups,folds,sub); cc=score_benchmark(X,gsms,y,folds,sub)
        within[s]=(cv or {}).get("auroc"); across[s]=(cc or {}).get("pooled_oof_auroc")
    return within,across

def _knee(curve):
    """Practical knee: smallest panel size whose AUROC is within 0.01 of the best size."""
    v={int(k):val for k,val in curve.items() if val is not None}
    if not v: return None
    best=max(v.values())
    for s in sorted(v):
        if v[s]>=best-0.01: return s
    return max(v,key=lambda s:v[s])

def _active_confounders(cls_bal):
    """A confounder only fakes the class signal if it is ALSO imbalanced between the two groups.
    Use effect sizes (not just p, which is tiny at large n): age gap >=3 yr, depth gap >=0.15 log10,
    sex fraction gap >=0.10. Returns the set of confounders that actually separate the classes."""
    active=set()
    a=cls_bal.get("age")
    if a and abs(a["pos_mean"]-a["neg_mean"])>=3.0: active.add("age")
    d=cls_bal.get("log10_depth")
    if d and abs(d["pos_mean"]-d["neg_mean"])>=0.15: active.add("log10_depth")
    s=cls_bal.get("sex_fraction_male")
    if s and s.get("pos") is not None and s.get("neg") is not None and abs(s["pos"]-s["neg"])>=0.10: active.add("sex")
    # blood cell-type scores are standardized, so a >=0.3 SD gap between groups is an active composition shift
    for k,v in cls_bal.items():
        if k.startswith("cell:") and abs(v["pos_mean"]-v["neg_mean"])>=0.3: active.add(k)
    return active

def _is_confounded(r, active, thresh=0.3, pmax=0.05):
    """True (returns the confounder name) only if the gene tracks an ACTIVE confounder, i.e. one that
    is imbalanced between the classes. A gene correlated with a BALANCED variable does not fake the signal."""
    for c in active:
        d=r.get(c)
        if d and abs(d.get("spearman_rho",0.0))>=thresh and d.get("p",1.0)<pmax:
            return c
    return None

def _autoclean_select(X, gsms, folds, y, panel, base, confthresh, cov_path, active, cell=None, max_iter=6):
    """Lock -> class-aware confounder-check -> drop flagged -> re-lock, until clean (or max_iter).
    Only genes that track an ACTIVE (class-imbalanced) confounder (incl. cell types) are dropped."""
    excluded=set(); trail=[]
    for it in range(1,max_iter+1):
        Xc=X.drop(index=[g for g in excluded if g in X.index])
        sel=select_features(Xc[gsms].T.values.astype(float), folds, y, screen="unsup", panel=panel, base=base)
        cand=[str(g) for g in Xc.index[sel]]
        cc=confounder_corr(Xc,gsms,cand,cov_path,cell=cell)
        flagged={g:_is_confounded(cc.get(g,{}),active,confthresh) for g in cand}
        flagged={g:c for g,c in flagged.items() if c}
        trail.append({"iter":it,"candidate":cand,"flagged":flagged})
        print(f"      autoclean iter {it}: {len(cand)} genes, flagged {list(flagged)}",flush=True)
        if not flagged: break
        excluded|=set(flagged)
    return excluded, trail

def freeze_panel(X, lab, kind, panel=15, base="logit", model_kind="xgb",
                 n_splits=5, do_stability=True, out_json=None,
                 autoclean=False, confthresh=0.3, cov_path="sample_covariates.csv"):
    """Lock a single panel for a contrast and build the FULL comparison the paper/patent needs:
      (A) full-data lock: run the selection ONCE on all the data -> THE panel (one gene list).
      (B) fold-recurrence (stability): re-run the selection inside each CV fold, count how often
          each gene is picked; genes chosen in most/all folds are the robust core.
      (C) head-to-head table: the locked panel AND every state-of-the-art panel (RISK6, RISK11,
          Sweeney3, Asif4, Asif4 sub-pairs) scored the SAME way on the SAME task -- within-study
          (subject-grouped CV) and across-cohort (leave-one-cohort-out). Apples-to-apples: all
          FIXED gene lists, so the new panel sits beside the benchmarks fairly.
      (D) per-gene: each locked gene's within-cohort (per real cohort, direction-aware) and
          across-cohort signal, so individual genes are assessed too, not just the whole panel.
    For triage, 'within/across' is against OTHER DISEASES (the hard WHO-style bar); for the
    progression contrasts it is progressors vs the chosen comparator -- the task defines it."""
    from collections import Counter
    gsms,y,folds,groups=contrast(lab,kind)
    cohorts_raw=lab.set_index("gsm").loc[gsms,"cohort"].values   # REAL cohort (no Berry merge) for within-cohort
    print(f"[freeze {kind}] n={len(y)} pos={int(y.sum())} neg={int((y==0).sum())} "
          f"cohorts={sorted(set(folds))}  base={base} panel<={panel}",flush=True)

    # blood cell-composition proxy (shared across all confounder checks below)
    cell=cell_scores(X,gsms)
    # class balance -> which confounders are ACTIVE (actually imbalanced between the two groups)
    cls_bal=class_balance(lab,kind,cov_path,X=X); active=_active_confounders(cls_bal)
    print(f"   class balance: {cls_bal}",flush=True)
    print(f"   ACTIVE confounders (imbalanced between groups, so they can fake signal): {sorted(active) or 'none'}",flush=True)
    # (0) optional autoclean: iteratively drop genes that track an ACTIVE confounder, and re-lock
    autoclean_excluded=[]; autoclean_trail=[]
    if autoclean:
        if not active:
            print("   (0) autoclean: no active confounders -> nothing to clean; locking as-is.",flush=True)
        else:
            print(f"   (0) autoclean: lock -> class-aware check (|rho|>={confthresh} vs {sorted(active)}) -> drop -> re-lock ...",flush=True)
            exc,autoclean_trail=_autoclean_select(X,gsms,folds,y,panel,base,confthresh,cov_path,active,cell=cell)
            autoclean_excluded=sorted(exc)
            print(f"       autoclean dropped {len(autoclean_excluded)}: {autoclean_excluded}",flush=True)
    Xsel=X.drop(index=[g for g in autoclean_excluded if g in X.index])   # selection matrix (clean); scoring uses full X
    Xs=Xsel[gsms].T.values.astype(float)

    # (A) full-data lock (on the cleaned matrix)
    print("   (A) full-data lock: selecting once on all data ...",flush=True)
    sel_full=select_features(Xs, folds, y, screen="unsup", panel=panel, base=base)
    locked=[str(g) for g in Xsel.index[sel_full]]
    print(f"       locked panel ({len(locked)} genes): {locked}",flush=True)
    # FINAL HARD FILTER (autoclean): the loop can stop at the cap with a few still-flagged genes in the
    # last lock. Remove any gene that still tracks an ACTIVE confounder, so the returned panel is clean.
    if autoclean and active:
        lc=confounder_corr(X,gsms,locked,cov_path,cell=cell)
        keep=[g for g in locked if not _is_confounded(lc.get(g,{}),active,confthresh)]
        dropped_final=[g for g in locked if g not in keep]
        if dropped_final:
            print(f"       final hard filter dropped still-flagged: {dropped_final}",flush=True)
        if len(keep)>=2:
            locked=keep; print(f"       CLEAN locked panel ({len(locked)} genes): {locked}",flush=True)
        else:
            print("       WARNING: <2 clean genes after hard filter; keeping unfiltered lock",flush=True)

    # (C) head-to-head comparison table: new panel + all benchmarks, FIXED genes, same task
    print("   (C) head-to-head: new panel vs state-of-the-art vs your Asif4 (within + across) ...",flush=True)
    panels={"THIS_locked_panel":locked, **BENCHMARKS}
    comparison={}
    for name,genes in panels.items():
        cv=score_benchmark_cv(X,gsms,y,groups,folds,genes)   # within-study, subject-grouped CV
        cc=score_benchmark(X,gsms,y,folds,genes)             # across-cohort, pooled LOCO
        comparison[name]={"n_genes":len([g for g in genes if g in X.index]),
                          "within_grouped_cv_auroc":(cv or {}).get("auroc"),
                          "within_ci":(cv or {}).get("ci"),
                          "across_cohort_loco_auroc":(cc or {}).get("pooled_oof_auroc"),
                          "across_ci":(cc or {}).get("ci")}
        w=comparison[name]["within_grouped_cv_auroc"]; a=comparison[name]["across_cohort_loco_auroc"]
        print(f"       {name:34s} n={comparison[name]['n_genes']:2d}  within={w}  across={a}",flush=True)
    locked_scores=comparison["THIS_locked_panel"]

    # (D) per-gene signal for the locked panel (within-cohort + across-cohort)
    print("   (D) per-gene within/across cohort for the locked panel ...",flush=True)
    pg_within=univariate_gene_check(X,gsms,y,cohorts_raw,locked)
    per_gene={}
    for g in locked:
        w=pg_within.get(g,{})
        per_gene[g]={"within_cohort_mean_auroc":w.get("mean_within_cohort_auroc"),
                     "within_cohort_per_cohort":w.get("within_cohort_auroc"),
                     "direction_consistent":w.get("direction_consistent"),
                     "across_cohort_loco_auroc":_gene_cross_loco(X,gsms,y,folds,g)}
        print(f"       {g:12s} within={per_gene[g]['within_cohort_mean_auroc']} "
              f"across={per_gene[g]['across_cohort_loco_auroc']} "
              f"dir_consistent={per_gene[g]['direction_consistent']}",flush=True)

    # (E) QUICK size curve (no extra PyImpetus): rank locked genes, score nested top-k fixed
    sizes=[s for s in [2,4,6,8,10,12,15] if s<=panel]
    print("   (E) size curve (quick, full-data ranked) ...",flush=True)
    ranked=_rank_by_fulldata_coef(X,gsms,y,folds,locked)
    qc_within,qc_across=_nested_fixed_curve(X,gsms,y,groups,folds,ranked,sizes)
    for s in sizes:
        print(f"          size={s:2d}  within={qc_within.get(s)}  across={qc_across.get(s)}",flush=True)
    knee_quick=_knee(qc_within)
    print(f"       quick knee (smallest size within 0.01 of best, within-study) ~ {knee_quick} genes",flush=True)

    # (F) stability + RIGOROUS size curve, in ONE per-fold pass (one PyImpetus selection per fold)
    stability={}; ns_used=0; pareto_within={}
    if do_stability:
        print(f"   (F) stability + rigorous size curve: re-selecting inside {n_splits} folds (slow part) ...",flush=True)
        ns=min(n_splits,int(np.min(np.bincount(y))),len(np.unique(groups)))
        if ns>=2:
            ns_used=ns
            sgkf=StratifiedGroupKFold(n_splits=ns,shuffle=True,random_state=0)
            cnt=Counter(); oofw={s:np.full(len(y),np.nan) for s in sizes}; fold_i=0
            for tr,te in sgkf.split(Xs,y,groups):
                fold_i+=1
                sel=select_features(Xs[tr], folds[tr], y[tr], screen="unsup", panel=panel, base=base)
                picks=[str(g) for g in Xsel.index[sel]]
                for g in picks: cnt[g]+=1
                if len(sel)>=1:   # nested curve: rank THIS fold's blanket on train only, score top-k on test
                    Ztr=zscore_per_cohort(Xs[tr],folds[tr]); Zte=zscore_per_cohort(Xs[te],folds[te])
                    lr=LogisticRegression(max_iter=2000).fit(Ztr[:,sel],y[tr])
                    order=sel[np.argsort(np.abs(lr.coef_[0]))[::-1]]
                    for s in sizes:
                        ss=order[:s]
                        if len(ss)<1: continue
                        m=make_model(model_kind).fit(Ztr[:,ss],y[tr]); oofw[s][te]=m.predict_proba(Zte[:,ss])[:,1]
                print(f"       fold {fold_i}/{ns}: {len(picks)} genes",flush=True)
            stability=dict(cnt.most_common())
            for s in sizes:
                o=oofw[s]; ok=~np.isnan(o)
                try: pareto_within[s]=float(roc_auc_score(y[ok],o[ok])) if ok.sum()>5 else None
                except ValueError: pareto_within[s]=None
            print("       rigorous size curve (nested, cross-validated, within-study):",flush=True)
            for s in sizes: print(f"          size={s:2d}  AUROC={pareto_within.get(s)}",flush=True)
    knee_rig=_knee(pareto_within) if pareto_within else None

    core=[g for g,c in stability.items() if c>=int(np.ceil(ns_used/2))] if ns_used else []
    in_both=[g for g in locked if g in core]
    if ns_used: print(f"       recurrent core (>= {int(np.ceil(ns_used/2))}/{ns_used} folds): {core}",flush=True)

    # final recommendation: knee size (rigorous if available), genes = top-knee of the ranked lock
    knee=knee_rig if knee_rig else knee_quick
    recommended=ranked[:knee] if knee else locked
    rec_in_core=[g for g in recommended if g in core]
    print(f"   >>> RECOMMENDED final {kind} panel ({len(recommended)} genes, knee={knee}): {recommended}",flush=True)
    if ns_used: print(f"       of which stable (in recurrent core): {rec_in_core}",flush=True)

    # confounder report on the FINAL locked panel (always, so the panel is never reported unchecked)
    locked_conf=confounder_corr(X,gsms,locked,cov_path,cell=cell)
    still_flagged={g:_is_confounded(locked_conf.get(g,{}),active,confthresh) for g in locked}
    still_flagged={g:c for g,c in still_flagged.items() if c}
    # depth-robustness is a DEPLOYABILITY note (not signal-faking): genes tracking depth even if depth is balanced
    depth_sensitive=[g for g in locked if (locked_conf.get(g,{}).get("log10_depth") or {}).get("spearman_rho",0)
                     and abs(locked_conf[g]["log10_depth"]["spearman_rho"])>=0.4]
    if still_flagged: print(f"   WARNING: locked panel still tracks an ACTIVE confounder: {still_flagged}",flush=True)
    if depth_sensitive: print(f"   NOTE (deployability): depth-sensitive genes (|rho_depth|>=0.4): {depth_sensitive}",flush=True)
    out={"contrast":kind,"base":base,"panel_cap":panel,
         "autoclean":autoclean,"autoclean_excluded":autoclean_excluded,"autoclean_trail":autoclean_trail,
         "active_confounders":sorted(active),
         "class_balance":cls_bal,"locked_panel_confounders":locked_conf,
         "still_flagged_active":still_flagged,"depth_sensitive_deployability":depth_sensitive,
         "full_data_locked_panel":locked,
         "locked_panel_scores":{"within_grouped_cv_auroc":locked_scores["within_grouped_cv_auroc"],
                                "within_ci":locked_scores["within_ci"],
                                "across_cohort_loco_auroc":locked_scores["across_cohort_loco_auroc"],
                                "across_ci":locked_scores["across_ci"]},
         "panel_comparison":comparison,
         "per_gene_locked":per_gene,
         "size_curve_quick_within":qc_within,"size_curve_quick_across":qc_across,"knee_quick":knee_quick,
         "size_curve_rigorous_within":pareto_within,"knee_rigorous":knee_rig,
         "fold_recurrence":stability,"n_folds":ns_used,
         "recurrent_core":core,"locked_and_recurrent":in_both,
         "recommended_size":knee,"recommended_final_panel":recommended,
         "recommended_final_in_stable_core":rec_in_core,
         "note":"recommended_final_panel = top-(knee) of the locked panel ranked by importance; the "
                "knee is the smallest size within 0.01 of the best (rigorous curve if present, else "
                "quick). panel_comparison = new panel vs each benchmark, FIXED genes, within (grouped-CV) "
                "and across (LOCO) cohorts, same task. per_gene_locked = gene-by-gene. recurrent_core = "
                "genes stable across folds. Report recommended_final_panel, flag which are in the core."}
    if out_json:
        json.dump(out,open(out_json,"w"),indent=1); print(f"   saved -> {out_json}",flush=True)
    print(f"   DONE {kind}: locked={len(locked)}, recommended={len(recommended)} (knee={knee}), "
          f"stable-core={len(core)}",flush=True)
    return out

def main(argv=None):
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
    ap.add_argument("--kvar",type=int,default=K_VAR_DEFAULT,
                    help="pre-screen width before PyImpetus (smaller = much faster; 300 default)")
    ap.add_argument("--numsimul",type=int,default=PPI_PARAMS["num_simul"],
                    help="PyImpetus simulations per feature (smaller = faster)")
    ap.add_argument("--contrast",default="all",
                    help="run ONE contrast (triage | progression_vs_contact | progression_vs_latent) "
                         "and merge into results, or 'all' for the three in sequence. Run one at a time "
                         "on Colab so a disconnect only costs that contrast.")
    ap.add_argument("--freeze",default="",
                    help="lock ONE panel for a contrast (e.g. triage) and exit: full-data lock + "
                         "fold-recurrence stability + fixed-panel scores -> results/<contrast>_frozen_panel.json")
    ap.add_argument("--nostability",action="store_true",
                    help="with --freeze: only the fast full-data lock (~1 selection), skip the "
                         "slower per-fold recurrence pass")
    ap.add_argument("--exclude",default="",
                    help="comma-separated genes to DROP before selection (e.g. confounders flagged by "
                         "the guards). The method then re-picks clean replacements. Applies to --freeze too.")
    ap.add_argument("--confounders",default="",
                    help="run the confounder check on ONE contrast's chosen panel and exit: per-gene age/"
                         "depth/sex correlation + class balance. Panel genes from --genes, else the frozen "
                         "panel's recommended_final_panel in results/<contrast>_frozen_panel.json.")
    ap.add_argument("--genes",default="",help="comma-separated gene list for --confounders/--fairbench (overrides the frozen panel)")
    ap.add_argument("--fairbench",default="",
                    help="hold ALL panels to the same stick on ONE contrast: raw AUROC, AUROC beyond cell "
                         "composition, and a cells-only baseline, for our panel + every benchmark. Our panel "
                         "from --genes, else recommended_final_panel in results/<contrast>_frozen_panel.json.")
    ap.add_argument("--fairwithin",default="",
                    help="WITHIN-cohort fair comparison (no platform pooling): per cohort, raw AUROC and "
                         "AUROC after adjusting out age/sex/depth/cell-composition, for our panel + every "
                         "benchmark + a confounder-only baseline, averaged across cohorts. For triage.")
    ap.add_argument("--autoclean",action="store_true",
                    help="with --freeze: auto-drop confounded genes (age/depth/sex) and re-lock until the "
                         "panel is clean, in one command. Final panel is confounder-screened by construction.")
    ap.add_argument("--confthresh",type=float,default=0.3,
                    help="autoclean/flag threshold: a gene is confounded if |Spearman rho| vs age/depth/sex "
                         ">= this with p<0.05 (default 0.3)")
    a,_=ap.parse_known_args(argv)   # parse_known_args ignores Jupyter's -f kernel.json, so it runs in-cell
    globals()["K_VAR_DEFAULT"]=a.kvar; PPI_PARAMS["num_simul"]=a.numsimul   # propagate speed knobs everywhere
    print(f"[config] kvar(pre-screen)={a.kvar}  num_simul={a.numsimul}  base={a.base}  panel={a.panel}  model={a.model}")
    os.makedirs(a.out,exist_ok=True)
    X,lab=load(a.data,a.labels)
    # drop sex-marker genes (reversible, modeling-time only)
    X=X.drop(index=[g for g in SEX_GENES if g in X.index])
    # drop any user-excluded genes (confounders flagged by the guards) so selection re-picks around them
    excl=[g.strip() for g in a.exclude.split(",") if g.strip()]
    if excl:
        drop=[g for g in excl if g in X.index]
        X=X.drop(index=drop); print(f"[exclude] dropped {len(drop)} gene(s) before selection: {drop}")
    # ---- optional: WITHIN-cohort fair comparison (no pooling; adjust age/sex/depth/cells), then stop ----
    if a.fairwithin:
        kind=a.fairwithin
        ours=[g.strip() for g in a.genes.split(",") if g.strip()]
        if not ours:
            fp=os.path.join(a.out,f"{kind}_frozen_panel.json")
            if os.path.exists(fp):
                fj=json.load(open(fp)); ours=fj.get("recommended_final_panel") or fj.get("full_data_locked_panel")
        panels={}
        if ours: panels["THIS_panel"]=ours
        panels.update(BENCHMARKS)
        print(f"[fairwithin {kind}] panels: {list(panels)}")
        fw=within_cohort_fairbench(X,lab,kind,panels)
        cm=fw["cohort_mean"]
        print(f"   cohorts used: {list(fw['per_cohort'])}")
        print(f"   confounder-only baseline (age/sex/depth/cells), cohort-mean AUROC: {cm.get('_baseline_confounders_only')}")
        print(f"   {'panel':24s} {'raw_mean':>8s}  {'adjusted_mean':>13s}  {'gain_vs_baseline':>16s}")
        base=cm.get("_baseline_confounders_only")
        for nm,v in cm.items():
            if nm=="_baseline_confounders_only" or not isinstance(v,dict): continue
            adj=v.get("adjusted_mean"); gain=(adj-base) if (adj is not None and base is not None) else None
            rawm=v.get("raw_mean")
            print(f"   {nm:24s} {('%.3f'%rawm) if rawm is not None else '  -  ':>8s}  {('%.3f'%adj) if adj is not None else '  -  ':>13s}  {('%+.3f'%gain) if gain is not None else '  -  ':>16s}")
        json.dump(fw,open(os.path.join(a.out,f"{kind}_fairwithin.json"),"w"),indent=1)
        print(f"   saved -> {os.path.join(a.out,f'{kind}_fairwithin.json')}"); return
    # ---- optional: fair benchmark (every panel to the same cell-composition stick), then stop ----
    if a.fairbench:
        kind=a.fairbench
        ours=[g.strip() for g in a.genes.split(",") if g.strip()]
        if not ours:
            fp=os.path.join(a.out,f"{kind}_frozen_panel.json")
            if os.path.exists(fp):
                fj=json.load(open(fp)); ours=fj.get("recommended_final_panel") or fj.get("full_data_locked_panel")
        panels={}
        if ours: panels["THIS_panel"]=ours
        panels.update(BENCHMARKS)
        print(f"[fairbench {kind}] panels: {list(panels)}")
        fb=fair_benchmark(X,lab,kind,panels)
        base=fb.get("_cells_only_baseline",{}).get("auroc")
        print(f"   cells-only baseline (a blood count alone): AUROC={base}")
        print(f"   {'panel':22s} {'n':>3s} {'raw':>6s} {'cells+panel':>11s} {'incr_gain':>9s} {'CI95':>18s} {'p<=0':>6s} {'beyond':>7s}")
        for name,v in fb.items():
            if name=="_cells_only_baseline" or "raw_auroc" not in v: continue
            cp=v.get("cells_plus_panel_auroc"); ig=v.get("incremental_gain"); ci=v.get("gain_ci95"); p=v.get("gain_p_le_0"); bc=v.get("beyond_cells_auroc")
            cis=f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "-"
            print(f"   {name:22s} {v['n_genes']:3d} {v['raw_auroc']:.3f} {(('%.3f'%cp) if cp is not None else '-'):>11s} {(('%+.3f'%ig) if ig is not None else '-'):>9s} {cis:>18s} {(('%.3f'%p) if p is not None else '-'):>6s} {(('%.3f'%bc) if bc is not None else '-'):>7s}")
        json.dump(fb,open(os.path.join(a.out,f"{kind}_fairbench.json"),"w"),indent=1)
        print(f"   saved -> {os.path.join(a.out,f'{kind}_fairbench.json')}"); return
    # ---- optional: confounder check on a chosen panel, then stop ----
    if a.confounders:
        kind=a.confounders
        genes=[g.strip() for g in a.genes.split(",") if g.strip()]
        if not genes:
            fp=os.path.join(a.out,f"{kind}_frozen_panel.json")
            if os.path.exists(fp):
                fj=json.load(open(fp)); genes=fj.get("recommended_final_panel") or fj.get("full_data_locked_panel")
        if not genes: print(f"ERROR: no genes; pass --genes or run --freeze {kind} first"); return
        gsms,y,folds,groups=contrast(lab,kind)
        print(f"[confounders {kind}] n={len(y)} genes({len(genes)})={genes}")
        cl=cell_scores(X,gsms)
        cc=confounder_corr(X,gsms,genes,cell=cl); cb=class_balance(lab,kind,X=X); active=_active_confounders(cb)
        print("   class balance (is a confounder lopsided between the two groups?):")
        for k,v in cb.items(): print(f"      {k}: {v}")
        print(f"   ACTIVE confounders (imbalanced between groups -> can fake signal): {sorted(active) or 'none'}")
        print("   per-gene Spearman vs age / depth / sex / top cell-type  (** = tracks an ACTIVE confounder):")
        flagged={}
        for g in genes:
            r=cc.get(g,{}); fc=_is_confounded(r,active)
            if fc: flagged[g]=fc
            def f(c):
                d=r.get(c)
                if not d: return "   -   "
                star="**" if (c in active and abs(d["spearman_rho"])>=0.3 and d["p"]<0.05) else "  "
                return f"{d['spearman_rho']:+.2f}{star}"
            cells={k:v for k,v in r.items() if k.startswith("cell:")}
            top=max(cells.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), default=None)
            tc=f"{top[0].split(':')[1][:12]}={top[1]['spearman_rho']:+.2f}" if top else "-"
            print(f"      {g:12s} age={f('age')} depth={f('log10_depth')} sex={f('sex')}  topcell[{tc}]")
        print(f"   genes tracking an ACTIVE confounder (candidates to drop): {flagged or 'none'}")
        out={"contrast":kind,"genes":genes,"class_balance":cb,"active_confounders":sorted(active),
             "per_gene_confounder_spearman":cc,"flagged_active":flagged,
             "note":"A gene fakes the class signal only if it tracks a confounder that is BOTH gene-correlated "
                    "AND imbalanced between groups (active). flagged_active = genes to consider --exclude and "
                    "re-lock. High depth correlation while depth is BALANCED is a deployability note (platform "
                    "transfer), not signal-faking."}
        json.dump(out,open(os.path.join(a.out,f"{kind}_confounders.json"),"w"),indent=1)
        print(f"   saved -> {os.path.join(a.out,f'{kind}_confounders.json')}"); return
    # ---- optional: lock a single panel for one contrast, then stop ----
    if a.freeze:
        ALLc=["triage","progression_vs_contact","progression_vs_latent"]
        if a.freeze not in ALLc:
            print(f"ERROR: --freeze must be one of {ALLc}"); return
        freeze_panel(X,lab,a.freeze,panel=a.panel,base=a.base,model_kind=a.model,
                     do_stability=not a.nostability,autoclean=a.autoclean,confthresh=a.confthresh,
                     out_json=os.path.join(a.out,f"{a.freeze}_frozen_panel.json"))
        return
    # ---- optional: decide the FS base model from this data, then stop ----
    if a.headtohead:
        gsms,y,folds,groups=contrast(lab,a.headtohead)
        print(f"[head-to-head on {a.headtohead}] n={len(y)} pos={int(y.sum())} neg={int((y==0).sum())}")
        htt=fs_base_headtohead(X,gsms,y,folds,panel=a.panel,screen="unsup",model_kind=a.model,
                               out_json=os.path.join(a.out,"fs_base_headtohead.json"))
        json.dump(htt,open(os.path.join(a.out,"fs_base_headtohead.json"),"w"),indent=1)
        print("saved",os.path.join(a.out,"fs_base_headtohead.json")); return
    ALL=["triage","progression_vs_contact","progression_vs_latent"]
    if a.contrast!="all" and a.contrast not in ALL:
        print(f"ERROR: --contrast must be 'all' or one of {ALL}"); return
    # merge/resume: load existing results so running contrasts one at a time accumulates into ONE file
    rpath=os.path.join(a.out,"phase1_results.json")
    RESULTS=json.load(open(rpath)) if os.path.exists(rpath) else {}
    RESULTS["config"]={"panel":a.panel,"model":a.model,"base":a.base,"kvar":a.kvar,"numsimul":a.numsimul,"pyimpetus":HAS_PYIMPETUS}
    contrasts = ALL if a.contrast=="all" else [a.contrast]
    print(f"[running contrasts] {contrasts}")
    for kind in contrasts:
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

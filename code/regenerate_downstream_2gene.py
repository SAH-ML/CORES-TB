"""
regenerate_downstream_2gene.py
--------------------------------
Reproducible regeneration of the progression downstream metrics for the
TB CORES manuscript, for the two-gene composition-clean core (ANKRD22, GBP5),
the five-gene core, and the RISK6 comparator.

Why this script exists: the original calibration / DeLong / OOF numbers in the
first draft (e.g. progression OOF AUROC 0.7282, Brier 0.153, DeLong p=0.88) were
produced by a one-off analysis that was not saved as code; only the output CSVs
survived. This script re-derives every downstream number from the processed data
with a fixed, documented method, so the paper's "code availability" statement is
fully honoured.

Inputs (processed_data/):
  expr_merged_v4_8cohorts.parquet   genes x samples (13527 x 2528), per-cohort-normalised log expr
  tb_sample_labels_v4.csv           per-sample infection-state and progression labels
Method:
  - progression contrast: progression vs nonprogressor_contact, compendium, HIV-negative/unknown
  - per-cohort z-scoring (leakage-free: fit per fold), logistic regression
  - progression OOF: subject-grouped StratifiedGroupKFold, averaged over 30 seeds (split-sensitive, n=178 progressors)
  - DeLong: fast Sun-Xu paired test on OOF probabilities
  - external: adult-trained -> paediatric (GSE39939, GSE39940) active-vs-LTBI, no refit
  - cross-platform: train one platform -> test the other, active-vs-LTBI
Run: python regenerate_downstream_2gene.py  (needs the two files above alongside, or edit PD)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
import scipy.stats as st

PD = "../../processed_data"            # adjust to where the processed data lives
PANELS = {"twogene": ["ANKRD22","GBP5"],
          "clean5":  ["TACSTD2","ANKRD22","COL5A3","CYP26B1","GBP5"],
          "RISK6":   ["GBP2","FCGR1A","SERPING1","TUBGCP6","TRMT2A","SDR39U1"]}
FOLD_GROUP = {"GSE107991":"BerryLondon","GSE19491":"BerryLondon"}
fold_of = lambda c: FOLD_GROUP.get(c, c)

lab  = pd.read_csv(f"{PD}/tb_sample_labels_v4.csv")
expr = pd.read_parquet(f"{PD}/expr_merged_v4_8cohorts.parquet")

def zc(X, f):
    Z = np.asarray(X, float).copy()
    for c in np.unique(f):
        m = f == c; mu = Z[m].mean(0); sd = Z[m].std(0); sd[sd == 0] = 1; Z[m] = (Z[m]-mu)/sd
    return Z

# ---- progression contrast ----
d = lab[(lab.set_role == "compendium") & (lab.hiv != "positive")]
pos = d[d.progression_label == "progression"]; neg = d[d.stage == "nonprogressor_contact"]
sub = pd.concat([pos, neg]); Y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
FOLDS = sub.cohort.map(fold_of).values
GRP = np.array(["BERRY" if r.cohort in FOLD_GROUP else
                ("S:"+str(r.subject_id) if pd.notna(r.subject_id) else "G:"+r.gsm) for r in sub.itertuples()])
GSMS = sub.gsm.tolist()

def oof(genes, seed):
    g = [x for x in genes if x in expr.index]; G = expr.loc[g, GSMS].T.values.astype(float)
    ns = min(5, int(np.min(np.bincount(Y))), len(np.unique(GRP))); o = np.full(len(Y), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=seed).split(G, Y, GRP):
        m = LogisticRegression(max_iter=2000).fit(zc(G[tr], FOLDS[tr]), Y[tr])
        o[te] = m.predict_proba(zc(G[te], FOLDS[te]))[:, 1]
    return o

def ece(y, p, b=10):
    e = 0
    for i in range(b):
        m = (p > i/b) & (p <= (i+1)/b)
        if m.sum(): e += abs(p[m].mean() - y[m].mean()) * m.sum()/len(y)
    return e

def delong(y, p1, p2):
    y = np.asarray(y)
    def mr(x):
        J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]: j += 1
            T[i:j] = 0.5*(i+j-1)+1; i = j
        T2 = np.empty(N); T2[J] = T; return T2
    def s(p):
        po = p[y==1]; ne = p[y==0]; m = len(po); n = len(ne); tz = mr(np.r_[po, ne])
        return (tz[:m].sum()-m*(m+1)/2)/(m*n), (tz[:m]-mr(po))/n, 1-(tz[m:]-mr(ne))/m, m, n
    a1,v01a,v10a,m,n = s(np.asarray(p1)); a2,v01b,v10b,_,_ = s(np.asarray(p2))
    S = np.cov(np.vstack([v01a,v01b]))/m + np.cov(np.vstack([v10a,v10b]))/n
    z = (a1-a2)/np.sqrt(S[0,0]+S[1,1]-2*S[0,1]+1e-12)
    return 2*(1 - st.norm.cdf(abs(z)))

SEEDS = range(30)
P = {nm: {sd: oof(gn, sd) for sd in SEEDS} for nm, gn in PANELS.items()}
print("PROGRESSION OOF (mean over 30 seeds):")
for nm in PANELS:
    au = [roc_auc_score(Y, P[nm][sd]) for sd in SEEDS]
    br = [brier_score_loss(Y, P[nm][sd]) for sd in SEEDS]
    ec = [ece(Y, P[nm][sd]) for sd in SEEDS]
    print(f"  {nm:8s} AUROC={np.mean(au):.3f}+/-{np.std(au):.3f}  Brier={np.mean(br):.3f}  ECE={np.mean(ec):.3f}")
for a, b in [("twogene","RISK6"), ("clean5","RISK6")]:
    ps = [delong(Y, P[a][sd], P[b][sd]) for sd in SEEDS]
    print(f"  DeLong {a} vs {b}: median p={np.median(ps):.2f} (range {min(ps):.2f}-{max(ps):.2f})")

# ---- external (paediatric) and cross-platform, deterministic ----
def avl(df):
    s = df[df.stage.isin(["active","LTBI"])]
    return s.gsm.values, (s.stage=="active").astype(int).values, s.cohort.values
def tt_auroc(genes, tr_df, te_df):
    g = [x for x in genes if x in expr.index]
    gtr,ytr,ctr = avl(tr_df); gte,yte,cte = avl(te_df)
    m = LogisticRegression(max_iter=2000).fit(zc(expr.loc[g,gtr].T.values, ctr), ytr)
    return roc_auc_score(yte, m.predict_proba(zc(expr.loc[g,gte].T.values, cte))[:,1])
adult  = lab[(lab.set_role=="compendium") & (lab.population=="adult") & (lab.hiv!="positive")]
paed   = lab[lab.cohort.isin(["GSE39939","GSE39940"])]
micro  = lab[(lab.platform=="microarray") & lab.stage.isin(["active","LTBI"])]
rnaseq = lab[(lab.platform=="RNAseq") & lab.stage.isin(["active","LTBI"]) & (lab.hiv!="positive")]
print("\nEXTERNAL / CROSS-PLATFORM:")
for nm, gn in PANELS.items():
    if nm == "RISK6": continue
    print(f"  {nm:8s} paediatric_active_vs_LTBI={tt_auroc(gn, adult, paed):.3f}  "
          f"micro->RNAseq={tt_auroc(gn, micro, rnaseq):.3f}  RNAseq->micro={tt_auroc(gn, rnaseq, micro):.3f}")

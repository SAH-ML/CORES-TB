"""
table_s17_two_gene.py
Five-classifier sensitivity for progression AUROC (SI Table S17), two-gene core
and comparators. Run on YOUR laptop, where your TabPFN login/API key is set up.

Needs, in the same folder:
  expr_merged_v4_8cohorts.parquet
  tb_sample_labels_v4.csv
Python packages: numpy pandas scikit-learn xgboost lightgbm catboost tabpfn_client
  pip install numpy pandas scikit-learn xgboost lightgbm catboost tabpfn-client

TabPFN: do NOT paste your key here. Either run `tabpfn_client` once interactively
so your token is saved, or set it in your shell before running:
  export TABPFN_API_KEY=...    (your key; the script reads it, never prints it)
Output: an AUROC table (panel x classifier). Send me the printed table.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

DATADIR = "."                      # folder holding the two data files
expr = pd.read_parquet(f"{DATADIR}/expr_merged_v4_8cohorts.parquet")
lab  = pd.read_csv(f"{DATADIR}/tb_sample_labels_v4.csv")

FOLD_GROUP = {"GSE107991": "BerryLondon", "GSE19491": "BerryLondon"}
fold_of = lambda c: FOLD_GROUP.get(c, c)

PANELS = {
    "Two-gene core": ["ANKRD22", "GBP5"],
    "RISK6":         ["GBP2", "FCGR1A", "SERPING1", "TUBGCP6", "TRMT2A", "SDR39U1"],
    "RISK11":        ["GBP2", "GBP5", "SERPING1", "FCGR1A", "FCGR1B", "STAT1",
                      "TAP1", "BATF2", "ANKRD22", "SCARF1", "TRAFD1"],
}

# ---- progression contrast: progressor vs non-progressor contact ----
d = lab[(lab.set_role == "compendium") & (lab.hiv != "positive")]
pos = d[d.progression_label == "progression"]; neg = d[d.stage == "nonprogressor_contact"]
sub = pd.concat([pos, neg]); Y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
GSMS  = sub.gsm.values
FOLDS = np.array([fold_of(c) for c in sub.cohort.values])
GRP   = np.array(["BERRY" if r.cohort in FOLD_GROUP else
                  ("S:" + str(r.subject_id) if pd.notna(r.subject_id) else "G:" + r.gsm)
                  for r in sub.itertuples()])

def zc(X, f):                       # per-cohort z-score (leakage-free, fit per split)
    Z = np.asarray(X, float).copy()
    for c in np.unique(f):
        m = f == c; mu = Z[m].mean(0); sd = Z[m].std(0); sd[sd == 0] = 1; Z[m] = (Z[m] - mu) / sd
    return Z

def build_models():
    m = {"Logistic": LogisticRegression(max_iter=2000)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, eval_metric="logloss", verbosity=0)
    except Exception as e: print("skip XGBoost:", e)
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, verbose=-1)
    except Exception as e: print("skip LightGBM:", e)
    try:
        from catboost import CatBoostClassifier
        m["CatBoost"] = CatBoostClassifier(iterations=300, depth=3, learning_rate=0.05, verbose=0)
    except Exception as e: print("skip CatBoost:", e)
    try:
        # TabPFN via the hosted client; uses your saved login or TABPFN_API_KEY env var.
        from tabpfn_client import TabPFNClassifier, init
        init()                      # no key passed here; reads your configured token
        m["TabPFN v3.5"] = TabPFNClassifier()
    except Exception as e:
        print("skip TabPFN (client not set up / no token):", e)
    return m

def oof_auroc(genes, model):
    g = [x for x in genes if x in expr.index]
    X = expr.loc[g, GSMS].T.values.astype(float)
    ns = min(5, int(np.min(np.bincount(Y))), len(np.unique(GRP)))
    oof = np.full(len(Y), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=0).split(X, Y, GRP):
        Xtr, Xte = zc(X[tr], FOLDS[tr]), zc(X[te], FOLDS[te])
        mdl = clone(model) if hasattr(model, "get_params") else model
        mdl.fit(Xtr, Y[tr])
        oof[te] = mdl.predict_proba(Xte)[:, 1]
    ok = ~np.isnan(oof)
    return roc_auc_score(Y[ok], oof[ok])

models = build_models()
cols = list(models.keys())
print("\nTable S17 — progression AUROC by classifier (OOF, subject-grouped 5-fold):")
print("Panel".ljust(16) + "".join(c.ljust(13) for c in cols))
for name, genes in PANELS.items():
    row = []
    for c in cols:
        try: row.append(f"{oof_auroc(genes, models[c]):.3f}")
        except Exception as e: row.append("ERR"); print(f"  {name}/{c} error: {e}")
    print(name.ljust(16) + "".join(v.ljust(13) for v in row))

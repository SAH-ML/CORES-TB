"""
Extended fair-benchmark: adds the combined (cells+panel) model, incremental gain
(combined - cells-only baseline), subject-level bootstrap 95% CI and one-sided p,
and AUPRC, on top of the pipeline's existing raw / beyond-cells fair_benchmark.
Reuses phase1_pipeline.py functions so splits and preprocessing are identical.
Validated to reproduce the frozen *_fairbench.json values.
"""
import importlib.util, numpy as np, pandas as pd, json, sys
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

spec = importlib.util.spec_from_file_location("p1", "phase1_pipeline.py")
p1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p1)
zscore_per_cohort = p1.zscore_per_cohort
_residualize = p1._residualize
cell_scores = p1.cell_scores
contrast = p1.contrast

def ext_fair(X, lab, kind, panels, n_splits=5, seed=0, n_boot=2000, boot_seed=0):
    gsms, y, folds, groups = contrast(lab, kind); y = np.asarray(y)
    cell = cell_scores(X, gsms); cts = sorted(cell)
    C = np.column_stack([cell[ct] for ct in cts]) if cts else None
    ns = min(n_splits, int(np.min(np.bincount(y))), len(np.unique(groups)))
    splits = list(StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=seed)
                  .split(np.zeros((len(y),1)), y, groups))
    uniq_groups = np.array(groups)

    def cv_oof(getF):
        # mirror phase1_pipeline.fair_benchmark.cv: z-score whatever getF returns, per cohort
        oof = np.full(len(y), np.nan)
        for tr, te in splits:
            Ftr, Fte = getF(tr, te)
            Ztr = zscore_per_cohort(Ftr, folds[tr]); Zte = zscore_per_cohort(Fte, folds[te])
            m = LogisticRegression(max_iter=2000).fit(Ztr, y[tr]); oof[te] = m.predict_proba(Zte)[:, 1]
        return oof

    # baseline OOF (cells only)
    base_oof = cv_oof(lambda tr, te: (C[tr], C[te])) if C is not None else None
    base_auc = float(roc_auc_score(y, base_oof)) if base_oof is not None else None
    base_ap = float(average_precision_score(y, base_oof)) if base_oof is not None else None

    def boot_gain_ci(comb_oof):
        # subject-level bootstrap: resample unique participants with replacement
        rng = np.random.default_rng(boot_seed)
        ug = np.unique(uniq_groups); idx_by_g = {g: np.where(uniq_groups == g)[0] for g in ug}
        gains = []
        for _ in range(n_boot):
            pick = rng.choice(ug, len(ug), replace=True)
            idx = np.concatenate([idx_by_g[g] for g in pick])
            yy = y[idx]
            if len(set(yy)) < 2: continue
            gains.append(roc_auc_score(yy, comb_oof[idx]) - roc_auc_score(yy, base_oof[idx]))
        gains = np.array(gains)
        return (float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5)),
                float((1 + np.sum(gains <= 0)) / (len(gains) + 1)))

    out = {"_cells_only_baseline": {"auroc": base_auc, "auprc": base_ap, "n_cell_types": len(cts),
                                    "prevalence": float(y.mean())}}
    for name, genes in panels.items():
        g = [x for x in genes if x in X.index]
        if len(g) < 2: out[name] = {"note": "<2 genes present"}; continue
        G = X.loc[g, gsms].T.values.astype(float)
        raw_oof = cv_oof(lambda tr, te: (G[tr], G[te]))
        comb_oof = cv_oof(lambda tr, te: (np.hstack([C[tr], G[tr]]),
                                          np.hstack([C[te], G[te]]))) if C is not None else None
        beyond_oof = cv_oof(lambda tr, te: _residualize(G[tr], C[tr], G[te], C[te])) if C is not None else None
        raw_auc = float(roc_auc_score(y, raw_oof))
        comb_auc = float(roc_auc_score(y, comb_oof)) if comb_oof is not None else None
        beyond_auc = float(roc_auc_score(y, beyond_oof)) if beyond_oof is not None else None
        gain = (comb_auc - base_auc) if (comb_auc is not None and base_auc is not None) else None
        ci_lo, ci_hi, p = boot_gain_ci(comb_oof) if comb_oof is not None else (None, None, None)
        out[name] = {"n_genes": len(g),
                     "raw_auroc": raw_auc, "cells_plus_panel_auroc": comb_auc, "beyond_cells_auroc": beyond_auc,
                     "incremental_gain": gain, "gain_ci95": [ci_lo, ci_hi], "gain_p_le_0": p,
                     "raw_auprc": float(average_precision_score(y, raw_oof)),
                     "cells_plus_panel_auprc": float(average_precision_score(y, comb_oof)) if comb_oof is not None else None}
    return out

if __name__ == "__main__":
    X, lab = p1.load("expr_v4.parquet", "labels_v4.csv")
    X = X.drop(index=[g for g in p1.SEX_GENES if g in X.index])
    # VALIDATION: reproduce frozen THIS_panel (clean5) progression gain 0.0508, CI [0.0092,0.096]
    clean5 = ["TACSTD2", "ANKRD22", "COL5A3", "CYP26B1", "GBP5"]
    fb = ext_fair(X, lab, "progression_vs_contact", {"THIS_panel": clean5})
    t = fb["THIS_panel"]
    print("VALIDATION progression THIS_panel:")
    print(f"  baseline auroc={fb['_cells_only_baseline']['auroc']:.4f} (frozen 0.6675)")
    print(f"  raw={t['raw_auroc']:.4f} (0.7018)  cells_plus_panel={t['cells_plus_panel_auroc']:.4f} (0.7183)  beyond={t['beyond_cells_auroc']:.4f} (0.6488)")
    print(f"  incremental_gain={t['incremental_gain']:.4f} (0.0508)  CI={[round(x,4) for x in t['gain_ci95']]} (frozen [0.0092,0.096])  p={t['gain_p_le_0']:.4f} (0.01)")

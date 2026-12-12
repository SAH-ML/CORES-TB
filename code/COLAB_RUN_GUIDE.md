# Phase 1 — Colab run guide

Upload the bundle contents to `/content/drive/MyDrive/TB_infection_state/` and run from there. Checkpoint results to Drive.

## 0. Setup
```
!pip install xgboost lightgbm catboost shap PyImpetus pyarrow scikit-learn scipy pandas
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/TB_infection_state
```

## 1a. Decide the PyImpetus judge FIRST (tree vs logit), from this data
PyImpetus needs an internal "judge" model to test each gene. Tree (DecisionTree, max_depth=5) gives a
sparser, faster panel but can latch onto a cohort's quirks; logit (LogisticRegression) gives a larger,
slower panel that often travels better across platforms. Do not inherit the choice from past projects;
decide it here, by cross-cohort generalization.
```
!python phase1_pipeline.py --headtohead progression_vs_contact --panel 15 --model xgb \
    --data expr_merged_v4_8cohorts.parquet --labels tb_sample_labels_v4_withexpr.csv --out results
```
Outputs results/fs_base_headtohead.json: for each base, the panel (genes + size), the cross-cohort
leave-one-cohort-out AUROC (the honest metric), and runtime, plus `recommended_base`. The winner is
chosen by cross-cohort AUROC, tie-broken by smaller panel then faster. Requires PyImpetus (without it
both bases fall back to L1 and come out identical). Tuned PyImpetus params live in PPI_PARAMS
(p_val_thresh 0.05, num_simul 30, simul_type 1, non-parametric, cv 5, n_jobs=-1).

## 1b. Core modeling with the chosen base (3 contrasts, grouped CV + LOCO, benchmarks, Pareto, SHAP)
```
!python phase1_pipeline.py --base tree --data expr_merged_v4_8cohorts.parquet \
    --labels tb_sample_labels_v4_withexpr.csv --out results --model xgb --panel 15
```
Set --base to the head-to-head winner. Outputs results/phase1_results.json. Re-run with --model lgb /
cat / enet to compare; the unsupervised within-cohort screen is the headline, the supervised screen is
stored as the sensitivity check. Read the Pareto block to pick the final panel size (knee, <=15 genes,
~6-10 preferred). For coherence: tree base pairs with --model xgb/lgb, logit base with --model enet.

## 2. Cell-composition guard (ABIS primary + MCP-counter), after the final panel is chosen
```
!python deconvolution_guard.py --data expr_merged_v4_8cohorts.parquet \
    --labels tb_sample_labels_v4_withexpr.csv --panel "GENE1,GENE2,..."
```
For ABIS on RNA-seq, prefer true TPM: recount3 gives ACS TPM; gene lengths give TPM for the other
RNA-seq sets. The bundled MCP-counter check runs on log2 as-is.

## 3. Age + RNA-quality guards
```
!python age_rnaquality_guards.py --data expr_merged_v4_8cohorts.parquet \
    --labels tb_sample_labels_v4_withexpr.csv --cov sample_covariates.csv --panel "GENE1,GENE2,..."
```
Reports age Table 1, depth confounding per cohort, age-adjusted driver correlations, and aging-gene overlap.

## Known confounders already measured (handle, don't rediscover)
- AGE: progression stages are much younger (incipient median 17, subclinical 23) than adult LTBI/active (~30-31). Lead with progression-vs-contact (same young cohorts); age-adjust and age-match for any progression-vs-adult contrast.
- DEPTH: confounded with stage in ACS (p~4e-9) and Leicester (p=0.04). CPM mitigates; confirm final drivers are not depth-driven.
- Cross-cohort transfer is the real challenge (within-cohort signal is strong, e.g. 0.955 triage within GSE37250; cross-cohort baseline ~0.55). Conformal + stable features target this.

## Reminders baked into the code
- Train only on set_role==compendium; pediatric = external test. Primary = hiv != positive.
- Subject-level grouped CV; Berry London platforms forced into one fold.
- Sex-marker genes dropped at modeling time; all feature steps inside training folds.

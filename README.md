# CORES: composition-robust blood-RNA signatures in tuberculosis and sepsis

Processed data and analysis code for the manuscript *"CORES: auditing blood-RNA
biomarkers for cell-composition confounding in tuberculosis and sepsis."*

CORES (COmposition-Robust Expression Signatures) audits blood-RNA biomarker panels
for cell-composition confounding: it measures the discrimination a panel adds beyond
an estimate of blood cell composition, and audits each gene for composition tracking.

All raw data are publicly available from NCBI GEO (accessions below). This repository
provides the processed, analysis-ready matrices, the reference files, and the code
needed to reproduce the results.

## Repository layout

```
data/        processed expression matrix, sample labels, covariates
reference/   deconvolution signatures and gene-name harmonization maps
code/        analysis pipeline and scripts, plus the Colab run guide
results/     frozen result files (JSON) that back the figures and tables
```

## Data files (`data/`)

- **expr_merged_v4_8cohorts.parquet** — merged whole-blood expression matrix,
  13,527 genes (rows) x 2,528 samples (columns), harmonized to current HGNC gene
  symbols across platforms. Values are merged log2-scale expression; per-cohort
  standardization is applied inside cross-validation by the pipeline
  (`zscore_per_cohort`), not baked into this file. Column names are GEO GSM IDs.
- **tb_sample_labels_v4.csv** — full per-sample label table (2,528 rows).
- **tb_sample_labels_v4_withexpr.csv** — labels aligned to the matrix columns, with
  the pooled `progression_label` and the modeling helper columns.
  Key columns: `cohort`, `gsm`, `platform` (microarray/RNAseq), `subject_id`,
  `stage` (control, LTBI, incipient, subclinical, active, nonprogressor_contact,
  other_disease, progressor_unresolved, excluded_*), `progression_label`
  (incipient+subclinical pooled vs rest), `months_to_tb`, `hiv`, `region`,
  `population`, `set_role` (compendium vs crosspop_holdout), `other_disease_type`,
  `berry_group`, `prior_tb`, `confirmation`, `outlier`.
- **acs_labels_final.csv** — per-sample stages for the ACS progression cohort
  (GSE79362), with `months_to_tb` and `subject_id`.
- **sample_covariates.csv** — per-sample `age`, `sex`, and `log10_depth`
  (sequencing-depth proxy) used for the age and RNA-quality guards and as part of
  the confounder baseline.

## Reference files (`reference/`)

- **ABIS_sigmatrixRNAseq.txt**, **ABIS_sigmatrixMicro.txt** — ABIS (Monaco et al.)
  blood signature matrices for NNLS deconvolution (RNA-seq and microarray).
- **MCP_genes.txt** — MCP-counter (Becht et al.) marker-gene sets for the second,
  independent cell-composition estimate.
- **hgnc_ens2sym.json**, **hgnc_alias2sym.json** — Ensembl-to-symbol and
  alias-to-symbol maps used to harmonize gene names across cohorts (guards against
  the Excel date-corruption and WARS/WARS1-type nomenclature splits).

## Cohorts (raw data on NCBI GEO)

| Accession | Platform   | Samples | Role |
|-----------|------------|--------:|------|
| GSE19491  | microarray | 498 | adult TB |
| GSE37250  | microarray | 537 | adult TB, Malawi/South Africa |
| GSE39939  | microarray | 157 | paediatric TB (cross-population hold-out) |
| GSE39940  | microarray | 334 | paediatric TB (cross-population hold-out) |
| GSE79362  | RNA-seq    | 355 | ACS adolescent progression |
| GSE94438  | RNA-seq    | 418 | GC6-74 progression |
| GSE107991 | RNA-seq    |  54 | Leicester cross-sectional |
| GSE107994 | RNA-seq    | 175 | Leicester cross-sectional + progression |
| **Total** |            | **2,528** | |

The sepsis transfer analysis used separate public GEO cohorts processed with the
same pipeline; those matrices are not included here.

## Code (`code/`)

- **phase1_pipeline.py** — core leakage-free pipeline: batch-robust gene screen,
  PyImpetus Markov-blanket feature selection, subject-level grouped CV and
  leave-one-cohort-out, benchmark scoring, Pareto panel-size curve, and
  state-resolved SHAP. Heavy dependencies are optional; the script falls back to an
  Elastic Net baseline so it runs anywhere.
- **phase1_pipeline_v7.py** — pipeline variant with the within-cohort fair-benchmark
  (`--fairwithin`) used for the triage benchmark table.
- **extend_fairbench.py** — the CORES extended fair-benchmark: combined cells+panel
  model, incremental AUROC gain beyond the cell-composition baseline, subject-level
  bootstrap 95% CIs and one-sided p, and AUPRC.
- **triage_exact_ci.py**, **triage_within.py** — within-cohort triage evaluation with
  bootstrap CIs and AUPRC.
- **deconvolution_guard.py** — ABIS (primary) + MCP-counter (corroboration)
  cell-composition estimation and the three-model (panel / cells / both) framework.
- **age_rnaquality_guards.py** — age Table 1, age-adjusted driver correlations,
  aging-gene overlap, and per-cohort depth-confounding checks.
- **make_figs.py** — regenerates the main composition-benchmark figures from the
  files in `results/`.
- **run_all.py** — convenience driver.
- **COLAB_RUN_GUIDE.md** — step-by-step commands for a full run.

## Reproducing the results

1. Install dependencies:
   `pip install scikit-learn==1.5.2 xgboost lightgbm catboost shap PyImpetus pyarrow scipy pandas numpy`
   (scikit-learn 1.5.2 is pinned so the frozen numbers reproduce exactly.)
2. Core modeling and benchmarks:
   `python code/phase1_pipeline.py --data data/expr_merged_v4_8cohorts.parquet --labels data/tb_sample_labels_v4_withexpr.csv --out results/`
3. CORES composition audit:
   `python code/deconvolution_guard.py --data data/expr_merged_v4_8cohorts.parquet --labels data/tb_sample_labels_v4_withexpr.csv --panel "GENE1,GENE2,..."`
4. Incremental-gain fair-benchmark (CORES headline numbers):
   `python code/extend_fairbench.py`
5. Figures: `python code/make_figs.py`

See `code/COLAB_RUN_GUIDE.md` for the full sequence, including the feature-selection
base decision and the guards.

## Notes

- Training uses `set_role == compendium`; the paediatric cohorts
  (GSE39939/GSE39940) are an external cross-population test only. The primary
  analysis is HIV-negative/unknown.
- Berry London samples appear on two platforms (GSE107991 RNA-seq and part of
  GSE19491 microarray) and are kept on the same side of every split to avoid
  cross-platform subject leakage.
- Sex-marker genes are dropped at modeling time (reversible; they remain in the
  stored matrix).

## Data and code availability

- **Raw data** are public at NCBI GEO. Tuberculosis: GSE19491, GSE37250, GSE39939,
  GSE39940, GSE79362, GSE94438, GSE107991, GSE107994. Sepsis transfer analysis:
  GSE95233, GSE57065, GSE32707.
- **Code, reference files, result files and the small processed tables** are in this
  repository (GitHub: https://github.com/SAH-ML/CORES-TB).
- **The merged expression matrix** `data/expr_merged_v4_8cohorts.parquet` (153 MB)
  exceeds GitHub's 100 MB per-file limit and is therefore distributed through the
  Zenodo archive of this repository (DOI below), not tracked in Git. See
  `data/README.md`.
- **Archived release with a citable DOI:** Zenodo, DOI 10.5281/zenodo.XXXXXXX
  (replace with the DOI you obtain at release; see the deposit instructions you were
  given).

## How to cite

If you use this code or the processed data, please cite the article and this
repository (see `CITATION.cff`). Raw data remain subject to the terms of their
original GEO depositions.

## License

Released under the MIT License (see `LICENSE`).

# Data files

## Included in this repository (GitHub)

- **tb_sample_labels_v4.csv** — per-sample infection-state labels and cohort.
- **tb_sample_labels_v4_withexpr.csv** — the same labels restricted to samples
  present in the expression matrix (used by the pipeline).
- **sample_covariates.csv** — per-sample age, sex, and sequencing depth
  (log10 library size for RNA-seq cohorts).
- **acs_labels_final.csv** — progression labels and `months_to_tb` for the
  adolescent cohort (GSE79362).

All of the above are de-identified metadata derived from the public GEO records.

## NOT in this repository (distributed via Zenodo)

- **expr_merged_v4_8cohorts.parquet** (153 MB) — the merged whole-blood expression
  matrix, 13,527 genes x 2,528 samples, harmonized to current HGNC symbols. This
  file is larger than GitHub's 100 MB per-file limit, so it is deposited on Zenodo
  with the archived release of this repository (see the DOI in the top-level
  README). Download it from Zenodo and place it in this `data/` folder before
  running the pipeline.

Alternatively, the matrix can be rebuilt from the raw GEO series (and, for the
RNA-seq cohorts, the uniformly processed recount3 summaries) listed in the
top-level README; the assembly follows the expression-processing section of the
manuscript's Methods.

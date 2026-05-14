# CalibNovo Experiment Plan

## Stage 0: Candidate Export

Goal:

- Export Top-K candidates from a base de novo model.
- Normalize candidate outputs into one table schema.

Expected output:

```text
candidate_table.parquet
data_manifest.csv
```

## Stage 1: Oracle Gap

Goal:

- Compare raw top-1 accuracy with Top-K oracle recall.
- Inspect where correct candidates appear in the candidate ranking.

Go condition:

```text
Top-K oracle recall is meaningfully higher than raw top-1 accuracy.
```

No-go condition:

```text
Correct candidates rarely appear in Top-K.
```

## Stage 2: Cheap Candidate-set Reranker

Goal:

- Train pointwise and candidate-set-aware baselines.
- Verify that setwise features improve ranking.

Baselines:

```text
raw top-1
raw score reranking
mass error reranking
pointwise logistic regression
pointwise LightGBM
candidate-set-aware reranker
```

## Stage 3: Calibration

Goal:

- Convert reranker scores into calibrated probabilities.
- Estimate posterior error probability and q-value.

Metrics:

```text
ECE
Brier score
NLL
Recall @ 1% FDR
Recall @ 5% FDR
```

## Stage 4: Model-agnostic Validation

Goal:

- Run the same pipeline on a second de novo model.
- Confirm that the method is not only an InstaNovo-specific postprocessor.

## Stage 5: Evidence Fusion and Routing

Goal:

- Add RT / MS2 / site-specific evidence for ambiguous spectra.
- Compare cheap-only, always-all-evidence, and adaptive routing.

# CalibNovo Research Workspace

CalibNovo is a research workspace for model-agnostic Top-K candidate-set reranking in de novo peptide sequencing.

The first milestone is not model training. It is to verify whether Top-K candidates contain enough correct but non-top-1 answers to justify a reranking method.

## Initial Milestones

1. Build a unified candidate table from one base de novo model.
2. Build candidate-level correctness labels.
3. Measure raw top-1 accuracy versus Top-K oracle recall.
4. Train a cheap candidate-set-aware reranker if the oracle gap is meaningful.
5. Calibrate reranked scores into probabilities and q-values.

## Main Research Claim

CalibNovo should be evaluated as a candidate-set-aware reranking and calibration layer, not as an InstaNovo-specific postprocessor.

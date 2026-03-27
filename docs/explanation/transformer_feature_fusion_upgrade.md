# Transformer Feature Fusion Upgrade

## Summary

This document records the current state of the decoder-side sequence and physicochemical feature fusion work on top of InstaNovo, how it changed relative to the original plan, what effect it achieved, the current recommended configuration, how to reproduce it, and what to do next.

The short version is:

- The original decoder-side residue and prefix feature fusion was implemented successfully.
- Decoder-side feature fusion alone was not stable enough to beat the original baseline across seeds.
- Adding a mass-constraint bias on top of the decoder made the system much more stable.
- The current best validated setup is:
  `mass_constraint + residue_features + prefix_features`

## What Changed Compared With The Original Plan

### Original plan

The original implementation target was:

- add residue-level physicochemical features after `aa_embed`
- add prefix-level dynamic sequence statistics
- fuse them in the decoder input before positional encoding
- keep train and inference consistent by deriving prefix features from the generated prefix

This part was implemented in:

- `instanovo/transformer/model.py`
- `instanovo/utils/residue_features.py`

### What was added beyond the original plan

During validation, feature fusion alone was not consistently better than the baseline across seeds. To make the improvement stable, the following changes were added:

1. `mass_constraint_bias` in decoder logits

- Instead of only enriching the decoder embedding, the model now applies a precursor-mass-aware bias directly to logits.
- Tokens that are chemically inconsistent with the remaining precursor mass are down-weighted.
- This adds a strong domain prior without breaking the original autoregressive structure.

2. More conservative feature subsets

- Residue features support subsets such as `mass_charge`.
- Prefix features support smaller subsets as well.
- This reduces noise from weaker physicochemical signals during early optimization.

3. Stability-oriented refinements

- feature-specific layer normalization
- zero initialization of feature projections
- feature dropout fairness fix so the plain baseline is not accidentally penalized

### Resulting final design

The current best design is no longer "feature fusion only".

It is:

- decoder-side residue features
- decoder-side prefix features
- mass-constraint bias at the decoder logits

So compared with the original plan, the major upgrade is:

**the system now combines learned sequence/physicochemical fusion with an explicit precursor-mass constraint**

## Implemented Components

### Residue physicochemical features

Implemented in `instanovo/utils/residue_features.py`.

Current residue descriptors include:

- mass
- hydrophobicity
- polarity
- isoelectric point
- acidic pKa
- basic pKa
- side-chain charge indicator
- aromatic indicator

### Prefix dynamic features

Implemented in `instanovo/transformer/model.py`.

Current prefix descriptors include:

- prefix length ratio
- prefix mass ratio
- average hydrophobicity
- average polarity
- acidic fraction
- basic fraction
- aromatic fraction
- charge mean
- remaining mass ratio
- precursor charge ratio

### Mass-constraint bias

Implemented in `instanovo/transformer/model.py`.

The bias uses:

- precursor mass
- current prefix mass
- candidate residue masses
- EOS validity under remaining mass tolerance

## Validation Results

### 7-seed validation

Main result file:

- `artifacts/ms_proteometools_large_mass_constraint_feature_combo_multiseed_v2_7seeds/summary.json`

Seeds used:

- `3 7 11 17 23 29 37`

Dataset used:

- `data/ms_proteometools_large/train.parquet`
- `data/ms_proteometools_large/validation.parquet`

Aggregate validation metrics:

| Configuration | Validation Loss | Token Accuracy |
| --- | ---: | ---: |
| `baseline` | `2.7722` | `0.1816` |
| `mass_constraint` | `2.6947` | `0.1838` |
| `residue_features_mass_constraint` | `2.6963` | `0.1849` |
| `residue_and_prefix_features_mass_constraint` | `2.6803` | `0.1885` |

### Interpretation

Relative to the plain baseline:

- `mass_constraint` wins on loss for `7/7` seeds and on accuracy for `4/7` seeds
- `residue_features_mass_constraint` wins on loss for `7/7` seeds and on accuracy for `6/7` seeds
- `residue_and_prefix_features_mass_constraint` wins on loss for `7/7` seeds and on accuracy for `6/7` seeds

Relative to `mass_constraint`:

- `residue_features_mass_constraint`
  - mean loss change: `-0.0016` worse
  - mean accuracy change: `+0.0012` better
  - mixed tradeoff, not the best final choice
- `residue_and_prefix_features_mass_constraint`
  - mean loss improvement: `+0.0144`
  - mean accuracy improvement: `+0.0047`
  - loss wins: `7/7`
  - accuracy wins: `6/7`

### Current conclusion

The current strongest validated setup is:

`mass_constraint + residue_features + prefix_features`

This is stronger than:

- the original baseline
- pure mass constraint
- mass constraint plus residue features only

## Current Recommended Configuration

The current recommended experiment configuration is:

```yaml
use_residue_features: true
use_prefix_features: true
residue_feature_set: mass_charge
prefix_feature_set: v1
feature_fusion: add
feature_dropout: 0.05
residue_feature_scale_init: 0.15
prefix_feature_scale_init: 0.05
use_mass_constraint_bias: true
mass_constraint_strength: 4.0
mass_constraint_tolerance: 0.5
```

This should be treated as the current best research configuration, not yet as a permanent production default.

## How To Run

### 1. Download the public dataset

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.download_ms_proteometools \
  --output-dir data/ms_proteometools_large \
  --train-rows 4096 \
  --validation-rows 1024 \
  --test-rows 1024
```

### 2. Run a compact ablation

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.run_ms_proteometools_ablation \
  --data-dir data/ms_proteometools_large \
  --output-dir artifacts/ms_proteometools_ablation_current \
  --steps 320 \
  --batch-size 64 \
  --device cpu \
  --dim-model 96 \
  --num-heads 8 \
  --num-layers 2 \
  --learning-rate 1e-4 \
  --mass-constraint-strength 4.0 \
  --mass-constraint-tolerance 0.5 \
  --residue-feature-set mass_charge \
  --configs baseline mass_constraint residue_features_mass_constraint residue_and_prefix_features_mass_constraint
```

### 3. Run multi-seed validation

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m instanovo.scripts.validate_ms_proteometools_multiseed \
  --data-dir data/ms_proteometools_large \
  --output-dir artifacts/ms_proteometools_large_mass_constraint_feature_combo_multiseed_v2_7seeds \
  --steps 320 \
  --batch-size 64 \
  --device cpu \
  --dim-model 96 \
  --num-heads 8 \
  --num-layers 2 \
  --learning-rate 1e-4 \
  --mass-constraint-strength 4.0 \
  --mass-constraint-tolerance 0.5 \
  --residue-feature-set mass_charge \
  --configs baseline mass_constraint residue_features_mass_constraint residue_and_prefix_features_mass_constraint \
  --seeds 3 7 11 17 23 29 37
```

## Files To Know

Core implementation:

- `instanovo/transformer/model.py`
- `instanovo/utils/residue_features.py`

Experiment scripts:

- `instanovo/scripts/download_ms_proteometools.py`
- `instanovo/scripts/run_ms_proteometools_ablation.py`
- `instanovo/scripts/validate_ms_proteometools_multiseed.py`

Tests:

- `tests/unit_test/transformer_test/feature_fusion_test.py`
- `tests/unit_test/transformer_test/model_test.py`
- `tests/unit_test/utils_test/residue_features_test.py`

## Next Steps

The next recommended work items are:

1. Add a dedicated experiment config file for the current best setup.

2. Validate on a larger public split or on the full available public dataset instead of the compact `4096/1024` subset.

3. Move beyond teacher-forcing validation and evaluate decoding-level metrics:

- peptide-level accuracy
- amino-acid precision and recall
- precursor consistency under greedy or beam decoding

4. Run a final ablation isolating exactly where the gain comes from:

- `mass_constraint`
- `mass_constraint + residue_features`
- `mass_constraint + residue_features + prefix_features`

5. If the decoding metrics confirm the current trend, promote this setup as the new default research baseline for follow-up work.

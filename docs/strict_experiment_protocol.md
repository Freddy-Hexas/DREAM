# Strict experiment protocol

This document defines the new leakage-resistant experiment family. It does not assign a numerical A0 in advance. Scores become evidence only after the corresponding runner completes and its artifact passes validation.

## Evidence levels

- **Strict nested metrics**: predictions emitted once for untouched outer-validation subjects after all choices were frozen on outer-train data through inner subject-wise CV.
- **Descriptive full refit**: a model refitted on all labelled competition subjects for public inference. Labelled train predictions from this fit are never OOF evidence.
- **Public unlabeled diagnostics**: score distributions, margins, and submission constraints. No public accuracy is available.
- **Legacy/descriptive**: historical artifacts under `outputs/` whose `contest_oof` or `proxy_oof` key does not establish strict provenance. These cannot be read by the strict stacker.

## Fixed partitions

A split manifest contains the complete `split_seed × training_seed` cross-product. The split seed alone determines HC/DEP-stratified outer and inner subject partitions. The training seed controls initialization, sampler randomness, and minibatch order without changing a subject list. Each manifest records exact outer train/validation and inner train/validation subjects and has a SHA-256 fingerprint.

Screening defaults are five outer folds, three inner folds, and three split seeds. Final candidates use five split seeds. No runner may create its own ad-hoc folds after a manifest is supplied.

## Public-matched proxy

Training source segment IDs map to eight videos and five offsets. Primary evaluation creates five independent tasks:

```text
one offset -> one 10-second clip from each of eight videos -> user-wise Top-4
```

No primary metric averages scores from several offsets of the same 50-second video. Reports include accuracy mean/minimum/per-offset, HC and DEP mean/minimum, subject-by-offset and aggregate subject rows, rank-4/rank-5 margins, positive-negative pair ordering, and optional paired subject bootstrap deltas.

## A0 and model selection

The strict statistical A0 fits trial-summary features with all scalers, reducers, and classifiers confined to the relevant training subjects. Candidate selection uses inner OOF mean single-offset Top-4 accuracy. The repaired EEGNet follows the same manifests and metric. Its epoch horizon is selected only in inner folds, then frozen for outer-train refitting; outer-validation labels are not present in the fit or prediction callback API.

## Euclidean Alignment

- `none`: no EA.
- `EA-8`: for every proxy offset, estimate each subject reference covariance from exactly its eight videos. This is the primary public-matched condition.
- `EA-40`: estimate from all forty training segments for a subject. This is diagnostic and must remain labelled as such.

Shrinkage, trace normalization, and eigenvalue floor are candidate preprocessing parameters selected inside inner CV. Public EA estimates a reference from that public user's eight unlabeled trials only when `--allow-transductive-subject-stats` is present. The run metadata records this transductive operation.

## User-wise ranking objective

`SubjectGroupBatchSampler` emits the eight different videos of one subject, selecting one of five offsets independently for each video on each epoch. The differentiable score is the raw binary logit margin, not a rank-normalized probability:

```text
L_rank = mean softplus((score_negative - score_positive) / temperature)
L_total = L_CE + lambda_rank * L_rank
```

All sixteen positive-negative pairs are used. CE-only, rank-only, and CE+rank are separate candidates. Ranking can start at epoch one or only in the final 20–30% of training.

## SpatialTCN

`SpatialTCN` is an explicitly in-repository compact architecture, not a claim of reproducing an external FMENet implementation. It contains a learnable channel mixer, depthwise-separable temporal processing, dilated residual temporal blocks, GroupNorm, and mean/attention/mean-plus-attention pooling. Candidate configurations are kept below one million trainable parameters.

## Strict stacking

Every candidate artifact stores the selected base model's inner OOF predictions separately for each parent outer fold. The stacker rank-normalizes each model within subject and offset, learns non-negative simplex weights using only those parent-fold inner OOF rows, and applies the frozen weights once to the parent outer-validation rows. Public weights are an average of already fitted outer-fold weights; complete strict OOF labels are never used for meta-selection.

Correlation, complementarity, DEP contribution, and incremental gain computed after strict predictions exist are diagnostics. They must not retroactively select weights on the same complete OOF labels.

## Artifact and output contract

Each run writes only to `outputs/strict/<experiment_id>/` and refuses to overwrite a non-empty experiment directory. Required files are:

```text
summary.json
fold_metrics.xlsx
subject_metrics.xlsx
strict_oof_predictions.npz
public_submission.xlsx
public_prediction_details.xlsx
experiment_notes.md
split_manifest.json
config.json
```

`strict_oof_predictions.npz` uses row-level split seed, training seed, outer fold, offset, subject, canonical video ID, source segment ID, and label fields. It rejects ambiguous historical OOF aliases and any `selection_scope` other than `outer_train_only`. Full-refit scores, when retained, use explicit descriptive names.

# Strict validation audit

Audit date: 2026-07-11
Source revision inspected: `4da8498`

Line numbers in this report refer to that audited revision; new strict modules added after the audit may shift current working-tree line numbers.

## Status of the historical result

The reported `0.8333` public-like proxy accuracy is a **legacy/descriptive result**. It is not a strict nested-CV baseline and must not be used as A0 for new comparisons. The files under `outputs/`, including the existing final submission under `outputs/final/`, are retained unchanged for reproducibility. New leakage-resistant experiments write only to `outputs/strict/<experiment_id>/`.

No claim about hidden-test performance can be made from the local proxy. All new conclusions must be phrased as local proxy evidence.

## Findings

### Outer-validation labels select EEGNet checkpoints

- `seed_transfer/torch_models.py::fit_supervised` evaluates the supplied validation arrays after every epoch and keeps the state with the highest validation accuracy (`seed_transfer/torch_models.py:188-205`).
- `scripts/run_eegnet_pretrain_finetune.py::main` supplies the outer contest fold as those validation arrays (`scripts/run_eegnet_pretrain_finetune.py:123-140`). Consequently the outer fold participates in epoch/checkpoint selection before its prediction is recorded.
- `scripts/run_eegnet_domain_adapt.py::fit_domain_adapt` predicts `x_val` each epoch and selects `best_state` using `y_val` (`scripts/run_eegnet_domain_adapt.py:94-123`). `main` passes the outer contest fold into that function (`scripts/run_eegnet_domain_adapt.py:167-183`).
- The final domain-adaptation fit passes the complete labeled contest set as both training and validation data (`scripts/run_eegnet_domain_adapt.py:203-215`). This is acceptable only as a clearly labelled descriptive/full refit; its score is not OOF evidence.

Strict replacement: epoch and hyperparameter selection occurs in subject-wise inner folds. The frozen epoch count is then used to refit on the complete outer-train subjects without an outer validation callback. Outer-validation labels are used only after predictions have been emitted.

### Full-OOF fusion selection

- `scripts/run_disease_aware_ensemble.py::main` assembles all base-model OOF scores (`scripts/run_disease_aware_ensemble.py:193-196`), searches separate HC and DEP simplex weights on the complete labeled OOF matrix (`scripts/run_disease_aware_ensemble.py:209-230`), and searches score space and gate alpha against the same complete OOF labels (`scripts/run_disease_aware_ensemble.py:248-275`). The selected full-OOF result is then saved as `contest_oof` (`scripts/run_disease_aware_ensemble.py:301-317`).
- `scripts/run_modma_softgate.py::main` does produce subject-wise fold predictions (`scripts/run_modma_softgate.py:439-552`), but subsequently sweeps blend weights using all OOF labels (`scripts/run_modma_softgate.py:554-582`) and saves the selected blend as `contest_oof` (`scripts/run_modma_softgate.py:688-701`).

These scores describe a meta-configuration selected on the same labels used for reporting. They are not strict OOF estimates. A strict stacker must be fitted separately inside each outer fold using only inner OOF predictions from that fold's outer-train subjects.

### Nested predictions versus frequent-configuration full-proxy scores

- `scripts/run_dep_aware_alpha_gate.py::main` constructs genuinely nested predictions as `nested_scores` (`scripts/run_dep_aware_alpha_gate.py:346-410`). It then chooses the most frequently selected configuration and reapplies it to the complete labeled proxy (`scripts/run_dep_aware_alpha_gate.py:411-422`). The latter is saved under `proxy_oof`, while the nested array is stored separately as `nested_proxy_oof` (`scripts/run_dep_aware_alpha_gate.py:441-456`).
- `scripts/run_boundary_window_reranker.py::main` follows the same pattern: `nested_scores` are formed fold-wise (`scripts/run_boundary_window_reranker.py:329-381`), the frequent configuration is applied to the complete proxy (`scripts/run_boundary_window_reranker.py:382-387`), and that full-proxy replay is saved as `proxy_oof` while the genuinely nested array is called `nested_proxy_oof` (`scripts/run_boundary_window_reranker.py:400-414`).

The retained reports quantify the distinction: DEP-aware gate nested versus frequent full-proxy accuracy is `0.8250` versus `0.8292`; boundary nested versus frequent full-proxy accuracy is `0.8292` versus `0.8333`. The boundary loader consumes its upstream base's `proxy_oof` in preference to `nested_proxy_oof`, so even the historical boundary `0.8292` path inherits non-strict upstream provenance and cannot be promoted to the new A0.

The reports themselves distinguish `nested_mean_rank_metrics` from `frequent_full_proxy_metrics`, but the NPZ key names reverse the safe default. New artifacts therefore permit `strict_oof_scores` only for untouched outer-fold predictions and use `descriptive_full_proxy_scores` or `full_refit_train_scores` for labelled full-data replays.

### Ambiguous historical keys

The legacy artifacts use `contest_oof` and `proxy_oof` for several incompatible provenances: base fold predictions, predictions after complete-OOF meta-selection, and full-proxy frequent-configuration replay. Consumers cannot establish strictness from those keys alone. New strict consumers reject legacy/ambiguous OOF keys and require row-level fold IDs, split seeds, training seeds, and explicit `selection_scope=outer_train_only` provenance.

The same issue also affects `scripts/run_subject_pairwise_reranker.py`: it builds a post-hoc sklearn pair classifier, generates candidate OOF arrays, selects the best candidate using the complete OOF labels, and saves the selected result as `contest_oof`. It is both a legacy full-OOF-selected artifact and conceptually different from an end-to-end neural ranking loss.

### Proxy/public mismatch

`seed_transfer/contest_data.py::load_contest_training_trials` splits each of eight 50-second videos into five 10-second offsets, producing 40 rows per training subject (`seed_transfer/contest_data.py:55-77`). `load_public_test_trials` produces only eight 10-second trials per public user (`seed_transfer/contest_data.py:93-119`). Several historical metrics rank 20 of 40 rows or combine multiple offsets before Top-4 selection. That validation task has more observations per video than public inference.

The strict primary metric instead creates five independent tasks. For each offset, every validation subject contributes exactly one 10-second clip from each of the eight videos, followed by user-wise Top-4 prediction. Metrics report the mean, minimum, and individual results over the five offsets. Any multi-offset aggregation is secondary and labelled diagnostic.

### Existing EA and pairwise code

- `seed_transfer/alignment.py` already implements covariance-based Euclidean Alignment, but its public API estimates a reference from every available trial for each subject and does not record whether this is EA-8 or EA-40.
- `scripts/run_ea_de_offset_experiment.py` contains useful subject-wise nested feature experiments, but the new pipeline must enforce the common manifests, artifact provenance, and five separate primary offset tasks.
- `scripts/run_subject_pairwise_reranker.py` is a post-hoc sklearn reranker over saved scores. It is not an end-to-end differentiable ranking objective and is not counted as the requested rank-loss experiment.

## Strict interpretation rules

1. `strict_oof_*` means every row was predicted exactly once per split/training-seed run by a model whose preprocessing, hyperparameters, stopping epoch, calibration, gates, offsets, and fusion weights were fixed using only outer-train subjects.
2. Public scores are unlabeled predictions, not evidence of accuracy. Subject-level transductive transforms such as EA may use a public user's eight unlabeled trials only when the run explicitly records `allow_transductive_subject_stats=true`.
3. Full-data fits may be used to create public predictions after nested selection. Their labelled train predictions, if retained, are descriptive and never stored under an OOF key.
4. The strict A0 value is intentionally unset until `scripts/run_strict_baseline.py` is executed. It must not be initialized from the historical `0.8333` result.

# DREAM Optimization PRD: Experiment Roadmap for Hidden-Test ACC

Version: v1.0  
Date: 2026-07-10  
Scope: planning only. No implementation code is included.  
Core constraint: evaluation can only be performed on the competition data available locally. The public test set and hidden/private test set have no visible labels, so their correctness cannot be measured locally.

> Validation correction (2026-07-11): the `0.8333` result below is a legacy/descriptive frequent-configuration full-proxy score, not a strict nested-CV A0. The new A0 must be recomputed with the protocol in `docs/strict_validation_audit.md`; all targets in this older roadmap are relative to that recomputed A0, not to `0.8333`.

## 1. Background And Key Judgment

The historical final-report solution recorded the following local public-like subject-wise proxy results:

| Stage | Overall ACC | HC ACC | DEP ACC |
|---|---:|---:|---:|
| Base multi-source fusion | 0.8125 | 0.8562 | 0.7250 |
| + consensus functional clustering | 0.8250 | 0.8625 | 0.7500 |
| + disease-aware fusion | 0.8292 | 0.8688 | 0.7500 |
| + rank-4/rank-5 boundary reranking | 0.8333 | 0.8750 | 0.7500 |

This means the current post-processing and hand-built experts already provide a small gain, but the main bottleneck remains:

- Weak raw EEG representation.
- Insufficient cross-subject generalization.
- A mismatch between segment-level binary training and the final Top-4 metric.
- DEP performance still trails HC by a large margin.

Therefore, the next optimization cycle should not focus on more interpretability modules, more hand-crafted experts, or more boundary rules. It should shift toward:

```text
stronger backbone
+ subject-level alignment
+ user-wise ranking loss
+ cross-subject / cross-dataset pretraining
+ robust OOF stacking
```

## 2. Goals

### 2.1 Product Goal

Build an ACC-first optimization program that produces a more credible final submission candidate for the hidden test set.

Because hidden-test labels are unavailable, the executable goal is to:

- Build a more robust subject-wise public-like validation protocol on the competition training set.
- Reduce overfitting to a single split through multi-seed nested validation and OOF fusion.
- Keep only modules that improve proxy metrics consistently and do not materially hurt DEP.
- Use the public test set only for submission generation and unlabeled diagnostics, not supervised validation.

### 2.2 Metric Goals

Hard requirements:

- Every `P_test` user must have exactly 4 positive and 4 neutral labels.
- Model selection must not use public-test or hidden-test labels.
- No subject may appear in both train and validation folds.

Desired targets (after strict A0 is recomputed):

- Mean strict single-offset public-matched ACC higher than the newly recomputed A0.
- Improvement in at least 3 out of 5 random seeds.
- DEP ACC no lower than strict A0 DEP ACC, with DEP improvement preferred.
- Mean improvement matters more than a single best run.

Recommended retention thresholds:

| Condition | Decision |
|---|---|
| mean ACC improves by > 0 and >=3/5 seeds improve | keep for observation |
| mean ACC improves by >= 0.005 and DEP does not drop | recommended to keep |
| mean ACC improves by >= 0.01 and variance decreases | strong candidate |
| only one seed or one fold improves | do not keep as a mainline module |

## 3. Data And Validation Constraints

### 3.1 Available Data

Available with labels:

- Competition training set: 40 HC subjects and 20 DEP subjects, each with 4 positive and 4 neutral 50-second videos.

Available without labels:

- Competition public test set: 10 `P_test` users, each with 8 unlabeled 10-second segments.

Unavailable:

- Hidden/private test labels.
- Per-sample correctness on the official private test set.

Optional external data, only for pretraining or auxiliary modeling:

- SEED.
- MODMA.
- FACED, recommended as an additional external emotion EEG dataset.

### 3.2 Validation Protocol

Subject-level splitting is mandatory:

```text
subject-wise outer CV
  train subjects -> model training, standardization, hyperparameter selection
  validation subjects -> evaluation only
```

Recommended protocol:

- 5-fold subject-wise CV.
- 5 random seeds, for example 2026, 2031, 2042, 2053, 2067.
- Stratify by HC/DEP as much as possible.
- Produce final labels through user-wise Top-4 selection for every validation subject.
- Report mean, standard deviation, minimum, HC, DEP, and per-subject distributions.

Public-like construction:

- A training video is 50 seconds, which can be split into five 10-second offsets.
- Public-test videos contain only 10 seconds, so validation should emulate 10-second segments rather than rely on full-video aggregation.
- Test offset strategies such as `[1,3,4]`, `[0,1,3,4]`, and `[0,1,2,3,4]`.
- Offset weights must be selected only inside training folds or inner validation.

### 3.3 Prohibited Practices

- No random trial split that leaks subject identity.
- No training on public-test feedback.
- No manual tuning toward public-test prediction patterns unless the rule was chosen from training validation.
- No claim that a hidden-test gain has been proven.

## 4. User-Wise Ranking Objective

The competition metric is equivalent to asking whether the true positive segments of each user rank inside the Top-4.

The current segment-level binary objective is not fully aligned with this metric. The next main model should add user-wise pairwise ranking loss:

```text
L_rank = mean_{p in P_u, n in N_u} softplus(s_n - s_p)
L = L_CE + lambda_r * L_rank
```

Search space:

| Parameter | Candidates |
|---|---|
| `lambda_r` | 0, 0.1, 0.25, 0.5, 1.0 |
| rank pairs | all user-wise 4x4 pairs, boundary hard pairs only |
| score input | logit, rank-normalized score, temperature-scaled logit |

Decision criteria:

- Prioritize user-wise Top-4 ACC rather than AUC or thresholded segment ACC.
- If ranking loss improves Top-4 but worsens calibration, that is acceptable.
- If ranking loss improves HC but drops DEP by more than 0.01, it should not become the mainline.

## 5. Roadmap

### Phase 0: Freeze A0 Baseline

Purpose: define an immutable reference.

A0 definition:

- Current final-report solution.
- public-like proxy ACC = 0.8333.
- HC = 0.8750.
- DEP = 0.7500.

Deliverables:

- baseline OOF predictions.
- fold-level, seed-level, and subject-level results.
- unified evaluation script and metric table.

Completion criteria:

- A0 metrics can be reproduced without changing the model.
- All future experiments compare against A0 under the same protocol.

### Phase 1: Low-Cost High-Priority Optimization

#### A1: Subject-Level Shrinkage Euclidean Alignment

Hypothesis:

Cross-subject covariance shift is a major source of error. EA can reduce the distribution gap between train and test subjects.

Design:

- Estimate mean covariance for each subject using all trials from that subject.
- Use shrinkage: `R = (1-rho)R + rho I`.
- Transform each trial with `R^{-1/2} X`.
- Compute this independently for each training subject. For public-test subjects, compute it from the 8 unlabeled segments of the same user if competition rules allow unlabeled user-level statistics.

Search:

| Parameter | Candidates |
|---|---|
| `rho` | 0, 0.01, 0.05, 0.1, 0.2 |
| input type | raw, bandpass raw, downsampled raw |
| insertion point | before raw backbone, before Riemannian model, before statistical features |

Success criteria:

- Mean ACC improves.
- DEP ACC does not drop.
- At least 3/5 seeds improve.

#### A2: Replace EEGNet With An FMENet-Style Backbone

Hypothesis:

The current EEGNet temporal-spatial expert is not strong enough. ESM + MTC is more suitable for 30-channel 10-second cross-subject EEG representation.

Architecture:

```text
30 x T EEG
-> optional EA
-> ESM spatial aggregation: 30 channels -> O latent sources
-> MTC dilated temporal blocks
-> temporal attention pooling
-> shared embedding
-> positive/neutral head
```

ESM search:

| Parameter | Candidates |
|---|---|
| latent sources O | 6, 8 |
| Fourier harmonics | 4, 8, 12 |
| spatial embedding dim | 64, 128 |
| dropout | 0.3, 0.4, 0.5 |

MTC search:

| Parameter | Candidates |
|---|---|
| dilations | `[1,2,4,8]`, `[1,2,4,8,16]` |
| channels | 32, 48, 64 |
| blocks | 2, 3, 4 |
| pooling | mean, attention, mean+attention |

Sampling rate search:

- 250 Hz: 30 x 2500.
- 125 Hz: 30 x 1250.
- 100 Hz: 30 x 1000.

Success criteria:

- The A2 single model outperforms the EEGNet-CORAL branch on public-like proxy.
- Fusion with statistical/Riemannian models improves overall or DEP ACC.
- Parameter count and training variance remain controlled.

#### A3: FMENet + User-Wise Rank Loss

Hypothesis:

Directly optimizing user-wise ranking better matches official ACC than post-hoc rank-4/rank-5 reranking.

Search:

- `lambda_r`: 0.1, 0.25, 0.5, 1.0.
- Whether to enable rank loss only in the final 20 epochs.
- Whether to use hard-pair mining, focusing on misranked or near-boundary pairs.

Success criteria:

- Top-4 ACC improves.
- DEP does not materially drop.
- Improvement comes from overall ranking, not a single subject's accidental boundary swap.

### Phase 2: Cross-Subject Representation Learning

#### A4: Cross-Subject SupCon

Hypothesis:

Embeddings with the same emotion but different subjects should be closer, while different emotions should be separated.

Positive pairs:

- Same emotion, different subject.
- Prioritize same-emotion pairs across HC/DEP.

Negative pairs:

- Different emotion.

Search:

| Parameter | Candidates |
|---|---|
| `lambda_c` | 0, 0.05, 0.1, 0.2 |
| temperature | 0.1, 0.15, 0.2 |
| batch sampler | balanced by subject, balanced by group, balanced by emotion |

Success criteria:

- DEP positive/neutral separability improves.
- Subject identity separability decreases while emotion separability is preserved.

#### A5: DMMR-Lite Pretraining

Hypothesis:

Cross-subject mutual reconstruction or denoising pretraining can reduce subject identity information and improve emotion-common representations.

Simplified design:

- Masked temporal reconstruction.
- Masked channel reconstruction.
- Same-emotion cross-subject representation reconstruction.
- Hidden-state mixup, avoiding naive mixup across subjects with ambiguous labels.

Search:

- First use only the competition training set for self-supervised pretraining.
- Then add SEED/FACED/MODMA for unsupervised EEG pretraining.
- Fine-tune with competition labels only.

Success criteria:

- Pretrained FMENet is more stable than training from scratch.
- Multi-seed standard deviation decreases.
- DEP does not drop.

### Phase 3: External Data Pretraining

#### A6: FACED + SEED External Emotion Pretraining

Hypothesis:

FACED is closer to the competition data than SEED because it uses 32 channels, video-induced emotions, and positive/neutral categories.

Label mapping:

- FACED positive: amusement, inspiration, joy, tenderness.
- FACED neutral: neutral.
- FACED negative: do not map to neutral. Use it only as optional contrastive negatives or exclude it.
- SEED positive/neutral: keep. Exclude negative from the main binary pretraining task.

Three-stage training:

1. Unsupervised EEG pretraining: FACED + SEED + MODMA + competition training.
2. External supervised emotion pretraining: FACED + SEED positive/neutral.
3. Target-domain fine-tuning: competition training only, learning the final head and a small number of backbone parameters.

Cross-dataset alignment:

```text
L = L_emotion + lambda_rank L_rank + lambda_con L_contrast + lambda_cov L_CDA
```

Search:

| Parameter | Candidates |
|---|---|
| `lambda_cov` | 0, 0.005, 0.01, 0.02, 0.05 |
| fine-tune lr ratio | backbone=head at 0.1, 0.3, 1.0 |
| channel mapping | nearest 30, learned ESM from full channels |

Success criteria:

- Target-domain fine-tuning improves, not just external-data performance.
- No evidence that dataset-domain artifacts dominate.
- Multi-seed mean improves against the no-external-pretraining version.

### Phase 4: Shared + Residual HC/DEP Experts

#### A7: User-Level Disease-Gated Shared/Group Experts

Hypothesis:

Disease state should be used as user-level routing or residual information, not as a direct emotion-classification shortcut.

Structure:

```text
FMENet encoder
  -> shared emotion head
  -> HC residual head
  -> DEP residual head
  -> HC/DEP gate head
```

User-level gate:

```text
q_u = mean_i P(DEP | X_{u,i})
s_i = beta * s_shared_i
    + (1 - beta) * ((1 - q_u) * s_HC_i + q_u * s_DEP_i)
```

Search:

| Parameter | Candidates |
|---|---|
| `beta` | 0.5, 0.7, 0.8 |
| group loss weight | 0, 0.05, 0.1, 0.2 |
| residual head capacity | linear, 1-layer MLP |

Success criteria:

- DEP improves or at least does not drop.
- HC does not drop substantially.
- All segments from the same user share the same `q_u`.

### Phase 5: High-Diversity Model Portfolio And OOF Stacking

#### A8: Three-Model Portfolio

The final portfolio should keep only three high-diversity model families:

1. FMENet-DG: raw EEG + EA + ESM/MTC + rank/SupCon/domain objectives.
2. Statistical feature model: DE, PSD, Hjorth, line length, asymmetry, frontal-posterior differences.
3. Riemannian/covariance model: band covariance, tangent space, shrinkage LDA/Logistic.

Temporarily downweight or remove:

- Video stimulus prototype expert.
- Multi-layer hand-built functional-connectivity rules.
- Neural dynamic gates.
- Multiple highly correlated deep models.

OOF stacking:

- Every base model must generate subject-wise OOF predictions.
- The second-level combiner trains only on OOF scores.
- Apply user-wise rank normalization before fusion.
- Fusion weights must be non-negative and sum to 1.

Search:

| Combiner | Candidates |
|---|---|
| grid search | step 0.05, 0.1 |
| non-negative logistic | L2 regularization |
| coordinate descent | simplex-constrained search |

Success criteria:

- OOF stacking improves mean ACC or lowers standard deviation.
- The gain is not driven by one accidental fold.
- The final public-test submission uses full-training refits and a fixed fusion rule selected from OOF validation.

### Phase 6: Optional Test-Time Unsupervised Adaptation

#### A9: TTA / Test-Time Alignment

Prerequisite:

Competition rules allow using the 8 unlabeled trials from the same test user for normalization or adaptation statistics.

Candidates:

- test-time EA.
- subject-level batch norm statistics.
- entropy minimization is not recommended as a first attempt due to higher risk.

Success criteria:

- TTA is tested only through public-like validation subjects from the training set.
- No TTA parameter uses true test labels.

## 6. Experiment Matrix

| ID | Experiment | Core Question | External Data Required | Priority |
|---|---|---|---|---|
| A0 | current final solution | baseline | no | done |
| A1 | EA | does subject-level covariance alignment help | no | very high |
| A2 | FMENet | does a stronger raw EEG backbone help | no | very high |
| A3 | Rank Loss | does metric-aligned training help Top-4 | no | very high |
| A4 | SupCon | does cross-subject same-class representation stabilize | no | high |
| A5 | DMMR-lite | does self-supervised/mutual reconstruction improve generalization | optional | high |
| A6 | FACED/SEED pretraining | does external emotion EEG help | yes | high |
| A7 | HC/DEP residual experts | can group differences be used safely | MODMA optional | medium-high |
| A8 | OOF stacking | can variance be reduced through robust fusion | no | very high |
| A9 | TTA | can unlabeled test-user statistics help | no | medium |

## 7. Experiment Logging Requirements

Every experiment must log:

- Git commit or experiment version.
- Data version and paths.
- Subject fold list.
- Random seed.
- Hyperparameters.
- Overall / HC / DEP / std per seed.
- Top-4 correct count per subject.
- Submission format check.
- Whether external data was used.
- Whether unlabeled public-test statistics were used.

Every experiment must output:

```text
outputs/<experiment_id>/summary.json
outputs/<experiment_id>/fold_metrics.xlsx
outputs/<experiment_id>/oof_predictions.npz
outputs/<experiment_id>/public_submission.xlsx
outputs/<experiment_id>/experiment_notes.md
```

## 8. Decision Rules

### 8.1 Single-Module Retention

Keep a module if:

- Multi-seed mean improves.
- At least 3/5 seeds improve.
- DEP does not drop, or drops by less than 0.005 while overall improves clearly.
- Complexity is justified by the gain.

Do not keep a module if:

- One seed improves but mean does not.
- It improves HC while clearly hurting DEP.
- It depends on public-test manual tuning.
- It adds many new rules without improving the training objective.

### 8.2 Final Submission Selection

The final candidate should not be selected by a single highest proxy score. Use the following priority:

1. mean ACC.
2. seed stability.
3. DEP ACC.
4. OOF stacking consistency.
5. whether public-test unlabeled distribution looks abnormal.
6. model complexity and reproducibility risk.

## 9. Risks And Mitigations

| Risk | Symptom | Mitigation |
|---|---|---|
| small-sample overfitting | one seed high, mean not high | multi-seed nested CV |
| limited DEP samples | DEP volatility | group-balanced sampler and small residual experts |
| external-data domain shift | pretraining hurts target validation | small LR fine-tuning, small CDA weight, keep only target-effective versions |
| rule overfitting | post-processing becomes increasingly complex | replace with rank loss and OOF stacking |
| invisible hidden test | hidden ACC cannot be confirmed | use robust proxy evidence and avoid overclaiming |

## 10. Explicit Non-Goals

Do not do in the first stage:

- Emoji/FELB reconstruction.
- More interpretability charts or explanation-only modules.
- More hand-written rank-4/rank-5 rules.
- Directly concatenating SEED/MODMA/FACED for supervised training.
- Frozen EEG foundation model plus linear probe only.

May explore later with lower priority:

- LaBraM/EEGPT/CBraMod as candidate experts.
- EmotionCLIP.
- Large-scale test-time adaptation.

## 11. Recommended Milestones

### M1: Freeze Validation Protocol And Baseline

Goals:

- Freeze A0 metrics.
- Produce a reusable evaluation table.
- Ensure all future experiments are subject-leakage free.

### M2: Fast EA + Rank Loss Validation

Goals:

- Complete A1/A3 on the existing backbone or a lightweight FMENet.
- Determine whether the approach can robustly beat 0.8333.

### M3: FMENet-DG Backbone

Goals:

- Implement ESM + MTC backbone.
- Compare against EEGNet-CORAL and SupCon MLP.

### M4: Cross-Subject Training Objectives

Goals:

- Add SupCon, DMMR-lite, and robust augmentations.
- Reduce multi-seed variance.

### M5: External Data Pretraining

Goals:

- Add FACED/SEED.
- Verify that external pretraining improves target-domain validation.

### M6: Final OOF Stacking And Submission

Goals:

- Keep only FMENet, statistical, and Riemannian model families.
- Produce a fixed final fusion rule.
- Generate the final public-test submission.

## 12. Final Recommended Route

Try these three changes first:

1. subject-level shrinkage Euclidean Alignment.
2. user-wise pairwise rank loss.
3. FMENet-style ESM + MTC backbone.

Second stage:

1. cross-subject SupCon.
2. DMMR-lite self-supervised / mutual reconstruction pretraining.
3. FACED + SEED external emotion pretraining.
4. HC/DEP shared + residual experts.
5. OOF stacking of FMENet + statistical model + Riemannian model.

The final judgment should not be based on one higher public-like proxy run. It should be based on stable improvement under strict subject-wise, multi-seed, leakage-free validation. Since the hidden test set is not visible, all conclusions must be phrased as "supported by local proxy evidence", not as "proven to improve hidden-test ACC".

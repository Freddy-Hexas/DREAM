from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .alignment import align_proxy_trials, align_public_trials
from .features import trial_summary_features
from .nested_cv import (
    InferenceView,
    InnerFitResult,
    LabeledView,
    NestedCVResult,
    canonical_config,
    derive_training_seed,
    run_strict_nested_cv,
    select_full_refit_recipe,
)
from .prediction_artifacts import (
    make_artifact_metadata,
    validate_artifact_against_manifest,
)
from .progress import ProgressReporter
from .splits import SplitManifestBundle, validate_split_manifest_bundle
from .topk_metrics import (
    compare_subject_accuracies,
    public_matched_metrics,
    video_and_offset,
)


FeatureExtractor = Callable[[np.ndarray], np.ndarray]


@dataclass
class FittedStatisticalModel:
    estimator: Any
    config: dict[str, Any]
    fit_subjects: tuple[str, ...]


@dataclass
class StrictStatisticalResult:
    manifest: SplitManifestBundle
    nested_results: tuple[NestedCVResult, ...]
    artifact: dict[str, np.ndarray]
    summary: dict[str, Any]
    fold_rows: list[dict[str, Any]]
    subject_rows: list[dict[str, Any]]
    public_scores: np.ndarray
    public_subjects: np.ndarray
    public_trial_ids: np.ndarray
    selected_refit_config: dict[str, Any]
    selection_frequency: dict[str, int]


def default_feature_extractor(trial: np.ndarray) -> np.ndarray:
    return trial_summary_features(trial)


def build_statistical_candidates(
    *,
    logreg_cs: Sequence[float] = (0.1, 0.3, 1.0),
    include_extra_trees: bool = True,
    extra_trees_estimators: int = 300,
    ea_modes: Sequence[str] = ("none",),
    ea_shrinkages: Sequence[float] = (0.05,),
    trace_normalizations: Sequence[bool] = (True,),
    eigenvalue_floor: float = 1e-6,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    preprocessors: list[dict[str, Any]] = []
    trace_options = tuple(bool(value) for value in trace_normalizations)
    if not trace_options:
        raise ValueError("trace_normalizations cannot be empty")
    for raw_mode in ea_modes:
        mode = _ea_mode(raw_mode)
        shrinkages = (0.0,) if mode == "none" else tuple(float(x) for x in ea_shrinkages)
        for shrinkage in shrinkages:
            modes = (True,) if mode == "none" else trace_options
            for trace_normalize in modes:
                preprocessors.append(
                    {
                        "ea_mode": mode,
                        "ea_shrinkage": float(shrinkage),
                        "ea_trace_normalize": bool(trace_normalize),
                        "ea_eigenvalue_floor": float(eigenvalue_floor),
                    }
                )
    for preprocessing in preprocessors:
        for c_value in logreg_cs:
            if float(c_value) <= 0:
                raise ValueError("Logistic-regression C values must be positive")
            candidates.append(
                {
                    **preprocessing,
                    "model": "logreg",
                    "C": float(c_value),
                    "class_weight": "balanced",
                }
            )
        if include_extra_trees:
            if int(extra_trees_estimators) < 1:
                raise ValueError("extra_trees_estimators must be positive")
            candidates.append(
                {
                    **preprocessing,
                    "model": "extra_trees",
                    "n_estimators": int(extra_trees_estimators),
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                    "class_weight": "balanced",
                }
            )
    if not candidates:
        raise ValueError("At least one statistical candidate is required")
    return candidates


def _ea_mode(value: Any) -> str:
    mode = str(value).strip().lower().replace("_", "-")
    aliases = {"no-ea": "none", "ea8": "ea-8", "ea40": "ea-40"}
    mode = aliases.get(mode, mode)
    if mode not in {"none", "ea-8", "ea-40"}:
        raise ValueError(f"Unsupported EA mode: {value}")
    return mode


def _preprocessing_key(config: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _ea_mode(config.get("ea_mode", "none")),
        float(config.get("ea_shrinkage", 0.05)),
        bool(config.get("ea_trace_normalize", True)),
        float(config.get("ea_eigenvalue_floor", 1e-6)),
    )


def _feature_matrix(
    raw: np.ndarray,
    extractor: FeatureExtractor,
    *,
    progress: ProgressReporter | None = None,
    label: str = "statistical feature extraction",
) -> np.ndarray:
    rows: list[np.ndarray] = []
    task = progress.task(label, len(raw), unit="trials") if progress is not None else None
    if task is not None:
        task.__enter__()
    for index, trial in enumerate(raw, start=1):
        rows.append(np.asarray(extractor(trial), dtype=np.float32).reshape(-1))
        if task is not None:
            task.update(index)
    if task is not None:
        task.close()
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Feature extractor must return one fixed-length vector per trial")
    matrix = np.vstack(rows).astype(np.float32)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Extracted statistical features contain NaN or infinity")
    return matrix


class _ProxyFeatureCache:
    """Cache deterministic, label-free EA/features once per preprocessing config."""

    def __init__(
        self,
        raw: np.ndarray,
        subjects: np.ndarray,
        source_trial_ids: np.ndarray,
        extractor: FeatureExtractor,
        progress: ProgressReporter | None = None,
    ) -> None:
        self.raw = raw
        self.subjects = subjects
        self.source_trial_ids = source_trial_ids
        self.extractor = extractor
        self.progress = progress
        self._cache: dict[tuple[Any, ...], np.ndarray] = {}

    def get(self, config: Mapping[str, Any]) -> np.ndarray:
        key = _preprocessing_key(config)
        if key not in self._cache:
            mode, shrinkage, trace_normalize, eigenvalue_floor = key
            transformed = align_proxy_trials(
                self.raw,
                self.subjects,
                self.source_trial_ids,
                mode=mode,
                shrinkage=shrinkage,
                trace_normalize=trace_normalize,
                eigenvalue_floor=eigenvalue_floor,
            )
            self._cache[key] = _feature_matrix(
                transformed,
                self.extractor,
                progress=self.progress,
                label=f"features ea={mode} shrink={shrinkage:g} trace={trace_normalize}",
            )
        return self._cache[key]

    @property
    def keys(self) -> list[tuple[Any, ...]]:
        return list(self._cache)


def _public_features(
    raw: np.ndarray,
    subjects: np.ndarray,
    config: Mapping[str, Any],
    extractor: FeatureExtractor,
    *,
    allow_transductive_subject_stats: bool,
    progress: ProgressReporter | None = None,
) -> np.ndarray:
    mode, shrinkage, trace_normalize, eigenvalue_floor = _preprocessing_key(config)
    transformed = raw
    if mode != "none":
        transformed = align_public_trials(
            raw,
            subjects,
            allow_transductive_subject_stats=allow_transductive_subject_stats,
            shrinkage=shrinkage,
            trace_normalize=trace_normalize,
            eigenvalue_floor=eigenvalue_floor,
        )
    return _feature_matrix(
        transformed,
        extractor,
        progress=progress,
        label=f"public features ea={mode} shrink={shrinkage:g} trace={trace_normalize}",
    )


def _fit_estimator(
    x: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model_name = str(config.get("model", ""))
    if model_name == "logreg":
        estimator = LogisticRegression(
            C=float(config.get("C", 1.0)),
            class_weight=config.get("class_weight", "balanced"),
            max_iter=4000,
            solver="lbfgs",
            random_state=int(seed),
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=int(config.get("n_estimators", 300)),
            min_samples_leaf=int(config.get("min_samples_leaf", 2)),
            max_features=config.get("max_features", "sqrt"),
            class_weight=config.get("class_weight", "balanced"),
            random_state=int(seed),
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown statistical model: {model_name!r}")
    # The scaler is intentionally fitted inside each inner/outer/full training fit.
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    pipeline.fit(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64))
    return pipeline


def _positive_scores(estimator: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probability = np.asarray(estimator.predict_proba(x), dtype=np.float64)
        classes = np.asarray(estimator.classes_)
        match = np.flatnonzero(classes == 1)
        if len(match) != 1:
            raise ValueError("Estimator does not expose binary positive class 1")
        return probability[:, int(match[0])].astype(np.float32)
    decision = np.asarray(estimator.decision_function(x), dtype=np.float64).reshape(-1)
    return (1.0 / (1.0 + np.exp(-np.clip(decision, -40.0, 40.0)))).astype(np.float32)


def _validate_inputs(
    train_raw: np.ndarray,
    train_y: np.ndarray,
    train_subjects: np.ndarray,
    train_source_trial_ids: np.ndarray,
    public_raw: np.ndarray,
    public_subjects: np.ndarray,
    public_trial_ids: np.ndarray,
    manifest: SplitManifestBundle,
) -> None:
    if train_raw.ndim != 3 or public_raw.ndim != 3:
        raise ValueError("Raw EEG arrays must have shape (trials, channels, samples)")
    if not (len(train_raw) == len(train_y) == len(train_subjects) == len(train_source_trial_ids)):
        raise ValueError("Training arrays have inconsistent lengths")
    if not (len(public_raw) == len(public_subjects) == len(public_trial_ids)):
        raise ValueError("Public arrays have inconsistent lengths")
    if set(train_subjects.tolist()) != set(manifest.subjects):
        raise ValueError("Training subjects do not match SplitManifestBundle")
    videos, _ = video_and_offset(train_source_trial_ids)
    for subject in sorted(set(train_subjects.tolist())):
        index = np.flatnonzero(train_subjects == subject)
        if len(index) != 40 or set(train_source_trial_ids[index].tolist()) != set(range(1, 41)):
            raise ValueError(f"Training subject {subject} must contain source trial IDs 1..40")
        expected = (videos[index] >= 5).astype(np.int64)
        if not np.array_equal(train_y[index], expected):
            raise ValueError(f"Training labels/source trial IDs are inconsistent for {subject}")
    for subject in sorted(set(public_subjects.tolist())):
        ids = public_trial_ids[public_subjects == subject]
        if len(ids) != 8 or set(ids.tolist()) != set(range(1, 9)):
            raise ValueError(f"Public subject {subject} must contain trial IDs 1..8")


def _selection_metric(
    y: np.ndarray,
    scores: np.ndarray,
    subjects: np.ndarray,
    source_trial_ids: np.ndarray,
) -> float:
    metrics = public_matched_metrics(y, scores, subjects, source_trial_ids)
    return float(metrics["primary"]["accuracy_mean"])


def _append_array(parts: dict[str, list[np.ndarray]], key: str, value: Any, dtype: Any) -> None:
    parts[key].append(np.asarray(value, dtype=dtype).reshape(-1))


def _identity_arrays(
    *,
    train_y: np.ndarray,
    train_subjects: np.ndarray,
    source_trial_ids: np.ndarray,
    run_records: Sequence[tuple[int, int, np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    videos, offsets = video_and_offset(source_trial_ids)
    parts: dict[str, list[np.ndarray]] = defaultdict(list)
    for split_seed, training_seed, _, fold_ids in run_records:
        n_rows = len(train_y)
        _append_array(parts, "strict_oof_subjects", train_subjects, str)
        _append_array(parts, "strict_oof_trial_ids", videos, np.int64)
        _append_array(parts, "strict_oof_source_trial_ids", source_trial_ids, np.int64)
        _append_array(parts, "strict_oof_offsets", offsets, np.int64)
        _append_array(parts, "strict_oof_labels", train_y, np.int64)
        _append_array(parts, "outer_fold_id", fold_ids, np.int64)
        _append_array(parts, "split_seed", np.full(n_rows, split_seed), np.int64)
        _append_array(parts, "training_seed", np.full(n_rows, training_seed), np.int64)
    return {key: np.concatenate(value) for key, value in parts.items()}


def _aligned_baseline_scores(
    baseline_artifact: Mapping[str, Any] | None,
    identities: Mapping[str, np.ndarray],
    manifest: SplitManifestBundle,
) -> np.ndarray | None:
    if baseline_artifact is None:
        return None
    validate_artifact_against_manifest(baseline_artifact, manifest)
    for key in (
        "strict_oof_subjects",
        "strict_oof_trial_ids",
        "strict_oof_source_trial_ids",
        "strict_oof_offsets",
        "strict_oof_labels",
        "outer_fold_id",
        "split_seed",
        "training_seed",
    ):
        expected = np.asarray(identities[key])
        actual = np.asarray(baseline_artifact[key]).astype(expected.dtype)
        if not np.array_equal(expected, actual):
            raise ValueError(f"Baseline artifact is not aligned on strict run/row identity: {key}")
    scores = np.asarray(baseline_artifact["strict_oof_scores"], dtype=np.float32)
    if len(scores) != len(identities["strict_oof_subjects"]):
        raise ValueError("Baseline artifact score length differs from strict rows")
    return scores


def _aggregate_primary(run_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    primary_rows = [row["primary"] for row in run_metrics]
    return {
        "accuracy_mean": float(np.mean([row["accuracy_mean"] for row in primary_rows])),
        "accuracy_min": float(np.min([row["accuracy_min"] for row in primary_rows])),
        "hc_accuracy_mean": float(np.mean([row["hc_accuracy_mean"] for row in primary_rows])),
        "hc_accuracy_min": float(np.min([row["hc_accuracy_min"] for row in primary_rows])),
        "dep_accuracy_mean": float(np.mean([row["dep_accuracy_mean"] for row in primary_rows])),
        "dep_accuracy_min": float(np.min([row["dep_accuracy_min"] for row in primary_rows])),
        "per_offset_accuracy": {
            str(offset): float(
                np.mean([row["per_offset_accuracy"][str(offset)] for row in primary_rows])
            )
            for offset in range(5)
        },
        "rank4_rank5_margin_mean": float(
            np.mean([row["rank4_rank5_margin_mean"] for row in run_metrics])
        ),
        "rank4_rank5_margin_min": float(
            np.min([row["rank4_rank5_margin_min"] for row in run_metrics])
        ),
        "correctly_ordered_pairs": int(
            sum(int(row["correctly_ordered_pairs"]) for row in run_metrics)
        ),
        "positive_negative_pairs": int(
            sum(int(row["positive_negative_pairs"]) for row in run_metrics)
        ),
        "pair_order_accuracy_mean": float(
            np.mean([row["pair_order_accuracy"] for row in run_metrics])
        ),
        "run_count": len(primary_rows),
    }


def run_strict_statistical(
    *,
    train_raw: np.ndarray,
    train_y: np.ndarray,
    train_subjects: np.ndarray,
    train_source_trial_ids: np.ndarray,
    public_raw: np.ndarray,
    public_subjects: np.ndarray,
    public_trial_ids: np.ndarray,
    manifest: SplitManifestBundle,
    candidates: Sequence[Mapping[str, Any]],
    allow_transductive_subject_stats: bool = False,
    feature_extractor: FeatureExtractor = default_feature_extractor,
    feature_name: str = "trial_summary_features",
    source_commit_sha: str = "unknown-working-tree",
    experiment_version: str = "strict-a0-statistical-v1",
    baseline_artifact: Mapping[str, Any] | None = None,
    bootstrap_iterations: int = 10_000,
    show_progress: bool = True,
    progress_reporter: ProgressReporter | None = None,
) -> StrictStatisticalResult:
    """Run target-only strict nested CV and one frequency-selected public refit."""

    validate_split_manifest_bundle(manifest)
    train_raw = np.asarray(train_raw, dtype=np.float32)
    train_y = np.asarray(train_y, dtype=np.int64).reshape(-1)
    train_subjects = np.asarray(train_subjects, dtype=str).reshape(-1)
    train_source_trial_ids = np.asarray(train_source_trial_ids, dtype=np.int64).reshape(-1)
    public_raw = np.asarray(public_raw, dtype=np.float32)
    public_subjects = np.asarray(public_subjects, dtype=str).reshape(-1)
    public_trial_ids = np.asarray(public_trial_ids, dtype=np.int64).reshape(-1)
    _validate_inputs(
        train_raw,
        train_y,
        train_subjects,
        train_source_trial_ids,
        public_raw,
        public_subjects,
        public_trial_ids,
        manifest,
    )
    candidate_list = [dict(candidate) for candidate in candidates]
    if not candidate_list:
        raise ValueError("At least one statistical candidate is required")
    if len({canonical_config(row) for row in candidate_list}) != len(candidate_list):
        raise ValueError("Statistical candidates must be unique")
    for candidate in candidate_list:
        _ea_mode(candidate.get("ea_mode", "none"))

    progress = progress_reporter or ProgressReporter(enabled=show_progress)
    cache = _ProxyFeatureCache(
        train_raw,
        train_subjects,
        train_source_trial_ids,
        feature_extractor,
        progress=progress,
    )

    def fit_inner(
        config: Mapping[str, Any], train: LabeledView, val: LabeledView, seed: int
    ) -> InnerFitResult:
        features = cache.get(config)
        estimator = _fit_estimator(features[train.row_indices], train.y, config, seed)
        scores = _positive_scores(estimator, features[val.row_indices])
        return InnerFitResult(
            scores=scores,
            metadata={"fit_subjects": sorted(set(train.subjects.tolist()))},
        )

    def fit_outer(
        config: Mapping[str, Any], train: LabeledView, fixed_epochs: int | None, seed: int
    ) -> tuple[FittedStatisticalModel, dict[str, Any]]:
        del fixed_epochs
        features = cache.get(config)
        fit_subjects = tuple(sorted(set(train.subjects.tolist())))
        estimator = _fit_estimator(features[train.row_indices], train.y, config, seed)
        model = FittedStatisticalModel(estimator, dict(config), fit_subjects)
        return model, {
            "fit_subjects": list(fit_subjects),
            "fit_rows": len(train.y),
            "scaler_fit_scope": "outer_train_only",
        }

    def predict(model: FittedStatisticalModel, view: InferenceView) -> np.ndarray:
        features = cache.get(model.config)
        return _positive_scores(model.estimator, features[view.row_indices])

    nested_results: list[NestedCVResult] = []
    run_records: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    fold_rows: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    all_fold_results = []
    for split_seed in manifest.split_seeds:
        for training_seed in manifest.training_seeds:
            nested = run_strict_nested_cv(
                x=train_raw,
                y=train_y,
                subjects=train_subjects,
                trial_ids=train_source_trial_ids,
                manifest=manifest,
                split_seed=split_seed,
                training_seed=training_seed,
                candidates=candidate_list,
                fit_inner=fit_inner,
                fit_outer=fit_outer,
                predict=predict,
                selection_metric=_selection_metric,
                progress=progress,
                progress_label=f"statistical nested CV split={split_seed} training={training_seed}",
            )
            nested_results.append(nested)
            all_fold_results.extend(nested.fold_results)
            scores = np.full(len(train_y), np.nan, dtype=np.float32)
            fold_ids = np.zeros(len(train_y), dtype=np.int64)
            for fold in nested.fold_results:
                scores[fold.outer_val_indices] = fold.outer_scores
                fold_ids[fold.outer_val_indices] = fold.outer_fold_id
            if not np.all(np.isfinite(scores)) or np.any(fold_ids < 1):
                raise RuntimeError("Strict outer OOF coverage is incomplete")
            run_records.append((split_seed, training_seed, scores, fold_ids))

    identities = _identity_arrays(
        train_y=train_y,
        train_subjects=train_subjects,
        source_trial_ids=train_source_trial_ids,
        run_records=run_records,
    )
    baseline_scores = _aligned_baseline_scores(baseline_artifact, identities, manifest)
    row_offset = 0
    current_subject_values: dict[str, list[float]] = defaultdict(list)
    baseline_subject_values: dict[str, list[float]] = defaultdict(list)
    for run_index, ((split_seed, training_seed, scores, _), nested) in enumerate(
        zip(run_records, nested_results)
    ):
        baseline_run = None
        if baseline_scores is not None:
            baseline_run = baseline_scores[row_offset : row_offset + len(train_y)]
        row_offset += len(train_y)
        metrics = public_matched_metrics(
            train_y,
            scores,
            train_subjects,
            train_source_trial_ids,
            baseline_scores=baseline_run,
            bootstrap_seed=int(split_seed),
            bootstrap_iterations=bootstrap_iterations,
        )
        run_metrics.append(metrics)
        for row in metrics["per_subject"]:
            subject = str(row["subject"])
            current_subject_values[subject].append(float(row["accuracy_mean"]))
            if baseline_run is not None:
                baseline_subject_values[subject].append(float(row["baseline_accuracy_mean"]))
            subject_rows.append(
                {
                    "split_seed": split_seed,
                    "training_seed": training_seed,
                    "subject": subject,
                    "group": row["group"],
                    "accuracy_mean": row["accuracy_mean"],
                    "accuracy_min": row["accuracy_min"],
                    **{
                        f"offset_{offset}_accuracy": row["per_offset_accuracy"][str(offset)]
                        for offset in range(5)
                    },
                    "rank4_rank5_margin_mean": row["rank4_rank5_margin_mean"],
                    "correctly_ordered_pairs": row["correctly_ordered_pairs"],
                    "pair_order_accuracy": row["pair_order_accuracy"],
                    "baseline_accuracy_mean": row.get("baseline_accuracy_mean"),
                    "accuracy_delta": row.get("accuracy_delta"),
                    "comparison": row.get("comparison", "not_applicable"),
                }
            )
        for fold in nested.fold_results:
            index = fold.outer_val_indices
            fold_baseline = None if baseline_run is None else baseline_run[index]
            fold_metric = public_matched_metrics(
                train_y[index],
                fold.outer_scores,
                train_subjects[index],
                train_source_trial_ids[index],
                baseline_scores=fold_baseline,
                bootstrap_seed=int(split_seed + fold.outer_fold_id),
                bootstrap_iterations=bootstrap_iterations,
            )
            fold_rows.append(
                {
                    "split_seed": split_seed,
                    "training_seed": training_seed,
                    "outer_fold_id": fold.outer_fold_id,
                    "selected_config": canonical_config(fold.selected_config),
                    "inner_selection_accuracy_mean": fold.selection_score,
                    **fold_metric["primary"],
                    "rank4_rank5_margin_mean": fold_metric["rank4_rank5_margin_mean"],
                    "correctly_ordered_pairs": fold_metric["correctly_ordered_pairs"],
                    "baseline_comparison": json.dumps(
                        fold_metric.get("baseline_comparison"), sort_keys=True
                    ),
                    "fit_subjects": ",".join(fold.fit_metadata.get("fit_subjects", [])),
                }
            )

    combined_nested = NestedCVResult(fold_results=list(all_fold_results))
    selected_config, _, selection_frequency = select_full_refit_recipe(combined_nested)
    if _ea_mode(selected_config.get("ea_mode", "none")) != "none" and not allow_transductive_subject_stats:
        raise PermissionError(
            "The nested-selected public refit uses EA; enable --allow-transductive-subject-stats"
        )
    full_features = cache.get(selected_config)
    public_features = _public_features(
        public_raw,
        public_subjects,
        selected_config,
        feature_extractor,
        allow_transductive_subject_stats=allow_transductive_subject_stats,
        progress=progress,
    )
    public_parts: list[np.ndarray] = []
    for training_seed in manifest.training_seeds:
        seed = derive_training_seed(
            training_seed,
            split_seed=0,
            outer_fold_id=0,
            config=selected_config,
        )
        estimator = _fit_estimator(full_features, train_y, selected_config, seed)
        public_parts.append(_positive_scores(estimator, public_features))
    public_scores = np.mean(np.vstack(public_parts), axis=0).astype(np.float32)

    artifact_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    for nested in nested_results:
        for fold in nested.fold_results:
            index = fold.inner_oof_indices
            videos, offsets = video_and_offset(train_source_trial_ids[index])
            n_rows = len(index)
            values = {
                "stacking_inner_oof_scores": fold.inner_oof_scores,
                "stacking_inner_oof_subjects": train_subjects[index],
                "stacking_inner_oof_trial_ids": videos,
                "stacking_inner_oof_source_trial_ids": train_source_trial_ids[index],
                "stacking_inner_oof_offsets": offsets,
                "stacking_inner_oof_labels": train_y[index],
                "stacking_inner_oof_outer_fold_id": np.full(n_rows, fold.outer_fold_id),
                "stacking_inner_oof_inner_fold_id": fold.inner_fold_ids,
                "stacking_inner_oof_split_seed": np.full(n_rows, fold.split_seed),
                "stacking_inner_oof_training_seed": np.full(n_rows, fold.training_seed),
            }
            for key, value in values.items():
                artifact_parts[key].append(np.asarray(value))

    artifact: dict[str, np.ndarray] = dict(identities)
    artifact["strict_oof_scores"] = np.concatenate([row[2] for row in run_records]).astype(
        np.float32
    )
    artifact["public_scores"] = public_scores
    artifact["public_subjects"] = public_subjects.astype(str)
    artifact["public_trial_ids"] = public_trial_ids.astype(np.int64)
    for key, values in artifact_parts.items():
        artifact[key] = np.concatenate(values)
    artifact.update(
        make_artifact_metadata(
            model_metadata={
                "family": "strict_statistical",
                "candidate_space": candidate_list,
                "public_refit_recipe": selected_config,
                "nested_selection_frequency": selection_frequency,
                "public_refit_training_seeds": list(manifest.training_seeds),
            },
            preprocessing_metadata={
                "feature_name": feature_name,
                "deterministic_label_free_feature_cache": True,
                "cache_keys": [list(key) for key in cache.keys],
                "standard_scaler_scope": "inner_or_outer_train_only",
                "allow_transductive_subject_stats": bool(allow_transductive_subject_stats),
                "public_ea_mode": "none"
                if _ea_mode(selected_config.get("ea_mode", "none")) == "none"
                else "ea-8",
            },
            source_commit_sha=source_commit_sha,
            experiment_version=experiment_version,
        )
    )
    validate_artifact_against_manifest(artifact, manifest)

    comparison = None
    baseline_status = "not_applicable"
    if baseline_scores is not None:
        comparison = compare_subject_accuracies(
            {key: float(np.mean(value)) for key, value in current_subject_values.items()},
            {key: float(np.mean(value)) for key, value in baseline_subject_values.items()},
            bootstrap_seed=int(manifest.split_seeds[0]),
            bootstrap_iterations=bootstrap_iterations,
        )
        baseline_status = "strict_aligned_baseline"
    aggregate = _aggregate_primary(run_metrics)
    summary = {
        "strict_nested_metrics": {
            **aggregate,
            "baseline_status": baseline_status,
            "baseline_comparison": comparison,
            "selection_metric": "five_offset_mean_top4_accuracy",
            "selection_scope": "inner_oof_within_outer_train_only",
        },
        "descriptive_full_refit_metrics": {
            "available": False,
            "reason": "Full-refit train labels are not scored as OOF evidence",
            "recipe_source": "nested_selection_frequency_only",
            "selected_config": selected_config,
            "selection_frequency": selection_frequency,
        },
        "public_unlabeled_diagnostics": {
            "accuracy_available": False,
            "score_mean": float(np.mean(public_scores)),
            "score_std": float(np.std(public_scores)),
            "selected_refit_config": selected_config,
        },
    }
    return StrictStatisticalResult(
        manifest=manifest,
        nested_results=tuple(nested_results),
        artifact=artifact,
        summary=summary,
        fold_rows=fold_rows,
        subject_rows=subject_rows,
        public_scores=public_scores,
        public_subjects=public_subjects,
        public_trial_ids=public_trial_ids,
        selected_refit_config=selected_config,
        selection_frequency=selection_frequency,
    )


__all__ = [
    "FittedStatisticalModel",
    "StrictStatisticalResult",
    "build_statistical_candidates",
    "default_feature_extractor",
    "run_strict_statistical",
]

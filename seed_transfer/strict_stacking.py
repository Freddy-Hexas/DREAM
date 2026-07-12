from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .experiment_outputs import (
    prepare_experiment_dir,
    source_commit_sha,
    write_strict_experiment_outputs,
)
from .prediction_artifacts import (
    load_strict_prediction_artifact,
    make_artifact_metadata,
)
from .progress import ProgressReporter
from .splits import SplitManifestBundle, load_split_manifest_bundle
from .strict_reporting import (
    align_scores_by_keys,
    align_stacking_inner_scores,
    align_strict_artifact_scores,
    stacking_inner_row_keys,
    strict_row_keys,
    summarize_repeated_strict_oof,
)
from .topk_metrics import (
    public_matched_metrics,
    rank_normalize_by_subject,
    rank_normalize_proxy,
)


@dataclass(frozen=True)
class InnerOOFStackData:
    scores: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    source_trial_ids: np.ndarray


@dataclass(frozen=True)
class OuterScoreData:
    """Outer inference matrix intentionally carrying no labels."""

    scores: np.ndarray
    subjects: np.ndarray
    source_trial_ids: np.ndarray


@dataclass(frozen=True)
class SimplexFit:
    weights: np.ndarray
    selection_accuracy: float
    selection_dep_accuracy: float
    method: str
    evaluations: int


def _simplex_grid(n_models: int, step: float) -> Iterable[np.ndarray]:
    if n_models < 2:
        raise ValueError("Strict stacking requires at least two candidate models")
    units = int(round(1.0 / float(step)))
    if units < 1 or not np.isclose(units * float(step), 1.0):
        raise ValueError("grid step must divide 1.0 exactly")

    def rec(remaining: int, slots: int, prefix: list[int]):
        if slots == 1:
            yield np.asarray(prefix + [remaining], dtype=np.float64) / units
            return
        for value in range(remaining + 1):
            yield from rec(remaining - value, slots - 1, prefix + [value])

    yield from rec(units, n_models, [])


def _selection_key(
    weights: np.ndarray,
    matrix: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    source_trial_ids: np.ndarray,
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    scores = np.asarray(matrix @ weights, dtype=np.float32)
    metrics = public_matched_metrics(y, scores, subjects, source_trial_ids)
    primary = metrics["primary"]
    # Accuracy is primary; DEP and worst-offset behavior only break exact ties.
    key = (
        float(primary["accuracy_mean"]),
        float(primary["dep_accuracy_mean"]),
        float(primary["accuracy_min"]),
        -float(np.sum(weights > 1e-12)),
    )
    return key, metrics


def fit_simplex_stacker(
    data: InnerOOFStackData,
    *,
    method: str = "coordinate",
    grid_step: float = 0.1,
    min_coordinate_step: float = 0.025,
) -> SimplexFit:
    """Fit non-negative sum-to-one weights using inner OOF labels only."""

    matrix = np.asarray(data.scores, dtype=np.float32)
    y = np.asarray(data.y, dtype=np.int64)
    subjects = np.asarray(data.subjects, dtype=str)
    source_ids = np.asarray(data.source_trial_ids, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("Inner OOF score matrix must be 2D with at least two models")
    if not (len(matrix) == len(y) == len(subjects) == len(source_ids)):
        raise ValueError("Inner stack arrays have inconsistent row counts")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Inner OOF score matrix contains non-finite values")
    ranked = np.column_stack(
        [rank_normalize_proxy(matrix[:, index], subjects, source_ids) for index in range(matrix.shape[1])]
    ).astype(np.float32)
    method = str(method).lower()
    evaluations = 0
    best_weights: np.ndarray | None = None
    best_key: tuple[float, float, float, float] | None = None
    best_metrics: dict[str, Any] | None = None

    def evaluate(weights: np.ndarray) -> None:
        nonlocal evaluations, best_weights, best_key, best_metrics
        weights = np.asarray(weights, dtype=np.float64)
        if np.any(weights < -1e-10) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Candidate stack weights are outside the simplex")
        weights = np.clip(weights, 0.0, None)
        weights /= weights.sum()
        key, metrics = _selection_key(weights, ranked, y, subjects, source_ids)
        evaluations += 1
        # Deterministic final tie break prefers lexicographically smaller weights.
        tie = tuple((-weights).tolist())
        full_key = (*key, *tie)
        previous = None if best_key is None or best_weights is None else (*best_key, *tuple((-best_weights).tolist()))
        if previous is None or full_key > previous:
            best_key = key
            best_weights = weights.copy()
            best_metrics = metrics

    if method == "grid":
        for weights in _simplex_grid(matrix.shape[1], grid_step):
            evaluate(weights)
    elif method == "coordinate":
        starts = [np.full(matrix.shape[1], 1.0 / matrix.shape[1], dtype=np.float64)]
        starts.extend(np.eye(matrix.shape[1], dtype=np.float64))
        for start in starts:
            evaluate(start)
        assert best_weights is not None
        step = float(grid_step)
        if not 0 < min_coordinate_step <= step <= 1:
            raise ValueError("coordinate steps must satisfy 0 < min <= grid_step <= 1")
        while step + 1e-12 >= min_coordinate_step:
            changed = True
            while changed:
                changed = False
                anchor = best_weights.copy()
                anchor_key = best_key
                for source in range(matrix.shape[1]):
                    if anchor[source] + 1e-12 < step:
                        continue
                    for target in range(matrix.shape[1]):
                        if source == target:
                            continue
                        candidate = anchor.copy()
                        candidate[source] -= step
                        candidate[target] += step
                        evaluate(candidate)
                if best_key != anchor_key or not np.allclose(best_weights, anchor):
                    changed = True
            step *= 0.5
    else:
        raise ValueError("stacker method must be grid or coordinate")

    assert best_weights is not None and best_metrics is not None
    return SimplexFit(
        weights=best_weights.astype(np.float32),
        selection_accuracy=float(best_metrics["primary"]["accuracy_mean"]),
        selection_dep_accuracy=float(best_metrics["primary"]["dep_accuracy_mean"]),
        method=method,
        evaluations=evaluations,
    )


def apply_simplex_stacker(fit: SimplexFit, data: OuterScoreData) -> np.ndarray:
    """Apply frozen weights to outer rows without accepting outer labels."""

    matrix = np.asarray(data.scores, dtype=np.float32)
    subjects = np.asarray(data.subjects, dtype=str)
    source_ids = np.asarray(data.source_trial_ids, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[1] != len(fit.weights):
        raise ValueError("Outer score matrix does not match fitted stack weights")
    if not (len(matrix) == len(subjects) == len(source_ids)):
        raise ValueError("Outer stack arrays have inconsistent row counts")
    ranked = np.column_stack(
        [rank_normalize_proxy(matrix[:, index], subjects, source_ids) for index in range(matrix.shape[1])]
    )
    return np.asarray(ranked @ fit.weights, dtype=np.float32)


def fit_apply_outer(
    inner: InnerOOFStackData,
    outer: OuterScoreData,
    *,
    method: str = "coordinate",
    grid_step: float = 0.1,
    min_coordinate_step: float = 0.025,
) -> tuple[SimplexFit, np.ndarray]:
    fit = fit_simplex_stacker(
        inner,
        method=method,
        grid_step=grid_step,
        min_coordinate_step=min_coordinate_step,
    )
    return fit, apply_simplex_stacker(fit, outer)


def _assert_candidate_semantics(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    outer_aligned_labels = align_scores_by_keys(
        strict_row_keys(reference),
        strict_row_keys(candidate),
        np.asarray(candidate["strict_oof_labels"], dtype=np.float32),
    ).astype(np.int64)
    if not np.array_equal(outer_aligned_labels, np.asarray(reference["strict_oof_labels"], dtype=np.int64)):
        raise ValueError("Candidate strict OOF labels differ")
    inner_aligned_labels = align_scores_by_keys(
        stacking_inner_row_keys(reference),
        stacking_inner_row_keys(candidate),
        np.asarray(candidate["stacking_inner_oof_labels"], dtype=np.float32),
    ).astype(np.int64)
    if not np.array_equal(
        inner_aligned_labels,
        np.asarray(reference["stacking_inner_oof_labels"], dtype=np.int64),
    ):
        raise ValueError("Candidate stacking inner OOF labels differ")


def _align_public(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> np.ndarray:
    ref_keys = list(
        zip(
            np.asarray(reference["public_subjects"], dtype=str).tolist(),
            np.asarray(reference["public_trial_ids"], dtype=np.int64).tolist(),
        )
    )
    candidate_keys = list(
        zip(
            np.asarray(candidate["public_subjects"], dtype=str).tolist(),
            np.asarray(candidate["public_trial_ids"], dtype=np.int64).tolist(),
        )
    )
    return align_scores_by_keys(ref_keys, candidate_keys, np.asarray(candidate["public_scores"]))


def _pairwise_diagnostics(
    names: Sequence[str],
    outer_matrix: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for left, right in combinations(range(len(names)), 2):
        left_scores = outer_matrix[:, left]
        right_scores = outer_matrix[:, right]
        if np.std(left_scores) < 1e-12 or np.std(right_scores) < 1e-12:
            correlation = None
        else:
            correlation = float(np.corrcoef(left_scores, right_scores)[0, 1])
        rows.append(
            {
                "left": names[left],
                "right": names[right],
                "score_correlation": correlation,
                "mean_absolute_score_difference": float(np.mean(np.abs(left_scores - right_scores))),
            }
        )
    return rows


def run_stacking_experiment(
    *,
    experiment_id: str,
    manifest_path: Path,
    artifact_paths: Sequence[Path],
    model_names: Sequence[str] | None = None,
    baseline_artifact: Path | None = None,
    method: str = "coordinate",
    grid_step: float = 0.1,
    min_coordinate_step: float = 0.025,
    strict_root: Path | None = None,
    bootstrap_iterations: int = 10_000,
    show_progress: bool = True,
    overwrite: bool = False,
) -> Path:
    if len(artifact_paths) < 2:
        raise ValueError("Provide at least two strict candidate artifacts")
    manifest = load_split_manifest_bundle(manifest_path)
    candidates = [
        load_strict_prediction_artifact(Path(path), manifest=manifest) for path in artifact_paths
    ]
    output_dir = prepare_experiment_dir(
        experiment_id,
        strict_root=strict_root,
        allow_existing_empty=True,
        overwrite=overwrite,
    )
    progress = ProgressReporter(enabled=show_progress)
    if model_names is None:
        names = [Path(path).parent.name for path in artifact_paths]
    else:
        names = list(map(str, model_names))
        if len(names) != len(candidates) or len(set(names)) != len(names):
            raise ValueError("model_names must be unique and match artifact_paths")
    reference = candidates[0]
    required_inner = "stacking_inner_oof_scores"
    if any(required_inner not in candidate for candidate in candidates):
        raise ValueError("Every base artifact must contain parent-fold stacking inner OOF predictions")
    for candidate in candidates[1:]:
        _assert_candidate_semantics(reference, candidate)

    outer_columns = [np.asarray(reference["strict_oof_scores"], dtype=np.float32)]
    outer_columns.extend(align_strict_artifact_scores(reference, candidate) for candidate in candidates[1:])
    outer_matrix = np.column_stack(outer_columns).astype(np.float32)
    inner_columns = [np.asarray(reference["stacking_inner_oof_scores"], dtype=np.float32)]
    inner_columns.extend(align_stacking_inner_scores(reference, candidate) for candidate in candidates[1:])
    inner_matrix = np.column_stack(inner_columns).astype(np.float32)

    outer_split = np.asarray(reference["split_seed"], dtype=np.int64)
    outer_training = np.asarray(reference["training_seed"], dtype=np.int64)
    outer_fold = np.asarray(reference["outer_fold_id"], dtype=np.int64)
    outer_subjects = np.asarray(reference["strict_oof_subjects"], dtype=str)
    outer_source_ids = np.asarray(reference["strict_oof_source_trial_ids"], dtype=np.int64)
    outer_y = np.asarray(reference["strict_oof_labels"], dtype=np.int64)
    inner_split = np.asarray(reference["stacking_inner_oof_split_seed"], dtype=np.int64)
    inner_training = np.asarray(reference["stacking_inner_oof_training_seed"], dtype=np.int64)
    inner_parent = np.asarray(reference["stacking_inner_oof_outer_fold_id"], dtype=np.int64)
    inner_subjects = np.asarray(reference["stacking_inner_oof_subjects"], dtype=str)
    inner_source_ids = np.asarray(reference["stacking_inner_oof_source_trial_ids"], dtype=np.int64)
    inner_y = np.asarray(reference["stacking_inner_oof_labels"], dtype=np.int64)

    stacked_scores = np.full(len(outer_y), np.nan, dtype=np.float32)
    fold_rows: list[dict[str, Any]] = []
    fitted_weights: list[np.ndarray] = []
    total_outer_folds = sum(len(child.outer_folds) for child in manifest.manifests)
    stack_task = progress.task("strict stacking inner-OOF fits", total_outer_folds, unit="folds")
    stack_task.__enter__()
    completed_outer_folds = 0
    for child in manifest.manifests:
        for fold in child.outer_folds:
            outer_mask = (
                (outer_split == child.split_seed)
                & (outer_training == child.training_seed)
                & (outer_fold == fold.outer_fold_id)
            )
            inner_mask = (
                (inner_split == child.split_seed)
                & (inner_training == child.training_seed)
                & (inner_parent == fold.outer_fold_id)
            )
            fit, scores = fit_apply_outer(
                InnerOOFStackData(
                    scores=inner_matrix[inner_mask],
                    y=inner_y[inner_mask],
                    subjects=inner_subjects[inner_mask],
                    source_trial_ids=inner_source_ids[inner_mask],
                ),
                OuterScoreData(
                    scores=outer_matrix[outer_mask],
                    subjects=outer_subjects[outer_mask],
                    source_trial_ids=outer_source_ids[outer_mask],
                ),
                method=method,
                grid_step=grid_step,
                min_coordinate_step=min_coordinate_step,
            )
            stacked_scores[outer_mask] = scores
            fitted_weights.append(fit.weights)
            completed_outer_folds += 1
            stack_task.update(
                completed_outer_folds,
                detail=(
                    f"split={child.split_seed} training={child.training_seed} "
                    f"outer={fold.outer_fold_id} inner_acc={fit.selection_accuracy:.4f}"
                ),
            )
            metrics = public_matched_metrics(
                outer_y[outer_mask],
                scores,
                outer_subjects[outer_mask],
                outer_source_ids[outer_mask],
            )
            fold_rows.append(
                {
                    "split_seed": child.split_seed,
                    "training_seed": child.training_seed,
                    "outer_fold_id": fold.outer_fold_id,
                    "inner_selection_accuracy": fit.selection_accuracy,
                    "inner_selection_dep_accuracy": fit.selection_dep_accuracy,
                    "outer_accuracy_mean": metrics["accuracy_mean"],
                    "outer_accuracy_min": metrics["accuracy_min"],
                    "outer_hc_accuracy_mean": metrics["hc_accuracy_mean"],
                    "outer_dep_accuracy_mean": metrics["dep_accuracy_mean"],
                    "weights": json.dumps(dict(zip(names, fit.weights.tolist())), sort_keys=True),
                    "evaluations": fit.evaluations,
                }
            )
    stack_task.close()
    if not np.all(np.isfinite(stacked_scores)):
        raise RuntimeError("Strict stacker did not produce complete outer OOF coverage")

    public_subjects = np.asarray(reference["public_subjects"], dtype=str)
    public_trial_ids = np.asarray(reference["public_trial_ids"], dtype=np.int64)
    public_columns = [np.asarray(reference["public_scores"], dtype=np.float32)]
    public_columns.extend(_align_public(reference, candidate) for candidate in candidates[1:])
    public_matrix = np.column_stack(
        [
            rank_normalize_by_subject(column, public_subjects, public_trial_ids)
            for column in public_columns
        ]
    )
    mean_weights = np.mean(np.vstack(fitted_weights), axis=0)
    mean_weights = np.clip(mean_weights, 0.0, None)
    mean_weights /= mean_weights.sum()
    public_scores = np.asarray(public_matrix @ mean_weights, dtype=np.float32)

    baseline_scores = outer_matrix[:, 0]
    baseline_name = names[0]
    if baseline_artifact is not None:
        baseline_data = load_strict_prediction_artifact(baseline_artifact, manifest=manifest)
        baseline_scores = align_strict_artifact_scores(reference, baseline_data)
        baseline_name = Path(baseline_artifact).parent.name
    report_data = dict(reference)
    report_data["strict_oof_scores"] = stacked_scores
    strict_summary, run_rows, subject_rows = summarize_repeated_strict_oof(
        report_data,
        baseline_scores=baseline_scores,
        bootstrap_iterations=bootstrap_iterations,
    )
    candidate_metrics: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        candidate_data = dict(reference)
        candidate_data["strict_oof_scores"] = outer_matrix[:, index]
        metrics, _, _ = summarize_repeated_strict_oof(
            candidate_data,
            bootstrap_iterations=min(bootstrap_iterations, 100),
        )
        candidate_metrics.append(
            {
                "model": name,
                "accuracy_mean": metrics["accuracy_mean"],
                "dep_accuracy_mean": metrics["dep_accuracy_mean"],
                "incremental_stacking_gain": float(strict_summary["accuracy_mean"] - metrics["accuracy_mean"]),
            }
        )

    artifact: dict[str, Any] = {
        "strict_oof_scores": stacked_scores,
        "strict_oof_subjects": reference["strict_oof_subjects"],
        "strict_oof_trial_ids": reference["strict_oof_trial_ids"],
        "strict_oof_source_trial_ids": reference["strict_oof_source_trial_ids"],
        "strict_oof_offsets": reference["strict_oof_offsets"],
        "strict_oof_labels": reference["strict_oof_labels"],
        "outer_fold_id": reference["outer_fold_id"],
        "split_seed": reference["split_seed"],
        "training_seed": reference["training_seed"],
        "public_scores": public_scores,
        "public_subjects": public_subjects,
        "public_trial_ids": public_trial_ids,
    }
    artifact.update(
        make_artifact_metadata(
            model_metadata={
                "model": "non_negative_simplex_stacker",
                "candidate_names": names,
                "candidate_artifacts": [str(Path(path)) for path in artifact_paths],
                "public_weight_rule": "mean_of_outer_fold_inner_oof_fitted_weights",
                "public_weights": dict(zip(names, mean_weights.tolist())),
            },
            preprocessing_metadata={"stack_input": "within_subject_offset_average_rank"},
            source_commit_sha=source_commit_sha(),
            experiment_version="strict-stacking-v1",
        )
    )
    config = {
        "experiment_id": experiment_id,
        "manifest": str(manifest_path),
        "manifest_fingerprint": manifest.fingerprint,
        "artifact_paths": [str(Path(path)) for path in artifact_paths],
        "model_names": names,
        "baseline_artifact": None if baseline_artifact is None else str(baseline_artifact),
        "stacker_method": method,
        "grid_step": grid_step,
        "min_coordinate_step": min_coordinate_step,
        "selection_scope": "parent_outer_fold_inner_oof_only",
    }
    summary = {
        "strict_nested_metrics": strict_summary,
        "descriptive_full_refit_metrics": {
            "status": "not_applicable",
            "reason": "public stack uses the mean of already inner-OOF-fitted outer-fold weights",
        },
        "public_unlabeled_diagnostics": {
            "score_mean": float(public_scores.mean()),
            "score_std": float(public_scores.std()),
            "mean_outer_fold_weights": dict(zip(names, mean_weights.tolist())),
        },
        "baseline": baseline_name,
        "candidate_metrics": candidate_metrics,
        "pairwise_score_diagnostics": _pairwise_diagnostics(names, outer_matrix),
        "fold_weights": fold_rows,
    }
    notes = f"""# Strict stacking: {experiment_id}

All stacker weights were fitted separately for each parent outer fold using only that fold's base-model inner OOF predictions. The weights were then applied once to outer-validation scores. No complete strict OOF label search was performed.

Public scores use the arithmetic mean of {len(fitted_weights)} already fitted outer-fold weight vectors. Public diagnostics are unlabeled and are not accuracy evidence. All reported accuracy is local proxy evidence.
"""
    write_strict_experiment_outputs(
        output_dir,
        summary=summary,
        fold_rows=[*fold_rows, *run_rows],
        subject_rows=subject_rows,
        artifact=artifact,
        manifest=manifest,
        config=config,
        public_scores=public_scores,
        public_subjects=public_subjects,
        public_trial_ids=public_trial_ids,
        notes=notes,
    )
    return output_dir


__all__ = [
    "InnerOOFStackData",
    "OuterScoreData",
    "SimplexFit",
    "apply_simplex_stacker",
    "fit_apply_outer",
    "fit_simplex_stacker",
    "run_stacking_experiment",
]

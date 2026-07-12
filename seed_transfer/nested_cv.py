from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .progress import ProgressReporter


@dataclass(frozen=True)
class InferenceView:
    """Feature/identity rows intentionally carrying no labels."""

    x: np.ndarray
    subjects: np.ndarray
    trial_ids: np.ndarray
    row_indices: np.ndarray


@dataclass(frozen=True)
class LabeledView(InferenceView):
    y: np.ndarray


@dataclass
class InnerFitResult:
    scores: np.ndarray
    best_epoch: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OuterFoldResult:
    split_seed: int
    training_seed: int
    outer_fold_id: int
    outer_val_indices: np.ndarray
    outer_scores: np.ndarray
    selected_config: dict[str, Any]
    selection_score: float
    fixed_epochs: int | None
    inner_oof_indices: np.ndarray
    inner_oof_scores: np.ndarray
    inner_fold_ids: np.ndarray
    inner_candidate_rows: list[dict[str, Any]]
    fit_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NestedCVResult:
    fold_results: list[OuterFoldResult]

    @property
    def selected_config_frequency(self) -> list[tuple[str, int]]:
        counts = Counter(canonical_config(row.selected_config) for row in self.fold_results)
        return counts.most_common()


InnerFitCallback = Callable[[Mapping[str, Any], LabeledView, LabeledView, int], InnerFitResult]
OuterFitCallback = Callable[
    [Mapping[str, Any], LabeledView, int | None, int],
    tuple[Any, Mapping[str, Any]] | Any,
]
PredictCallback = Callable[[Any, InferenceView], np.ndarray]
SelectionMetric = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]


def canonical_config(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, separators=(",", ":"), default=str)


def derive_training_seed(
    training_seed: int,
    *,
    split_seed: int,
    outer_fold_id: int,
    inner_fold_id: int = 0,
    config: Mapping[str, Any] | None = None,
) -> int:
    """Derive reproducible fit seeds without changing the subject partition seed."""

    payload = {
        "training_seed": int(training_seed),
        "split_seed": int(split_seed),
        "outer_fold_id": int(outer_fold_id),
        "inner_fold_id": int(inner_fold_id),
        "config": None if config is None else canonical_config(config),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _manifest_mapping(manifest: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(manifest, Mapping):
        return manifest
    if hasattr(manifest, "to_dict"):
        return manifest.to_dict()
    raise TypeError("manifest must be a mapping or expose to_dict()")


def _fold_for_seed(
    manifest: Mapping[str, Any] | Any,
    split_seed: int,
    training_seed: int,
) -> list[Mapping[str, Any]]:
    payload = _manifest_mapping(manifest)
    if "manifests" in payload:
        candidates = payload.get("manifests", [])
    elif "splits" in payload:  # Compatibility with early strict-development manifests.
        candidates = payload.get("splits", [])
    else:
        candidates = [payload]
    matches = [
        split
        for split in candidates
        if int(split["split_seed"]) == int(split_seed)
        and ("training_seed" not in split or int(split["training_seed"]) == int(training_seed))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one manifest entry for split={split_seed}, training={training_seed}; "
            f"found {len(matches)}"
        )
    folds = list(matches[0].get("outer_folds", []))
    if not folds:
        raise ValueError(f"Manifest split seed {split_seed} has no outer folds")
    return sorted(folds, key=lambda fold: int(fold["outer_fold_id"]))


def _mask_for_subjects(subjects: np.ndarray, selected: Sequence[str]) -> np.ndarray:
    selected_set = set(map(str, selected))
    return np.asarray([str(subject) in selected_set for subject in subjects], dtype=bool)


def _labeled_view(
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    mask: np.ndarray,
) -> LabeledView:
    indices = np.flatnonzero(mask).astype(np.int64)
    return LabeledView(
        x=x[indices],
        y=y[indices],
        subjects=subjects[indices],
        trial_ids=trial_ids[indices],
        row_indices=indices,
    )


def _inference_view(
    x: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    mask: np.ndarray,
) -> InferenceView:
    indices = np.flatnonzero(mask).astype(np.int64)
    return InferenceView(
        x=x[indices],
        subjects=subjects[indices],
        trial_ids=trial_ids[indices],
        row_indices=indices,
    )


def _validate_inputs(
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
) -> None:
    lengths = {"x": len(x), "y": len(y), "subjects": len(subjects), "trial_ids": len(trial_ids)}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Nested-CV arrays have inconsistent lengths: {lengths}")
    if len(x) == 0:
        raise ValueError("Nested-CV input cannot be empty")
    if not set(np.unique(y).tolist()).issubset({0, 1}):
        raise ValueError("Nested-CV labels must be binary")


def run_strict_nested_cv(
    *,
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    manifest: Mapping[str, Any],
    split_seed: int,
    training_seed: int,
    candidates: Sequence[Mapping[str, Any]],
    fit_inner: InnerFitCallback,
    fit_outer: OuterFitCallback,
    predict: PredictCallback,
    selection_metric: SelectionMetric,
    progress: ProgressReporter | None = None,
    progress_label: str | None = None,
) -> NestedCVResult:
    """Run subject-wise nested CV while withholding outer labels from model callbacks.

    `fit_inner` is the only callback that receives validation labels, and those rows
    are always part of the current outer-train set. `fit_outer` receives the complete
    labelled outer-train view and a frozen epoch count. `predict` receives an
    `InferenceView`, which has no `y` attribute.
    """

    x = np.asarray(x)
    y = np.asarray(y, dtype=np.int64)
    subjects = np.asarray(subjects, dtype=str)
    trial_ids = np.asarray(trial_ids, dtype=np.int64)
    _validate_inputs(x, y, subjects, trial_ids)
    if not candidates:
        raise ValueError("At least one inner-CV candidate is required")

    all_subjects = set(subjects.tolist())
    results: list[OuterFoldResult] = []
    outer_seen: set[str] = set()
    outer_folds = _fold_for_seed(manifest, split_seed, training_seed)
    total_fits = sum(
        len(candidates) * len(outer.get("inner_folds", [])) + 1
        for outer in outer_folds
    )
    progress_task = None
    if progress is not None:
        progress_task = progress.task(
            progress_label or f"nested CV split={split_seed} training={training_seed}",
            total_fits,
            unit="fits",
        )
        progress_task.__enter__()
    completed_fits = 0
    for outer in outer_folds:
        outer_fold_id = int(outer["outer_fold_id"])
        train_subjects = set(map(str, outer["train_subjects"]))
        val_subjects = set(map(str, outer["val_subjects"]))
        if train_subjects & val_subjects:
            raise ValueError(f"Outer fold {outer_fold_id} has train/validation subject overlap")
        if train_subjects | val_subjects != all_subjects:
            raise ValueError(f"Outer fold {outer_fold_id} does not partition all input subjects")
        if outer_seen & val_subjects:
            raise ValueError("An outer validation subject appears in more than one fold")
        outer_seen.update(val_subjects)

        outer_train_mask = _mask_for_subjects(subjects, sorted(train_subjects))
        outer_val_mask = _mask_for_subjects(subjects, sorted(val_subjects))
        inner_folds = sorted(outer.get("inner_folds", []), key=lambda fold: int(fold["inner_fold_id"]))
        if not inner_folds:
            raise ValueError(f"Outer fold {outer_fold_id} has no inner folds")

        candidate_payloads: list[dict[str, Any]] = []
        for candidate_index, config in enumerate(candidates):
            inner_scores = np.full(len(y), np.nan, dtype=np.float32)
            inner_fold_for_row = np.zeros(len(y), dtype=np.int64)
            best_epochs: list[int] = []
            inner_metadata: list[dict[str, Any]] = []
            for inner in inner_folds:
                inner_fold_id = int(inner["inner_fold_id"])
                inner_train_subjects = set(map(str, inner["train_subjects"]))
                inner_val_subjects = set(map(str, inner["val_subjects"]))
                if inner_train_subjects & inner_val_subjects:
                    raise ValueError(
                        f"Outer {outer_fold_id}, inner {inner_fold_id} has subject overlap"
                    )
                if inner_train_subjects | inner_val_subjects != train_subjects:
                    raise ValueError(
                        f"Outer {outer_fold_id}, inner {inner_fold_id} does not partition outer-train subjects"
                    )
                train_mask = _mask_for_subjects(subjects, sorted(inner_train_subjects))
                val_mask = _mask_for_subjects(subjects, sorted(inner_val_subjects))
                if np.any(train_mask & outer_val_mask) or np.any(val_mask & outer_val_mask):
                    raise ValueError("Inner CV attempted to use an outer-validation subject")
                seed = derive_training_seed(
                    training_seed,
                    split_seed=split_seed,
                    outer_fold_id=outer_fold_id,
                    inner_fold_id=inner_fold_id,
                    config=config,
                )
                fit = fit_inner(
                    config,
                    _labeled_view(x, y, subjects, trial_ids, train_mask),
                    _labeled_view(x, y, subjects, trial_ids, val_mask),
                    seed,
                )
                completed_fits += 1
                if progress_task is not None:
                    progress_task.update(
                        completed_fits,
                        detail=(
                            f"outer={outer_fold_id} inner={inner_fold_id} "
                            f"candidate={candidate_index + 1}/{len(candidates)}"
                        ),
                    )
                scores = np.asarray(fit.scores, dtype=np.float32).reshape(-1)
                expected = int(val_mask.sum())
                if len(scores) != expected or not np.all(np.isfinite(scores)):
                    raise ValueError(
                        f"Inner callback returned invalid scores for outer={outer_fold_id}, "
                        f"inner={inner_fold_id}: expected {expected}, got {len(scores)}"
                    )
                if np.any(np.isfinite(inner_scores[val_mask])):
                    raise ValueError("Inner OOF rows were predicted more than once")
                inner_scores[val_mask] = scores
                inner_fold_for_row[val_mask] = inner_fold_id
                if fit.best_epoch is not None:
                    if int(fit.best_epoch) < 1:
                        raise ValueError("best_epoch must be positive")
                    best_epochs.append(int(fit.best_epoch))
                inner_metadata.append(dict(fit.metadata))

            if np.any(~np.isfinite(inner_scores[outer_train_mask])):
                missing_subjects = sorted(set(subjects[outer_train_mask & ~np.isfinite(inner_scores)].tolist()))
                raise ValueError(f"Incomplete inner OOF coverage for subjects: {missing_subjects}")
            if np.any(np.isfinite(inner_scores[outer_val_mask])):
                raise ValueError("Inner OOF scores contain outer-validation rows")
            selection_score = float(
                selection_metric(
                    y[outer_train_mask],
                    inner_scores[outer_train_mask],
                    subjects[outer_train_mask],
                    trial_ids[outer_train_mask],
                )
            )
            if not np.isfinite(selection_score):
                raise ValueError("selection_metric returned a non-finite value")
            fixed_epochs = None
            if best_epochs:
                fixed_epochs = max(1, int(np.median(np.asarray(best_epochs, dtype=np.float64)).round()))
            candidate_payloads.append(
                {
                    "candidate_index": candidate_index,
                    "config": dict(config),
                    "selection_score": selection_score,
                    "fixed_epochs": fixed_epochs,
                    "inner_scores": inner_scores,
                    "inner_fold_for_row": inner_fold_for_row,
                    "inner_metadata": inner_metadata,
                }
            )

        best = max(
            candidate_payloads,
            key=lambda row: (
                float(row["selection_score"]),
                -int(row["candidate_index"]),
            ),
        )
        selected_config = dict(best["config"])
        outer_seed = derive_training_seed(
            training_seed,
            split_seed=split_seed,
            outer_fold_id=outer_fold_id,
            config=selected_config,
        )
        outer_fit = fit_outer(
            selected_config,
            _labeled_view(x, y, subjects, trial_ids, outer_train_mask),
            best["fixed_epochs"],
            outer_seed,
        )
        if isinstance(outer_fit, tuple) and len(outer_fit) == 2:
            model, fit_metadata_raw = outer_fit
            fit_metadata = dict(fit_metadata_raw)
        else:
            model = outer_fit
            fit_metadata = {}
        inference = _inference_view(x, subjects, trial_ids, outer_val_mask)
        outer_scores = np.asarray(predict(model, inference), dtype=np.float32).reshape(-1)
        completed_fits += 1
        if progress_task is not None:
            progress_task.update(
                completed_fits,
                detail=f"outer={outer_fold_id} frozen outer fit",
            )
        if len(outer_scores) != len(inference.row_indices) or not np.all(np.isfinite(outer_scores)):
            raise ValueError(
                f"Outer prediction callback returned invalid scores for fold {outer_fold_id}"
            )

        inner_mask = outer_train_mask
        candidate_rows = [
            {
                "candidate_index": int(row["candidate_index"]),
                "config": canonical_config(row["config"]),
                "selection_score": float(row["selection_score"]),
                "fixed_epochs": row["fixed_epochs"],
            }
            for row in candidate_payloads
        ]
        results.append(
            OuterFoldResult(
                split_seed=int(split_seed),
                training_seed=int(training_seed),
                outer_fold_id=outer_fold_id,
                outer_val_indices=np.flatnonzero(outer_val_mask).astype(np.int64),
                outer_scores=outer_scores,
                selected_config=selected_config,
                selection_score=float(best["selection_score"]),
                fixed_epochs=best["fixed_epochs"],
                inner_oof_indices=np.flatnonzero(inner_mask).astype(np.int64),
                inner_oof_scores=np.asarray(best["inner_scores"], dtype=np.float32)[inner_mask],
                inner_fold_ids=np.asarray(best["inner_fold_for_row"], dtype=np.int64)[inner_mask],
                inner_candidate_rows=candidate_rows,
                fit_metadata=fit_metadata,
            )
        )

    if outer_seen != all_subjects:
        raise ValueError(f"Outer OOF coverage is incomplete: missing {sorted(all_subjects - outer_seen)}")
    if progress_task is not None:
        progress_task.close()
    return NestedCVResult(fold_results=results)


def select_full_refit_recipe(result: NestedCVResult) -> tuple[dict[str, Any], int | None, dict[str, int]]:
    """Choose a public refit recipe without optimizing against complete OOF labels.

    The configuration is the most frequently selected outer-fold configuration.
    Ties are resolved lexicographically. The epoch count is the median of the
    already-frozen outer-fold epoch counts for that configuration.
    """

    if not result.fold_results:
        raise ValueError("Cannot select a refit recipe from an empty nested result")
    counts = Counter(canonical_config(row.selected_config) for row in result.fold_results)
    best_count = max(counts.values())
    best_key = sorted(key for key, count in counts.items() if count == best_count)[0]
    config = json.loads(best_key)
    epochs = [
        int(row.fixed_epochs)
        for row in result.fold_results
        if canonical_config(row.selected_config) == best_key and row.fixed_epochs is not None
    ]
    fixed_epochs = None if not epochs else max(1, int(np.median(epochs).round()))
    return config, fixed_epochs, dict(counts)

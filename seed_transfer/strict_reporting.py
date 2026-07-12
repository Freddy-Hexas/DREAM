from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from .topk_metrics import compare_subject_accuracies, public_matched_metrics


def strict_row_keys(data: Mapping[str, Any]) -> list[tuple[int, int, int, str, int]]:
    return list(
        zip(
            np.asarray(data["split_seed"], dtype=np.int64).tolist(),
            np.asarray(data["training_seed"], dtype=np.int64).tolist(),
            np.asarray(data["strict_oof_offsets"], dtype=np.int64).tolist(),
            np.asarray(data["strict_oof_subjects"], dtype=str).tolist(),
            np.asarray(data["strict_oof_trial_ids"], dtype=np.int64).tolist(),
        )
    )


def stacking_inner_row_keys(
    data: Mapping[str, Any],
) -> list[tuple[int, int, int, int, str, int]]:
    return list(
        zip(
            np.asarray(data["stacking_inner_oof_split_seed"], dtype=np.int64).tolist(),
            np.asarray(data["stacking_inner_oof_training_seed"], dtype=np.int64).tolist(),
            np.asarray(data["stacking_inner_oof_outer_fold_id"], dtype=np.int64).tolist(),
            np.asarray(data["stacking_inner_oof_offsets"], dtype=np.int64).tolist(),
            np.asarray(data["stacking_inner_oof_subjects"], dtype=str).tolist(),
            np.asarray(data["stacking_inner_oof_trial_ids"], dtype=np.int64).tolist(),
        )
    )


def align_scores_by_keys(
    reference_keys: Sequence[tuple],
    candidate_keys: Sequence[tuple],
    candidate_scores: np.ndarray,
) -> np.ndarray:
    """Strictly align scores and fail on missing, extra, or duplicate identities."""

    if len(set(reference_keys)) != len(reference_keys):
        raise ValueError("Reference row identities are duplicated")
    if len(set(candidate_keys)) != len(candidate_keys):
        raise ValueError("Candidate row identities are duplicated")
    if set(reference_keys) != set(candidate_keys):
        missing = list(set(reference_keys) - set(candidate_keys))[:8]
        extra = list(set(candidate_keys) - set(reference_keys))[:8]
        raise ValueError(f"Prediction row identities differ; missing={missing}, extra={extra}")
    scores = np.asarray(candidate_scores, dtype=np.float32).reshape(-1)
    if len(scores) != len(candidate_keys):
        raise ValueError("Candidate score count does not match its row identities")
    mapping = {key: float(score) for key, score in zip(candidate_keys, scores)}
    return np.asarray([mapping[key] for key in reference_keys], dtype=np.float32)


def align_strict_artifact_scores(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> np.ndarray:
    return align_scores_by_keys(
        strict_row_keys(reference),
        strict_row_keys(candidate),
        np.asarray(candidate["strict_oof_scores"]),
    )


def align_stacking_inner_scores(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> np.ndarray:
    return align_scores_by_keys(
        stacking_inner_row_keys(reference),
        stacking_inner_row_keys(candidate),
        np.asarray(candidate["stacking_inner_oof_scores"]),
    )


def summarize_repeated_strict_oof(
    data: Mapping[str, Any],
    *,
    baseline_scores: np.ndarray | None = None,
    bootstrap_seed: int = 2026,
    bootstrap_iterations: int = 10_000,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Report strict metrics per split/training run and aggregate without pooling duplicate rows."""

    scores = np.asarray(data["strict_oof_scores"], dtype=np.float32)
    y = np.asarray(data["strict_oof_labels"], dtype=np.int64)
    subjects = np.asarray(data["strict_oof_subjects"], dtype=str)
    source_ids = np.asarray(data["strict_oof_source_trial_ids"], dtype=np.int64)
    split_seeds = np.asarray(data["split_seed"], dtype=np.int64)
    training_seeds = np.asarray(data["training_seed"], dtype=np.int64)
    baseline = None if baseline_scores is None else np.asarray(baseline_scores, dtype=np.float32)
    if baseline is not None and len(baseline) != len(scores):
        raise ValueError("baseline_scores must align one-to-one with strict OOF rows")

    run_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, float]] = []
    current_subject_values: dict[str, list[float]] = defaultdict(list)
    baseline_subject_values: dict[str, list[float]] = defaultdict(list)
    run_pairs = sorted(set(zip(split_seeds.tolist(), training_seeds.tolist())))
    for split_seed, training_seed in run_pairs:
        mask = (split_seeds == split_seed) & (training_seeds == training_seed)
        run_baseline = None if baseline is None else baseline[mask]
        metrics = public_matched_metrics(
            y[mask],
            scores[mask],
            subjects[mask],
            source_ids[mask],
            baseline_scores=run_baseline,
            bootstrap_seed=bootstrap_seed,
            bootstrap_iterations=bootstrap_iterations,
        )
        primary = dict(metrics["primary"])
        primary_rows.append({key: float(value) for key, value in primary.items() if key != "per_offset_accuracy"})
        row: dict[str, Any] = {
            "split_seed": int(split_seed),
            "training_seed": int(training_seed),
            **{key: value for key, value in primary.items() if key != "per_offset_accuracy"},
            **{f"offset_{key}": value for key, value in primary["per_offset_accuracy"].items()},
            "rank4_rank5_margin_mean": metrics["rank4_rank5_margin_mean"],
            "rank4_rank5_margin_min": metrics["rank4_rank5_margin_min"],
            "correctly_ordered_pairs": metrics["correctly_ordered_pairs"],
            "positive_negative_pairs": metrics["positive_negative_pairs"],
            "pair_order_accuracy": metrics["pair_order_accuracy"],
        }
        if "baseline_comparison" in metrics:
            row.update(metrics["baseline_comparison"])
        run_rows.append(row)
        for subject_row in metrics["per_subject"]:
            annotated = {
                "split_seed": int(split_seed),
                "training_seed": int(training_seed),
                **subject_row,
            }
            subject_rows.append(annotated)
            current_subject_values[str(subject_row["subject"])].append(
                float(subject_row["accuracy_mean"])
            )
            if baseline is not None:
                baseline_subject_values[str(subject_row["subject"])].append(
                    float(subject_row["baseline_accuracy_mean"])
                )

    metric_names = (
        "accuracy_mean",
        "accuracy_min",
        "hc_accuracy_mean",
        "hc_accuracy_min",
        "dep_accuracy_mean",
        "dep_accuracy_min",
    )
    aggregate: dict[str, Any] = {
        "run_count": len(run_rows),
        "per_run": run_rows,
    }
    for name in metric_names:
        values = np.asarray([row[name] for row in primary_rows], dtype=np.float64)
        aggregate[name] = float(values.mean())
        aggregate[f"{name}_std_across_runs"] = float(values.std(ddof=0))
        aggregate[f"{name}_worst_run"] = float(values.min())
    for offset in range(5):
        values = np.asarray([row[f"offset_{offset}"] for row in run_rows], dtype=np.float64)
        aggregate.setdefault("per_offset_accuracy_mean", {})[str(offset)] = float(values.mean())
        aggregate.setdefault("per_offset_accuracy_min", {})[str(offset)] = float(values.min())
    aggregate["rank4_rank5_margin_mean"] = float(
        np.mean([row["rank4_rank5_margin_mean"] for row in run_rows])
    )
    aggregate["rank4_rank5_margin_min"] = float(
        np.min([row["rank4_rank5_margin_min"] for row in run_rows])
    )
    aggregate["correctly_ordered_pairs"] = int(
        sum(int(row["correctly_ordered_pairs"]) for row in run_rows)
    )
    aggregate["positive_negative_pairs"] = int(
        sum(int(row["positive_negative_pairs"]) for row in run_rows)
    )
    aggregate["pair_order_accuracy_mean"] = float(
        np.mean([row["pair_order_accuracy"] for row in run_rows])
    )

    if baseline is None:
        aggregate["baseline_comparison"] = {"status": "not_applicable"}
    else:
        current_mean = {subject: float(np.mean(values)) for subject, values in current_subject_values.items()}
        baseline_mean = {subject: float(np.mean(values)) for subject, values in baseline_subject_values.items()}
        aggregate["baseline_comparison"] = compare_subject_accuracies(
            current_mean,
            baseline_mean,
            bootstrap_seed=bootstrap_seed,
            bootstrap_iterations=bootstrap_iterations,
        )
    return aggregate, run_rows, subject_rows


__all__ = [
    "align_scores_by_keys",
    "align_stacking_inner_scores",
    "align_strict_artifact_scores",
    "stacking_inner_row_keys",
    "strict_row_keys",
    "summarize_repeated_strict_oof",
]

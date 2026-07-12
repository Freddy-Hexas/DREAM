"""Public-matched user-wise Top-K evaluation utilities.

The contest training set encodes one 50-second video as five consecutive
10-second trials.  Training ``trial_id`` values therefore identify both a
video and an offset::

    neutral videos:  1..20  -> videos 1..4, offsets 0..4
    positive videos: 21..40 -> videos 5..8, offsets 0..4

Primary proxy evaluation must compare each offset separately so that every
subject contributes exactly eight trials, matching public inference.  This
module centralizes that construction and the deterministic Top-4 policy.

Score ties are resolved by ascending trial/video id.  If no trial ids are
provided to :func:`top4_labels`, original row order is the fallback.  Rank
normalization uses average ranks for exact score ties, so it does not create
an artificial ordering between tied trials.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


N_OFFSETS = 5
VIDEOS_PER_SUBJECT = 8
POSITIVE_VIDEOS_PER_SUBJECT = 4
SOURCE_TRIAL_ID_MIN = 1
SOURCE_TRIAL_ID_MAX = 40


def _as_1d(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    return array


def _as_integral_1d(name: str, values: Any) -> np.ndarray:
    array = _as_1d(name, values)
    if np.issubdtype(array.dtype, np.integer):
        return array.astype(np.int64, copy=False)
    try:
        numeric = array.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer values") from exc
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.rint(numeric)):
        raise ValueError(f"{name} must contain finite integer values")
    return numeric.astype(np.int64)


def _as_subjects(subjects: Any) -> np.ndarray:
    array = _as_1d("subjects", subjects).astype(str)
    invalid = {"", "nan", "none"}
    if any(subject.strip().lower() in invalid for subject in array.tolist()):
        raise ValueError("subjects must contain non-empty subject identifiers")
    return array


def _as_scores(scores: Any) -> np.ndarray:
    array = _as_1d("scores", scores).astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("scores must contain only finite values")
    return array


def _as_binary_labels(labels: Any) -> np.ndarray:
    array = _as_integral_1d("labels", labels)
    if not np.all(np.isin(array, [0, 1])):
        raise ValueError("labels must contain only 0 and 1")
    return array


def _require_same_length(**arrays: np.ndarray) -> int:
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) != 1:
        joined = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"arrays must have equal length ({joined})")
    return next(iter(lengths.values()), 0)


def subject_group(subject: str) -> str:
    """Return ``HC`` or ``DEP`` from a validated contest subject id."""

    normalized = str(subject).strip().upper()
    if normalized.startswith("HC"):
        return "HC"
    if normalized.startswith("DEP"):
        return "DEP"
    raise ValueError(f"Cannot infer HC/DEP group from subject id {subject!r}")


def video_and_offset(trial_ids: Any) -> tuple[np.ndarray, np.ndarray]:
    """Map contest source trial ids (1..40) to video ids (1..8) and offsets.

    The returned arrays preserve the input shape and order.  Public trial ids
    1..8 are *not* source ids and must not be passed to this function.
    """

    source_ids = _as_integral_1d("trial_ids", trial_ids)
    if np.any((source_ids < SOURCE_TRIAL_ID_MIN) | (source_ids > SOURCE_TRIAL_ID_MAX)):
        bad = source_ids[
            (source_ids < SOURCE_TRIAL_ID_MIN) | (source_ids > SOURCE_TRIAL_ID_MAX)
        ]
        raise ValueError(f"contest source trial ids must be in 1..40; got {bad[:8].tolist()}")

    zero_based = source_ids - 1
    label_block = zero_based // 20
    within_block = zero_based % 20
    video_ids = within_block // 5 + 1 + 4 * label_block
    offsets = within_block % 5
    return video_ids.astype(np.int64), offsets.astype(np.int64)


def _single_offset_indices(
    subjects: np.ndarray,
    source_trial_ids: np.ndarray,
    offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical subject/video ordered indices for one offset."""

    if int(offset) != offset or not 0 <= int(offset) < N_OFFSETS:
        raise ValueError(f"offset must be in 0..{N_OFFSETS - 1}, got {offset!r}")
    offset = int(offset)
    video_ids, offsets = video_and_offset(source_trial_ids)
    selected: list[int] = []
    expected_videos = np.arange(1, VIDEOS_PER_SUBJECT + 1, dtype=np.int64)
    for subject in sorted(set(subjects.tolist())):
        indices = np.flatnonzero((subjects == subject) & (offsets == offset))
        if len(indices) != VIDEOS_PER_SUBJECT:
            raise ValueError(
                f"Expected {VIDEOS_PER_SUBJECT} trials for {subject} at offset {offset}, "
                f"got {len(indices)}"
            )
        local_videos = video_ids[indices]
        if not np.array_equal(np.sort(local_videos), expected_videos):
            raise ValueError(
                f"Expected one trial for every video 1..8 for {subject} at offset {offset}; "
                f"got {local_videos.tolist()}"
            )
        order = np.argsort(local_videos, kind="stable")
        selected.extend(indices[order].tolist())
    return np.asarray(selected, dtype=np.int64), video_ids


def top4_labels(
    scores: Any,
    subjects: Any,
    trial_ids: Any | None = None,
    k: int = POSITIVE_VIDEOS_PER_SUBJECT,
) -> np.ndarray:
    """Assign one deterministic Top-K label vector within every subject.

    Higher scores rank first.  Exact ties use ascending ``trial_ids`` as the
    secondary key and original row position as the final key.  Trial ids must
    be unique within a subject when supplied.
    """

    score_array = _as_scores(scores)
    subject_array = _as_subjects(subjects)
    arrays: dict[str, np.ndarray] = {"scores": score_array, "subjects": subject_array}
    if trial_ids is None:
        tie_ids = np.arange(len(score_array), dtype=np.int64)
        validate_unique_ids = False
    else:
        tie_ids = _as_integral_1d("trial_ids", trial_ids)
        arrays["trial_ids"] = tie_ids
        validate_unique_ids = True
    _require_same_length(**arrays)
    if not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    k = int(k)

    labels = np.zeros(len(score_array), dtype=np.int64)
    for subject in sorted(set(subject_array.tolist())):
        indices = np.flatnonzero(subject_array == subject)
        if len(indices) < k:
            raise ValueError(f"Subject {subject} has {len(indices)} trials, fewer than k={k}")
        if validate_unique_ids and len(np.unique(tie_ids[indices])) != len(indices):
            raise ValueError(f"Subject {subject} has duplicated trial ids")
        # np.lexsort uses the last key as primary: score desc, id asc, row asc.
        order = np.lexsort((indices, tie_ids[indices], -score_array[indices]))
        labels[indices[order[:k]]] = 1
    return labels


def _average_rank_normalize(values: np.ndarray, tie_ids: np.ndarray) -> np.ndarray:
    """Normalize ascending average ranks to [0, 1]."""

    n_values = len(values)
    if n_values == 1:
        return np.asarray([0.5], dtype=np.float32)
    order = np.lexsort((tie_ids, values))
    sorted_values = values[order]
    sorted_ranks = np.empty(n_values, dtype=np.float64)
    start = 0
    while start < n_values:
        stop = start + 1
        while stop < n_values and sorted_values[stop] == sorted_values[start]:
            stop += 1
        sorted_ranks[start:stop] = 0.5 * (start + stop - 1)
        start = stop
    ranks = np.empty(n_values, dtype=np.float64)
    ranks[order] = sorted_ranks / float(n_values - 1)
    return ranks.astype(np.float32)


def rank_normalize_by_subject(
    scores: Any,
    subjects: Any,
    trial_ids: Any | None = None,
) -> np.ndarray:
    """Average-rank normalize scores independently within each subject."""

    score_array = _as_scores(scores)
    subject_array = _as_subjects(subjects)
    arrays: dict[str, np.ndarray] = {"scores": score_array, "subjects": subject_array}
    if trial_ids is None:
        tie_ids = np.arange(len(score_array), dtype=np.int64)
    else:
        tie_ids = _as_integral_1d("trial_ids", trial_ids)
        arrays["trial_ids"] = tie_ids
    _require_same_length(**arrays)
    out = np.empty(len(score_array), dtype=np.float32)
    for subject in sorted(set(subject_array.tolist())):
        indices = np.flatnonzero(subject_array == subject)
        if trial_ids is not None and len(np.unique(tie_ids[indices])) != len(indices):
            raise ValueError(f"Subject {subject} has duplicated trial ids")
        out[indices] = _average_rank_normalize(score_array[indices], tie_ids[indices])
    return out


def rank_normalize_proxy(scores: Any, subjects: Any, source_trial_ids: Any) -> np.ndarray:
    """Rank-normalize a 40-trial training proxy within subject and offset.

    The returned vector is aligned to the original input rows.  Every
    subject/offset block is validated to contain exactly the eight videos.
    """

    score_array = _as_scores(scores)
    subject_array = _as_subjects(subjects)
    source_ids = _as_integral_1d("source_trial_ids", source_trial_ids)
    _require_same_length(scores=score_array, subjects=subject_array, source_trial_ids=source_ids)
    normalized = np.empty(len(score_array), dtype=np.float32)
    for offset in range(N_OFFSETS):
        indices, video_ids = _single_offset_indices(subject_array, source_ids, offset)
        local_subjects = subject_array[indices]
        local_videos = video_ids[indices]
        normalized[indices] = rank_normalize_by_subject(
            score_array[indices], local_subjects, local_videos
        )
    return normalized


def _validate_single_offset_labels(
    labels: np.ndarray,
    subjects: np.ndarray,
    video_ids: np.ndarray,
) -> None:
    _require_same_length(labels=labels, subjects=subjects, video_ids=video_ids)
    expected_videos = np.arange(1, VIDEOS_PER_SUBJECT + 1, dtype=np.int64)
    for subject in sorted(set(subjects.tolist())):
        indices = np.flatnonzero(subjects == subject)
        if len(indices) != VIDEOS_PER_SUBJECT:
            raise ValueError(
                f"Expected {VIDEOS_PER_SUBJECT} proxy trials for {subject}, got {len(indices)}"
            )
        if not np.array_equal(np.sort(video_ids[indices]), expected_videos):
            raise ValueError(f"Subject {subject} must contain video ids 1..8 exactly once")
        positives = int(labels[indices].sum())
        if positives != POSITIVE_VIDEOS_PER_SUBJECT:
            raise ValueError(
                f"Expected four positive and four neutral labels for {subject}, got {positives} positives"
            )


def _single_offset_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    subjects: np.ndarray,
    video_ids: np.ndarray,
    offset: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _validate_single_offset_labels(labels, subjects, video_ids)
    predictions = top4_labels(scores, subjects, video_ids, k=POSITIVE_VIDEOS_PER_SUBJECT)
    subject_rows: list[dict[str, Any]] = []

    for subject in sorted(set(subjects.tolist())):
        indices = np.flatnonzero(subjects == subject)
        local_scores = scores[indices]
        local_videos = video_ids[indices]
        order = np.lexsort((indices, local_videos, -local_scores))
        margin = float(
            local_scores[order[POSITIVE_VIDEOS_PER_SUBJECT - 1]]
            - local_scores[order[POSITIVE_VIDEOS_PER_SUBJECT]]
        )
        positive_scores = local_scores[labels[indices] == 1]
        negative_scores = local_scores[labels[indices] == 0]
        correctly_ordered = int(
            np.sum(positive_scores[:, None] > negative_scores[None, :])
        )
        tied_pairs = int(np.sum(positive_scores[:, None] == negative_scores[None, :]))
        total_pairs = int(positive_scores.size * negative_scores.size)
        correct = int(np.sum(predictions[indices] == labels[indices]))
        subject_rows.append(
            {
                "subject": str(subject),
                "group": subject_group(str(subject)),
                "offset": int(offset),
                "correct": correct,
                "trials": int(len(indices)),
                "accuracy": float(correct / len(indices)),
                "rank4_rank5_margin": margin,
                "correctly_ordered_pairs": correctly_ordered,
                "tied_positive_negative_pairs": tied_pairs,
                "positive_negative_pairs": total_pairs,
                "pair_order_accuracy": float(correctly_ordered / total_pairs),
            }
        )

    accuracy = float(np.mean(predictions == labels))
    hc_indices = np.asarray(
        [row["group"] == "HC" for row in subject_rows], dtype=bool
    )
    dep_indices = ~hc_indices
    subject_accuracies = np.asarray([row["accuracy"] for row in subject_rows], dtype=np.float64)
    margins = np.asarray([row["rank4_rank5_margin"] for row in subject_rows], dtype=np.float64)
    correct_pairs = int(sum(int(row["correctly_ordered_pairs"]) for row in subject_rows))
    tied_pairs = int(sum(int(row["tied_positive_negative_pairs"]) for row in subject_rows))
    total_pairs = int(sum(int(row["positive_negative_pairs"]) for row in subject_rows))
    metrics: dict[str, Any] = {
        "offset": int(offset),
        "accuracy": accuracy,
        "overall_accuracy": accuracy,
        "hc_accuracy": float(subject_accuracies[hc_indices].mean())
        if np.any(hc_indices)
        else float("nan"),
        "dep_accuracy": float(subject_accuracies[dep_indices].mean())
        if np.any(dep_indices)
        else float("nan"),
        "rank4_rank5_margin_mean": float(margins.mean()),
        "rank4_rank5_margin_min": float(margins.min()),
        "correctly_ordered_pairs": correct_pairs,
        "tied_positive_negative_pairs": tied_pairs,
        "positive_negative_pairs": total_pairs,
        "pair_order_accuracy": float(correct_pairs / total_pairs),
        "subjects": int(len(subject_rows)),
    }
    return metrics, subject_rows


def paired_subject_bootstrap_ci(
    current_accuracy: Any,
    baseline_accuracy: Any,
    *,
    seed: int = 2026,
    iterations: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a paired mean subject-accuracy delta."""

    current = _as_scores(current_accuracy)
    baseline = _as_scores(baseline_accuracy)
    _require_same_length(current_accuracy=current, baseline_accuracy=baseline)
    if len(current) == 0:
        raise ValueError("At least one paired subject is required")
    if not isinstance(iterations, (int, np.integer)) or int(iterations) < 1:
        raise ValueError("iterations must be a positive integer")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    iterations = int(iterations)
    differences = current - baseline
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(differences), size=(iterations, len(differences)))
    bootstrap_deltas = differences[sampled].mean(axis=1)
    alpha = 0.5 * (1.0 - float(confidence))
    low, high = np.quantile(bootstrap_deltas, [alpha, 1.0 - alpha])
    return float(low), float(high)


def compare_subject_accuracies(
    current: Mapping[str, float],
    baseline: Mapping[str, float],
    *,
    bootstrap_seed: int = 2026,
    bootstrap_iterations: int = 10_000,
    confidence: float = 0.95,
    tie_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare aligned subject accuracies and bootstrap their mean delta."""

    current_subjects = set(current)
    baseline_subjects = set(baseline)
    if current_subjects != baseline_subjects:
        missing_current = sorted(baseline_subjects - current_subjects)
        missing_baseline = sorted(current_subjects - baseline_subjects)
        raise ValueError(
            "Current/baseline subjects differ: "
            f"missing_current={missing_current}, missing_baseline={missing_baseline}"
        )
    ordered_subjects = sorted(current_subjects)
    current_values = np.asarray([current[s] for s in ordered_subjects], dtype=np.float64)
    baseline_values = np.asarray([baseline[s] for s in ordered_subjects], dtype=np.float64)
    if not np.all(np.isfinite(current_values)) or not np.all(np.isfinite(baseline_values)):
        raise ValueError("Subject accuracies must be finite")
    differences = current_values - baseline_values
    improved = differences > tie_tolerance
    worsened = differences < -tie_tolerance
    tied = ~(improved | worsened)
    ci_low, ci_high = paired_subject_bootstrap_ci(
        current_values,
        baseline_values,
        seed=bootstrap_seed,
        iterations=bootstrap_iterations,
        confidence=confidence,
    )
    return {
        "accuracy_delta": float(differences.mean()),
        "improved_subjects": int(improved.sum()),
        "tied_subjects": int(tied.sum()),
        "worsened_subjects": int(worsened.sum()),
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "bootstrap_confidence": float(confidence),
        "bootstrap_iterations": int(bootstrap_iterations),
        "bootstrap_seed": int(bootstrap_seed),
    }


def _public_matched_core(
    labels: np.ndarray,
    scores: np.ndarray,
    subjects: np.ndarray,
    source_trial_ids: np.ndarray,
) -> dict[str, Any]:
    per_offset: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    for offset in range(N_OFFSETS):
        indices, all_video_ids = _single_offset_indices(subjects, source_trial_ids, offset)
        metrics, rows = _single_offset_metrics(
            labels[indices],
            scores[indices],
            subjects[indices],
            all_video_ids[indices],
            offset,
        )
        per_offset.append(metrics)
        subject_rows.extend(rows)

    accuracy_values = np.asarray([row["accuracy"] for row in per_offset], dtype=np.float64)
    hc_values = np.asarray([row["hc_accuracy"] for row in per_offset], dtype=np.float64)
    dep_values = np.asarray([row["dep_accuracy"] for row in per_offset], dtype=np.float64)
    primary = {
        "accuracy_mean": float(accuracy_values.mean()),
        "accuracy_min": float(accuracy_values.min()),
        "per_offset_accuracy": {
            str(int(row["offset"])): float(row["accuracy"]) for row in per_offset
        },
        "hc_accuracy_mean": float(hc_values.mean()),
        "hc_accuracy_min": float(hc_values.min()),
        "dep_accuracy_mean": float(dep_values.mean()),
        "dep_accuracy_min": float(dep_values.min()),
    }

    aggregate_subject_rows: list[dict[str, Any]] = []
    for subject in sorted(set(subjects.tolist())):
        rows = [row for row in subject_rows if row["subject"] == subject]
        if len(rows) != N_OFFSETS:
            raise RuntimeError(f"Expected five metric rows for {subject}, got {len(rows)}")
        accuracies = np.asarray([row["accuracy"] for row in rows], dtype=np.float64)
        margins = np.asarray([row["rank4_rank5_margin"] for row in rows], dtype=np.float64)
        correct_pairs = int(sum(int(row["correctly_ordered_pairs"]) for row in rows))
        total_pairs = int(sum(int(row["positive_negative_pairs"]) for row in rows))
        aggregate_subject_rows.append(
            {
                "subject": str(subject),
                "group": subject_group(str(subject)),
                "accuracy_mean": float(accuracies.mean()),
                "accuracy_min": float(accuracies.min()),
                "per_offset_accuracy": {
                    str(int(row["offset"])): float(row["accuracy"]) for row in rows
                },
                "rank4_rank5_margin_mean": float(margins.mean()),
                "rank4_rank5_margin_min": float(margins.min()),
                "correctly_ordered_pairs": correct_pairs,
                "positive_negative_pairs": total_pairs,
                "pair_order_accuracy": float(correct_pairs / total_pairs),
            }
        )

    all_margins = np.asarray(
        [row["rank4_rank5_margin"] for row in subject_rows], dtype=np.float64
    )
    correct_pairs = int(sum(int(row["correctly_ordered_pairs"]) for row in subject_rows))
    tied_pairs = int(sum(int(row["tied_positive_negative_pairs"]) for row in subject_rows))
    total_pairs = int(sum(int(row["positive_negative_pairs"]) for row in subject_rows))
    return {
        "primary": primary,
        # Flat aliases keep JSON/report consumers simple while ``primary``
        # explicitly marks the model-selection quantities.
        **primary,
        "per_offset": per_offset,
        "subject_rows": subject_rows,
        "per_subject": aggregate_subject_rows,
        "rank4_rank5_margin_mean": float(all_margins.mean()),
        "rank4_rank5_margin_min": float(all_margins.min()),
        "correctly_ordered_pairs": correct_pairs,
        "tied_positive_negative_pairs": tied_pairs,
        "positive_negative_pairs": total_pairs,
        "pair_order_accuracy": float(correct_pairs / total_pairs),
    }


def public_matched_metrics(
    y: Any,
    scores: Any,
    subjects: Any,
    source_trial_ids: Any,
    baseline_scores: Any | None = None,
    bootstrap_seed: int = 2026,
    *,
    bootstrap_iterations: int = 10_000,
    bootstrap_confidence: float = 0.95,
) -> dict[str, Any]:
    """Evaluate all five public-matched single-offset Top-4 proxy tasks.

    ``scores`` and optional ``baseline_scores`` must contain all 40 source
    trials for every included subject.  The primary score is the mean of five
    independently evaluated offset accuracies; multi-offset score averaging is
    deliberately not performed here.
    """

    labels = _as_binary_labels(y)
    score_array = _as_scores(scores)
    subject_array = _as_subjects(subjects)
    source_ids = _as_integral_1d("source_trial_ids", source_trial_ids)
    _require_same_length(
        y=labels,
        scores=score_array,
        subjects=subject_array,
        source_trial_ids=source_ids,
    )
    result = _public_matched_core(labels, score_array, subject_array, source_ids)

    if baseline_scores is not None:
        baseline_array = _as_scores(baseline_scores)
        _require_same_length(scores=score_array, baseline_scores=baseline_array)
        baseline = _public_matched_core(labels, baseline_array, subject_array, source_ids)
        current_map = {
            str(row["subject"]): float(row["accuracy_mean"]) for row in result["per_subject"]
        }
        baseline_map = {
            str(row["subject"]): float(row["accuracy_mean"])
            for row in baseline["per_subject"]
        }
        comparison = compare_subject_accuracies(
            current_map,
            baseline_map,
            bootstrap_seed=bootstrap_seed,
            bootstrap_iterations=bootstrap_iterations,
            confidence=bootstrap_confidence,
        )
        result["baseline_comparison"] = comparison
        result["baseline_primary"] = baseline["primary"]

        baseline_subject_offset = {
            (str(row["subject"]), int(row["offset"])): float(row["accuracy"])
            for row in baseline["subject_rows"]
        }
        for row in result["subject_rows"]:
            baseline_accuracy = baseline_subject_offset[(str(row["subject"]), int(row["offset"]))]
            row["baseline_accuracy"] = baseline_accuracy
            row["accuracy_delta"] = float(row["accuracy"] - baseline_accuracy)
        for row in result["per_subject"]:
            baseline_accuracy = baseline_map[str(row["subject"])]
            delta = float(row["accuracy_mean"] - baseline_accuracy)
            row["baseline_accuracy_mean"] = baseline_accuracy
            row["accuracy_delta"] = delta
            row["comparison"] = (
                "improved" if delta > 1e-12 else "worsened" if delta < -1e-12 else "tied"
            )

    return result


def validate_submission(
    submission_or_subjects: Any,
    trial_ids: Any | None = None,
    labels: Any | None = None,
    *,
    expected_users: int = 10,
    expected_trials_per_user: int = VIDEOS_PER_SUBJECT,
    positives_per_user: int = POSITIVE_VIDEOS_PER_SUBJECT,
    expected_user_ids: Sequence[str] | None = None,
) -> dict[str, int]:
    """Validate a public submission DataFrame or three aligned arrays.

    DataFrames must have exactly ``user_id``, ``trial_id`` and
    ``Emotion_label`` in that order.  Array usage is
    ``validate_submission(subjects, trial_ids, labels)``.
    """

    if hasattr(submission_or_subjects, "columns"):
        if trial_ids is not None or labels is not None:
            raise ValueError("Do not pass trial_ids/labels with a submission DataFrame")
        frame = submission_or_subjects
        expected_columns = ["user_id", "trial_id", "Emotion_label"]
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"Submission columns must be {expected_columns}, got {list(frame.columns)}"
            )
        subjects = _as_subjects(frame["user_id"].to_numpy())
        trial_array = _as_integral_1d("trial_ids", frame["trial_id"].to_numpy())
        label_array = _as_binary_labels(frame["Emotion_label"].to_numpy())
    else:
        if trial_ids is None or labels is None:
            raise ValueError("Array validation requires subjects, trial_ids, and labels")
        subjects = _as_subjects(submission_or_subjects)
        trial_array = _as_integral_1d("trial_ids", trial_ids)
        label_array = _as_binary_labels(labels)

    n_rows = _require_same_length(
        subjects=subjects, trial_ids=trial_array, labels=label_array
    )
    expected_rows = int(expected_users) * int(expected_trials_per_user)
    if n_rows != expected_rows:
        raise ValueError(f"Submission must contain {expected_rows} rows, got {n_rows}")
    unique_users = sorted(set(subjects.tolist()))
    if len(unique_users) != int(expected_users):
        raise ValueError(f"Submission must contain {expected_users} users, got {len(unique_users)}")
    if expected_user_ids is not None and set(unique_users) != {str(x) for x in expected_user_ids}:
        raise ValueError("Submission user ids do not match expected_user_ids")

    expected_trial_ids = np.arange(1, int(expected_trials_per_user) + 1, dtype=np.int64)
    for subject in unique_users:
        indices = np.flatnonzero(subjects == subject)
        if len(indices) != int(expected_trials_per_user):
            raise ValueError(
                f"User {subject} must have {expected_trials_per_user} rows, got {len(indices)}"
            )
        if not np.array_equal(np.sort(trial_array[indices]), expected_trial_ids):
            raise ValueError(
                f"User {subject} must contain trial ids 1..{expected_trials_per_user} exactly once"
            )
        positives = int(label_array[indices].sum())
        if positives != int(positives_per_user):
            raise ValueError(
                f"User {subject} must have exactly {positives_per_user} positive labels, got {positives}"
            )

    return {
        "rows": int(n_rows),
        "users": int(len(unique_users)),
        "trials_per_user": int(expected_trials_per_user),
        "positives_per_user": int(positives_per_user),
        "total_positives": int(label_array.sum()),
    }


# Descriptive aliases for callers that prefer explicit names.
contest_trial_ids_to_video_offset = video_and_offset
stable_topk_labels = top4_labels


__all__ = [
    "N_OFFSETS",
    "POSITIVE_VIDEOS_PER_SUBJECT",
    "VIDEOS_PER_SUBJECT",
    "compare_subject_accuracies",
    "contest_trial_ids_to_video_offset",
    "paired_subject_bootstrap_ci",
    "public_matched_metrics",
    "rank_normalize_by_subject",
    "rank_normalize_proxy",
    "stable_topk_labels",
    "subject_group",
    "top4_labels",
    "validate_submission",
    "video_and_offset",
]

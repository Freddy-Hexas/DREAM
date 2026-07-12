from __future__ import annotations

import numpy as np


EA_SHRINKAGE_GRID = (0.0, 0.01, 0.05, 0.1, 0.2)


def inv_sqrtm_spd(
    matrix: np.ndarray,
    *,
    eps: float | None = None,
    eigenvalue_floor: float = 1e-6,
) -> np.ndarray:
    """Return the inverse square root of an SPD matrix.

    ``eps`` is retained as a backwards-compatible alias. New strict experiments
    should record and pass ``eigenvalue_floor`` explicitly.
    """

    if eps is not None:
        eigenvalue_floor = float(eps)
    if not np.isfinite(eigenvalue_floor) or eigenvalue_floor <= 0:
        raise ValueError("eigenvalue_floor must be finite and positive")
    values, vectors = np.linalg.eigh(matrix.astype(np.float64))
    values = np.clip(values, eigenvalue_floor, None)
    return ((vectors * (1.0 / np.sqrt(values))) @ vectors.T).astype(np.float32)


def trial_covariance(
    trial: np.ndarray,
    *,
    trace_normalize: bool = True,
    shrinkage: float = 0.05,
) -> np.ndarray:
    if trial.ndim != 2:
        raise ValueError(f"Expected a trial shaped (channels, samples), got {trial.shape}")
    if not 0.0 <= float(shrinkage) <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    centered = trial - trial.mean(axis=-1, keepdims=True)
    cov = centered @ centered.T / max(centered.shape[-1] - 1, 1)
    if trace_normalize:
        cov = cov / max(float(np.trace(cov)), 1e-6)
    if shrinkage > 0:
        # Shrink towards an isotropic covariance at the same overall scale.
        scale = max(float(np.trace(cov)) / cov.shape[0], 1e-12)
        target = np.eye(cov.shape[0], dtype=np.float64) * scale
        cov = (1.0 - shrinkage) * cov + shrinkage * target
    return cov.astype(np.float32)


def subject_reference_covariance(
    x_subject: np.ndarray,
    *,
    trace_normalize: bool = True,
    shrinkage: float = 0.05,
    expected_trials: int | None = None,
) -> np.ndarray:
    if x_subject.ndim != 3:
        raise ValueError(f"Expected subject trials shaped (N,C,T), got {x_subject.shape}")
    if expected_trials is not None and len(x_subject) != int(expected_trials):
        raise ValueError(
            f"Expected exactly {int(expected_trials)} trials for the subject reference, got {len(x_subject)}"
        )
    if len(x_subject) == 0:
        raise ValueError("Cannot estimate a subject reference from zero trials")
    cov = np.mean(
        np.stack(
            [
                trial_covariance(
                    trial,
                    trace_normalize=trace_normalize,
                    shrinkage=shrinkage,
                )
                for trial in x_subject
            ],
            axis=0,
        ),
        axis=0,
    )
    cov = 0.5 * (cov + cov.T)
    return cov.astype(np.float32)


def euclidean_align_trials(
    x: np.ndarray,
    subjects: np.ndarray,
    *,
    trace_normalize: bool = True,
    shrinkage: float = 0.05,
    eigenvalue_floor: float = 1e-6,
    expected_trials_per_subject: int | None = None,
) -> np.ndarray:
    """Apply per-subject Euclidean Alignment to raw EEG trials.

    The alignment matrix is estimated from all trials available for a subject.
    In contest/public inference this is an unsupervised subject-level transform.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected raw trials shaped (N,C,T), got {x.shape}")
    out = np.empty_like(x, dtype=np.float32)
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        reference = subject_reference_covariance(
            x[idx],
            trace_normalize=trace_normalize,
            shrinkage=shrinkage,
            expected_trials=expected_trials_per_subject,
        )
        transform = inv_sqrtm_spd(reference, eigenvalue_floor=eigenvalue_floor)
        out[idx] = np.einsum("cd,ndt->nct", transform, x[idx], optimize=True).astype(np.float32)
    return out


def video_and_offset(trial_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map contest source segment IDs 1..40 to video IDs 1..8 and offsets 0..4."""

    ids = np.asarray(trial_ids, dtype=np.int64).reshape(-1)
    if np.any((ids < 1) | (ids > 40)):
        raise ValueError("Contest training source trial IDs must be in 1..40")
    video_ids = np.where(ids <= 20, (ids - 1) // 5 + 1, (ids - 21) // 5 + 5)
    offsets = np.where(ids <= 20, (ids - 1) % 5, (ids - 21) % 5)
    return video_ids.astype(np.int64), offsets.astype(np.int64)


def align_proxy_trials(
    x: np.ndarray,
    subjects: np.ndarray,
    source_trial_ids: np.ndarray,
    *,
    mode: str,
    trace_normalize: bool = True,
    shrinkage: float = 0.05,
    eigenvalue_floor: float = 1e-6,
) -> np.ndarray:
    """Align the five training proxies using public-matched EA-8 or diagnostic EA-40.

    EA-8 estimates a separate reference from the eight videos at each offset.
    EA-40 estimates one reference from all 40 segments and is intentionally a
    diagnostic condition because public users expose only eight trials.
    """

    x = np.asarray(x, dtype=np.float32)
    subjects = np.asarray(subjects, dtype=str)
    source_trial_ids = np.asarray(source_trial_ids, dtype=np.int64)
    if not (len(x) == len(subjects) == len(source_trial_ids)):
        raise ValueError("x, subjects, and source_trial_ids must have equal lengths")
    mode_key = str(mode).lower().replace("_", "-")
    if mode_key in {"none", "no-ea"}:
        return x.copy()
    _, offsets = video_and_offset(source_trial_ids)
    if mode_key in {"ea-40", "ea40"}:
        return euclidean_align_trials(
            x,
            subjects,
            trace_normalize=trace_normalize,
            shrinkage=shrinkage,
            eigenvalue_floor=eigenvalue_floor,
            expected_trials_per_subject=40,
        )
    if mode_key not in {"ea-8", "ea8"}:
        raise ValueError(f"Unknown EA mode: {mode}")
    out = np.empty_like(x, dtype=np.float32)
    for offset in range(5):
        mask = offsets == offset
        if not np.any(mask):
            raise ValueError(f"EA-8 input is missing offset {offset}")
        out[mask] = euclidean_align_trials(
            x[mask],
            subjects[mask],
            trace_normalize=trace_normalize,
            shrinkage=shrinkage,
            eigenvalue_floor=eigenvalue_floor,
            expected_trials_per_subject=8,
        )
    return out


def align_public_trials(
    x: np.ndarray,
    subjects: np.ndarray,
    *,
    allow_transductive_subject_stats: bool,
    trace_normalize: bool = True,
    shrinkage: float = 0.05,
    eigenvalue_floor: float = 1e-6,
) -> np.ndarray:
    """Apply EA to eight unlabeled public trials per user behind an explicit flag."""

    if not allow_transductive_subject_stats:
        raise PermissionError(
            "Public subject-level EA requires --allow-transductive-subject-stats; "
            "the eight unlabeled trials are used to estimate each user's reference covariance"
        )
    return euclidean_align_trials(
        np.asarray(x, dtype=np.float32),
        np.asarray(subjects, dtype=str),
        trace_normalize=trace_normalize,
        shrinkage=shrinkage,
        eigenvalue_floor=eigenvalue_floor,
        expected_trials_per_subject=8,
    )

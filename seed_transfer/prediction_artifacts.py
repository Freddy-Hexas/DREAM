from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


ARTIFACT_VERSION = "strict-predictions-v1"

STRICT_REQUIRED_FIELDS = (
    "strict_oof_scores",
    "strict_oof_subjects",
    "strict_oof_trial_ids",
    "strict_oof_source_trial_ids",
    "strict_oof_offsets",
    "strict_oof_labels",
    "outer_fold_id",
    "split_seed",
    "training_seed",
    "public_scores",
    "public_subjects",
    "public_trial_ids",
    "model_metadata",
    "preprocessing_metadata",
    "source_commit_sha",
    "experiment_version",
    "artifact_version",
    "artifact_kind",
    "selection_scope",
)

_STRICT_OOF_FIELDS = {
    "strict_oof_scores",
    "strict_oof_subjects",
    "strict_oof_trial_ids",
    "strict_oof_source_trial_ids",
    "strict_oof_offsets",
    "strict_oof_labels",
}

_STACKING_INNER_OOF_FIELDS = {
    "stacking_inner_oof_scores",
    "stacking_inner_oof_subjects",
    "stacking_inner_oof_trial_ids",
    "stacking_inner_oof_source_trial_ids",
    "stacking_inner_oof_offsets",
    "stacking_inner_oof_labels",
    "stacking_inner_oof_outer_fold_id",
    "stacking_inner_oof_inner_fold_id",
    "stacking_inner_oof_split_seed",
    "stacking_inner_oof_training_seed",
}

_ALLOWED_OOF_FIELDS = _STRICT_OOF_FIELDS | _STACKING_INNER_OOF_FIELDS
_LEGACY_AMBIGUOUS_FIELDS = {"oof", "contest_oof", "proxy_oof", "nested_proxy_oof"}


class ArtifactValidationError(ValueError):
    """Raised when a prediction artifact cannot prove strict provenance."""


def _array(data: Mapping[str, Any], key: str) -> np.ndarray:
    if key not in data:
        raise ArtifactValidationError(f"Missing required artifact field: {key}")
    return np.asarray(data[key])


def _scalar_text(data: Mapping[str, Any], key: str) -> str:
    value = _array(data, key)
    if value.size != 1:
        raise ArtifactValidationError(f"{key} must contain exactly one value")
    return str(value.reshape(-1)[0])


def _json_object(data: Mapping[str, Any], key: str) -> dict[str, Any]:
    text = _scalar_text(data, key)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactValidationError(f"{key} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{key} must encode a JSON object")
    return value


def _validate_oof_names(data: Mapping[str, Any]) -> None:
    keys = set(data)
    ambiguous = sorted(keys & _LEGACY_AMBIGUOUS_FIELDS)
    if ambiguous:
        raise ArtifactValidationError(
            "Ambiguous legacy OOF fields are forbidden in strict artifacts: " + ", ".join(ambiguous)
        )
    unknown = sorted(key for key in keys if "oof" in key.lower() and key not in _ALLOWED_OOF_FIELDS)
    if unknown:
        raise ArtifactValidationError(
            "Unrecognized OOF fields cannot establish provenance: " + ", ".join(unknown)
        )


def _validate_equal_lengths(data: Mapping[str, Any], fields: tuple[str, ...], expected: int | None = None) -> int:
    lengths: dict[str, int] = {}
    for key in fields:
        arr = _array(data, key)
        if arr.ndim == 0:
            raise ArtifactValidationError(f"{key} must be a row-level array")
        lengths[key] = len(arr)
    unique = set(lengths.values())
    if len(unique) != 1:
        raise ArtifactValidationError(f"Artifact row arrays have inconsistent lengths: {lengths}")
    length = next(iter(unique))
    if expected is not None and length != expected:
        raise ArtifactValidationError(f"Expected {expected} rows, found {length}: {lengths}")
    return length


def _validate_proxy_rows(data: Mapping[str, Any]) -> None:
    row_fields = (
        "strict_oof_scores",
        "strict_oof_subjects",
        "strict_oof_trial_ids",
        "strict_oof_source_trial_ids",
        "strict_oof_offsets",
        "strict_oof_labels",
        "outer_fold_id",
        "split_seed",
        "training_seed",
    )
    n_rows = _validate_equal_lengths(data, row_fields)
    if n_rows == 0:
        raise ArtifactValidationError("strict_oof arrays cannot be empty")

    scores = _array(data, "strict_oof_scores").astype(np.float64)
    subjects = _array(data, "strict_oof_subjects").astype(str)
    trial_ids = _array(data, "strict_oof_trial_ids").astype(np.int64)
    source_trial_ids = _array(data, "strict_oof_source_trial_ids").astype(np.int64)
    offsets = _array(data, "strict_oof_offsets").astype(np.int64)
    labels = _array(data, "strict_oof_labels").astype(np.int64)
    fold_ids = _array(data, "outer_fold_id").astype(np.int64)
    split_seeds = _array(data, "split_seed").astype(np.int64)
    training_seeds = _array(data, "training_seed").astype(np.int64)

    if not np.all(np.isfinite(scores)):
        raise ArtifactValidationError("strict_oof_scores contains NaN or infinity")
    if np.any(subjects == ""):
        raise ArtifactValidationError("strict_oof_subjects contains an empty subject ID")
    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        raise ArtifactValidationError("strict_oof_labels must be binary")
    if np.any((trial_ids < 1) | (trial_ids > 8)):
        raise ArtifactValidationError("strict_oof_trial_ids must be canonical video IDs 1..8")
    if np.any((source_trial_ids < 1) | (source_trial_ids > 40)):
        raise ArtifactValidationError("strict_oof_source_trial_ids must be source segment IDs 1..40")
    if np.any((offsets < 0) | (offsets > 4)):
        raise ArtifactValidationError("strict_oof_offsets must be in 0..4")
    expected_source_ids = (trial_ids - 1) * 5 + offsets + 1
    if not np.array_equal(source_trial_ids, expected_source_ids):
        raise ArtifactValidationError(
            "strict_oof_source_trial_ids are inconsistent with canonical video IDs and offsets"
        )
    if np.any(fold_ids < 1):
        raise ArtifactValidationError("Every strict OOF row must have a positive outer_fold_id")

    identities = [
        (int(split_seed), int(training_seed), int(offset), str(subject), int(trial_id))
        for split_seed, training_seed, offset, subject, trial_id in zip(
            split_seeds, training_seeds, offsets, subjects, trial_ids
        )
    ]
    if len(set(identities)) != len(identities):
        raise ArtifactValidationError(
            "Duplicated strict OOF row; identity is (split_seed, training_seed, offset, subject, trial_id)"
        )

    run_pairs = sorted(set(zip(split_seeds.tolist(), training_seeds.tolist())))
    for split_seed, training_seed in run_pairs:
        run = (split_seeds == split_seed) & (training_seeds == training_seed)
        run_subjects = sorted(set(subjects[run].tolist()))
        for subject in run_subjects:
            subject_mask = run & (subjects == subject)
            if set(offsets[subject_mask].tolist()) != {0, 1, 2, 3, 4}:
                raise ArtifactValidationError(
                    f"{subject} in split={split_seed}, training={training_seed} lacks all five offsets"
                )
            subject_folds = set(fold_ids[subject_mask].tolist())
            if len(subject_folds) != 1:
                raise ArtifactValidationError(
                    f"{subject} is assigned to multiple outer folds in one run: {sorted(subject_folds)}"
                )
            for offset in range(5):
                group = subject_mask & (offsets == offset)
                if int(group.sum()) != 8:
                    raise ArtifactValidationError(
                        f"Expected exactly eight proxy trials for {subject} offset {offset}; found {int(group.sum())}"
                    )
                local_ids = trial_ids[group]
                if set(local_ids.tolist()) != set(range(1, 9)):
                    raise ArtifactValidationError(
                        f"Proxy trial IDs for {subject} offset {offset} must be exactly 1..8"
                    )
                if int(labels[group].sum()) != 4:
                    raise ArtifactValidationError(
                        f"Proxy labels for {subject} offset {offset} must contain exactly four positives"
                    )


def _validate_public_rows(data: Mapping[str, Any]) -> None:
    n_public = _validate_equal_lengths(
        data,
        ("public_scores", "public_subjects", "public_trial_ids"),
    )
    if n_public == 0:
        raise ArtifactValidationError("Public prediction arrays cannot be empty")
    scores = _array(data, "public_scores").astype(np.float64)
    subjects = _array(data, "public_subjects").astype(str)
    trial_ids = _array(data, "public_trial_ids").astype(np.int64)
    if not np.all(np.isfinite(scores)):
        raise ArtifactValidationError("public_scores contains NaN or infinity")
    identities = list(zip(subjects.tolist(), trial_ids.tolist()))
    if len(set(identities)) != n_public:
        raise ArtifactValidationError("Public prediction rows are duplicated")
    if n_public != 80 or len(set(subjects.tolist())) != 10:
        raise ArtifactValidationError(
            f"Competition public predictions require 80 rows from 10 users; got {n_public} rows "
            f"from {len(set(subjects.tolist()))} users"
        )
    for subject in sorted(set(subjects.tolist())):
        ids = trial_ids[subjects == subject]
        if len(ids) != 8 or set(ids.tolist()) != set(range(1, 9)):
            raise ArtifactValidationError(f"Public user {subject} must have trial IDs 1..8 exactly once")


def _validate_stacking_inner_rows(data: Mapping[str, Any]) -> None:
    present = set(data) & _STACKING_INNER_OOF_FIELDS
    if not present:
        return
    missing = sorted(_STACKING_INNER_OOF_FIELDS - set(data))
    if missing:
        raise ArtifactValidationError("Incomplete stacking inner-OOF payload: " + ", ".join(missing))
    fields = tuple(sorted(_STACKING_INNER_OOF_FIELDS))
    n_rows = _validate_equal_lengths(data, fields)
    if n_rows == 0:
        raise ArtifactValidationError("Stacking inner-OOF arrays cannot be empty when present")
    scores = _array(data, "stacking_inner_oof_scores").astype(np.float64)
    if not np.all(np.isfinite(scores)):
        raise ArtifactValidationError("stacking_inner_oof_scores contains NaN or infinity")
    subjects = _array(data, "stacking_inner_oof_subjects").astype(str)
    trial_ids = _array(data, "stacking_inner_oof_trial_ids").astype(np.int64)
    source_trial_ids = _array(data, "stacking_inner_oof_source_trial_ids").astype(np.int64)
    offsets = _array(data, "stacking_inner_oof_offsets").astype(np.int64)
    labels = _array(data, "stacking_inner_oof_labels").astype(np.int64)
    outer_ids = _array(data, "stacking_inner_oof_outer_fold_id").astype(np.int64)
    inner_ids = _array(data, "stacking_inner_oof_inner_fold_id").astype(np.int64)
    split_seeds = _array(data, "stacking_inner_oof_split_seed").astype(np.int64)
    training_seeds = _array(data, "stacking_inner_oof_training_seed").astype(np.int64)
    if np.any(outer_ids < 1) or np.any(inner_ids < 1):
        raise ArtifactValidationError("Stacking rows require positive outer and inner fold IDs")
    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        raise ArtifactValidationError("stacking_inner_oof_labels must be binary")
    if np.any((trial_ids < 1) | (trial_ids > 8)) or np.any((offsets < 0) | (offsets > 4)):
        raise ArtifactValidationError("Stacking proxy video IDs/offsets are outside their valid ranges")
    if not np.array_equal(source_trial_ids, (trial_ids - 1) * 5 + offsets + 1):
        raise ArtifactValidationError(
            "stacking inner source trial IDs are inconsistent with video IDs and offsets"
        )
    identities = list(
        zip(
            split_seeds.tolist(),
            training_seeds.tolist(),
            outer_ids.tolist(),
            offsets.tolist(),
            subjects.tolist(),
            trial_ids.tolist(),
        )
    )
    if len(set(identities)) != len(identities):
        raise ArtifactValidationError(
            "Duplicated stacking inner-OOF row within a parent outer fold"
        )
    parent_runs = sorted(
        set(zip(split_seeds.tolist(), training_seeds.tolist(), outer_ids.tolist()))
    )
    for split_seed, training_seed, outer_id in parent_runs:
        parent = (
            (split_seeds == split_seed)
            & (training_seeds == training_seed)
            & (outer_ids == outer_id)
        )
        for subject in sorted(set(subjects[parent].tolist())):
            subject_mask = parent & (subjects == subject)
            if set(offsets[subject_mask].tolist()) != {0, 1, 2, 3, 4}:
                raise ArtifactValidationError(
                    f"Stacking inner rows for {subject} lack all offsets in parent outer fold {outer_id}"
                )
            if len(set(inner_ids[subject_mask].tolist())) != 1:
                raise ArtifactValidationError(
                    f"Stacking subject {subject} belongs to multiple inner validation folds"
                )
            for offset in range(5):
                group = subject_mask & (offsets == offset)
                if int(group.sum()) != 8 or set(trial_ids[group].tolist()) != set(range(1, 9)):
                    raise ArtifactValidationError(
                        f"Stacking inner proxy for {subject} offset {offset} must contain videos 1..8"
                    )
                if int(labels[group].sum()) != 4:
                    raise ArtifactValidationError(
                        f"Stacking inner proxy for {subject} offset {offset} must contain four positives"
                    )


def validate_strict_prediction_artifact(data: Mapping[str, Any]) -> None:
    """Validate schema, row identity, proxy construction, and selection provenance.

    This deliberately does not accept historical aliases. Legacy artifacts must be
    handled by a separate descriptive reader and cannot enter strict stacking.
    """

    missing = sorted(set(STRICT_REQUIRED_FIELDS) - set(data))
    if missing:
        raise ArtifactValidationError("Missing required artifact fields: " + ", ".join(missing))
    _validate_oof_names(data)
    if _scalar_text(data, "artifact_version") != ARTIFACT_VERSION:
        raise ArtifactValidationError(
            f"Unsupported artifact_version: {_scalar_text(data, 'artifact_version')}"
        )
    if _scalar_text(data, "artifact_kind") != "strict_nested_oof":
        raise ArtifactValidationError("artifact_kind must be strict_nested_oof")
    if _scalar_text(data, "selection_scope") != "outer_train_only":
        raise ArtifactValidationError(
            "strict_oof_scores may only be saved with selection_scope=outer_train_only"
        )
    if not _scalar_text(data, "source_commit_sha").strip():
        raise ArtifactValidationError("source_commit_sha cannot be empty")
    if not _scalar_text(data, "experiment_version").strip():
        raise ArtifactValidationError("experiment_version cannot be empty")
    _json_object(data, "model_metadata")
    _json_object(data, "preprocessing_metadata")
    _validate_proxy_rows(data)
    _validate_public_rows(data)
    _validate_stacking_inner_rows(data)


def _manifest_mapping(manifest: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(manifest, Mapping):
        return manifest
    if hasattr(manifest, "to_dict"):
        return manifest.to_dict()
    raise ArtifactValidationError("manifest must be a mapping or expose to_dict()")


def _manifest_outer_lookup(
    manifest: Mapping[str, Any] | Any,
) -> dict[tuple[int, int | None, int], tuple[set[str], set[str]]]:
    lookup: dict[tuple[int, int | None, int], tuple[set[str], set[str]]] = {}
    payload = _manifest_mapping(manifest)
    if "manifests" in payload:
        splits = payload.get("manifests", [])
    elif "splits" in payload:  # Compatibility with early strict-development manifests.
        splits = payload.get("splits", [])
    else:
        splits = [payload]
    for split in splits:
        split_seed = int(split["split_seed"])
        training_seed = None if "training_seed" not in split else int(split["training_seed"])
        for fold in split.get("outer_folds", []):
            fold_id = int(fold["outer_fold_id"])
            key = (split_seed, training_seed, fold_id)
            if key in lookup:
                raise ArtifactValidationError(f"Duplicate manifest fold {key}")
            lookup[key] = (set(map(str, fold["train_subjects"])), set(map(str, fold["val_subjects"])))
    if not lookup:
        raise ArtifactValidationError("Split manifest contains no outer folds")
    return lookup


def _manifest_inner_lookup(
    manifest: Mapping[str, Any] | Any,
) -> dict[tuple[int, int | None, int, int], set[str]]:
    payload = _manifest_mapping(manifest)
    if "manifests" in payload:
        splits = payload.get("manifests", [])
    elif "splits" in payload:
        splits = payload.get("splits", [])
    else:
        splits = [payload]
    lookup: dict[tuple[int, int | None, int, int], set[str]] = {}
    for split in splits:
        split_seed = int(split["split_seed"])
        training_seed = None if "training_seed" not in split else int(split["training_seed"])
        for outer in split.get("outer_folds", []):
            outer_id = int(outer["outer_fold_id"])
            for inner in outer.get("inner_folds", []):
                inner_id = int(inner["inner_fold_id"])
                key = (split_seed, training_seed, outer_id, inner_id)
                if key in lookup:
                    raise ArtifactValidationError(f"Duplicate manifest inner fold {key}")
                lookup[key] = set(map(str, inner["val_subjects"]))
    return lookup


def validate_artifact_against_manifest(data: Mapping[str, Any], manifest: Mapping[str, Any] | Any) -> None:
    """Prove that every strict row belongs to its declared untouched outer fold."""

    validate_strict_prediction_artifact(data)
    lookup = _manifest_outer_lookup(manifest)
    subjects = _array(data, "strict_oof_subjects").astype(str)
    split_seeds = _array(data, "split_seed").astype(np.int64)
    fold_ids = _array(data, "outer_fold_id").astype(np.int64)
    training_seeds = _array(data, "training_seed").astype(np.int64)
    for subject, split_seed, training_seed, fold_id in zip(
        subjects, split_seeds, training_seeds, fold_ids
    ):
        key = (int(split_seed), int(training_seed), int(fold_id))
        if key not in lookup:
            key = (int(split_seed), None, int(fold_id))
        if key not in lookup:
            raise ArtifactValidationError(f"Artifact row references absent manifest fold {key}")
        train, val = lookup[key]
        if str(subject) in train:
            raise ArtifactValidationError(
                f"Subject {subject} appears in both training and OOF validation for fold {key}"
            )
        if str(subject) not in val:
            raise ArtifactValidationError(
                f"Subject {subject} is not a validation subject in declared fold {key}"
            )

    actual_by_fold: dict[tuple[int, int, int], set[str]] = {}
    for subject, split_seed, training_seed, fold_id in zip(
        subjects, split_seeds, training_seeds, fold_ids
    ):
        actual_by_fold.setdefault(
            (int(split_seed), int(training_seed), int(fold_id)), set()
        ).add(str(subject))
    exact_manifest_keys = {key for key in lookup if key[1] is not None}
    if exact_manifest_keys:
        if set(actual_by_fold) != exact_manifest_keys:
            missing = sorted(exact_manifest_keys - set(actual_by_fold))
            extra = sorted(set(actual_by_fold) - exact_manifest_keys)
            raise ArtifactValidationError(
                f"Strict OOF fold coverage differs from manifest; missing={missing}, extra={extra}"
            )
        for key, actual_subjects in actual_by_fold.items():
            expected_subjects = lookup[key][1]
            if actual_subjects != expected_subjects:
                raise ArtifactValidationError(
                    f"Strict OOF subject coverage differs for fold {key}; "
                    f"missing={sorted(expected_subjects - actual_subjects)}, "
                    f"extra={sorted(actual_subjects - expected_subjects)}"
                )
    else:
        # Early single-seed manifests omitted training_seed. Validate every
        # artifact training run against the same declared subject partition.
        for key, actual_subjects in actual_by_fold.items():
            legacy_key = (key[0], None, key[2])
            if legacy_key not in lookup:
                raise ArtifactValidationError(f"Artifact fold is absent from manifest: {key}")
            expected_subjects = lookup[legacy_key][1]
            if actual_subjects != expected_subjects:
                raise ArtifactValidationError(
                    f"Strict OOF subject coverage differs for fold {key}; "
                    f"missing={sorted(expected_subjects - actual_subjects)}, "
                    f"extra={sorted(actual_subjects - expected_subjects)}"
                )

    if "stacking_inner_oof_scores" not in data:
        return
    inner_lookup = _manifest_inner_lookup(manifest)
    inner_subjects = _array(data, "stacking_inner_oof_subjects").astype(str)
    inner_split_seeds = _array(data, "stacking_inner_oof_split_seed").astype(np.int64)
    inner_training_seeds = _array(data, "stacking_inner_oof_training_seed").astype(np.int64)
    inner_outer_ids = _array(data, "stacking_inner_oof_outer_fold_id").astype(np.int64)
    inner_fold_ids = _array(data, "stacking_inner_oof_inner_fold_id").astype(np.int64)
    for subject, split_seed, training_seed, fold_id, inner_fold_id in zip(
        inner_subjects,
        inner_split_seeds,
        inner_training_seeds,
        inner_outer_ids,
        inner_fold_ids,
    ):
        key = (int(split_seed), int(training_seed), int(fold_id))
        if key not in lookup:
            key = (int(split_seed), None, int(fold_id))
        if key not in lookup:
            raise ArtifactValidationError(f"Stacking row references absent manifest fold {key}")
        train, val = lookup[key]
        if str(subject) in val or str(subject) not in train:
            raise ArtifactValidationError(
                f"Stacking inner-OOF subject {subject} is not confined to outer-train for fold {key}"
            )
        inner_key = (
            int(split_seed),
            int(training_seed),
            int(fold_id),
            int(inner_fold_id),
        )
        if inner_key not in inner_lookup:
            inner_key = (int(split_seed), None, int(fold_id), int(inner_fold_id))
        if inner_key not in inner_lookup or str(subject) not in inner_lookup[inner_key]:
            raise ArtifactValidationError(
                f"Stacking row for {subject} is not in its declared inner validation fold {inner_key}"
            )

    actual_inner: dict[tuple[int, int, int, int], set[str]] = {}
    for subject, split_seed, training_seed, outer_id, inner_id in zip(
        inner_subjects,
        inner_split_seeds,
        inner_training_seeds,
        inner_outer_ids,
        inner_fold_ids,
    ):
        actual_inner.setdefault(
            (int(split_seed), int(training_seed), int(outer_id), int(inner_id)), set()
        ).add(str(subject))
    exact_inner_keys = {key for key in inner_lookup if key[1] is not None}
    if exact_inner_keys and set(actual_inner) != exact_inner_keys:
        missing = sorted(exact_inner_keys - set(actual_inner))
        extra = sorted(set(actual_inner) - exact_inner_keys)
        raise ArtifactValidationError(
            f"Stacking inner-OOF fold coverage differs from manifest; missing={missing}, extra={extra}"
        )
    for key, actual_subjects in actual_inner.items():
        lookup_key: tuple[int, int | None, int, int] = key
        if lookup_key not in inner_lookup:
            lookup_key = (key[0], None, key[2], key[3])
        expected_subjects = inner_lookup[lookup_key]
        if actual_subjects != expected_subjects:
            raise ArtifactValidationError(
                f"Stacking inner subject coverage differs for fold {key}; "
                f"missing={sorted(expected_subjects - actual_subjects)}, "
                f"extra={sorted(actual_subjects - expected_subjects)}"
            )


def encode_metadata(value: Mapping[str, Any]) -> np.ndarray:
    return np.asarray([json.dumps(dict(value), ensure_ascii=False, sort_keys=True)], dtype=str)


def make_artifact_metadata(
    *,
    model_metadata: Mapping[str, Any],
    preprocessing_metadata: Mapping[str, Any],
    source_commit_sha: str,
    experiment_version: str,
) -> dict[str, np.ndarray]:
    return {
        "model_metadata": encode_metadata(model_metadata),
        "preprocessing_metadata": encode_metadata(preprocessing_metadata),
        "source_commit_sha": np.asarray([source_commit_sha], dtype=str),
        "experiment_version": np.asarray([experiment_version], dtype=str),
        "artifact_version": np.asarray([ARTIFACT_VERSION], dtype=str),
        "artifact_kind": np.asarray(["strict_nested_oof"], dtype=str),
        "selection_scope": np.asarray(["outer_train_only"], dtype=str),
    }


def save_strict_prediction_artifact(
    path: Path,
    data: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | Any | None = None,
) -> Path:
    payload = {key: np.asarray(value) for key, value in data.items()}
    if manifest is None:
        validate_strict_prediction_artifact(payload)
    else:
        validate_artifact_against_manifest(payload, manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_strict_prediction_artifact(
    path: Path,
    *,
    manifest: Mapping[str, Any] | Any | None = None,
) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    if manifest is None:
        validate_strict_prediction_artifact(data)
    else:
        validate_artifact_against_manifest(data, manifest)
    return data

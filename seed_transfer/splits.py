from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SPLIT_MANIFEST_SCHEMA_VERSION = 1
SPLIT_MANIFEST_BUNDLE_SCHEMA_VERSION = 1
SUBJECT_GROUPS = ("HC", "DEP")


class SplitManifestError(ValueError):
    """Raised when a subject split manifest violates the strict CV contract."""


def subject_group(subject: str) -> str:
    """Return the HC/DEP stratum encoded by a competition subject ID."""

    value = str(subject).strip()
    upper = value.upper()
    if upper.startswith("HC"):
        return "HC"
    if upper.startswith("DEP"):
        return "DEP"
    raise SplitManifestError(
        f"Cannot infer HC/DEP stratum from subject {value!r}; "
        "competition subject IDs must start with 'HC' or 'DEP'."
    )


def _as_subject_tuple(subjects: Iterable[object], *, unique: bool) -> tuple[str, ...]:
    values = tuple(str(subject).strip() for subject in subjects)
    if any(not subject for subject in values):
        raise SplitManifestError("Subject IDs must be non-empty strings")
    if unique:
        values = tuple(sorted(set(values)))
    return values


def _require_seed(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SplitManifestError(f"{name} must be a non-negative integer")
    value = int(value)
    if value < 0:
        raise SplitManifestError(f"{name} must be a non-negative integer")
    return value


def _require_fold_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SplitManifestError(f"{name} must be an integer >= 2")
    value = int(value)
    if value < 2:
        raise SplitManifestError(f"{name} must be an integer >= 2")
    return value


def _derived_seed(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def derive_training_seed(
    training_seed: int,
    *,
    outer_fold_id: int,
    inner_fold_id: int | None = None,
    stream: int = 0,
) -> int:
    """Derive a stable model seed without affecting subject partitions.

    ``stream`` can distinguish initialization, sampler, or augmentation streams.
    The returned seed is in the range accepted by NumPy and PyTorch.
    """

    base = _require_seed("training_seed", training_seed)
    outer = _require_seed("outer_fold_id", outer_fold_id)
    inner = 0 if inner_fold_id is None else _require_seed("inner_fold_id", inner_fold_id)
    stream_value = _require_seed("stream", stream)
    return _derived_seed("training", base, outer, inner_fold_id is not None, inner, stream_value) % (2**31)


@dataclass(frozen=True)
class InnerFold:
    inner_fold_id: int
    train_subjects: tuple[str, ...]
    val_subjects: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inner_fold_id", int(self.inner_fold_id))
        object.__setattr__(self, "train_subjects", _as_subject_tuple(self.train_subjects, unique=False))
        object.__setattr__(self, "val_subjects", _as_subject_tuple(self.val_subjects, unique=False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "inner_fold_id": self.inner_fold_id,
            "train_subjects": list(self.train_subjects),
            "val_subjects": list(self.val_subjects),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "InnerFold":
        try:
            return cls(
                inner_fold_id=int(value["inner_fold_id"]),
                train_subjects=tuple(value["train_subjects"]),
                val_subjects=tuple(value["val_subjects"]),
            )
        except (KeyError, TypeError) as exc:
            raise SplitManifestError(f"Invalid inner fold payload: {exc}") from exc


@dataclass(frozen=True)
class OuterFold:
    outer_fold_id: int
    train_subjects: tuple[str, ...]
    val_subjects: tuple[str, ...]
    inner_folds: tuple[InnerFold, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outer_fold_id", int(self.outer_fold_id))
        object.__setattr__(self, "train_subjects", _as_subject_tuple(self.train_subjects, unique=False))
        object.__setattr__(self, "val_subjects", _as_subject_tuple(self.val_subjects, unique=False))
        object.__setattr__(self, "inner_folds", tuple(self.inner_folds))

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_fold_id": self.outer_fold_id,
            "train_subjects": list(self.train_subjects),
            "val_subjects": list(self.val_subjects),
            "inner_folds": [fold.to_dict() for fold in self.inner_folds],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OuterFold":
        try:
            return cls(
                outer_fold_id=int(value["outer_fold_id"]),
                train_subjects=tuple(value["train_subjects"]),
                val_subjects=tuple(value["val_subjects"]),
                inner_folds=tuple(InnerFold.from_dict(fold) for fold in value["inner_folds"]),
            )
        except (KeyError, TypeError) as exc:
            raise SplitManifestError(f"Invalid outer fold payload: {exc}") from exc


@dataclass(frozen=True)
class SplitManifest:
    split_seed: int
    training_seed: int
    n_outer_folds: int
    n_inner_folds: int
    subjects: tuple[str, ...]
    hc_subjects: tuple[str, ...]
    dep_subjects: tuple[str, ...]
    outer_folds: tuple[OuterFold, ...]
    schema_version: int = SPLIT_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "split_seed", int(self.split_seed))
        object.__setattr__(self, "training_seed", int(self.training_seed))
        object.__setattr__(self, "n_outer_folds", int(self.n_outer_folds))
        object.__setattr__(self, "n_inner_folds", int(self.n_inner_folds))
        object.__setattr__(self, "subjects", _as_subject_tuple(self.subjects, unique=False))
        object.__setattr__(self, "hc_subjects", _as_subject_tuple(self.hc_subjects, unique=False))
        object.__setattr__(self, "dep_subjects", _as_subject_tuple(self.dep_subjects, unique=False))
        object.__setattr__(self, "outer_folds", tuple(self.outer_folds))
        object.__setattr__(self, "schema_version", int(self.schema_version))

    @property
    def fingerprint(self) -> str:
        return manifest_fingerprint(self)

    def training_seed_for(
        self,
        outer_fold_id: int,
        inner_fold_id: int | None = None,
        *,
        stream: int = 0,
    ) -> int:
        return derive_training_seed(
            self.training_seed,
            outer_fold_id=outer_fold_id,
            inner_fold_id=inner_fold_id,
            stream=stream,
        )

    def outer_fold(self, outer_fold_id: int) -> OuterFold:
        for fold in self.outer_folds:
            if fold.outer_fold_id == outer_fold_id:
                return fold
        raise KeyError(f"Unknown outer_fold_id={outer_fold_id}")

    def to_dict(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        value: dict[str, Any] = {
            "schema_version": self.schema_version,
            "split_seed": self.split_seed,
            "training_seed": self.training_seed,
            "n_outer_folds": self.n_outer_folds,
            "n_inner_folds": self.n_inner_folds,
            "subjects": list(self.subjects),
            "subject_groups": {
                "HC": list(self.hc_subjects),
                "DEP": list(self.dep_subjects),
            },
            "outer_folds": [fold.to_dict() for fold in self.outer_folds],
        }
        if include_fingerprint:
            value["fingerprint"] = manifest_fingerprint(value)
        return value

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        verify_fingerprint: bool = True,
    ) -> "SplitManifest":
        if verify_fingerprint:
            expected = value.get("fingerprint")
            if not isinstance(expected, str) or not expected:
                raise SplitManifestError("Split manifest is missing its fingerprint")
            actual = manifest_fingerprint(value)
            if expected != actual:
                raise SplitManifestError(
                    f"Split manifest fingerprint mismatch: expected {expected}, computed {actual}"
                )
        try:
            groups = value["subject_groups"]
            manifest = cls(
                schema_version=int(value["schema_version"]),
                split_seed=int(value["split_seed"]),
                training_seed=int(value["training_seed"]),
                n_outer_folds=int(value["n_outer_folds"]),
                n_inner_folds=int(value["n_inner_folds"]),
                subjects=tuple(value["subjects"]),
                hc_subjects=tuple(groups["HC"]),
                dep_subjects=tuple(groups["DEP"]),
                outer_folds=tuple(OuterFold.from_dict(fold) for fold in value["outer_folds"]),
            )
        except (KeyError, TypeError) as exc:
            raise SplitManifestError(f"Invalid split manifest payload: {exc}") from exc
        validate_split_manifest(manifest)
        return manifest


@dataclass(frozen=True)
class SplitManifestBundle:
    """All split-seed/training-seed runs belonging to one experiment."""

    split_seeds: tuple[int, ...]
    training_seeds: tuple[int, ...]
    n_outer_folds: int
    n_inner_folds: int
    subjects: tuple[str, ...]
    hc_subjects: tuple[str, ...]
    dep_subjects: tuple[str, ...]
    manifests: tuple[SplitManifest, ...]
    schema_version: int = SPLIT_MANIFEST_BUNDLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "split_seeds", tuple(int(seed) for seed in self.split_seeds))
        object.__setattr__(self, "training_seeds", tuple(int(seed) for seed in self.training_seeds))
        object.__setattr__(self, "n_outer_folds", int(self.n_outer_folds))
        object.__setattr__(self, "n_inner_folds", int(self.n_inner_folds))
        object.__setattr__(self, "subjects", _as_subject_tuple(self.subjects, unique=False))
        object.__setattr__(self, "hc_subjects", _as_subject_tuple(self.hc_subjects, unique=False))
        object.__setattr__(self, "dep_subjects", _as_subject_tuple(self.dep_subjects, unique=False))
        object.__setattr__(self, "manifests", tuple(self.manifests))
        object.__setattr__(self, "schema_version", int(self.schema_version))

    @property
    def fingerprint(self) -> str:
        return manifest_fingerprint(self)

    def manifest(self, split_seed: int, training_seed: int) -> SplitManifest:
        key = (int(split_seed), int(training_seed))
        for manifest in self.manifests:
            if (manifest.split_seed, manifest.training_seed) == key:
                return manifest
        raise KeyError(f"Unknown split/training seed pair={key}")

    def to_dict(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        value: dict[str, Any] = {
            "schema_version": self.schema_version,
            "manifest_type": "split_manifest_bundle",
            "split_seeds": list(self.split_seeds),
            "training_seeds": list(self.training_seeds),
            "n_outer_folds": self.n_outer_folds,
            "n_inner_folds": self.n_inner_folds,
            "subjects": list(self.subjects),
            "subject_groups": {
                "HC": list(self.hc_subjects),
                "DEP": list(self.dep_subjects),
            },
            "manifests": [manifest.to_dict() for manifest in self.manifests],
        }
        if include_fingerprint:
            value["fingerprint"] = manifest_fingerprint(value)
        return value

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        verify_fingerprint: bool = True,
    ) -> "SplitManifestBundle":
        if verify_fingerprint:
            expected = value.get("fingerprint")
            if not isinstance(expected, str) or not expected:
                raise SplitManifestError("Split manifest bundle is missing its fingerprint")
            actual = manifest_fingerprint(value)
            if expected != actual:
                raise SplitManifestError(
                    f"Split manifest bundle fingerprint mismatch: expected {expected}, computed {actual}"
                )
        if value.get("manifest_type") != "split_manifest_bundle":
            raise SplitManifestError(
                "Split manifest bundle must have manifest_type='split_manifest_bundle'"
            )
        try:
            groups = value["subject_groups"]
            bundle = cls(
                schema_version=int(value["schema_version"]),
                split_seeds=tuple(value["split_seeds"]),
                training_seeds=tuple(value["training_seeds"]),
                n_outer_folds=int(value["n_outer_folds"]),
                n_inner_folds=int(value["n_inner_folds"]),
                subjects=tuple(value["subjects"]),
                hc_subjects=tuple(groups["HC"]),
                dep_subjects=tuple(groups["DEP"]),
                manifests=tuple(
                    SplitManifest.from_dict(manifest, verify_fingerprint=True)
                    for manifest in value["manifests"]
                ),
            )
        except (KeyError, TypeError) as exc:
            raise SplitManifestError(f"Invalid split manifest bundle payload: {exc}") from exc
        validate_split_manifest_bundle(bundle)
        return bundle


# Descriptive aliases make the serialized hierarchy explicit to callers.
InnerFoldManifest = InnerFold
OuterFoldManifest = OuterFold


def _stratified_validation_folds(
    subjects: tuple[str, ...],
    *,
    n_folds: int,
    seed: int,
) -> tuple[tuple[str, ...], ...]:
    n_folds = _require_fold_count("n_folds", n_folds)
    if n_folds > len(subjects):
        raise SplitManifestError(
            f"Cannot create {n_folds} folds from only {len(subjects)} unique subjects"
        )

    grouped = {group: [] for group in SUBJECT_GROUPS}
    for subject in subjects:
        grouped[subject_group(subject)].append(subject)

    rng = np.random.default_rng(_require_seed("seed", seed))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for group in SUBJECT_GROUPS:
        values = np.asarray(sorted(grouped[group]), dtype=str)
        if len(values):
            values = values[rng.permutation(len(values))]
        for index, subject in enumerate(values.tolist()):
            folds[index % n_folds].append(str(subject))

    if any(not fold for fold in folds):
        raise SplitManifestError(
            "Stratified allocation produced an empty fold; reduce the fold count"
        )
    return tuple(tuple(sorted(fold)) for fold in folds)


def create_split_manifest(
    subjects: Iterable[object],
    *,
    split_seed: int = 2026,
    training_seed: int = 2026,
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
) -> SplitManifest:
    """Create deterministic nested HC/DEP subject-wise folds.

    Repeated row-level subject IDs are intentionally collapsed. ``split_seed`` is
    the only training-independent input to the partitions; changing
    ``training_seed`` leaves every train/validation subject list unchanged.
    Fold IDs are one-based for direct use in experiment reports.
    """

    split_seed = _require_seed("split_seed", split_seed)
    training_seed = _require_seed("training_seed", training_seed)
    n_outer_folds = _require_fold_count("n_outer_folds", n_outer_folds)
    n_inner_folds = _require_fold_count("n_inner_folds", n_inner_folds)
    unique_subjects = _as_subject_tuple(subjects, unique=True)
    if not unique_subjects:
        raise SplitManifestError("At least one subject is required")

    hc_subjects = tuple(subject for subject in unique_subjects if subject_group(subject) == "HC")
    dep_subjects = tuple(subject for subject in unique_subjects if subject_group(subject) == "DEP")
    if not hc_subjects or not dep_subjects:
        raise SplitManifestError("Both HC and DEP subjects are required for stratified splits")

    outer_validation_folds = _stratified_validation_folds(
        unique_subjects,
        n_folds=n_outer_folds,
        seed=split_seed,
    )
    all_subjects = set(unique_subjects)
    outer_folds: list[OuterFold] = []
    for outer_index, outer_val in enumerate(outer_validation_folds, start=1):
        outer_train = tuple(sorted(all_subjects.difference(outer_val)))
        inner_seed = _derived_seed("inner-partition", split_seed, outer_index)
        inner_validation_folds = _stratified_validation_folds(
            outer_train,
            n_folds=n_inner_folds,
            seed=inner_seed,
        )
        outer_train_set = set(outer_train)
        inner_folds = tuple(
            InnerFold(
                inner_fold_id=inner_index,
                train_subjects=tuple(sorted(outer_train_set.difference(inner_val))),
                val_subjects=inner_val,
            )
            for inner_index, inner_val in enumerate(inner_validation_folds, start=1)
        )
        outer_folds.append(
            OuterFold(
                outer_fold_id=outer_index,
                train_subjects=outer_train,
                val_subjects=outer_val,
                inner_folds=inner_folds,
            )
        )

    manifest = SplitManifest(
        split_seed=split_seed,
        training_seed=training_seed,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        subjects=unique_subjects,
        hc_subjects=hc_subjects,
        dep_subjects=dep_subjects,
        outer_folds=tuple(outer_folds),
    )
    validate_split_manifest(manifest)
    return manifest


def _canonical_seed_collection(name: str, seeds: Iterable[int]) -> tuple[int, ...]:
    values = tuple(_require_seed(name, seed) for seed in seeds)
    if not values:
        raise SplitManifestError(f"{name} must contain at least one seed")
    if len(set(values)) != len(values):
        raise SplitManifestError(f"{name} must not contain duplicate seeds")
    return tuple(sorted(values))


def create_split_manifest_bundle(
    subjects: Iterable[object],
    *,
    split_seeds: Iterable[int] = (2026,),
    training_seeds: Iterable[int] = (2026,),
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
) -> SplitManifestBundle:
    """Create the deterministic split/training-seed cross-product for an experiment."""

    canonical_split_seeds = _canonical_seed_collection("split_seeds", split_seeds)
    canonical_training_seeds = _canonical_seed_collection("training_seeds", training_seeds)
    unique_subjects = _as_subject_tuple(subjects, unique=True)
    manifests = tuple(
        create_split_manifest(
            unique_subjects,
            split_seed=split_seed,
            training_seed=training_seed,
            n_outer_folds=n_outer_folds,
            n_inner_folds=n_inner_folds,
        )
        for split_seed in canonical_split_seeds
        for training_seed in canonical_training_seeds
    )
    reference = manifests[0]
    bundle = SplitManifestBundle(
        split_seeds=canonical_split_seeds,
        training_seeds=canonical_training_seeds,
        n_outer_folds=reference.n_outer_folds,
        n_inner_folds=reference.n_inner_folds,
        subjects=reference.subjects,
        hc_subjects=reference.hc_subjects,
        dep_subjects=reference.dep_subjects,
        manifests=manifests,
    )
    validate_split_manifest_bundle(bundle)
    return bundle


def _require_sorted_unique(subjects: tuple[str, ...], *, context: str) -> set[str]:
    if tuple(sorted(subjects)) != subjects:
        raise SplitManifestError(f"{context} subjects must be sorted")
    if len(set(subjects)) != len(subjects):
        raise SplitManifestError(f"{context} contains duplicate subjects")
    return set(subjects)


def _validate_partition(
    *,
    universe: set[str],
    train_subjects: tuple[str, ...],
    val_subjects: tuple[str, ...],
    context: str,
) -> set[str]:
    train = _require_sorted_unique(train_subjects, context=f"{context} train")
    val = _require_sorted_unique(val_subjects, context=f"{context} validation")
    overlap = train.intersection(val)
    if overlap:
        raise SplitManifestError(
            f"{context} train/validation subject overlap: {sorted(overlap)}"
        )
    combined = train.union(val)
    if combined != universe:
        missing = sorted(universe.difference(combined))
        extra = sorted(combined.difference(universe))
        raise SplitManifestError(
            f"{context} does not cover its subject universe; missing={missing}, extra={extra}"
        )
    if not train or not val:
        raise SplitManifestError(f"{context} train and validation subjects must both be non-empty")
    return val


def _validate_stratum_balance(
    validation_folds: tuple[tuple[str, ...], ...],
    *,
    context: str,
) -> None:
    for group in SUBJECT_GROUPS:
        counts = [sum(subject_group(subject) == group for subject in fold) for fold in validation_folds]
        if max(counts) - min(counts) > 1:
            raise SplitManifestError(
                f"{context} is not balanced for {group}: validation counts={counts}"
            )


def validate_split_manifest(manifest: SplitManifest) -> SplitManifest:
    """Fail fast on overlap, incomplete OOF coverage, or malformed fold metadata."""

    if manifest.schema_version != SPLIT_MANIFEST_SCHEMA_VERSION:
        raise SplitManifestError(
            f"Unsupported split manifest schema_version={manifest.schema_version}; "
            f"expected {SPLIT_MANIFEST_SCHEMA_VERSION}"
        )
    _require_seed("split_seed", manifest.split_seed)
    _require_seed("training_seed", manifest.training_seed)
    _require_fold_count("n_outer_folds", manifest.n_outer_folds)
    _require_fold_count("n_inner_folds", manifest.n_inner_folds)

    subjects = _require_sorted_unique(manifest.subjects, context="manifest")
    if not subjects:
        raise SplitManifestError("Manifest must contain at least one subject")
    inferred_hc = {subject for subject in subjects if subject_group(subject) == "HC"}
    inferred_dep = {subject for subject in subjects if subject_group(subject) == "DEP"}
    hc = _require_sorted_unique(manifest.hc_subjects, context="HC group")
    dep = _require_sorted_unique(manifest.dep_subjects, context="DEP group")
    if hc != inferred_hc or dep != inferred_dep or hc.intersection(dep) or hc.union(dep) != subjects:
        raise SplitManifestError("Manifest HC/DEP subject groups do not match the subject IDs")

    if len(manifest.outer_folds) != manifest.n_outer_folds:
        raise SplitManifestError(
            f"Expected {manifest.n_outer_folds} outer folds, got {len(manifest.outer_folds)}"
        )
    expected_outer_ids = tuple(range(1, manifest.n_outer_folds + 1))
    actual_outer_ids = tuple(fold.outer_fold_id for fold in manifest.outer_folds)
    if actual_outer_ids != expected_outer_ids:
        raise SplitManifestError(
            f"Outer fold IDs must be {expected_outer_ids}, got {actual_outer_ids}"
        )

    outer_validation: list[tuple[str, ...]] = []
    outer_counts: Counter[str] = Counter()
    for outer in manifest.outer_folds:
        context = f"outer fold {outer.outer_fold_id}"
        outer_val = _validate_partition(
            universe=subjects,
            train_subjects=outer.train_subjects,
            val_subjects=outer.val_subjects,
            context=context,
        )
        outer_validation.append(outer.val_subjects)
        outer_counts.update(outer_val)

        if len(outer.inner_folds) != manifest.n_inner_folds:
            raise SplitManifestError(
                f"{context} expected {manifest.n_inner_folds} inner folds, got {len(outer.inner_folds)}"
            )
        expected_inner_ids = tuple(range(1, manifest.n_inner_folds + 1))
        actual_inner_ids = tuple(fold.inner_fold_id for fold in outer.inner_folds)
        if actual_inner_ids != expected_inner_ids:
            raise SplitManifestError(
                f"{context} inner fold IDs must be {expected_inner_ids}, got {actual_inner_ids}"
            )

        outer_train = set(outer.train_subjects)
        inner_counts: Counter[str] = Counter()
        inner_validation: list[tuple[str, ...]] = []
        for inner in outer.inner_folds:
            inner_context = f"{context}, inner fold {inner.inner_fold_id}"
            inner_val = _validate_partition(
                universe=outer_train,
                train_subjects=inner.train_subjects,
                val_subjects=inner.val_subjects,
                context=inner_context,
            )
            inner_counts.update(inner_val)
            inner_validation.append(inner.val_subjects)
        if set(inner_counts) != outer_train or any(inner_counts[subject] != 1 for subject in outer_train):
            raise SplitManifestError(
                f"{context} inner validation folds do not provide complete, unique OOF coverage"
            )
        _validate_stratum_balance(tuple(inner_validation), context=f"{context} inner folds")

    if set(outer_counts) != subjects or any(outer_counts[subject] != 1 for subject in subjects):
        raise SplitManifestError(
            "Outer validation folds do not provide complete, unique OOF coverage"
        )
    _validate_stratum_balance(tuple(outer_validation), context="outer folds")
    return manifest


def validate_split_manifest_bundle(bundle: SplitManifestBundle) -> SplitManifestBundle:
    """Validate bundle coverage and split/training-seed separation."""

    if bundle.schema_version != SPLIT_MANIFEST_BUNDLE_SCHEMA_VERSION:
        raise SplitManifestError(
            f"Unsupported split manifest bundle schema_version={bundle.schema_version}; "
            f"expected {SPLIT_MANIFEST_BUNDLE_SCHEMA_VERSION}"
        )
    split_seeds = _canonical_seed_collection("split_seeds", bundle.split_seeds)
    training_seeds = _canonical_seed_collection("training_seeds", bundle.training_seeds)
    if bundle.split_seeds != split_seeds:
        raise SplitManifestError("Bundle split_seeds must be sorted")
    if bundle.training_seeds != training_seeds:
        raise SplitManifestError("Bundle training_seeds must be sorted")
    _require_fold_count("n_outer_folds", bundle.n_outer_folds)
    _require_fold_count("n_inner_folds", bundle.n_inner_folds)

    subjects = _require_sorted_unique(bundle.subjects, context="bundle manifest")
    hc = _require_sorted_unique(bundle.hc_subjects, context="bundle HC group")
    dep = _require_sorted_unique(bundle.dep_subjects, context="bundle DEP group")
    inferred_hc = {subject for subject in subjects if subject_group(subject) == "HC"}
    inferred_dep = {subject for subject in subjects if subject_group(subject) == "DEP"}
    if hc != inferred_hc or dep != inferred_dep or hc.union(dep) != subjects:
        raise SplitManifestError("Bundle HC/DEP subject groups do not match the subject IDs")

    expected_pairs = tuple(
        (split_seed, training_seed)
        for split_seed in split_seeds
        for training_seed in training_seeds
    )
    actual_pairs = tuple(
        (manifest.split_seed, manifest.training_seed) for manifest in bundle.manifests
    )
    if actual_pairs != expected_pairs:
        raise SplitManifestError(
            f"Bundle manifests must contain the ordered split/training seed cross-product; "
            f"expected={expected_pairs}, actual={actual_pairs}"
        )

    partitions_by_split_seed: dict[int, tuple[OuterFold, ...]] = {}
    for manifest in bundle.manifests:
        validate_split_manifest(manifest)
        if manifest.n_outer_folds != bundle.n_outer_folds or manifest.n_inner_folds != bundle.n_inner_folds:
            raise SplitManifestError("Bundle and child manifest fold counts do not match")
        if (
            manifest.subjects != bundle.subjects
            or manifest.hc_subjects != bundle.hc_subjects
            or manifest.dep_subjects != bundle.dep_subjects
        ):
            raise SplitManifestError("Bundle and child manifest subject sets do not match")

        reference_partitions = partitions_by_split_seed.setdefault(
            manifest.split_seed, manifest.outer_folds
        )
        if manifest.outer_folds != reference_partitions:
            raise SplitManifestError(
                "Subject partitions changed across training seeds for "
                f"split_seed={manifest.split_seed}; partitions must depend only on split_seed"
            )
    return bundle


def manifest_fingerprint(
    manifest: SplitManifest | SplitManifestBundle | Mapping[str, Any],
) -> str:
    """Return the canonical SHA-256 fingerprint of a split manifest."""

    if isinstance(manifest, (SplitManifest, SplitManifestBundle)):
        payload = manifest.to_dict(include_fingerprint=False)
    else:
        payload = dict(manifest)
        payload.pop("fingerprint", None)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def save_split_manifest(manifest: SplitManifest, path: str | Path) -> Path:
    validate_split_manifest(manifest)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_split_manifest(path: str | Path) -> SplitManifest:
    input_path = Path(path)
    try:
        value = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitManifestError(f"Could not load split manifest {input_path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise SplitManifestError(f"Split manifest {input_path} must contain a JSON object")
    return SplitManifest.from_dict(value, verify_fingerprint=True)


def save_split_manifest_bundle(
    bundle: SplitManifestBundle,
    path: str | Path,
) -> Path:
    validate_split_manifest_bundle(bundle)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(bundle.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_split_manifest_bundle(path: str | Path) -> SplitManifestBundle:
    input_path = Path(path)
    try:
        value = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitManifestError(
            f"Could not load split manifest bundle {input_path}: {exc}"
        ) from exc
    if not isinstance(value, Mapping):
        raise SplitManifestError(
            f"Split manifest bundle {input_path} must contain a JSON object"
        )
    return SplitManifestBundle.from_dict(value, verify_fingerprint=True)


# A convenient synonym for callers that use "generate" terminology.
generate_split_manifest = create_split_manifest


__all__ = [
    "InnerFold",
    "InnerFoldManifest",
    "OuterFold",
    "OuterFoldManifest",
    "SPLIT_MANIFEST_BUNDLE_SCHEMA_VERSION",
    "SPLIT_MANIFEST_SCHEMA_VERSION",
    "SplitManifest",
    "SplitManifestBundle",
    "SplitManifestError",
    "create_split_manifest",
    "create_split_manifest_bundle",
    "derive_training_seed",
    "generate_split_manifest",
    "load_split_manifest",
    "load_split_manifest_bundle",
    "manifest_fingerprint",
    "save_split_manifest",
    "save_split_manifest_bundle",
    "subject_group",
    "validate_split_manifest",
    "validate_split_manifest_bundle",
]

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from seed_transfer.splits import (
    InnerFold,
    SplitManifestBundle,
    SplitManifestError,
    create_split_manifest,
    create_split_manifest_bundle,
    derive_training_seed,
    load_split_manifest,
    load_split_manifest_bundle,
    manifest_fingerprint,
    save_split_manifest,
    save_split_manifest_bundle,
    subject_group,
    validate_split_manifest,
    validate_split_manifest_bundle,
)


def competition_subjects() -> list[str]:
    return [f"HC{index:04d}" for index in range(1, 21)] + [
        f"DEP{index:04d}" for index in range(1, 11)
    ]


class SplitManifestTests(unittest.TestCase):
    def test_generation_is_deterministic_and_row_duplicates_are_collapsed(self) -> None:
        subjects = competition_subjects()
        row_level_subjects = [subject for subject in subjects for _ in range(8)]
        first = create_split_manifest(
            row_level_subjects,
            split_seed=17,
            training_seed=101,
            n_outer_folds=5,
            n_inner_folds=3,
        )
        second = create_split_manifest(
            list(reversed(row_level_subjects)),
            split_seed=17,
            training_seed=101,
            n_outer_folds=5,
            n_inner_folds=3,
        )

        self.assertEqual(first, second)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.subjects), len(subjects))
        self.assertEqual(len(first.fingerprint), 64)

    def test_training_seed_is_separate_from_subject_partitions(self) -> None:
        first = create_split_manifest(
            competition_subjects(), split_seed=29, training_seed=101
        )
        second = create_split_manifest(
            competition_subjects(), split_seed=29, training_seed=202
        )

        self.assertEqual(first.outer_folds, second.outer_folds)
        self.assertNotEqual(first.training_seed, second.training_seed)
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(first.training_seed_for(1), second.training_seed_for(1))

    def test_split_seed_changes_partitions_but_is_deterministic(self) -> None:
        first = create_split_manifest(
            competition_subjects(), split_seed=1, training_seed=77
        )
        second = create_split_manifest(
            competition_subjects(), split_seed=2, training_seed=77
        )
        self.assertNotEqual(
            tuple(fold.val_subjects for fold in first.outer_folds),
            tuple(fold.val_subjects for fold in second.outer_folds),
        )

    def test_outer_and_inner_folds_have_no_overlap_and_complete_oof_coverage(self) -> None:
        manifest = create_split_manifest(
            competition_subjects(),
            split_seed=2026,
            training_seed=9001,
            n_outer_folds=5,
            n_inner_folds=4,
        )
        all_subjects = set(manifest.subjects)
        outer_counts: Counter[str] = Counter()

        for outer in manifest.outer_folds:
            outer_train = set(outer.train_subjects)
            outer_val = set(outer.val_subjects)
            self.assertFalse(outer_train & outer_val)
            self.assertEqual(outer_train | outer_val, all_subjects)
            outer_counts.update(outer_val)

            inner_counts: Counter[str] = Counter()
            for inner in outer.inner_folds:
                inner_train = set(inner.train_subjects)
                inner_val = set(inner.val_subjects)
                self.assertFalse(inner_train & inner_val)
                self.assertEqual(inner_train | inner_val, outer_train)
                self.assertTrue(inner_train <= outer_train)
                self.assertTrue(inner_val <= outer_train)
                inner_counts.update(inner_val)
            self.assertEqual(inner_counts, Counter({subject: 1 for subject in outer_train}))

        self.assertEqual(outer_counts, Counter({subject: 1 for subject in all_subjects}))
        self.assertIs(validate_split_manifest(manifest), manifest)

    def test_hc_dep_stratification_is_balanced_at_both_levels(self) -> None:
        manifest = create_split_manifest(
            competition_subjects(), n_outer_folds=5, n_inner_folds=3
        )
        for group in ("HC", "DEP"):
            outer_counts = [
                sum(subject_group(subject) == group for subject in fold.val_subjects)
                for fold in manifest.outer_folds
            ]
            self.assertLessEqual(max(outer_counts) - min(outer_counts), 1)

        for outer in manifest.outer_folds:
            for group in ("HC", "DEP"):
                inner_counts = [
                    sum(subject_group(subject) == group for subject in fold.val_subjects)
                    for fold in outer.inner_folds
                ]
                self.assertLessEqual(max(inner_counts) - min(inner_counts), 1)

    def test_json_round_trip_and_fingerprint_validation(self) -> None:
        manifest = create_split_manifest(
            competition_subjects(), split_seed=31, training_seed=41
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "split_manifest.json"
            self.assertEqual(save_split_manifest(manifest, path), path)
            loaded = load_split_manifest(path)
            self.assertEqual(loaded, manifest)
            self.assertEqual(loaded.fingerprint, manifest.fingerprint)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["fingerprint"], manifest_fingerprint(payload))
            payload["outer_folds"][0]["val_subjects"][0] = "HC9999"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(SplitManifestError, "fingerprint mismatch"):
                load_split_manifest(path)

    def test_validation_rejects_outer_overlap(self) -> None:
        manifest = create_split_manifest(competition_subjects())
        outer = manifest.outer_folds[0]
        overlapping_subject = outer.val_subjects[0]
        invalid_outer = replace(
            outer,
            train_subjects=tuple(sorted((*outer.train_subjects, overlapping_subject))),
        )
        invalid = replace(
            manifest,
            outer_folds=(invalid_outer, *manifest.outer_folds[1:]),
        )
        with self.assertRaisesRegex(SplitManifestError, "overlap"):
            validate_split_manifest(invalid)

    def test_validation_rejects_incomplete_inner_oof_coverage(self) -> None:
        manifest = create_split_manifest(competition_subjects())
        outer = manifest.outer_folds[0]
        first_inner = outer.inner_folds[0]
        missing_subject = first_inner.val_subjects[0]
        shortened_val = tuple(
            subject for subject in first_inner.val_subjects if subject != missing_subject
        )
        invalid_inner = InnerFold(
            inner_fold_id=first_inner.inner_fold_id,
            train_subjects=first_inner.train_subjects,
            val_subjects=shortened_val,
        )
        invalid_outer = replace(
            outer,
            inner_folds=(invalid_inner, *outer.inner_folds[1:]),
        )
        invalid = replace(
            manifest,
            outer_folds=(invalid_outer, *manifest.outer_folds[1:]),
        )
        with self.assertRaisesRegex(SplitManifestError, "does not cover"):
            validate_split_manifest(invalid)

    def test_invalid_subject_group_and_fold_count_fail_fast(self) -> None:
        with self.assertRaisesRegex(SplitManifestError, "Cannot infer"):
            create_split_manifest(["HC0001", "OTHER0001"])
        with self.assertRaisesRegex(SplitManifestError, "n_outer_folds"):
            create_split_manifest(competition_subjects(), n_outer_folds=1)

    def test_derived_training_seed_is_stable_and_stream_specific(self) -> None:
        seed = derive_training_seed(101, outer_fold_id=2, inner_fold_id=3)
        self.assertEqual(
            seed,
            derive_training_seed(101, outer_fold_id=2, inner_fold_id=3),
        )
        self.assertNotEqual(
            seed,
            derive_training_seed(101, outer_fold_id=2, inner_fold_id=3, stream=1),
        )
        self.assertNotEqual(seed, derive_training_seed(101, outer_fold_id=3, inner_fold_id=3))


class SplitManifestBundleTests(unittest.TestCase):
    def test_bundle_contains_ordered_seed_cross_product(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(),
            split_seeds=(31, 17),
            training_seeds=(303, 101, 202),
            n_outer_folds=5,
            n_inner_folds=3,
        )

        self.assertEqual(bundle.split_seeds, (17, 31))
        self.assertEqual(bundle.training_seeds, (101, 202, 303))
        self.assertEqual(
            tuple((item.split_seed, item.training_seed) for item in bundle.manifests),
            (
                (17, 101),
                (17, 202),
                (17, 303),
                (31, 101),
                (31, 202),
                (31, 303),
            ),
        )
        self.assertIs(bundle.manifest(31, 202), bundle.manifests[4])
        self.assertEqual(len(bundle.fingerprint), 64)

    def test_same_split_seed_has_identical_partitions_for_all_training_seeds(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(),
            split_seeds=(7, 11),
            training_seeds=(101, 102, 103),
        )

        for split_seed in bundle.split_seeds:
            reference = bundle.manifest(split_seed, bundle.training_seeds[0])
            for training_seed in bundle.training_seeds[1:]:
                candidate = bundle.manifest(split_seed, training_seed)
                self.assertEqual(candidate.outer_folds, reference.outer_folds)
                self.assertNotEqual(candidate.training_seed, reference.training_seed)
        self.assertIs(validate_split_manifest_bundle(bundle), bundle)

    def test_bundle_generation_and_fingerprint_are_deterministic(self) -> None:
        first = create_split_manifest_bundle(
            competition_subjects(),
            split_seeds=(3, 1, 2),
            training_seeds=(20, 10),
        )
        second = create_split_manifest_bundle(
            reversed(competition_subjects()),
            split_seeds=(2, 3, 1),
            training_seeds=(10, 20),
        )
        self.assertEqual(first, second)
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_bundle_json_round_trip_and_serialized_shape(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(),
            split_seeds=(2026, 2031),
            training_seeds=(41, 43),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split_manifest.json"
            self.assertEqual(save_split_manifest_bundle(bundle, path), path)
            loaded = load_split_manifest_bundle(path)
            self.assertEqual(loaded, bundle)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["manifest_type"], "split_manifest_bundle")
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(len(payload["manifests"]), 4)
            self.assertIn("outer_folds", payload["manifests"][0])
            self.assertIn("inner_folds", payload["manifests"][0]["outer_folds"][0])
            self.assertEqual(payload["fingerprint"], manifest_fingerprint(payload))

    def test_bundle_load_rejects_tampered_top_level_fingerprint(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(), split_seeds=(1, 2), training_seeds=(3, 4)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split_manifest.json"
            save_split_manifest_bundle(bundle, path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["training_seeds"][0] = 999
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(SplitManifestError, "fingerprint mismatch"):
                load_split_manifest_bundle(path)

    def test_bundle_validation_rejects_training_seed_dependent_partition(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(), split_seeds=(1, 2), training_seeds=(10, 20)
        )
        first = bundle.manifest(1, 10)
        second = bundle.manifest(1, 20)
        other_partition = bundle.manifest(2, 10)
        changed_second = replace(second, outer_folds=other_partition.outer_folds)
        invalid_manifests = tuple(
            changed_second if manifest is second else manifest for manifest in bundle.manifests
        )
        invalid = replace(bundle, manifests=invalid_manifests)

        # The changed child is internally valid; only the bundle-level invariant catches it.
        self.assertIs(validate_split_manifest(changed_second), changed_second)
        with self.assertRaisesRegex(SplitManifestError, "partitions changed"):
            validate_split_manifest_bundle(invalid)

    def test_bundle_validation_rejects_missing_cross_product_entry(self) -> None:
        bundle = create_split_manifest_bundle(
            competition_subjects(), split_seeds=(1, 2), training_seeds=(10, 20)
        )
        invalid = SplitManifestBundle(
            split_seeds=bundle.split_seeds,
            training_seeds=bundle.training_seeds,
            n_outer_folds=bundle.n_outer_folds,
            n_inner_folds=bundle.n_inner_folds,
            subjects=bundle.subjects,
            hc_subjects=bundle.hc_subjects,
            dep_subjects=bundle.dep_subjects,
            manifests=bundle.manifests[:-1],
        )
        with self.assertRaisesRegex(SplitManifestError, "cross-product"):
            validate_split_manifest_bundle(invalid)

    def test_bundle_rejects_empty_or_duplicate_seed_collections(self) -> None:
        with self.assertRaisesRegex(SplitManifestError, "at least one"):
            create_split_manifest_bundle(
                competition_subjects(), split_seeds=(), training_seeds=(1,)
            )
        with self.assertRaisesRegex(SplitManifestError, "duplicate"):
            create_split_manifest_bundle(
                competition_subjects(), split_seeds=(1, 1), training_seeds=(2,)
            )


if __name__ == "__main__":
    unittest.main()

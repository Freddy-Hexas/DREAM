from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from seed_transfer.topk_metrics import (
    compare_subject_accuracies,
    paired_subject_bootstrap_ci,
    public_matched_metrics,
    rank_normalize_proxy,
    top4_labels,
    validate_submission,
    video_and_offset,
)


def make_full_proxy(
    *, reverse_offset: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subjects: list[str] = []
    source_trial_ids: list[int] = []
    labels: list[int] = []
    scores: list[float] = []
    for subject in ["HC0001", "DEP0001"]:
        for source_trial_id in range(1, 41):
            video_ids, offsets = video_and_offset(np.asarray([source_trial_id]))
            video_id = int(video_ids[0])
            offset = int(offsets[0])
            subjects.append(subject)
            source_trial_ids.append(source_trial_id)
            labels.append(int(video_id >= 5))
            score = float(video_id)
            if reverse_offset is not None and offset == reverse_offset:
                score = float(9 - video_id)
            scores.append(score)
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float32),
        np.asarray(subjects, dtype=str),
        np.asarray(source_trial_ids, dtype=np.int64),
    )


class VideoOffsetTests(unittest.TestCase):
    def test_canonical_mapping(self) -> None:
        source_ids = np.asarray([1, 5, 6, 20, 21, 25, 26, 40], dtype=np.int64)
        videos, offsets = video_and_offset(source_ids)
        np.testing.assert_array_equal(videos, [1, 1, 2, 4, 5, 5, 6, 8])
        np.testing.assert_array_equal(offsets, [0, 4, 0, 4, 0, 4, 0, 4])

    def test_invalid_source_trial_ids_fail(self) -> None:
        for bad in [np.asarray([0]), np.asarray([41]), np.asarray([1.5])]:
            with self.subTest(bad=bad.tolist()):
                with self.assertRaises(ValueError):
                    video_and_offset(bad)


class TopKPolicyTests(unittest.TestCase):
    def test_ties_are_resolved_by_ascending_trial_id(self) -> None:
        trial_ids = np.asarray([8, 2, 5, 1, 7, 4, 6, 3], dtype=np.int64)
        scores = np.zeros(8, dtype=np.float32)
        subjects = np.asarray(["P_test1"] * 8)
        labels = top4_labels(scores, subjects, trial_ids)
        self.assertEqual(set(trial_ids[labels == 1].tolist()), {1, 2, 3, 4})

        permutation = np.asarray([5, 0, 7, 1, 6, 3, 2, 4])
        permuted_labels = top4_labels(
            scores[permutation], subjects[permutation], trial_ids[permutation]
        )
        self.assertEqual(
            set(trial_ids[permutation][permuted_labels == 1].tolist()), {1, 2, 3, 4}
        )

    def test_duplicate_tie_ids_fail(self) -> None:
        with self.assertRaises(ValueError):
            top4_labels(
                np.arange(8, dtype=np.float32),
                np.asarray(["P_test1"] * 8),
                np.asarray([1, 1, 2, 3, 4, 5, 6, 7]),
            )


class PublicMatchedMetricTests(unittest.TestCase):
    def test_five_offsets_are_evaluated_independently(self) -> None:
        y, scores, subjects, source_ids = make_full_proxy(reverse_offset=2)
        metrics = public_matched_metrics(y, scores, subjects, source_ids)

        self.assertAlmostEqual(metrics["primary"]["accuracy_mean"], 0.8)
        self.assertAlmostEqual(metrics["primary"]["accuracy_min"], 0.0)
        self.assertAlmostEqual(metrics["primary"]["hc_accuracy_mean"], 0.8)
        self.assertAlmostEqual(metrics["primary"]["hc_accuracy_min"], 0.0)
        self.assertAlmostEqual(metrics["primary"]["dep_accuracy_mean"], 0.8)
        self.assertAlmostEqual(metrics["primary"]["dep_accuracy_min"], 0.0)
        self.assertEqual(metrics["primary"]["per_offset_accuracy"]["2"], 0.0)
        self.assertEqual(len(metrics["per_offset"]), 5)
        self.assertEqual(len(metrics["subject_rows"]), 10)
        self.assertEqual(len(metrics["per_subject"]), 2)
        self.assertTrue(
            all(abs(float(row["accuracy_mean"]) - 0.8) < 1e-12 for row in metrics["per_subject"])
        )
        self.assertEqual(metrics["correctly_ordered_pairs"], 128)
        self.assertEqual(metrics["positive_negative_pairs"], 160)
        self.assertAlmostEqual(metrics["pair_order_accuracy"], 0.8)
        self.assertAlmostEqual(metrics["rank4_rank5_margin_mean"], 1.0)

    def test_baseline_subject_comparison_and_bootstrap(self) -> None:
        y, current, subjects, source_ids = make_full_proxy(reverse_offset=2)
        _, baseline, _, _ = make_full_proxy(reverse_offset=None)
        metrics = public_matched_metrics(
            y,
            current,
            subjects,
            source_ids,
            baseline_scores=baseline,
            bootstrap_seed=17,
            bootstrap_iterations=250,
        )
        comparison = metrics["baseline_comparison"]
        self.assertAlmostEqual(comparison["accuracy_delta"], -0.2)
        self.assertEqual(comparison["improved_subjects"], 0)
        self.assertEqual(comparison["tied_subjects"], 0)
        self.assertEqual(comparison["worsened_subjects"], 2)
        self.assertAlmostEqual(comparison["bootstrap_ci_low"], -0.2)
        self.assertAlmostEqual(comparison["bootstrap_ci_high"], -0.2)
        self.assertTrue(all(row["comparison"] == "worsened" for row in metrics["per_subject"]))

    def test_missing_proxy_row_fails(self) -> None:
        y, scores, subjects, source_ids = make_full_proxy()
        keep = np.arange(len(y)) != 0
        with self.assertRaises(ValueError):
            public_matched_metrics(y[keep], scores[keep], subjects[keep], source_ids[keep])

    def test_wrong_positive_count_fails(self) -> None:
        y, scores, subjects, source_ids = make_full_proxy()
        y[20] = 0
        with self.assertRaises(ValueError):
            public_matched_metrics(y, scores, subjects, source_ids)

    def test_rank_normalization_is_per_subject_and_offset(self) -> None:
        _, scores, subjects, source_ids = make_full_proxy()
        normalized = rank_normalize_proxy(scores, subjects, source_ids)
        videos, offsets = video_and_offset(source_ids)
        for subject in sorted(set(subjects.tolist())):
            for offset in range(5):
                indices = np.flatnonzero((subjects == subject) & (offsets == offset))
                expected = (videos[indices] - 1) / 7.0
                np.testing.assert_allclose(normalized[indices], expected, atol=1e-7)

        tied = rank_normalize_proxy(np.ones_like(scores), subjects, source_ids)
        np.testing.assert_allclose(tied, 0.5)

    def test_standalone_subject_comparison_counts(self) -> None:
        comparison = compare_subject_accuracies(
            {"a": 0.8, "b": 0.5, "c": 0.6},
            {"a": 0.7, "b": 0.5, "c": 0.8},
            bootstrap_seed=3,
            bootstrap_iterations=500,
        )
        self.assertEqual(comparison["improved_subjects"], 1)
        self.assertEqual(comparison["tied_subjects"], 1)
        self.assertEqual(comparison["worsened_subjects"], 1)
        self.assertAlmostEqual(comparison["accuracy_delta"], -1.0 / 30.0)
        self.assertLessEqual(comparison["bootstrap_ci_low"], comparison["accuracy_delta"])
        self.assertGreaterEqual(comparison["bootstrap_ci_high"], comparison["accuracy_delta"])

    def test_constant_paired_delta_has_exact_ci(self) -> None:
        low, high = paired_subject_bootstrap_ci(
            [0.75, 0.5, 1.0],
            [0.5, 0.25, 0.75],
            iterations=100,
            seed=4,
        )
        self.assertAlmostEqual(low, 0.25)
        self.assertAlmostEqual(high, 0.25)


class SubmissionValidationTests(unittest.TestCase):
    @staticmethod
    def valid_frame() -> pd.DataFrame:
        rows = []
        for user_index in range(1, 11):
            for trial_id in range(1, 9):
                rows.append(
                    {
                        "user_id": f"P_test{user_index}",
                        "trial_id": trial_id,
                        "Emotion_label": int(trial_id <= 4),
                    }
                )
        return pd.DataFrame(rows, columns=["user_id", "trial_id", "Emotion_label"])

    def test_valid_dataframe_and_array_submission(self) -> None:
        frame = self.valid_frame()
        summary = validate_submission(frame)
        self.assertEqual(summary["rows"], 80)
        self.assertEqual(summary["users"], 10)
        self.assertEqual(summary["total_positives"], 40)

        array_summary = validate_submission(
            frame["user_id"].to_numpy(),
            frame["trial_id"].to_numpy(),
            frame["Emotion_label"].to_numpy(),
        )
        self.assertEqual(array_summary, summary)

    def test_submission_requires_four_positives(self) -> None:
        frame = self.valid_frame()
        frame.loc[(frame["user_id"] == "P_test1") & (frame["trial_id"] == 5), "Emotion_label"] = 1
        with self.assertRaises(ValueError):
            validate_submission(frame)

    def test_submission_rejects_duplicate_or_missing_trial_id(self) -> None:
        frame = self.valid_frame()
        frame.loc[(frame["user_id"] == "P_test1") & (frame["trial_id"] == 8), "trial_id"] = 1
        with self.assertRaises(ValueError):
            validate_submission(frame)

    def test_submission_requires_80_rows_and_exact_columns(self) -> None:
        frame = self.valid_frame()
        with self.assertRaises(ValueError):
            validate_submission(frame.iloc[:-1].copy())
        with self.assertRaises(ValueError):
            validate_submission(frame.assign(score=0.5))


if __name__ == "__main__":
    unittest.main()

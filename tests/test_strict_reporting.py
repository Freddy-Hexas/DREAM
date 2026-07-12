from __future__ import annotations

import unittest

import numpy as np

from seed_transfer.strict_reporting import (
    align_scores_by_keys,
    summarize_repeated_strict_oof,
)
from tests.test_prediction_artifacts import valid_artifact


class StrictReportingTests(unittest.TestCase):
    def test_repeated_oof_is_evaluated_per_run(self) -> None:
        data = valid_artifact()
        summary, run_rows, subject_rows = summarize_repeated_strict_oof(
            data,
            baseline_scores=data["strict_oof_scores"],
            bootstrap_iterations=100,
        )
        self.assertEqual(summary["run_count"], 1)
        self.assertEqual(len(run_rows), 1)
        self.assertEqual(len(subject_rows), 2)
        self.assertAlmostEqual(summary["accuracy_mean"], 1.0)
        self.assertEqual(summary["baseline_comparison"]["tied_subjects"], 2)

    def test_alignment_reorders_and_rejects_mismatch(self) -> None:
        reference = [(1, "a"), (1, "b")]
        candidate = [(1, "b"), (1, "a")]
        aligned = align_scores_by_keys(reference, candidate, np.asarray([0.2, 0.8]))
        np.testing.assert_allclose(aligned, [0.8, 0.2])
        with self.assertRaises(ValueError):
            align_scores_by_keys(reference, [(1, "a"), (1, "c")], np.asarray([0.1, 0.2]))


if __name__ == "__main__":
    unittest.main()

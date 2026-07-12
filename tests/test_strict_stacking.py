from __future__ import annotations

import unittest

import numpy as np

from seed_transfer.strict_stacking import (
    InnerOOFStackData,
    OuterScoreData,
    fit_apply_outer,
)


def proxy_arrays(subjects=("HC01", "DEP01")):
    row_subjects: list[str] = []
    source_ids: list[int] = []
    y: list[int] = []
    good: list[float] = []
    bad: list[float] = []
    for subject in subjects:
        for source_id in range(1, 41):
            video = (source_id - 1) // 5 + 1
            label = int(video > 4)
            row_subjects.append(subject)
            source_ids.append(source_id)
            y.append(label)
            good.append(float(video))
            bad.append(float(9 - video))
    return (
        np.column_stack([good, bad]).astype(np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(row_subjects, dtype=str),
        np.asarray(source_ids, dtype=np.int64),
    )


class StrictStackingTests(unittest.TestCase):
    def test_fit_sees_inner_labels_but_outer_object_has_no_labels(self) -> None:
        matrix, y, subjects, source_ids = proxy_arrays()
        outer = OuterScoreData(matrix.copy(), subjects.copy(), source_ids.copy())
        self.assertFalse(hasattr(outer, "y"))
        fit, scores = fit_apply_outer(
            InnerOOFStackData(matrix, y, subjects, source_ids),
            outer,
            method="grid",
            grid_step=0.5,
        )
        self.assertGreater(float(fit.weights[0]), float(fit.weights[1]))
        self.assertEqual(scores.shape, y.shape)

    def test_incomplete_proxy_fails_before_weight_fit(self) -> None:
        matrix, y, subjects, source_ids = proxy_arrays()
        with self.assertRaises(ValueError):
            fit_apply_outer(
                InnerOOFStackData(matrix[:-1], y[:-1], subjects[:-1], source_ids[:-1]),
                OuterScoreData(matrix, subjects, source_ids),
                method="grid",
                grid_step=0.5,
            )


if __name__ == "__main__":
    unittest.main()

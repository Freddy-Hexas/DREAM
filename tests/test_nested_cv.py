from __future__ import annotations

import unittest

import numpy as np

from seed_transfer.nested_cv import (
    InferenceView,
    InnerFitResult,
    LabeledView,
    run_strict_nested_cv,
    select_full_refit_recipe,
)


def manifest() -> dict:
    return {
        "splits": [
            {
                "split_seed": 11,
                "outer_folds": [
                    {
                        "outer_fold_id": 1,
                        "train_subjects": ["HC2", "DEP2"],
                        "val_subjects": ["HC1", "DEP1"],
                        "inner_folds": [
                            {"inner_fold_id": 1, "train_subjects": ["DEP2"], "val_subjects": ["HC2"]},
                            {"inner_fold_id": 2, "train_subjects": ["HC2"], "val_subjects": ["DEP2"]},
                        ],
                    },
                    {
                        "outer_fold_id": 2,
                        "train_subjects": ["HC1", "DEP1"],
                        "val_subjects": ["HC2", "DEP2"],
                        "inner_folds": [
                            {"inner_fold_id": 1, "train_subjects": ["DEP1"], "val_subjects": ["HC1"]},
                            {"inner_fold_id": 2, "train_subjects": ["HC1"], "val_subjects": ["DEP1"]},
                        ],
                    },
                ],
            }
        ]
    }


class NestedCVTests(unittest.TestCase):
    def test_outer_labels_are_not_exposed_to_fit_or_predict(self) -> None:
        subjects = np.asarray(["HC1", "DEP1", "HC2", "DEP2"], dtype=str)
        y = np.asarray([0, 1, 0, 1], dtype=np.int64)
        x = y[:, None].astype(np.float32)
        trial_ids = np.ones(len(y), dtype=np.int64)
        inner_seen: list[set[str]] = []
        outer_fit_seen: list[set[str]] = []

        def fit_inner(config, train: LabeledView, val: LabeledView, seed: int) -> InnerFitResult:
            self.assertIsInstance(train, LabeledView)
            self.assertIsInstance(val, LabeledView)
            self.assertFalse(set(train.subjects) & set(val.subjects))
            inner_seen.append(set(val.subjects.tolist()))
            scores = val.y.astype(np.float32) if config["direction"] == 1 else 1.0 - val.y
            return InnerFitResult(scores=scores, best_epoch=3)

        def fit_outer(config, train: LabeledView, fixed_epochs: int | None, seed: int):
            self.assertEqual(fixed_epochs, 3)
            outer_fit_seen.append(set(train.subjects.tolist()))
            return dict(config)

        def predict(model, view: InferenceView) -> np.ndarray:
            self.assertFalse(hasattr(view, "y"))
            return view.x[:, 0] if model["direction"] == 1 else 1.0 - view.x[:, 0]

        def metric(y_true, scores, row_subjects, ids) -> float:
            return float(((scores >= 0.5).astype(np.int64) == y_true).mean())

        result = run_strict_nested_cv(
            x=x,
            y=y,
            subjects=subjects,
            trial_ids=trial_ids,
            manifest=manifest(),
            split_seed=11,
            training_seed=99,
            candidates=[{"direction": 1}, {"direction": -1}],
            fit_inner=fit_inner,
            fit_outer=fit_outer,
            predict=predict,
            selection_metric=metric,
        )
        self.assertEqual(len(result.fold_results), 2)
        self.assertTrue(all(row.selected_config == {"direction": 1} for row in result.fold_results))
        self.assertEqual(outer_fit_seen[0], {"HC2", "DEP2"})
        self.assertEqual(outer_fit_seen[1], {"HC1", "DEP1"})
        self.assertEqual(len(inner_seen), 8)  # two candidates x two inner folds x two outer folds
        config, epochs, frequency = select_full_refit_recipe(result)
        self.assertEqual(config, {"direction": 1})
        self.assertEqual(epochs, 3)
        self.assertEqual(sum(frequency.values()), 2)

    def test_rejects_outer_overlap(self) -> None:
        bad = manifest()
        bad["splits"][0]["outer_folds"][0]["train_subjects"].append("HC1")
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_strict_nested_cv(
                x=np.zeros((4, 1), dtype=np.float32),
                y=np.asarray([0, 1, 0, 1]),
                subjects=np.asarray(["HC1", "DEP1", "HC2", "DEP2"]),
                trial_ids=np.ones(4, dtype=np.int64),
                manifest=bad,
                split_seed=11,
                training_seed=1,
                candidates=[{"x": 1}],
                fit_inner=lambda *args: InnerFitResult(np.zeros(1, dtype=np.float32)),
                fit_outer=lambda *args: object(),
                predict=lambda *args: np.zeros(1, dtype=np.float32),
                selection_metric=lambda *args: 0.0,
            )


if __name__ == "__main__":
    unittest.main()

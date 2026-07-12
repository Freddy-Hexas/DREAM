from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from seed_transfer.experiment_outputs import REQUIRED_EXPERIMENT_FILES
from seed_transfer.nested_cv import InferenceView, InnerFitResult, LabeledView
from seed_transfer.prediction_artifacts import validate_artifact_against_manifest
from seed_transfer.splits import create_split_manifest_bundle
from seed_transfer.strict_neural import (
    StrictNeuralData,
    build_neural_candidates,
    run_strict_neural_experiment,
)


def tiny_data() -> StrictNeuralData:
    subjects_unique = [f"HC{i:02d}" for i in range(1, 5)] + [f"DEP{i:02d}" for i in range(1, 5)]
    subjects = np.repeat(np.asarray(subjects_unique), 40)
    trial_ids = np.tile(np.arange(1, 41, dtype=np.int64), len(subjects_unique))
    y = (trial_ids > 20).astype(np.int64)
    x = np.zeros((len(y), 2, 8), dtype=np.float32)
    public_subjects = np.repeat(np.asarray([f"P_test{i}" for i in range(1, 11)]), 8)
    public_ids = np.tile(np.arange(1, 9, dtype=np.int64), 10)
    return StrictNeuralData(
        x=x,
        y=y,
        subjects=subjects,
        trial_ids=trial_ids,
        public_x=np.zeros((80, 2, 8), dtype=np.float32),
        public_subjects=public_subjects,
        public_trial_ids=public_ids,
    )


class FakeBackend:
    def __init__(self) -> None:
        self.predict_views_without_labels = 0
        self.fit_inner_calls = 0
        self.fit_outer_calls = 0

    def fit_inner(self, config, train: LabeledView, val: LabeledView, seed: int) -> InnerFitResult:
        self.fit_inner_calls += 1
        self.assert_disjoint(train, val)
        return InnerFitResult(scores=(val.trial_ids > 20).astype(np.float32), best_epoch=2)

    @staticmethod
    def assert_disjoint(train: LabeledView, val: LabeledView) -> None:
        if set(train.subjects.tolist()) & set(val.subjects.tolist()):
            raise AssertionError("inner subject leakage")

    def fit_outer(self, config, train: LabeledView, epochs: int | None, seed: int):
        self.fit_outer_calls += 1
        if epochs != 2:
            raise AssertionError("outer epoch horizon was not frozen from inner folds")
        return {"config": dict(config), "seed": seed}

    def predict(self, model, view: InferenceView) -> np.ndarray:
        if hasattr(view, "y"):
            raise AssertionError("outer inference exposed labels")
        self.predict_views_without_labels += 1
        return (view.trial_ids > 20).astype(np.float32)

    def predict_public(self, model, view: InferenceView) -> np.ndarray:
        if hasattr(view, "y"):
            raise AssertionError("public inference exposed labels")
        return view.trial_ids.astype(np.float32)


class StrictNeuralTests(unittest.TestCase):
    def test_baseline_directory_fails_before_output_or_fit(self) -> None:
        data = tiny_data()
        bundle = create_split_manifest_bundle(
            sorted(set(data.subjects.tolist())),
            split_seeds=(11,),
            training_seeds=(7,),
            n_outer_folds=2,
            n_inner_folds=2,
        )
        candidate = build_neural_candidates(
            backbones=("eegnet",), ea_modes=("none",), sampling_rates=(250,), loss_modes=("ce",)
        )
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(IsADirectoryError, "shell variable"):
                run_strict_neural_experiment(
                    data=data,
                    bundle=bundle,
                    candidates=candidate,
                    backend=backend,
                    experiment_id="must_not_be_created",
                    strict_root=Path(tmp),
                    baseline_artifact=Path(tmp),
                    show_progress=False,
                )
            self.assertFalse((Path(tmp) / "must_not_be_created").exists())
        self.assertEqual(backend.fit_inner_calls, 0)
        self.assertEqual(backend.fit_outer_calls, 0)

    def test_spatial_candidates_use_complete_dilation_cycles(self) -> None:
        candidates = build_neural_candidates(
            backbones=("spatialtcn",),
            ea_modes=("none",),
            sampling_rates=(100,),
            loss_modes=("ce",),
            spatial_hidden_channels=(32,),
            spatial_blocks=(2, 3),
            spatial_dropouts=(0.3,),
            spatial_poolings=("mean",),
        )
        self.assertEqual([len(row["active_dilations"]) for row in candidates], [8, 12])
        self.assertTrue(all(8 in row["active_dilations"] for row in candidates))
        self.assertTrue(all(row["blocks_semantics"] == "complete_dilation_cycles" for row in candidates))

    def test_nested_assembly_stacking_and_nine_outputs(self) -> None:
        data = tiny_data()
        bundle = create_split_manifest_bundle(
            sorted(set(data.subjects.tolist())),
            split_seeds=(11,),
            training_seeds=(7,),
            n_outer_folds=2,
            n_inner_folds=2,
        )
        candidate = build_neural_candidates(
            backbones=("eegnet",), ea_modes=("none",), sampling_rates=(250,), loss_modes=("ce",)
        )
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_strict_neural_experiment(
                data=data,
                bundle=bundle,
                candidates=candidate,
                backend=backend,
                experiment_id="tiny",
                strict_root=Path(tmp),
                bootstrap_iterations=50,
                show_progress=False,
            )
            validate_artifact_against_manifest(result.artifact, bundle)
            self.assertEqual(len(result.artifact["strict_oof_scores"]), 320)
            self.assertEqual(len(result.artifact["stacking_inner_oof_scores"]), 320)
            self.assertGreater(backend.predict_views_without_labels, 0)
            self.assertEqual(
                result.summary["strict_nested_metrics"]["baseline_comparison"]["status"],
                "not_applicable",
            )
            for filename in REQUIRED_EXPERIMENT_FILES:
                self.assertTrue((Path(tmp) / "tiny" / filename).is_file(), filename)
            with np.load(Path(tmp) / "tiny" / "strict_oof_predictions.npz", allow_pickle=False) as loaded:
                self.assertFalse(any(loaded[key].dtype == object for key in loaded.files))

        baseline_result = run_strict_neural_experiment(
            data=data,
            bundle=bundle,
            candidates=candidate,
            backend=FakeBackend(),
            baseline_artifact=result.artifact,
            bootstrap_iterations=50,
            show_progress=False,
        )
        comparison = baseline_result.summary["strict_nested_metrics"]["baseline_comparison"]
        self.assertEqual(comparison["improved_subjects"], 0)
        self.assertEqual(comparison["worsened_subjects"], 0)
        self.assertEqual(comparison["tied_subjects"], 8)


if __name__ == "__main__":
    unittest.main()

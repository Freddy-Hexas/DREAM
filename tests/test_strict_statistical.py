from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from seed_transfer.experiment_outputs import (
    REQUIRED_EXPERIMENT_FILES,
    prepare_experiment_dir,
    write_strict_experiment_outputs,
)
from seed_transfer.splits import create_split_manifest_bundle
from seed_transfer.strict_statistical import run_strict_statistical
from seed_transfer.topk_metrics import video_and_offset


def synthetic_data():
    train_subjects_unique = ["HC01", "HC02", "HC03", "HC04", "DEP01", "DEP02"]
    rng = np.random.default_rng(4)
    raw, labels, subjects, source_ids = [], [], [], []
    for subject_index, subject in enumerate(train_subjects_unique):
        for source_id in range(1, 41):
            video, offset = video_and_offset(np.asarray([source_id]))
            level = float(video[0]) + 0.01 * subject_index + 0.001 * float(offset[0])
            raw.append(level + 0.02 * rng.normal(size=(2, 16)))
            labels.append(int(video[0] >= 5))
            subjects.append(subject)
            source_ids.append(source_id)
    public_raw, public_subjects, public_ids = [], [], []
    for user_index in range(1, 11):
        for trial_id in range(1, 9):
            public_raw.append(float(trial_id) + 0.02 * rng.normal(size=(2, 16)))
            public_subjects.append(f"P_test{user_index}")
            public_ids.append(trial_id)
    return (
        np.asarray(raw, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(subjects, dtype=str),
        np.asarray(source_ids, dtype=np.int64),
        np.asarray(public_raw, dtype=np.float32),
        np.asarray(public_subjects, dtype=str),
        np.asarray(public_ids, dtype=np.int64),
    )


def extractor(trial: np.ndarray) -> np.ndarray:
    return np.asarray([trial.mean(), trial.std(), trial[0].mean()], dtype=np.float32)


def candidate(ea_mode: str = "none") -> dict:
    return {
        "model": "logreg",
        "C": 1.0,
        "class_weight": "balanced",
        "ea_mode": ea_mode,
        "ea_shrinkage": 0.05,
        "ea_trace_normalize": True,
        "ea_eigenvalue_floor": 1e-5,
    }


class StrictStatisticalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = synthetic_data()
        self.manifest = create_split_manifest_bundle(
            self.data[2],
            split_seeds=(17,),
            training_seeds=(23,),
            n_outer_folds=2,
            n_inner_folds=2,
        )

    def run_model(self, **kwargs):
        return run_strict_statistical(
            train_raw=self.data[0],
            train_y=self.data[1],
            train_subjects=self.data[2],
            train_source_trial_ids=self.data[3],
            public_raw=self.data[4],
            public_subjects=self.data[5],
            public_trial_ids=self.data[6],
            manifest=self.manifest,
            candidates=[candidate()],
            feature_extractor=extractor,
            feature_name="synthetic_summary",
            source_commit_sha="deadbeef",
            experiment_version="test-v1",
            bootstrap_iterations=50,
            show_progress=False,
            **kwargs,
        )

    def test_strict_oof_and_inner_stacking_artifact(self) -> None:
        result = self.run_model()
        self.assertAlmostEqual(result.summary["strict_nested_metrics"]["accuracy_mean"], 1.0)
        self.assertEqual(result.summary["strict_nested_metrics"]["baseline_status"], "not_applicable")
        self.assertIsNone(result.summary["strict_nested_metrics"]["baseline_comparison"])
        self.assertEqual(len(result.artifact["strict_oof_scores"]), len(self.data[1]))
        self.assertEqual(
            len(result.artifact["stacking_inner_oof_scores"]), len(self.data[1])
        )
        self.assertFalse(any(value.dtype == object for value in result.artifact.values()))
        for fold in result.nested_results[0].fold_results:
            declared = self.manifest.manifest(17, 23).outer_fold(fold.outer_fold_id)
            self.assertFalse(set(fold.fit_metadata["fit_subjects"]) & set(declared.val_subjects))

    def test_aligned_baseline_reporting_and_nine_outputs(self) -> None:
        baseline = self.run_model()
        result = self.run_model(baseline_artifact=baseline.artifact)
        comparison = result.summary["strict_nested_metrics"]["baseline_comparison"]
        self.assertEqual(comparison["tied_subjects"], 6)
        self.assertAlmostEqual(comparison["accuracy_delta"], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            strict_root = Path(directory)
            experiment_dir = prepare_experiment_dir(
                "synthetic", strict_root=strict_root, allow_existing_empty=False
            )
            write_strict_experiment_outputs(
                experiment_dir,
                summary=result.summary,
                fold_rows=result.fold_rows,
                subject_rows=result.subject_rows,
                artifact=result.artifact,
                manifest=self.manifest,
                config={"test": True},
                public_scores=result.public_scores,
                public_subjects=result.public_subjects,
                public_trial_ids=result.public_trial_ids,
                notes="synthetic strict test",
            )
            self.assertTrue(
                all((experiment_dir / name).is_file() for name in REQUIRED_EXPERIMENT_FILES)
            )
            with self.assertRaises(FileExistsError):
                prepare_experiment_dir(
                    "synthetic", strict_root=strict_root, allow_existing_empty=False
                )

    def test_public_ea_requires_explicit_transductive_flag(self) -> None:
        with self.assertRaisesRegex(PermissionError, "allow-transductive"):
            run_strict_statistical(
                train_raw=self.data[0],
                train_y=self.data[1],
                train_subjects=self.data[2],
                train_source_trial_ids=self.data[3],
                public_raw=self.data[4],
                public_subjects=self.data[5],
                public_trial_ids=self.data[6],
                manifest=self.manifest,
                candidates=[candidate("ea-8")],
                feature_extractor=extractor,
                source_commit_sha="deadbeef",
                experiment_version="test-v1",
                bootstrap_iterations=10,
                show_progress=False,
            )


if __name__ == "__main__":
    unittest.main()

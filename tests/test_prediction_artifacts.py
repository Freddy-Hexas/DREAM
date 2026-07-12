from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from seed_transfer.prediction_artifacts import (
    ArtifactValidationError,
    load_strict_prediction_artifact,
    make_artifact_metadata,
    save_strict_prediction_artifact,
    validate_artifact_against_manifest,
    validate_strict_prediction_artifact,
)
from seed_transfer.splits import create_split_manifest_bundle


def valid_artifact() -> dict[str, np.ndarray]:
    scores: list[float] = []
    subjects: list[str] = []
    trial_ids: list[int] = []
    source_trial_ids: list[int] = []
    offsets: list[int] = []
    labels: list[int] = []
    folds: list[int] = []
    split_seeds: list[int] = []
    training_seeds: list[int] = []
    for subject, fold in (("HC01", 1), ("DEP01", 2)):
        for offset in range(5):
            for video_id in range(1, 9):
                label = int(video_id > 4)
                source_id = (video_id - 1) * 5 + offset + 1
                scores.append(float(video_id) + 0.01 * offset)
                subjects.append(subject)
                trial_ids.append(video_id)
                source_trial_ids.append(source_id)
                offsets.append(offset)
                labels.append(label)
                folds.append(fold)
                split_seeds.append(2026)
                training_seeds.append(7)
    public_subjects = np.repeat([f"P_test{i}" for i in range(1, 11)], 8)
    public_ids = np.tile(np.arange(1, 9), 10)
    data: dict[str, np.ndarray] = {
        "strict_oof_scores": np.asarray(scores, dtype=np.float32),
        "strict_oof_subjects": np.asarray(subjects, dtype=str),
        "strict_oof_trial_ids": np.asarray(trial_ids, dtype=np.int64),
        "strict_oof_source_trial_ids": np.asarray(source_trial_ids, dtype=np.int64),
        "strict_oof_offsets": np.asarray(offsets, dtype=np.int64),
        "strict_oof_labels": np.asarray(labels, dtype=np.int64),
        "outer_fold_id": np.asarray(folds, dtype=np.int64),
        "split_seed": np.asarray(split_seeds, dtype=np.int64),
        "training_seed": np.asarray(training_seeds, dtype=np.int64),
        "public_scores": np.tile(np.linspace(0.0, 1.0, 8), 10).astype(np.float32),
        "public_subjects": public_subjects.astype(str),
        "public_trial_ids": public_ids.astype(np.int64),
    }
    data.update(
        make_artifact_metadata(
            model_metadata={"name": "dummy"},
            preprocessing_metadata={"ea": "none"},
            source_commit_sha="deadbeef",
            experiment_version="test-v1",
        )
    )
    return data


def valid_manifest() -> dict:
    return {
        "splits": [
            {
                "split_seed": 2026,
                "outer_folds": [
                    {
                        "outer_fold_id": 1,
                        "train_subjects": ["DEP01"],
                        "val_subjects": ["HC01"],
                        "inner_folds": [],
                    },
                    {
                        "outer_fold_id": 2,
                        "train_subjects": ["HC01"],
                        "val_subjects": ["DEP01"],
                        "inner_folds": [],
                    },
                ],
            }
        ]
    }


class PredictionArtifactTests(unittest.TestCase):
    def test_valid_artifact_round_trip(self) -> None:
        data = valid_artifact()
        validate_artifact_against_manifest(data, valid_manifest())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strict.npz"
            save_strict_prediction_artifact(path, data, manifest=valid_manifest())
            loaded = load_strict_prediction_artifact(path, manifest=valid_manifest())
        np.testing.assert_allclose(loaded["strict_oof_scores"], data["strict_oof_scores"])

    def test_rejects_full_data_selected_prediction_under_oof(self) -> None:
        data = valid_artifact()
        data["selection_scope"] = np.asarray(["full_data"], dtype=str)
        with self.assertRaisesRegex(ArtifactValidationError, "outer_train_only"):
            validate_strict_prediction_artifact(data)

    def test_rejects_legacy_oof_alias(self) -> None:
        data = valid_artifact()
        data["contest_oof"] = data["strict_oof_scores"].copy()
        with self.assertRaisesRegex(ArtifactValidationError, "Ambiguous legacy"):
            validate_strict_prediction_artifact(data)

    def test_rejects_duplicate_oof_row(self) -> None:
        data = valid_artifact()
        for key in (
            "strict_oof_scores",
            "strict_oof_subjects",
            "strict_oof_trial_ids",
            "strict_oof_source_trial_ids",
            "strict_oof_offsets",
            "strict_oof_labels",
            "outer_fold_id",
            "split_seed",
            "training_seed",
        ):
            data[key] = np.concatenate([data[key], data[key][:1]])
        with self.assertRaisesRegex(ArtifactValidationError, "Duplicated strict OOF"):
            validate_strict_prediction_artifact(data)

    def test_rejects_missing_proxy_row(self) -> None:
        data = valid_artifact()
        for key in (
            "strict_oof_scores",
            "strict_oof_subjects",
            "strict_oof_trial_ids",
            "strict_oof_source_trial_ids",
            "strict_oof_offsets",
            "strict_oof_labels",
            "outer_fold_id",
            "split_seed",
            "training_seed",
        ):
            data[key] = data[key][1:]
        with self.assertRaisesRegex(ArtifactValidationError, "exactly eight"):
            validate_strict_prediction_artifact(data)

    def test_rejects_train_validation_overlap(self) -> None:
        manifest = valid_manifest()
        manifest["splits"][0]["outer_folds"][0]["train_subjects"].append("HC01")
        with self.assertRaisesRegex(ArtifactValidationError, "both training and OOF validation"):
            validate_artifact_against_manifest(valid_artifact(), manifest)

    def test_bundle_and_stacking_inner_oof_have_exact_fold_coverage(self) -> None:
        all_subjects = [f"HC{i:02d}" for i in range(1, 5)] + [f"DEP{i:02d}" for i in range(1, 5)]
        bundle = create_split_manifest_bundle(
            all_subjects,
            split_seeds=[3],
            training_seeds=[5],
            n_outer_folds=2,
            n_inner_folds=2,
        )
        child = bundle.manifests[0]
        strict_rows: list[tuple] = []
        inner_rows: list[tuple] = []
        for outer in child.outer_folds:
            for subject in outer.val_subjects:
                for source_id in range(1, 41):
                    offset = (source_id - 1) % 5
                    video = (source_id - 1) // 5 + 1
                    strict_rows.append(
                        (float(video), subject, video, source_id, offset, int(video > 4), outer.outer_fold_id)
                    )
            for inner in outer.inner_folds:
                for subject in inner.val_subjects:
                    for source_id in range(1, 41):
                        offset = (source_id - 1) % 5
                        video = (source_id - 1) // 5 + 1
                        inner_rows.append(
                            (
                                float(video), subject, video, source_id, offset, int(video > 4),
                                outer.outer_fold_id, inner.inner_fold_id,
                            )
                        )
        public_subjects = np.repeat([f"P_test{i}" for i in range(1, 11)], 8)
        data = {
            "strict_oof_scores": np.asarray([row[0] for row in strict_rows], dtype=np.float32),
            "strict_oof_subjects": np.asarray([row[1] for row in strict_rows], dtype=str),
            "strict_oof_trial_ids": np.asarray([row[2] for row in strict_rows], dtype=np.int64),
            "strict_oof_source_trial_ids": np.asarray([row[3] for row in strict_rows], dtype=np.int64),
            "strict_oof_offsets": np.asarray([row[4] for row in strict_rows], dtype=np.int64),
            "strict_oof_labels": np.asarray([row[5] for row in strict_rows], dtype=np.int64),
            "outer_fold_id": np.asarray([row[6] for row in strict_rows], dtype=np.int64),
            "split_seed": np.full(len(strict_rows), 3, dtype=np.int64),
            "training_seed": np.full(len(strict_rows), 5, dtype=np.int64),
            "public_scores": np.tile(np.arange(1, 9), 10).astype(np.float32),
            "public_subjects": public_subjects.astype(str),
            "public_trial_ids": np.tile(np.arange(1, 9), 10).astype(np.int64),
            "stacking_inner_oof_scores": np.asarray([row[0] for row in inner_rows], dtype=np.float32),
            "stacking_inner_oof_subjects": np.asarray([row[1] for row in inner_rows], dtype=str),
            "stacking_inner_oof_trial_ids": np.asarray([row[2] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_source_trial_ids": np.asarray([row[3] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_offsets": np.asarray([row[4] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_labels": np.asarray([row[5] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_outer_fold_id": np.asarray([row[6] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_inner_fold_id": np.asarray([row[7] for row in inner_rows], dtype=np.int64),
            "stacking_inner_oof_split_seed": np.full(len(inner_rows), 3, dtype=np.int64),
            "stacking_inner_oof_training_seed": np.full(len(inner_rows), 5, dtype=np.int64),
        }
        data.update(
            make_artifact_metadata(
                model_metadata={"name": "stackable"},
                preprocessing_metadata={"ea": "none"},
                source_commit_sha="deadbeef",
                experiment_version="test-v1",
            )
        )
        validate_artifact_against_manifest(data, bundle)

        for key in list(data):
            if key.startswith("stacking_inner_oof_"):
                data[key] = data[key][1:]
        with self.assertRaises(ArtifactValidationError):
            validate_artifact_against_manifest(data, bundle)


if __name__ == "__main__":
    unittest.main()

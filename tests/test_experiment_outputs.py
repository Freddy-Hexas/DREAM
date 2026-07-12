from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from seed_transfer.experiment_outputs import (
    REQUIRED_EXPERIMENT_FILES,
    prepare_experiment_dir,
    write_strict_experiment_outputs,
)
from tests.test_prediction_artifacts import valid_artifact, valid_manifest


class ExperimentOutputTests(unittest.TestCase):
    def test_complete_output_contract_is_written_and_validated(self) -> None:
        artifact = valid_artifact()
        with tempfile.TemporaryDirectory() as tmp:
            experiment_dir = prepare_experiment_dir("a0_test", strict_root=Path(tmp))
            paths = write_strict_experiment_outputs(
                experiment_dir,
                summary={
                    "strict_nested_metrics": {"accuracy_mean": 1.0},
                    "descriptive_full_refit_metrics": {
                        "labelled_accuracy_reported": False,
                        "note": "public-only refit",
                    },
                    "public_unlabeled_diagnostics": {"score_mean": 0.5},
                },
                fold_rows=[{"fold": 1, "accuracy": 1.0}],
                subject_rows=[{"subject": "HC01", "accuracy_mean": 1.0}],
                artifact=artifact,
                manifest=valid_manifest(),
                config={"experiment_id": "a0_test"},
                public_scores=artifact["public_scores"],
                public_subjects=artifact["public_subjects"],
                public_trial_ids=artifact["public_trial_ids"],
                notes="# Test\n\nLocal proxy evidence only.",
            )
            self.assertEqual(set(paths), {
                "summary", "fold_metrics", "subject_metrics", "artifact", "submission",
                "public_details", "notes", "manifest", "config",
            })
            self.assertTrue(all((experiment_dir / name).is_file() for name in REQUIRED_EXPERIMENT_FILES))
            submission = pd.read_excel(experiment_dir / "public_submission.xlsx")
            self.assertEqual(len(submission), 80)
            self.assertTrue((submission.groupby("user_id")["Emotion_label"].sum() == 4).all())

    def test_existing_experiment_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = prepare_experiment_dir("same", strict_root=Path(tmp))
            (path / "sentinel.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_experiment_dir("same", strict_root=Path(tmp))
            self.assertEqual((path / "sentinel.txt").read_text(encoding="utf-8"), "keep")

    def test_explicit_overwrite_replaces_only_target_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            strict_root = Path(tmp) / "outputs" / "strict"
            path = prepare_experiment_dir("same", strict_root=strict_root)
            nested = path / "nested"
            nested.mkdir()
            (nested / "old.txt").write_text("old", encoding="utf-8")
            sibling = strict_root / "other_experiment"
            sibling.mkdir()
            (sibling / "sentinel.txt").write_text("keep", encoding="utf-8")
            final = strict_root.parent / "final"
            final.mkdir()
            (final / "sentinel.txt").write_text("historical", encoding="utf-8")

            replaced = prepare_experiment_dir(
                "same", strict_root=strict_root, overwrite=True
            )

            self.assertEqual(replaced, path)
            self.assertEqual(list(replaced.iterdir()), [])
            self.assertEqual(
                (sibling / "sentinel.txt").read_text(encoding="utf-8"), "keep"
            )
            self.assertEqual(
                (final / "sentinel.txt").read_text(encoding="utf-8"), "historical"
            )

    def test_dangerous_experiment_ids_are_rejected(self) -> None:
        dangerous_ids = (
            "",
            ".",
            "..",
            "../final",
            "nested/name",
            r"nested\name",
            "/absolute",
            "with space",
            " leading",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for experiment_id in dangerous_ids:
                with self.subTest(experiment_id=experiment_id):
                    with self.assertRaises(ValueError):
                        prepare_experiment_dir(
                            experiment_id, strict_root=Path(tmp), overwrite=True
                        )

    def test_overwrite_refuses_project_final_output(self) -> None:
        final_root = Path(__file__).resolve().parents[1] / "outputs" / "final"
        with self.assertRaisesRegex(ValueError, "protected output path"):
            prepare_experiment_dir(
                "unsafe_test", strict_root=final_root, overwrite=True
            )


if __name__ == "__main__":
    unittest.main()

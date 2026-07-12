from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from seed_transfer.pretraining import (
    SEED_BINARY_LABEL_POLICY,
    initialization_metadata,
    load_pretrained_checkpoint,
    save_pretrained_checkpoint,
    source_trial_balancing_weights,
    validate_initialization_for_candidates,
)
from seed_transfer.seed_data import SEED_LABELS
from seed_transfer.strict_neural import _model_factory, build_neural_candidates
from seed_transfer.torch_models import SpatialTCN


def metadata(*, dropout: float = 0.4) -> dict[str, object]:
    return {
        "source_dataset": "SJTU_SEED",
        "source_root": "/source/SEED_EEG",
        "source_inventory_sha256": "a" * 64,
        "source_commit_sha": "deadbeef-dirty",
        "label_policy": SEED_BINARY_LABEL_POLICY,
        "preprocessing": {
            "source_channels": 62,
            "target_channels": 30,
            "source_fs": 200,
            "target_fs": 250,
            "segment_seconds": 10,
            "segment_samples": 2500,
            "normalization": "per-segment per-channel temporal z-score",
            "resample_poly": {"up": 5, "down": 4},
        },
        "source_counts": {
            "segments": 10,
            "positive": 5,
            "neutral": 5,
            "subjects": 15,
            "sessions": 45,
        },
        "architecture": {
            "backbone": "spatialtcn",
            "sampling_rate": 250,
            "n_channels": 30,
            "n_classes": 2,
            "hidden_channels": 32,
            "blocks": 2,
            "dropout": dropout,
            "pooling": "mean",
            "dilation_cycle": [1, 2, 4, 8],
            "active_dilations": [1, 2, 4, 8, 1, 2, 4, 8],
            "temporal_kernel": 7,
        },
        "training": {
            "objective": "cross_entropy",
            "epoch_policy": "fixed_source_only_no_competition_label_selection",
            "epochs": 1,
            "batch_size": 2,
            "lr": 0.001,
            "weight_decay": 0.001,
            "training_seed": 7,
            "sampling": "inverse source session/trial segment count",
        },
    }


class SeedLabelPolicyTests(unittest.TestCase):
    def test_binary_policy_excludes_negative_instead_of_merging_it(self) -> None:
        selected = [int(label) for label in SEED_LABELS if int(label) in (0, 1)]
        self.assertEqual(selected.count(1), 5)
        self.assertEqual(selected.count(0), 5)
        self.assertEqual(int((SEED_LABELS == -1).sum()), 5)

    def test_source_trial_weights_equalize_segment_counts(self) -> None:
        sessions = np.asarray(["s1", "s1", "s1", "s2", "s2"])
        trial_ids = np.asarray([1, 1, 2, 1, 1])
        weights = source_trial_balancing_weights(sessions, trial_ids)
        np.testing.assert_allclose(weights, np.asarray([0.5, 0.5, 1.0, 0.5, 0.5]))


class PretrainingCheckpointTests(unittest.TestCase):
    def test_safe_round_trip_candidate_validation_and_fresh_factory(self) -> None:
        torch.manual_seed(3)
        model = SpatialTCN(
            hidden_channels=32,
            blocks=2,
            dropout=0.4,
            pooling="mean",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.pt"
            save_pretrained_checkpoint(path, state_dict=model.state_dict(), metadata=metadata())
            initialization = load_pretrained_checkpoint(path)
            self.assertEqual(len(initialization.sha256), 64)
            self.assertEqual(
                initialization_metadata(initialization)["checkpoint_path"],
                str(path.resolve()),
            )

            candidates = build_neural_candidates(
                backbones=("spatialtcn",),
                ea_modes=("none",),
                sampling_rates=(250,),
                loss_modes=("ce",),
                spatial_hidden_channels=(32,),
                spatial_blocks=(2,),
                spatial_dropouts=(0.4,),
                spatial_poolings=("mean",),
            )
            validate_initialization_for_candidates(initialization, candidates)

            factory = _model_factory(candidates[0], initialization)
            first = factory()
            second = factory()
            first_parameter = next(first.parameters())
            second_parameter = next(second.parameters())
            checkpoint_parameter = next(iter(initialization.state_dict.values()))
            with torch.no_grad():
                first_parameter.add_(1.0)
            torch.testing.assert_close(second_parameter, checkpoint_parameter)
            self.assertFalse(torch.equal(first_parameter, second_parameter))

    def test_dropout_metadata_mismatch_is_rejected(self) -> None:
        model = SpatialTCN(hidden_channels=32, blocks=2, dropout=0.4, pooling="mean")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.pt"
            save_pretrained_checkpoint(path, state_dict=model.state_dict(), metadata=metadata())
            initialization = load_pretrained_checkpoint(path)
            mismatched = build_neural_candidates(
                backbones=("spatialtcn",),
                ea_modes=("none",),
                sampling_rates=(250,),
                loss_modes=("ce",),
                spatial_hidden_channels=(32,),
                spatial_blocks=(2,),
                spatial_dropouts=(0.5,),
                spatial_poolings=("mean",),
            )
            with self.assertRaisesRegex(ValueError, "dropout"):
                validate_initialization_for_candidates(initialization, mismatched)

    def test_invalid_label_policy_is_rejected(self) -> None:
        model = SpatialTCN(hidden_channels=32, blocks=2, dropout=0.4, pooling="mean")
        invalid = metadata()
        invalid["label_policy"] = {"positive": 1, "neutral_or_negative": 0}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.pt"
            save_pretrained_checkpoint(path, state_dict=model.state_dict(), metadata=invalid)
            with self.assertRaisesRegex(ValueError, "negative=excluded"):
                load_pretrained_checkpoint(path)

    def test_reserved_computed_provenance_cannot_be_spoofed(self) -> None:
        model = SpatialTCN(hidden_channels=32, blocks=2, dropout=0.4, pooling="mean")
        invalid = metadata()
        invalid["checkpoint_sha256"] = "spoof"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "reserved"):
                save_pretrained_checkpoint(
                    Path(tmp) / "seed.pt",
                    state_dict=model.state_dict(),
                    metadata=invalid,
                )

    def test_noncompetition_channel_count_is_rejected_at_load(self) -> None:
        model = SpatialTCN(
            n_channels=31,
            hidden_channels=32,
            blocks=2,
            dropout=0.4,
            pooling="mean",
        )
        invalid = metadata()
        architecture = dict(invalid["architecture"])
        architecture["n_channels"] = 31
        invalid["architecture"] = architecture
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.pt"
            save_pretrained_checkpoint(path, state_dict=model.state_dict(), metadata=invalid)
            with self.assertRaisesRegex(ValueError, "30 channels"):
                load_pretrained_checkpoint(path)


if __name__ == "__main__":
    unittest.main()

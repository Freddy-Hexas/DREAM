from __future__ import annotations

import io
import unittest

import numpy as np
import torch
from torch import nn

from seed_transfer.neural_training import (
    RankingLossConfig,
    SubjectGroupBatchSampler,
    SubjectVideoDataset,
    fit_grouped_fixed_epochs,
    make_subject_group_loader,
    pairwise_rank_loss,
    raw_logit_margin,
    select_epoch_inner_only,
    trial_ids_to_video_offset,
    userwise_objective,
)
from seed_transfer.progress import ProgressReporter
from seed_transfer.torch_models import SpatialTCN


def make_dataset(subject_names: tuple[str, ...] = ("S1", "S2")) -> SubjectVideoDataset:
    subject_values = {subject: float(index + 1) for index, subject in enumerate(subject_names)}
    if "OUTER" in subject_values:
        subject_values["OUTER"] = 99.0
    x_parts: list[np.ndarray] = []
    labels: list[int] = []
    subjects: list[str] = []
    videos: list[int] = []
    offsets: list[int] = []
    for subject in subject_names:
        for video_id in range(1, 9):
            label = int(video_id > 4)
            for offset in range(5):
                value = subject_values[subject] + video_id * 0.005 + offset * 0.0005
                x_parts.append(np.full((2, 16), value, dtype=np.float32))
                labels.append(label)
                subjects.append(subject)
                videos.append(video_id)
                offsets.append(offset)
    return SubjectVideoDataset(
        np.stack(x_parts),
        np.asarray(labels),
        np.asarray(subjects),
        video_ids=np.asarray(videos),
        offsets=np.asarray(offsets),
    )


class SubjectGroupTests(unittest.TestCase):
    def test_trial_id_mapping(self) -> None:
        trial_ids = np.asarray([1, 10, 11, 20, 21, 30, 31, 40])
        videos, offsets = trial_ids_to_video_offset(trial_ids)
        np.testing.assert_array_equal(videos, np.arange(1, 9))
        np.testing.assert_array_equal(offsets, np.asarray([0, 4, 0, 4, 0, 4, 0, 4]))

    def test_sampler_yields_one_offset_for_each_of_eight_videos(self) -> None:
        dataset = make_dataset(("S1", "S2"))
        sampler = SubjectGroupBatchSampler(dataset, seed=17, shuffle=True)
        batches = list(iter(sampler))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(len(batch), 8)
            self.assertEqual(len(set(dataset.subjects[batch].tolist())), 1)
            self.assertEqual(set(dataset.video_ids[batch].tolist()), set(range(1, 9)))
            self.assertEqual(len(set(zip(dataset.video_ids[batch], dataset.offsets[batch]))), 8)
            self.assertEqual(int(dataset.y[batch].sum()), 4)

        same = SubjectGroupBatchSampler(dataset, seed=17, shuffle=True)
        self.assertEqual(batches, list(iter(same)))
        loader, _ = make_subject_group_loader(dataset, seed=17)
        first = next(iter(loader))
        self.assertEqual(tuple(first["x"].shape), (8, 1, 2, 16))
        self.assertEqual(tuple(first["y"].shape), (8,))

    def test_dataset_rejects_incomplete_subject_group(self) -> None:
        dataset = make_dataset(("S1",))
        with self.assertRaisesRegex(ValueError, "expected 8"):
            SubjectVideoDataset(
                dataset.x[:-5],
                dataset.y[:-5],
                dataset.subjects[:-5],
                video_ids=dataset.video_ids[:-5],
                offsets=dataset.offsets[:-5],
            )


class RankingLossTests(unittest.TestCase):
    def test_all_pair_formula_and_gradient(self) -> None:
        scores = torch.tensor([1.5, 0.5, -0.25, -1.0], requires_grad=True)
        labels = torch.tensor([1, 1, 0, 0])
        temperature = 0.5
        actual = pairwise_rank_loss(scores, labels, temperature=temperature)
        positive = scores[:2]
        negative = scores[2:]
        expected = torch.nn.functional.softplus(
            (negative[:, None] - positive[None, :]) / temperature
        ).mean()
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNotNone(scores.grad)
        self.assertGreater(float(scores.grad.abs().sum()), 0.0)

    def test_raw_two_class_margin_and_ce_rank_modes(self) -> None:
        torch.manual_seed(2)
        logits = torch.randn(8, 2, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        torch.testing.assert_close(raw_logit_margin(logits), logits[:, 1] - logits[:, 0])

        ce_config = RankingLossConfig(mode="ce")
        ce_loss = userwise_objective(logits, labels, config=ce_config, epoch=1, total_epochs=10)
        torch.testing.assert_close(ce_loss.total, torch.nn.functional.cross_entropy(logits, labels))
        self.assertFalse(ce_loss.rank_active)

        late_config = RankingLossConfig(
            mode="ce_rank",
            lambda_rank=0.25,
            temperature=1.0,
            rank_start_fraction=0.8,
        )
        before = userwise_objective(logits, labels, config=late_config, epoch=8, total_epochs=10)
        after = userwise_objective(logits, labels, config=late_config, epoch=9, total_epochs=10)
        self.assertFalse(before.rank_active)
        self.assertTrue(after.rank_active)
        torch.testing.assert_close(before.total, before.ce)
        torch.testing.assert_close(after.total, after.ce + 0.25 * after.rank)
        after.total.backward()
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

        rank_only = userwise_objective(
            logits.detach(),
            labels,
            config=RankingLossConfig(mode="rank", temperature=2.0),
            epoch=1,
            total_epochs=1,
        )
        torch.testing.assert_close(rank_only.total, rank_only.rank)


class SpatialTCNTests(unittest.TestCase):
    def test_shapes_pooling_and_parameter_budget(self) -> None:
        for pooling, expected_embedding in [("mean", 16), ("attention", 16), ("mean+attention", 32)]:
            with self.subTest(pooling=pooling):
                model = SpatialTCN(
                    n_channels=30,
                    hidden_channels=16,
                    blocks=2,
                    pooling=pooling,
                    dropout=0.0,
                )
                logits, embedding = model(
                    torch.randn(2, 1, 30, 128),
                    return_embedding=True,
                )
                self.assertEqual(tuple(logits.shape), (2, 2))
                self.assertEqual(tuple(embedding.shape), (2, expected_embedding))
                self.assertEqual(tuple(model(torch.randn(2, 30, 128)).shape), (2, 2))

        largest = SpatialTCN(hidden_channels=64, dropout=0.5, pooling="mean+attention")
        parameter_count = sum(parameter.numel() for parameter in largest.parameters() if parameter.requires_grad)
        self.assertLess(parameter_count, 1_000_000)
        self.assertEqual(len(largest.temporal_blocks), 4)

        three_cycles = SpatialTCN(hidden_channels=64, blocks=3, pooling="mean+attention")
        self.assertEqual(len(three_cycles.temporal_blocks), 12)
        self.assertLess(sum(parameter.numel() for parameter in three_cycles.parameters()), 1_000_000)


class InnerEarlyStoppingTests(unittest.TestCase):
    def test_helper_uses_only_explicit_inner_subjects(self) -> None:
        dataset = make_dataset(("S1", "S2", "OUTER"))
        built_models: list[RecordingClassifier] = []
        progress_stream = io.StringIO()

        def factory() -> RecordingClassifier:
            model = RecordingClassifier()
            built_models.append(model)
            return model

        result = select_epoch_inner_only(
            factory,
            dataset,
            inner_train_subjects=("S1",),
            inner_validation_subjects=("S2",),
            max_epochs=2,
            patience=1,
            loss_config=RankingLossConfig(mode="ce_rank", lambda_rank=0.1),
            training_seed=3,
            device=torch.device("cpu"),
            progress=ProgressReporter(
                enabled=True,
                stream=progress_stream,
            ),
            progress_label="inner test",
        )
        self.assertEqual(result.inner_train_subjects, ("S1",))
        self.assertEqual(result.inner_validation_subjects, ("S2",))
        self.assertNotIn(99, built_models[0].seen_subject_values)
        self.assertTrue({1, 2}.issubset(built_models[0].seen_subject_values))
        self.assertGreaterEqual(result.best_epoch, 1)
        self.assertLessEqual(result.best_epoch, 2)
        progress_output = progress_stream.getvalue()
        self.assertIn("inner test", progress_output)
        self.assertIn("loss=", progress_output)
        self.assertIn("ce=", progress_output)
        self.assertIn("rank=", progress_output)
        self.assertIn("inner_top4=", progress_output)

    def test_fixed_epoch_fit_reports_training_components(self) -> None:
        dataset = make_dataset(("S1",))
        progress_stream = io.StringIO()
        result = fit_grouped_fixed_epochs(
            RecordingClassifier,
            dataset,
            train_subjects=("S1",),
            epochs=2,
            loss_config=RankingLossConfig(mode="ce_rank", lambda_rank=0.1),
            training_seed=4,
            device=torch.device("cpu"),
            progress=ProgressReporter(
                enabled=True,
                stream=progress_stream,
            ),
            progress_label="full-refit test",
        )
        self.assertEqual(len(result.history), 2)
        progress_output = progress_stream.getvalue()
        self.assertIn("full-refit test", progress_output)
        self.assertIn("loss=", progress_output)
        self.assertIn("ce=", progress_output)
        self.assertIn("rank=", progress_output)

    def test_helper_rejects_inner_subject_overlap(self) -> None:
        dataset = make_dataset(("S1", "S2"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_epoch_inner_only(
                RecordingClassifier,
                dataset,
                inner_train_subjects=("S1",),
                inner_validation_subjects=("S1",),
                max_epochs=1,
                patience=1,
                loss_config=RankingLossConfig(mode="ce"),
                training_seed=1,
                device=torch.device("cpu"),
            )


class RecordingClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(2 * 16, 2)
        self.seen_subject_values: set[int] = set()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = torch.round(x.detach().mean(dim=(1, 2, 3))).to(torch.int64).cpu().tolist()
        self.seen_subject_values.update(int(value) for value in values)
        return self.classifier(x.flatten(1))


if __name__ == "__main__":
    unittest.main()

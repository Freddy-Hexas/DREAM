from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from .progress import ProgressReporter


def trial_ids_to_video_offset(trial_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode the contest's 1..40 segment ids into video ids and offsets."""
    trial_ids = np.asarray(trial_ids, dtype=np.int64).reshape(-1)
    if np.any((trial_ids < 1) | (trial_ids > 40)):
        raise ValueError("contest training trial_ids must be in [1, 40]")
    neutral = trial_ids <= 20
    video_ids = np.where(neutral, (trial_ids - 1) // 5 + 1, (trial_ids - 21) // 5 + 5)
    offsets = np.where(neutral, (trial_ids - 1) % 5, (trial_ids - 21) % 5)
    return video_ids.astype(np.int64), offsets.astype(np.int64)


class SubjectVideoDataset(Dataset):
    """Raw clips indexed as eight videos with five offsets per subject.

    The dataset remains row based.  :class:`SubjectGroupBatchSampler` chooses
    one offset for each of a subject's eight videos and emits those eight rows
    as one training batch.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        subjects: np.ndarray,
        trial_ids: np.ndarray | None = None,
        *,
        video_ids: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
        expected_videos: int = 8,
        offsets_per_video: int = 5,
        positive_videos: int = 4,
        validate: bool = True,
    ) -> None:
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64).reshape(-1)
        self.subjects = np.asarray(subjects, dtype=str).reshape(-1)
        if self.x.ndim not in (3, 4):
            raise ValueError("x must have shape (rows, channels, time) or (rows, 1, channels, time)")
        if self.x.ndim == 4 and self.x.shape[1] != 1:
            raise ValueError("4D x must have a singleton EEGNet input dimension")
        n_rows = self.x.shape[0]
        if len(self.y) != n_rows or len(self.subjects) != n_rows:
            raise ValueError("x, y, and subjects must have equal row counts")
        if not np.isin(self.y, [0, 1]).all():
            raise ValueError("y must contain only binary labels")
        if (video_ids is None) != (offsets is None):
            raise ValueError("video_ids and offsets must be provided together")
        if video_ids is None:
            if trial_ids is None:
                raise ValueError("provide trial_ids or explicit video_ids and offsets")
            decoded_videos, decoded_offsets = trial_ids_to_video_offset(trial_ids)
            self.video_ids = decoded_videos
            self.offsets = decoded_offsets
        else:
            self.video_ids = np.asarray(video_ids, dtype=np.int64).reshape(-1)
            self.offsets = np.asarray(offsets, dtype=np.int64).reshape(-1)
        if len(self.video_ids) != n_rows or len(self.offsets) != n_rows:
            raise ValueError("video_ids and offsets must match x rows")
        if trial_ids is None:
            self.trial_ids = np.arange(n_rows, dtype=np.int64)
        else:
            self.trial_ids = np.asarray(trial_ids, dtype=np.int64).reshape(-1)
            if len(self.trial_ids) != n_rows:
                raise ValueError("trial_ids must match x rows")

        self.expected_videos = int(expected_videos)
        self.offsets_per_video = int(offsets_per_video)
        self.positive_videos = int(positive_videos)
        if self.expected_videos < 1 or self.offsets_per_video < 1:
            raise ValueError("expected group sizes must be positive")

        self._group_indices: dict[str, dict[int, np.ndarray]] = {}
        for subject in sorted(set(self.subjects.tolist())):
            subject_indices = np.where(self.subjects == subject)[0]
            per_video: dict[int, np.ndarray] = {}
            for video_id in sorted(set(self.video_ids[subject_indices].tolist())):
                per_video[int(video_id)] = subject_indices[self.video_ids[subject_indices] == video_id]
            self._group_indices[str(subject)] = per_video
        if validate:
            self.validate_groups()

    @property
    def subject_ids(self) -> tuple[str, ...]:
        return tuple(self._group_indices)

    def validate_groups(self) -> None:
        keys = np.asarray(
            [f"{subject}\0{video}\0{offset}" for subject, video, offset in zip(self.subjects, self.video_ids, self.offsets)],
            dtype=str,
        )
        if len(np.unique(keys)) != len(keys):
            raise ValueError("duplicate subject/video/offset rows")
        expected_offsets = set(range(self.offsets_per_video))
        for subject, per_video in self._group_indices.items():
            if len(per_video) != self.expected_videos:
                raise ValueError(f"{subject} has {len(per_video)} videos, expected {self.expected_videos}")
            video_labels: list[int] = []
            for video_id, indices in per_video.items():
                if len(indices) != self.offsets_per_video:
                    raise ValueError(
                        f"{subject} video {video_id} has {len(indices)} offsets, expected {self.offsets_per_video}"
                    )
                if set(self.offsets[indices].tolist()) != expected_offsets:
                    raise ValueError(f"{subject} video {video_id} does not contain offsets {sorted(expected_offsets)}")
                labels = np.unique(self.y[indices])
                if len(labels) != 1:
                    raise ValueError(f"{subject} video {video_id} has inconsistent labels across offsets")
                video_labels.append(int(labels[0]))
            if sum(video_labels) != self.positive_videos:
                raise ValueError(
                    f"{subject} has {sum(video_labels)} positive videos, expected {self.positive_videos}"
                )

    def indices_for_subjects(self, subjects: Sequence[str]) -> np.ndarray:
        requested = tuple(dict.fromkeys(str(subject) for subject in subjects))
        unknown = sorted(set(requested) - set(self.subject_ids))
        if unknown:
            raise ValueError(f"unknown subjects: {unknown}")
        if not requested:
            raise ValueError("at least one subject is required")
        return np.flatnonzero(np.isin(self.subjects, np.asarray(requested, dtype=str)))

    def video_indices(self, subject: str) -> dict[int, np.ndarray]:
        try:
            return self._group_indices[str(subject)]
        except KeyError as exc:
            raise ValueError(f"unknown subject: {subject}") from exc

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> dict[str, object]:
        sample = torch.from_numpy(self.x[idx])
        if sample.ndim == 2:
            sample = sample.unsqueeze(0)
        return {
            "x": sample,
            "y": torch.tensor(self.y[idx], dtype=torch.long),
            "subject": str(self.subjects[idx]),
            "video_id": int(self.video_ids[idx]),
            "offset": int(self.offsets[idx]),
            "row_index": int(idx),
        }


class SubjectGroupBatchSampler(Sampler[list[int]]):
    """Yield one eight-video, one-random-offset group for each subject."""

    def __init__(
        self,
        dataset: SubjectVideoDataset,
        *,
        subjects: Sequence[str] | None = None,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.subjects = tuple(dataset.subject_ids if subjects is None else dict.fromkeys(str(s) for s in subjects))
        dataset.indices_for_subjects(self.subjects)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.subjects)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        subject_order = np.arange(len(self.subjects))
        if self.shuffle:
            rng.shuffle(subject_order)
        for subject_position in subject_order:
            per_video = self.dataset.video_indices(self.subjects[int(subject_position)])
            batch = [int(rng.choice(per_video[video_id])) for video_id in sorted(per_video)]
            if self.shuffle:
                rng.shuffle(batch)
            yield batch


def make_subject_group_loader(
    dataset: SubjectVideoDataset,
    *,
    subjects: Sequence[str] | None = None,
    shuffle: bool = True,
    seed: int = 0,
) -> tuple[DataLoader, SubjectGroupBatchSampler]:
    sampler = SubjectGroupBatchSampler(dataset, subjects=subjects, shuffle=shuffle, seed=seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
    return loader, sampler


def raw_logit_margin(logits: torch.Tensor) -> torch.Tensor:
    """Return an unnormalized positive-vs-neutral score for ranking."""
    if logits.ndim == 1:
        return logits
    if logits.ndim != 2:
        raise ValueError(f"logits must be 1D or 2D, got {tuple(logits.shape)}")
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    raise ValueError("binary emotion ranking expects one logit or two class logits")


def pairwise_rank_loss(scores: torch.Tensor, labels: torch.Tensor, *, temperature: float = 1.0) -> torch.Tensor:
    """All-pair user-wise logistic ranking loss on raw model scores."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = scores.reshape(-1)
    labels = labels.to(device=scores.device).reshape(-1)
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal lengths")
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("ranking groups must contain both positive and neutral videos")
    differences = (negative[:, None] - positive[None, :]) / float(temperature)
    return F.softplus(differences).mean()


LossMode = Literal["ce", "rank", "ce_rank"]


@dataclass(frozen=True)
class RankingLossConfig:
    mode: LossMode = "ce_rank"
    lambda_rank: float = 0.25
    temperature: float = 1.0
    rank_start_epoch: int = 1
    rank_start_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"ce", "rank", "ce_rank"}:
            raise ValueError("mode must be ce, rank, or ce_rank")
        if self.lambda_rank < 0:
            raise ValueError("lambda_rank must be non-negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.rank_start_epoch < 1:
            raise ValueError("rank_start_epoch must be >= 1")
        if self.rank_start_fraction is not None and not (0.0 <= self.rank_start_fraction < 1.0):
            raise ValueError("rank_start_fraction must lie in [0, 1)")

    def rank_is_active(self, epoch: int, total_epochs: int) -> bool:
        if self.mode == "rank":
            return True
        if self.mode != "ce_rank":
            return False
        start_epoch = self.rank_start_epoch
        if self.rank_start_fraction is not None:
            # 0.7 and 0.8 enable ranking for the final 30% and 20%.
            start_epoch = max(start_epoch, math.floor(total_epochs * self.rank_start_fraction) + 1)
        return epoch >= start_epoch


@dataclass
class UserwiseLoss:
    total: torch.Tensor
    ce: torch.Tensor
    rank: torch.Tensor
    rank_active: bool


def _classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 2 and logits.shape[1] == 2:
        return F.cross_entropy(logits, labels.long())
    scores = raw_logit_margin(logits)
    return F.binary_cross_entropy_with_logits(scores, labels.to(dtype=scores.dtype))


def userwise_objective(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    config: RankingLossConfig,
    epoch: int,
    total_epochs: int,
) -> UserwiseLoss:
    """Compute CE, rank-only, or CE+rank for one subject group."""
    labels = labels.to(device=logits.device)
    zero = logits.sum() * 0.0
    ce = _classification_loss(logits, labels) if config.mode in {"ce", "ce_rank"} else zero
    rank_active = config.rank_is_active(epoch, total_epochs)
    rank = (
        pairwise_rank_loss(raw_logit_margin(logits), labels, temperature=config.temperature)
        if rank_active
        else zero
    )
    if config.mode == "ce":
        total = ce
    elif config.mode == "rank":
        total = rank
    else:
        total = ce + float(config.lambda_rank) * rank
    return UserwiseLoss(total=total, ce=ce, rank=rank, rank_active=rank_active)


def train_grouped_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    config: RankingLossConfig,
    epoch: int,
    total_epochs: int,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_values: list[float] = []
    ce_values: list[float] = []
    rank_values: list[float] = []
    for batch in loader:
        xb = batch["x"].to(device, non_blocking=True)
        yb = batch["y"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = userwise_objective(model(xb), yb, config=config, epoch=epoch, total_epochs=total_epochs)
        loss.total.backward()
        optimizer.step()
        total_values.append(float(loss.total.detach().cpu()))
        ce_values.append(float(loss.ce.detach().cpu()))
        rank_values.append(float(loss.rank.detach().cpu()))
    if not total_values:
        raise ValueError("group loader produced no batches")
    return {
        "loss": float(np.mean(total_values)),
        "ce_loss": float(np.mean(ce_values)),
        "rank_loss": float(np.mean(rank_values)),
    }


def _epoch_progress_detail(
    metrics: dict[str, float],
    *,
    inner_top4: float | None = None,
    best_top4: float | None = None,
) -> str:
    detail = (
        f"loss={metrics['loss']:.4f} "
        f"ce={metrics['ce_loss']:.4f} "
        f"rank={metrics['rank_loss']:.4f}"
    )
    if inner_top4 is not None:
        detail += f" inner_top4={inner_top4:.4f}"
    if best_top4 is not None:
        detail += f" best_top4={best_top4:.4f}"
    return detail


@torch.no_grad()
def predict_dataset_scores(
    model: nn.Module,
    dataset: SubjectVideoDataset,
    indices: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    parts: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        block = torch.from_numpy(dataset.x[indices[start : start + batch_size]]).to(device)
        if block.ndim == 3:
            block = block.unsqueeze(1)
        parts.append(raw_logit_margin(model(block)).detach().cpu().numpy())
    if not parts:
        raise ValueError("cannot predict an empty index set")
    return np.concatenate(parts).astype(np.float32)


@torch.no_grad()
def evaluate_single_offset_top4(
    model: nn.Module,
    dataset: SubjectVideoDataset,
    subjects: Sequence[str],
    *,
    device: torch.device,
    topk: int = 4,
    batch_size: int = 256,
) -> dict[str, object]:
    """Evaluate five separate eight-trial proxies without offset averaging."""
    selected_subjects = tuple(dict.fromkeys(str(s) for s in subjects))
    indices = dataset.indices_for_subjects(selected_subjects)
    scores = predict_dataset_scores(model, dataset, indices, device=device, batch_size=batch_size)
    score_by_row = {int(row): float(score) for row, score in zip(indices, scores)}
    per_offset: list[float] = []
    for offset in range(dataset.offsets_per_video):
        correct = 0
        total = 0
        for subject in selected_subjects:
            subject_rows = indices[(dataset.subjects[indices] == subject) & (dataset.offsets[indices] == offset)]
            if len(subject_rows) != dataset.expected_videos:
                raise ValueError(
                    f"{subject} offset {offset} has {len(subject_rows)} trials, expected {dataset.expected_videos}"
                )
            local_scores = np.asarray([score_by_row[int(row)] for row in subject_rows], dtype=np.float32)
            # Deterministic trial/video id tie breaking.
            order = np.lexsort((dataset.video_ids[subject_rows], -local_scores))
            pred = np.zeros(len(subject_rows), dtype=np.int64)
            pred[order[:topk]] = 1
            correct += int((pred == dataset.y[subject_rows]).sum())
            total += len(subject_rows)
        per_offset.append(correct / max(total, 1))
    return {
        "mean_accuracy": float(np.mean(per_offset)),
        "min_accuracy": float(np.min(per_offset)),
        "per_offset_accuracy": per_offset,
    }


@dataclass
class InnerEpochSelection:
    best_epoch: int
    best_score: float
    epochs_ran: int
    history: list[dict[str, float]]
    inner_train_subjects: tuple[str, ...]
    inner_validation_subjects: tuple[str, ...]


def _validated_inner_subjects(
    dataset: SubjectVideoDataset,
    inner_train_subjects: Sequence[str],
    inner_validation_subjects: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    train_subjects = tuple(dict.fromkeys(str(s) for s in inner_train_subjects))
    validation_subjects = tuple(dict.fromkeys(str(s) for s in inner_validation_subjects))
    if not train_subjects or not validation_subjects:
        raise ValueError("inner train and validation subjects must both be non-empty")
    overlap = sorted(set(train_subjects) & set(validation_subjects))
    if overlap:
        raise ValueError(f"inner train/validation subject overlap: {overlap}")
    dataset.indices_for_subjects(train_subjects)
    dataset.indices_for_subjects(validation_subjects)
    return train_subjects, validation_subjects


def select_epoch_inner_only(
    model_factory: Callable[[], nn.Module],
    outer_train_dataset: SubjectVideoDataset,
    *,
    inner_train_subjects: Sequence[str],
    inner_validation_subjects: Sequence[str],
    max_epochs: int,
    patience: int,
    loss_config: RankingLossConfig,
    training_seed: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    min_delta: float = 0.0,
    device: torch.device | None = None,
    progress: ProgressReporter | None = None,
    progress_label: str = "inner epoch selection",
) -> InnerEpochSelection:
    """Select a fixed epoch horizon using explicitly named inner subjects.

    The API intentionally has no outer-validation arrays or labels.  Extra
    subjects present in ``outer_train_dataset`` are ignored unless explicitly
    listed in one of the two inner subject sets.
    """
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    train_subjects, validation_subjects = _validated_inner_subjects(
        outer_train_dataset, inner_train_subjects, inner_validation_subjects
    )
    torch.manual_seed(int(training_seed))
    torch.cuda.manual_seed_all(int(training_seed))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader, sampler = make_subject_group_loader(
        outer_train_dataset,
        subjects=train_subjects,
        shuffle=True,
        seed=training_seed,
    )

    best_epoch = 1
    best_score = -math.inf
    stale = 0
    history: list[dict[str, float]] = []
    task_context = (
        progress.task(progress_label, max_epochs, unit="epochs")
        if progress is not None
        else nullcontext(None)
    )
    with task_context as progress_task:
        for epoch in range(1, max_epochs + 1):
            sampler.set_epoch(epoch - 1)
            train_metrics = train_grouped_epoch(
                model,
                loader,
                optimizer,
                config=loss_config,
                epoch=epoch,
                total_epochs=max_epochs,
                device=device,
            )
            validation_metrics = evaluate_single_offset_top4(
                model,
                outer_train_dataset,
                validation_subjects,
                device=device,
            )
            score = float(validation_metrics["mean_accuracy"])
            history.append(
                {
                    "epoch": float(epoch),
                    **train_metrics,
                    "inner_validation_top4_mean": score,
                    "inner_validation_top4_min": float(validation_metrics["min_accuracy"]),
                }
            )
            if score > best_score + float(min_delta):
                best_score = score
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if progress_task is not None:
                progress_task.update(
                    epoch,
                    detail=_epoch_progress_detail(
                        train_metrics,
                        inner_top4=score,
                        best_top4=best_score,
                    ),
                )
            if stale >= patience:
                break
    return InnerEpochSelection(
        best_epoch=best_epoch,
        best_score=best_score,
        epochs_ran=len(history),
        history=history,
        inner_train_subjects=train_subjects,
        inner_validation_subjects=validation_subjects,
    )


@dataclass
class FixedEpochFit:
    model: nn.Module
    history: list[dict[str, float]]


def fit_grouped_fixed_epochs(
    model_factory: Callable[[], nn.Module],
    outer_train_dataset: SubjectVideoDataset,
    *,
    train_subjects: Sequence[str],
    epochs: int,
    loss_config: RankingLossConfig,
    training_seed: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    device: torch.device | None = None,
    progress: ProgressReporter | None = None,
    progress_label: str = "fixed epoch fit",
) -> FixedEpochFit:
    """Refit on frozen outer-train subjects for a preselected epoch count."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    selected_subjects = tuple(dict.fromkeys(str(s) for s in train_subjects))
    outer_train_dataset.indices_for_subjects(selected_subjects)
    torch.manual_seed(int(training_seed))
    torch.cuda.manual_seed_all(int(training_seed))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader, sampler = make_subject_group_loader(
        outer_train_dataset,
        subjects=selected_subjects,
        shuffle=True,
        seed=training_seed,
    )
    history: list[dict[str, float]] = []
    task_context = (
        progress.task(progress_label, epochs, unit="epochs")
        if progress is not None
        else nullcontext(None)
    )
    with task_context as progress_task:
        for epoch in range(1, epochs + 1):
            sampler.set_epoch(epoch - 1)
            train_metrics = train_grouped_epoch(
                model,
                loader,
                optimizer,
                config=loss_config,
                epoch=epoch,
                total_epochs=epochs,
                device=device,
            )
            history.append({"epoch": float(epoch), **train_metrics})
            if progress_task is not None:
                progress_task.update(
                    epoch,
                    detail=_epoch_progress_detail(train_metrics),
                )
    return FixedEpochFit(model=model, history=history)

from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from scipy.signal import resample_poly

from .alignment import align_proxy_trials, align_public_trials
from .experiment_outputs import prepare_experiment_dir, source_commit_sha, write_strict_experiment_outputs
from .nested_cv import (
    InferenceView,
    InnerFitResult,
    LabeledView,
    NestedCVResult,
    canonical_config,
    derive_training_seed,
    run_strict_nested_cv,
    select_full_refit_recipe,
)
from .neural_training import (
    RankingLossConfig,
    SubjectVideoDataset,
    fit_grouped_fixed_epochs,
    predict_dataset_scores,
    raw_logit_margin,
    select_epoch_inner_only,
)
from .prediction_artifacts import (
    load_strict_prediction_artifact,
    make_artifact_metadata,
    validate_artifact_against_manifest,
)
from .pretraining import (
    PretrainedInitialization,
    initialization_metadata,
    validate_initialization_for_candidates,
)
from .progress import ProgressReporter
from .splits import SplitManifestBundle, validate_split_manifest_bundle
from .strict_reporting import summarize_repeated_strict_oof
from .topk_metrics import public_matched_metrics, video_and_offset
from .torch_models import EEGNet, SpatialTCN


ALLOWED_BACKBONES = ("eegnet", "spatialtcn")
ALLOWED_EA_MODES = ("none", "ea-8", "ea-40")
ALLOWED_SAMPLING_RATES = (100, 125, 250)
ALLOWED_LOSS_MODES = ("ce", "rank", "ce_rank")
ALLOWED_LAMBDAS = (0.0, 0.1, 0.25, 0.5, 1.0)
ALLOWED_TEMPERATURES = (0.5, 1.0, 2.0)
ALLOWED_RANK_STARTS = ("epoch1", "late0.7", "late0.8")
SPATIAL_DILATION_CYCLE = (1, 2, 4, 8)
EXPERIMENT_VERSION = "strict-neural-v2"


@dataclass(frozen=True)
class StrictNeuralData:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    trial_ids: np.ndarray
    public_x: np.ndarray
    public_subjects: np.ndarray
    public_trial_ids: np.ndarray

    def validate(self) -> None:
        n = len(self.x)
        if not (n == len(self.y) == len(self.subjects) == len(self.trial_ids)):
            raise ValueError("training arrays have inconsistent lengths")
        SubjectVideoDataset(self.x, self.y, self.subjects, self.trial_ids)
        if not (len(self.public_x) == len(self.public_subjects) == len(self.public_trial_ids)):
            raise ValueError("public arrays have inconsistent lengths")
        if len(self.public_x) != 80:
            raise ValueError("competition public inference requires 80 rows")


@dataclass
class StrictNeuralResult:
    nested_result: NestedCVResult
    artifact: dict[str, np.ndarray]
    summary: dict[str, Any]
    fold_rows: list[dict[str, Any]]
    subject_rows: list[dict[str, Any]]
    public_recipe: dict[str, Any]
    output_paths: dict[str, Path] | None


class NeuralBackend(Protocol):
    def fit_inner(self, config: Mapping[str, Any], train: LabeledView, val: LabeledView, seed: int) -> InnerFitResult: ...
    def fit_outer(self, config: Mapping[str, Any], train: LabeledView, epochs: int | None, seed: int) -> Any: ...
    def predict(self, model: Any, view: InferenceView) -> np.ndarray: ...
    def predict_public(self, model: Any, view: InferenceView) -> np.ndarray: ...


def _as_tuple(values: Sequence[Any], allowed: Sequence[Any], name: str) -> tuple[Any, ...]:
    result = tuple(values)
    if not result or any(value not in allowed for value in result):
        raise ValueError(f"{name} must be a non-empty subset of {list(allowed)}")
    return result


def build_neural_candidates(
    *,
    backbones: Sequence[str] = ("eegnet",),
    ea_modes: Sequence[str] = ("none",),
    sampling_rates: Sequence[int] = (250,),
    loss_modes: Sequence[str] = ("ce",),
    lambda_ranks: Sequence[float] = ALLOWED_LAMBDAS,
    temperatures: Sequence[float] = ALLOWED_TEMPERATURES,
    rank_starts: Sequence[str] = ALLOWED_RANK_STARTS,
    ea_shrinkages: Sequence[float] = (0.05,),
    ea_trace_normalizations: Sequence[bool] = (True,),
    eigenvalue_floor: float = 1e-6,
    eegnet_dropouts: Sequence[float] = (0.35,),
    spatial_hidden_channels: Sequence[int] = (32, 48, 64),
    spatial_blocks: Sequence[int] = (2, 3),
    spatial_dropouts: Sequence[float] = (0.3, 0.4, 0.5),
    spatial_poolings: Sequence[str] = ("mean", "attention", "mean+attention"),
) -> list[dict[str, Any]]:
    backbones = _as_tuple(backbones, ALLOWED_BACKBONES, "backbones")
    ea_modes = _as_tuple(ea_modes, ALLOWED_EA_MODES, "ea_modes")
    sampling_rates = _as_tuple(sampling_rates, ALLOWED_SAMPLING_RATES, "sampling_rates")
    loss_modes = _as_tuple(loss_modes, ALLOWED_LOSS_MODES, "loss_modes")
    lambda_ranks = _as_tuple(tuple(float(v) for v in lambda_ranks), ALLOWED_LAMBDAS, "lambda_ranks")
    temperatures = _as_tuple(tuple(float(v) for v in temperatures), ALLOWED_TEMPERATURES, "temperatures")
    rank_starts = _as_tuple(rank_starts, ALLOWED_RANK_STARTS, "rank_starts")
    if eigenvalue_floor <= 0 or any(not 0 <= float(v) <= 1 for v in ea_shrinkages):
        raise ValueError("invalid EA shrinkage or eigenvalue floor")

    architectures: list[dict[str, Any]] = []
    for backbone in backbones:
        if backbone == "eegnet":
            architectures.extend({"backbone": backbone, "dropout": float(drop)} for drop in eegnet_dropouts)
        else:
            for hidden in spatial_hidden_channels:
                for blocks in spatial_blocks:
                    for dropout in spatial_dropouts:
                        for pooling in spatial_poolings:
                            if int(hidden) not in {32, 48, 64} or int(blocks) not in {2, 3}:
                                raise ValueError("SpatialTCN hidden/blocks are outside the controlled grid")
                            architectures.append(
                                {
                                    "backbone": backbone,
                                    "hidden_channels": int(hidden),
                                    "blocks": int(blocks),
                                    "dropout": float(dropout),
                                    "pooling": str(pooling),
                                    "dilation_cycle": list(SPATIAL_DILATION_CYCLE),
                                    "active_dilations": list(SPATIAL_DILATION_CYCLE) * int(blocks),
                                    "blocks_semantics": "complete_dilation_cycles",
                                }
                            )
    losses: list[dict[str, Any]] = []
    for mode in loss_modes:
        if mode == "ce":
            losses.append({"loss_mode": mode, "lambda_rank": 0.0, "temperature": 1.0, "rank_start": "epoch1"})
        elif mode == "rank":
            losses.extend(
                {"loss_mode": mode, "lambda_rank": 1.0, "temperature": temp, "rank_start": "epoch1"}
                for temp in temperatures
            )
        else:
            for lam in lambda_ranks:
                starts = ("epoch1",) if lam == 0 else rank_starts
                temps = (1.0,) if lam == 0 else temperatures
                losses.extend(
                    {"loss_mode": mode, "lambda_rank": lam, "temperature": temp, "rank_start": start}
                    for temp in temps for start in starts
                )
    candidates: list[dict[str, Any]] = []
    for architecture in architectures:
        for ea_mode in ea_modes:
            ea_options = [(0.0, True)] if ea_mode == "none" else [
                (float(shrink), bool(trace)) for shrink in ea_shrinkages for trace in ea_trace_normalizations
            ]
            for shrinkage, trace_normalize in ea_options:
                for sampling_rate in sampling_rates:
                    for loss in losses:
                        candidates.append(
                            {
                                **architecture,
                                "ea_mode": ea_mode,
                                "ea_shrinkage": shrinkage,
                                "ea_trace_normalize": trace_normalize,
                                "eigenvalue_floor": float(eigenvalue_floor),
                                "sampling_rate": int(sampling_rate),
                                **loss,
                            }
                        )
    return candidates


def _loss_config(config: Mapping[str, Any]) -> RankingLossConfig:
    start = str(config["rank_start"])
    fraction = None if start == "epoch1" else float(start.replace("late", ""))
    return RankingLossConfig(
        mode=str(config["loss_mode"]),  # type: ignore[arg-type]
        lambda_rank=float(config["lambda_rank"]),
        temperature=float(config["temperature"]),
        rank_start_fraction=fraction,
    )


def _model_factory(
    config: Mapping[str, Any],
    initialization: PretrainedInitialization | None = None,
):
    fs = int(config["sampling_rate"])
    if config["backbone"] == "eegnet":
        build = lambda: EEGNet(n_samples=fs * 10, dropout=float(config["dropout"]))
    else:
        build = lambda: SpatialTCN(
            hidden_channels=int(config["hidden_channels"]),
            blocks=int(config["blocks"]),
            dropout=float(config["dropout"]),
            pooling=str(config["pooling"]),
        )

    def factory() -> torch.nn.Module:
        model = build()
        if initialization is not None:
            # load_state_dict copies tensors into a fresh model. Every inner,
            # outer, and full-refit fit therefore starts from the exact same
            # immutable source-only checkpoint rather than a previous fold.
            model.load_state_dict(initialization.state_dict, strict=True)
        return model

    return factory


def _resample_and_normalize(x: np.ndarray, sampling_rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if sampling_rate != 250:
        divisor = math.gcd(250, sampling_rate)
        x = resample_poly(x, sampling_rate // divisor, 250 // divisor, axis=-1).astype(np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32)


def _preprocess_proxy(x: np.ndarray, subjects: np.ndarray, trial_ids: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    aligned = align_proxy_trials(
        x, subjects, trial_ids,
        mode=str(config["ea_mode"]),
        shrinkage=float(config["ea_shrinkage"]),
        trace_normalize=bool(config["ea_trace_normalize"]),
        eigenvalue_floor=float(config["eigenvalue_floor"]),
    )
    return _resample_and_normalize(aligned, int(config["sampling_rate"]))


@dataclass
class _TorchBundle:
    model: torch.nn.Module
    config: dict[str, Any]


class TorchNeuralBackend:
    def __init__(
        self,
        data: StrictNeuralData,
        *,
        max_epochs: int = 60,
        patience: int = 12,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        allow_transductive_subject_stats: bool = False,
        device: torch.device | None = None,
        cache_entries: int = 2,
        progress: ProgressReporter | None = None,
        initialization: PretrainedInitialization | None = None,
    ) -> None:
        self.data = data
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.allow_transductive_subject_stats = bool(allow_transductive_subject_stats)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_entries = max(1, int(cache_entries))
        self.progress = progress
        self.initialization = initialization
        self._fit_phase = "outer"
        self._inner_fit_count = 0
        self._outer_fit_count = 0
        self._full_refit_count = 0
        self._proxy_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def set_fit_phase(self, phase: str) -> None:
        if phase not in {"outer", "full-refit"}:
            raise ValueError("fit phase must be outer or full-refit")
        self._fit_phase = phase

    @staticmethod
    def _progress_config(config: Mapping[str, Any]) -> str:
        return "/".join(
            (
                str(config["backbone"]),
                str(config["ea_mode"]),
                str(config["loss_mode"]),
            )
        )

    def _cached_proxy(self, config: Mapping[str, Any]) -> np.ndarray:
        key = json.dumps(
            {name: config[name] for name in ("ea_mode", "ea_shrinkage", "ea_trace_normalize", "eigenvalue_floor", "sampling_rate")},
            sort_keys=True,
        )
        if key not in self._proxy_cache:
            self._proxy_cache[key] = _preprocess_proxy(
                self.data.x, self.data.subjects, self.data.trial_ids, config
            )
            while len(self._proxy_cache) > self.cache_entries:
                self._proxy_cache.popitem(last=False)
        self._proxy_cache.move_to_end(key)
        return self._proxy_cache[key]

    def _dataset(self, indices: np.ndarray, config: Mapping[str, Any]) -> SubjectVideoDataset:
        x = self._cached_proxy(config)[indices]
        return SubjectVideoDataset(x, self.data.y[indices], self.data.subjects[indices], self.data.trial_ids[indices])

    def fit_inner(self, config: Mapping[str, Any], train: LabeledView, val: LabeledView, seed: int) -> InnerFitResult:
        self._inner_fit_count += 1
        fit_label = f"inner fit {self._inner_fit_count} {self._progress_config(config)}"
        indices = np.concatenate([train.row_indices, val.row_indices]).astype(np.int64)
        dataset = self._dataset(indices, config)
        train_subjects = tuple(sorted(set(train.subjects.tolist())))
        val_subjects = tuple(sorted(set(val.subjects.tolist())))
        factory = _model_factory(config, self.initialization)
        selection = select_epoch_inner_only(
            factory, dataset,
            inner_train_subjects=train_subjects,
            inner_validation_subjects=val_subjects,
            max_epochs=self.max_epochs,
            patience=self.patience,
            loss_config=_loss_config(config),
            training_seed=seed,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            progress=self.progress,
            progress_label=f"{fit_label}: epoch selection",
        )
        fit = fit_grouped_fixed_epochs(
            factory, dataset,
            train_subjects=train_subjects,
            epochs=selection.best_epoch,
            loss_config=_loss_config(config),
            training_seed=seed + 1,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            progress=self.progress,
            progress_label=f"{fit_label}: fixed refit",
        )
        val_indices = dataset.indices_for_subjects(val_subjects)
        scores = predict_dataset_scores(fit.model, dataset, val_indices, device=self.device)
        return InnerFitResult(
            scores=scores,
            best_epoch=selection.best_epoch,
            metadata={"best_inner_top4_mean": selection.best_score, "epochs_ran": selection.epochs_ran},
        )

    def fit_outer(self, config: Mapping[str, Any], train: LabeledView, epochs: int | None, seed: int) -> tuple[_TorchBundle, dict[str, Any]]:
        if epochs is None or epochs < 1:
            raise ValueError("outer fit requires an inner-selected positive epoch count")
        if self._fit_phase == "full-refit":
            self._full_refit_count += 1
            fit_number = self._full_refit_count
        else:
            self._outer_fit_count += 1
            fit_number = self._outer_fit_count
        fit_label = f"{self._fit_phase} fit {fit_number} {self._progress_config(config)}"
        dataset = self._dataset(train.row_indices, config)
        fit = fit_grouped_fixed_epochs(
            _model_factory(config, self.initialization), dataset,
            train_subjects=tuple(sorted(set(train.subjects.tolist()))),
            epochs=int(epochs),
            loss_config=_loss_config(config),
            training_seed=seed,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            progress=self.progress,
            progress_label=fit_label,
        )
        return _TorchBundle(fit.model, dict(config)), {"fixed_epochs": int(epochs)}

    @torch.no_grad()
    def _predict_x(self, model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
        model.eval()
        parts: list[np.ndarray] = []
        for start in range(0, len(x), 256):
            block = torch.from_numpy(x[start : start + 256]).to(self.device)
            if block.ndim == 3:
                block = block.unsqueeze(1)
            parts.append(raw_logit_margin(model(block)).cpu().numpy())
        return np.concatenate(parts).astype(np.float32)

    def predict(self, bundle: _TorchBundle, view: InferenceView) -> np.ndarray:
        return self._predict_x(bundle.model, self._cached_proxy(bundle.config)[view.row_indices])

    def predict_public(self, bundle: _TorchBundle, view: InferenceView) -> np.ndarray:
        config = bundle.config
        x = self.data.public_x
        if config["ea_mode"] != "none":
            x = align_public_trials(
                x, self.data.public_subjects,
                allow_transductive_subject_stats=self.allow_transductive_subject_stats,
                shrinkage=float(config["ea_shrinkage"]),
                trace_normalize=bool(config["ea_trace_normalize"]),
                eigenvalue_floor=float(config["eigenvalue_floor"]),
            )
        x = _resample_and_normalize(x, int(config["sampling_rate"]))
        return self._predict_x(bundle.model, x)


def _selection_metric(y: np.ndarray, scores: np.ndarray, subjects: np.ndarray, trial_ids: np.ndarray) -> float:
    return float(public_matched_metrics(y, scores, subjects, trial_ids)["accuracy_mean"])


def _artifact_key(data: Mapping[str, Any], index: int) -> tuple[int, int, int, str, int]:
    return (
        int(np.asarray(data["split_seed"])[index]),
        int(np.asarray(data["training_seed"])[index]),
        int(np.asarray(data["strict_oof_offsets"])[index]),
        str(np.asarray(data["strict_oof_subjects"])[index]),
        int(np.asarray(data["strict_oof_trial_ids"])[index]),
    )


def align_baseline_scores(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> np.ndarray:
    baseline_map = {
        _artifact_key(baseline, index): float(np.asarray(baseline["strict_oof_scores"])[index])
        for index in range(len(np.asarray(baseline["strict_oof_scores"])))
    }
    current_keys = [_artifact_key(current, index) for index in range(len(np.asarray(current["strict_oof_scores"])))]
    if set(current_keys) != set(baseline_map):
        raise ValueError("baseline artifact rows do not exactly match split/training/offset/subject/video keys")
    return np.asarray([baseline_map[key] for key in current_keys], dtype=np.float32)


def run_strict_neural_experiment(
    *,
    data: StrictNeuralData,
    bundle: SplitManifestBundle,
    candidates: Sequence[Mapping[str, Any]],
    backend: NeuralBackend | None = None,
    experiment_id: str | None = None,
    strict_root: Path | None = None,
    baseline_artifact: Mapping[str, Any] | Path | None = None,
    allow_transductive_subject_stats: bool = False,
    max_epochs: int = 60,
    patience: int = 12,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    bootstrap_iterations: int = 10_000,
    show_progress: bool = True,
    progress_reporter: ProgressReporter | None = None,
    overwrite: bool = False,
    initialization: PretrainedInitialization | None = None,
) -> StrictNeuralResult:
    data.validate()
    validate_split_manifest_bundle(bundle)
    if set(data.subjects.tolist()) != set(bundle.subjects):
        raise ValueError("data subjects do not match the split bundle")
    if not candidates:
        raise ValueError("at least one neural candidate is required")
    if backend is not None and initialization is not None:
        raise ValueError("initialization cannot be combined with a caller-supplied neural backend")
    if isinstance(backend, TorchNeuralBackend) and backend.initialization is not None:
        initialization = backend.initialization
    if initialization is not None:
        validate_initialization_for_candidates(initialization, candidates)
    # Validate comparison data before reserving an output directory or fitting any
    # model. In particular, Path("") becomes "."; report that mistake here rather
    # than after a complete nested-CV run.
    resolved_baseline: dict[str, Any] | None = None
    if baseline_artifact is not None:
        if isinstance(baseline_artifact, (str, Path)):
            baseline_path = Path(baseline_artifact).expanduser().resolve()
            if baseline_path.is_dir():
                raise IsADirectoryError(
                    "baseline artifact must be an .npz file, but is a directory: "
                    f"{baseline_path}. Check that the shell variable passed to "
                    "--baseline-artifact is exported and non-empty."
                )
            if not baseline_path.is_file():
                raise FileNotFoundError(f"baseline artifact does not exist: {baseline_path}")
            resolved_baseline = load_strict_prediction_artifact(baseline_path, manifest=bundle)
        else:
            resolved_baseline = dict(baseline_artifact)
            validate_artifact_against_manifest(resolved_baseline, bundle)
    experiment_dir = None
    if experiment_id is not None:
        experiment_dir = prepare_experiment_dir(
            experiment_id,
            strict_root=strict_root,
            allow_existing_empty=True,
            overwrite=overwrite,
        )
    progress = progress_reporter or ProgressReporter(enabled=show_progress)
    if backend is None:
        backend = TorchNeuralBackend(
            data,
            max_epochs=max_epochs,
            patience=patience,
            lr=lr,
            weight_decay=weight_decay,
            allow_transductive_subject_stats=allow_transductive_subject_stats,
            progress=progress,
            initialization=initialization,
        )
    elif isinstance(backend, TorchNeuralBackend):
        backend.progress = progress
    if isinstance(backend, TorchNeuralBackend):
        backend.set_fit_phase("outer")
    manifest_payload = bundle.to_dict()
    run_results: list[NestedCVResult] = []
    for manifest in bundle.manifests:
        run_results.append(
            run_strict_nested_cv(
                x=data.x, y=data.y, subjects=data.subjects, trial_ids=data.trial_ids,
                manifest=manifest_payload,
                split_seed=manifest.split_seed,
                training_seed=manifest.training_seed,
                candidates=candidates,
                fit_inner=backend.fit_inner,
                fit_outer=backend.fit_outer,
                predict=backend.predict,
                selection_metric=_selection_metric,
                progress=progress,
                progress_label=(
                    f"neural nested CV split={manifest.split_seed} "
                    f"training={manifest.training_seed}"
                ),
            )
        )
    all_folds = [fold for result in run_results for fold in result.fold_results]
    combined = NestedCVResult(all_folds)
    recipe, fixed_epochs, frequency = select_full_refit_recipe(combined)
    if fixed_epochs is None:
        raise ValueError("nested neural selection did not produce a frozen epoch recipe")
    if recipe["ea_mode"] != "none" and not allow_transductive_subject_stats:
        raise PermissionError(
            "The nested-frequency public recipe uses subject-level EA; rerun with "
            "--allow-transductive-subject-stats to use each public user's eight unlabeled trials"
        )

    full_train = LabeledView(
        x=data.x, y=data.y, subjects=data.subjects, trial_ids=data.trial_ids,
        row_indices=np.arange(len(data.x), dtype=np.int64),
    )
    public_view = InferenceView(
        x=data.public_x, subjects=data.public_subjects, trial_ids=data.public_trial_ids,
        row_indices=np.arange(len(data.public_x), dtype=np.int64),
    )
    public_parts: list[np.ndarray] = []
    if isinstance(backend, TorchNeuralBackend):
        backend.set_fit_phase("full-refit")
    for training_seed in bundle.training_seeds:
        seed = derive_training_seed(
            training_seed, split_seed=0, outer_fold_id=0, config=recipe
        )
        fitted = backend.fit_outer(recipe, full_train, fixed_epochs, seed)
        model = fitted[0] if isinstance(fitted, tuple) else fitted
        public_parts.append(np.asarray(backend.predict_public(model, public_view), dtype=np.float32))
    public_scores = np.mean(np.vstack(public_parts), axis=0).astype(np.float32)

    videos, offsets = video_and_offset(data.trial_ids)
    strict_parts: dict[str, list[np.ndarray]] = {name: [] for name in (
        "scores", "subjects", "videos", "source", "offsets", "labels", "outer", "split", "training"
    )}
    stacking: dict[str, list[np.ndarray]] = {name: [] for name in (
        "scores", "subjects", "videos", "source", "offsets", "labels", "outer", "inner", "split", "training"
    )}
    fold_rows: list[dict[str, Any]] = []
    for result in run_results:
        run_scores = np.full(len(data.y), np.nan, dtype=np.float32)
        run_outer = np.zeros(len(data.y), dtype=np.int64)
        for fold in result.fold_results:
            idx = fold.outer_val_indices
            run_scores[idx] = fold.outer_scores
            run_outer[idx] = fold.outer_fold_id
            fold_metrics = public_matched_metrics(data.y[idx], fold.outer_scores, data.subjects[idx], data.trial_ids[idx])
            fold_rows.append({
                "split_seed": fold.split_seed,
                "training_seed": fold.training_seed,
                "outer_fold_id": fold.outer_fold_id,
                "selection_score": fold.selection_score,
                "fixed_epochs": fold.fixed_epochs,
                "selected_config": canonical_config(fold.selected_config),
                **fold_metrics["primary"],
                "rank4_rank5_margin_mean": fold_metrics["rank4_rank5_margin_mean"],
                "correctly_ordered_pairs": fold_metrics["correctly_ordered_pairs"],
                "pair_order_accuracy": fold_metrics["pair_order_accuracy"],
            })
            inner_idx = fold.inner_oof_indices
            stacking["scores"].append(fold.inner_oof_scores)
            stacking["subjects"].append(data.subjects[inner_idx])
            stacking["videos"].append(videos[inner_idx])
            stacking["source"].append(data.trial_ids[inner_idx])
            stacking["offsets"].append(offsets[inner_idx])
            stacking["labels"].append(data.y[inner_idx])
            stacking["outer"].append(np.full(len(inner_idx), fold.outer_fold_id, dtype=np.int64))
            stacking["inner"].append(fold.inner_fold_ids)
            stacking["split"].append(np.full(len(inner_idx), fold.split_seed, dtype=np.int64))
            stacking["training"].append(np.full(len(inner_idx), fold.training_seed, dtype=np.int64))
        if np.any(~np.isfinite(run_scores)) or np.any(run_outer < 1):
            raise RuntimeError("incomplete strict neural OOF assembly")
        for name, value in (
            ("scores", run_scores), ("subjects", data.subjects), ("videos", videos),
            ("source", data.trial_ids), ("offsets", offsets), ("labels", data.y),
            ("outer", run_outer),
            ("split", np.full(len(data.y), result.fold_results[0].split_seed, dtype=np.int64)),
            ("training", np.full(len(data.y), result.fold_results[0].training_seed, dtype=np.int64)),
        ):
            strict_parts[name].append(np.asarray(value))

    artifact: dict[str, np.ndarray] = {
        "strict_oof_scores": np.concatenate(strict_parts["scores"]).astype(np.float32),
        "strict_oof_subjects": np.concatenate(strict_parts["subjects"]).astype(str),
        "strict_oof_trial_ids": np.concatenate(strict_parts["videos"]).astype(np.int64),
        "strict_oof_source_trial_ids": np.concatenate(strict_parts["source"]).astype(np.int64),
        "strict_oof_offsets": np.concatenate(strict_parts["offsets"]).astype(np.int64),
        "strict_oof_labels": np.concatenate(strict_parts["labels"]).astype(np.int64),
        "outer_fold_id": np.concatenate(strict_parts["outer"]).astype(np.int64),
        "split_seed": np.concatenate(strict_parts["split"]).astype(np.int64),
        "training_seed": np.concatenate(strict_parts["training"]).astype(np.int64),
        "public_scores": public_scores,
        "public_subjects": np.asarray(data.public_subjects, dtype=str),
        "public_trial_ids": np.asarray(data.public_trial_ids, dtype=np.int64),
        "stacking_inner_oof_scores": np.concatenate(stacking["scores"]).astype(np.float32),
        "stacking_inner_oof_subjects": np.concatenate(stacking["subjects"]).astype(str),
        "stacking_inner_oof_trial_ids": np.concatenate(stacking["videos"]).astype(np.int64),
        "stacking_inner_oof_source_trial_ids": np.concatenate(stacking["source"]).astype(np.int64),
        "stacking_inner_oof_offsets": np.concatenate(stacking["offsets"]).astype(np.int64),
        "stacking_inner_oof_labels": np.concatenate(stacking["labels"]).astype(np.int64),
        "stacking_inner_oof_outer_fold_id": np.concatenate(stacking["outer"]).astype(np.int64),
        "stacking_inner_oof_inner_fold_id": np.concatenate(stacking["inner"]).astype(np.int64),
        "stacking_inner_oof_split_seed": np.concatenate(stacking["split"]).astype(np.int64),
        "stacking_inner_oof_training_seed": np.concatenate(stacking["training"]).astype(np.int64),
    }
    sha = source_commit_sha()
    external_pretraining = (
        None if initialization is None else initialization_metadata(initialization)
    )
    artifact.update(make_artifact_metadata(
        model_metadata={
            "family": "strict_neural",
            "candidates": [dict(candidate) for candidate in candidates],
            "public_recipe": recipe,
            "public_fixed_epochs": fixed_epochs,
            "nested_selection_frequency": frequency,
            "spatial_blocks_semantics": "complete [1,2,4,8] dilation cycles",
            "external_pretraining": external_pretraining,
        },
        preprocessing_metadata={
            "single_offset_primary": True,
            "ea8_proxy_transductive_subject_statistics": True,
            "ea40_is_diagnostic": True,
            "public_ea_reference_trials": 8 if recipe["ea_mode"] != "none" else 0,
            "allow_transductive_subject_stats": allow_transductive_subject_stats,
        },
        source_commit_sha=sha,
        experiment_version=EXPERIMENT_VERSION,
    ))

    baseline_scores: np.ndarray | None = None
    if resolved_baseline is not None:
        baseline_scores = align_baseline_scores(artifact, resolved_baseline)
    strict_metrics, run_rows, subject_rows = summarize_repeated_strict_oof(
        artifact,
        baseline_scores=baseline_scores,
        bootstrap_iterations=bootstrap_iterations,
    )
    strict_metrics.update(
        {
            "selection_metric": "five_offset_mean_top4_accuracy",
            "selection_scope": "inner_oof_within_outer_train_only",
        }
    )
    summary = {
        "strict_nested_metrics": strict_metrics,
        "descriptive_full_refit_metrics": {
            "status": "not_computed",
            "reason": "full-refit labels are not used for neural evidence",
        },
        "public_unlabeled_diagnostics": {
            "recipe_source": "nested_selection_frequency_only",
            "recipe": recipe,
            "fixed_epochs": fixed_epochs,
            "nested_selection_frequency": frequency,
            "ea40_public_note": "EA-40 proxy is diagnostic; public EA always uses the eight available unlabeled trials",
            "external_pretraining": external_pretraining,
        },
    }
    config_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "candidates": [dict(candidate) for candidate in candidates],
        "max_epochs": max_epochs,
        "patience": patience,
        "lr": lr,
        "weight_decay": weight_decay,
        "allow_transductive_subject_stats": allow_transductive_subject_stats,
        "external_pretraining": external_pretraining,
    }
    output_paths = None
    if experiment_dir is not None:
        pretraining_note = (
            " Models were randomly initialized."
            if external_pretraining is None
            else (
                " Every inner, outer, and full-refit model was independently initialized from "
                f"the same source-only SJTU SEED checkpoint SHA256 "
                f"`{external_pretraining['checkpoint_sha256']}`; competition outer labels were "
                "not used to create that checkpoint."
            )
        )
        notes = (
            "# Strict neural experiment\n\n"
            "All reported accuracies are local public-matched proxy evidence, not hidden-test evidence. "
            "Outer labels were unavailable to fit/predict callbacks. SpatialTCN blocks count complete "
            "[1,2,4,8] dilation cycles. EA-8 uses unlabeled statistics from each proxy subject's eight trials; "
            "EA-40 remains diagnostic. Public EA requires the explicit transductive flag."
            + pretraining_note
        )
        output_paths = write_strict_experiment_outputs(
            experiment_dir,
            summary=summary,
            fold_rows=[*fold_rows, *run_rows],
            subject_rows=subject_rows,
            artifact=artifact,
            manifest=bundle,
            config=config_payload,
            public_scores=public_scores,
            public_subjects=data.public_subjects,
            public_trial_ids=data.public_trial_ids,
            notes=notes,
        )
    return StrictNeuralResult(combined, artifact, summary, fold_rows, subject_rows, recipe, output_paths)


__all__ = [
    "ALLOWED_BACKBONES", "ALLOWED_EA_MODES", "ALLOWED_SAMPLING_RATES",
    "ALLOWED_LOSS_MODES", "ALLOWED_LAMBDAS", "ALLOWED_TEMPERATURES",
    "ALLOWED_RANK_STARTS", "StrictNeuralData", "StrictNeuralResult",
    "TorchNeuralBackend", "align_baseline_scores", "build_neural_candidates",
    "run_strict_neural_experiment",
]

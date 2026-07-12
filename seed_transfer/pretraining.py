from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .torch_models import SpatialTCN


PRETRAIN_CHECKPOINT_TYPE = "dream_spatialtcn_seed_pretrain"
PRETRAIN_CHECKPOINT_SCHEMA_VERSION = 1
SEED_BINARY_LABEL_POLICY = {
    "positive": 1,
    "neutral": 0,
    "negative": "excluded",
}
_RESERVED_METADATA_KEYS = {"checkpoint_path", "checkpoint_sha256"}


@dataclass(frozen=True)
class PretrainedInitialization:
    state_dict: dict[str, torch.Tensor]
    metadata: dict[str, Any]
    checkpoint_path: Path
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        raise ValueError("pretrained state_dict cannot be empty")
    out: dict[str, torch.Tensor] = {}
    for name, value in state_dict.items():
        if not isinstance(name, str) or not name:
            raise TypeError("pretrained state_dict keys must be non-empty strings")
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"pretrained state_dict value for {name!r} is not a tensor")
        tensor = value.detach().cpu().clone()
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"pretrained state_dict tensor {name!r} contains non-finite values")
        out[name] = tensor
    return out


def save_pretrained_checkpoint(
    path: str | Path,
    *,
    state_dict: Mapping[str, torch.Tensor],
    metadata: Mapping[str, Any],
    overwrite: bool = False,
) -> Path:
    output_path = Path(path).expanduser().resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Pretraining checkpoint already exists: {output_path}; pass --overwrite to replace it"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Round-trip through JSON so checkpoint metadata remains weights-only safe,
    # deterministic, and free of arbitrary Python objects.
    reserved = sorted(_RESERVED_METADATA_KEYS & set(metadata))
    if reserved:
        raise ValueError(f"pretraining metadata cannot define reserved keys: {reserved}")
    metadata_json = json.dumps(
        dict(metadata), ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    payload = {
        "checkpoint_type": PRETRAIN_CHECKPOINT_TYPE,
        "schema_version": PRETRAIN_CHECKPOINT_SCHEMA_VERSION,
        "metadata_json": metadata_json,
        "state_dict": _cpu_state_dict(state_dict),
    }
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def _load_weights_only(path: Path) -> object:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:  # pragma: no cover - current production env supports this.
        raise RuntimeError(
            "Safe checkpoint loading requires a PyTorch version with weights_only=True support"
        ) from exc


def _validate_checkpoint_metadata(metadata: Mapping[str, Any]) -> None:
    reserved = sorted(_RESERVED_METADATA_KEYS & set(metadata))
    if reserved:
        raise ValueError(f"pretraining checkpoint metadata contains reserved keys: {reserved}")
    if metadata.get("source_dataset") != "SJTU_SEED":
        raise ValueError("pretraining checkpoint source_dataset must be 'SJTU_SEED'")
    source_root = metadata.get("source_root")
    if not isinstance(source_root, str) or not Path(source_root).is_absolute():
        raise ValueError("pretraining checkpoint source_root must be an absolute path")
    inventory_sha = metadata.get("source_inventory_sha256")
    if (
        not isinstance(inventory_sha, str)
        or len(inventory_sha) != 64
        or any(character not in "0123456789abcdef" for character in inventory_sha)
    ):
        raise ValueError("pretraining checkpoint source_inventory_sha256 must be lowercase SHA256")
    revision = metadata.get("source_commit_sha")
    if not isinstance(revision, str) or not revision:
        raise ValueError("pretraining checkpoint source_commit_sha cannot be empty")
    if metadata.get("label_policy") != SEED_BINARY_LABEL_POLICY:
        raise ValueError(
            "pretraining checkpoint must use positive=1, neutral=0, negative=excluded"
        )
    architecture = metadata.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("pretraining checkpoint is missing architecture metadata")
    required_architecture = {
        "backbone",
        "sampling_rate",
        "n_channels",
        "n_classes",
        "hidden_channels",
        "blocks",
        "dropout",
        "pooling",
        "dilation_cycle",
        "active_dilations",
        "temporal_kernel",
    }
    missing = sorted(required_architecture - set(architecture))
    if missing:
        raise ValueError(f"pretraining checkpoint architecture is missing: {missing}")
    if architecture["backbone"] != "spatialtcn":
        raise ValueError("pretraining checkpoint backbone must be spatialtcn")
    if int(architecture["sampling_rate"]) != 250 or int(architecture["n_channels"]) != 30:
        raise ValueError("pretraining checkpoint must use 30 channels at 250 Hz")
    if int(architecture["n_classes"]) != 2:
        raise ValueError("pretraining checkpoint must use a two-class head")
    if architecture["dilation_cycle"] != [1, 2, 4, 8]:
        raise ValueError("pretraining checkpoint dilation_cycle must be [1,2,4,8]")
    if architecture["active_dilations"] != [1, 2, 4, 8] * int(architecture["blocks"]):
        raise ValueError("pretraining checkpoint active_dilations do not match blocks")
    if int(architecture["temporal_kernel"]) != 7:
        raise ValueError("pretraining checkpoint temporal_kernel must be 7")

    preprocessing = metadata.get("preprocessing")
    expected_preprocessing = {
        "source_channels": 62,
        "target_channels": 30,
        "source_fs": 200,
        "target_fs": 250,
        "segment_seconds": 10,
        "segment_samples": 2500,
        "normalization": "per-segment per-channel temporal z-score",
        "resample_poly": {"up": 5, "down": 4},
    }
    if not isinstance(preprocessing, Mapping):
        raise ValueError("pretraining checkpoint is missing preprocessing metadata")
    mismatched_preprocessing = {
        key: {"expected": value, "actual": preprocessing.get(key)}
        for key, value in expected_preprocessing.items()
        if preprocessing.get(key) != value
    }
    if mismatched_preprocessing:
        raise ValueError(
            f"pretraining checkpoint preprocessing mismatch: {mismatched_preprocessing}"
        )

    counts = metadata.get("source_counts")
    if not isinstance(counts, Mapping):
        raise ValueError("pretraining checkpoint is missing source_counts metadata")
    for key in ("segments", "positive", "neutral", "subjects", "sessions"):
        value = counts.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"pretraining checkpoint source_counts.{key} must be positive")
    if counts["positive"] + counts["neutral"] != counts["segments"]:
        raise ValueError("pretraining checkpoint source class counts do not sum to segments")

    training = metadata.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("pretraining checkpoint is missing training metadata")
    if training.get("objective") != "cross_entropy":
        raise ValueError("SEED pretraining objective must be cross_entropy")
    if training.get("epoch_policy") != "fixed_source_only_no_competition_label_selection":
        raise ValueError("SEED checkpoint was not produced by the fixed source-only epoch policy")
    if training.get("sampling") != "inverse source session/trial segment count":
        raise ValueError("SEED checkpoint has an unsupported source sampling policy")
    for key in ("epochs", "batch_size", "training_seed"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"pretraining checkpoint training.{key} must be a positive integer")
    for key in ("lr", "weight_decay"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"pretraining checkpoint training.{key} must be numeric")
        if not math.isfinite(float(value)) or float(value) < 0 or (key == "lr" and float(value) == 0):
            raise ValueError(f"pretraining checkpoint training.{key} is invalid")


def load_pretrained_checkpoint(path: str | Path) -> PretrainedInitialization:
    checkpoint_path = Path(path).expanduser().resolve()
    if checkpoint_path.is_dir():
        raise IsADirectoryError(f"pretraining checkpoint must be a file: {checkpoint_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"pretraining checkpoint does not exist: {checkpoint_path}")
    payload = _load_weights_only(checkpoint_path)
    if not isinstance(payload, Mapping):
        raise ValueError("pretraining checkpoint payload must be a mapping")
    if payload.get("checkpoint_type") != PRETRAIN_CHECKPOINT_TYPE:
        raise ValueError(
            f"unsupported pretraining checkpoint type: {payload.get('checkpoint_type')!r}"
        )
    if payload.get("schema_version") != PRETRAIN_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported pretraining checkpoint schema: {payload.get('schema_version')!r}"
        )
    metadata_json = payload.get("metadata_json")
    if not isinstance(metadata_json, str):
        raise ValueError("pretraining checkpoint metadata_json must be text")
    try:
        metadata = json.loads(metadata_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid pretraining checkpoint metadata JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("pretraining checkpoint metadata must be a JSON object")
    _validate_checkpoint_metadata(metadata)
    state_payload = payload.get("state_dict")
    if not isinstance(state_payload, Mapping):
        raise ValueError("pretraining checkpoint state_dict must be a mapping")
    state_dict = _cpu_state_dict(state_payload)

    architecture = metadata["architecture"]
    model = SpatialTCN(
        n_channels=int(architecture["n_channels"]),
        hidden_channels=int(architecture["hidden_channels"]),
        blocks=int(architecture["blocks"]),
        dropout=float(architecture["dropout"]),
        pooling=str(architecture["pooling"]),
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"pretraining checkpoint state_dict is incompatible: {exc}") from exc

    return PretrainedInitialization(
        state_dict=state_dict,
        metadata=metadata,
        checkpoint_path=checkpoint_path,
        sha256=_sha256(checkpoint_path),
    )


def initialization_metadata(initialization: PretrainedInitialization) -> dict[str, Any]:
    return {
        **initialization.metadata,
        "checkpoint_path": str(initialization.checkpoint_path),
        "checkpoint_sha256": initialization.sha256,
    }


def validate_initialization_for_candidates(
    initialization: PretrainedInitialization,
    candidates: Sequence[Mapping[str, Any]],
) -> None:
    if not candidates:
        raise ValueError("at least one candidate is required for checkpoint validation")
    architecture = initialization.metadata["architecture"]
    expected = {
        "backbone": architecture["backbone"],
        "sampling_rate": int(architecture["sampling_rate"]),
        "hidden_channels": int(architecture["hidden_channels"]),
        "blocks": int(architecture["blocks"]),
        "dropout": float(architecture["dropout"]),
        "pooling": architecture["pooling"],
        "dilation_cycle": architecture["dilation_cycle"],
        "active_dilations": architecture["active_dilations"],
    }
    for index, candidate in enumerate(candidates):
        mismatches: dict[str, dict[str, Any]] = {}
        for key, wanted in expected.items():
            got = candidate.get(key)
            if isinstance(wanted, float):
                matches = (
                    isinstance(got, (int, float))
                    and not isinstance(got, bool)
                    and math.isclose(float(got), wanted, rel_tol=0.0, abs_tol=1e-12)
                )
            else:
                matches = got == wanted
            if not matches:
                mismatches[key] = {"checkpoint": wanted, "candidate": got}
        if mismatches:
            raise ValueError(
                f"pretraining checkpoint is incompatible with candidate {index}: {mismatches}"
            )
        model = SpatialTCN(
            n_channels=30,
            hidden_channels=int(candidate["hidden_channels"]),
            blocks=int(candidate["blocks"]),
            dropout=float(candidate["dropout"]),
            pooling=str(candidate["pooling"]),
        )
        try:
            model.load_state_dict(initialization.state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"pretraining checkpoint tensors are incompatible with candidate {index}: {exc}"
            ) from exc


def validate_seed_pretraining_recipe(
    initialization: PretrainedInitialization,
    *,
    seed_root: str | Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    training_seed: int,
    hidden_channels: int,
    blocks: int,
    dropout: float,
    pooling: str,
) -> None:
    from .raw_trials import seed_raw_source_inventory

    resolved_root = Path(seed_root).expanduser().resolve()
    _, _, inventory_sha256 = seed_raw_source_inventory(resolved_root)
    metadata = initialization.metadata
    expected_top_level = {
        "source_root": str(resolved_root),
        "source_inventory_sha256": inventory_sha256,
    }
    expected_architecture = {
        "backbone": "spatialtcn",
        "sampling_rate": 250,
        "n_channels": 30,
        "n_classes": 2,
        "hidden_channels": int(hidden_channels),
        "blocks": int(blocks),
        "dropout": float(dropout),
        "pooling": str(pooling),
        "dilation_cycle": [1, 2, 4, 8],
        "active_dilations": [1, 2, 4, 8] * int(blocks),
        "temporal_kernel": 7,
    }
    expected_training = {
        "objective": "cross_entropy",
        "epoch_policy": "fixed_source_only_no_competition_label_selection",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "training_seed": int(training_seed),
        "sampling": "inverse source session/trial segment count",
    }
    expected_counts = {
        "segments": 9990,
        "positive": 5130,
        "neutral": 4860,
        "subjects": 15,
        "sessions": 45,
    }
    mismatches: dict[str, dict[str, Any]] = {}

    def compare(prefix: str, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
        for key, wanted in expected.items():
            got = actual.get(key)
            if isinstance(wanted, float):
                matches = (
                    isinstance(got, (int, float))
                    and not isinstance(got, bool)
                    and math.isclose(float(got), wanted, rel_tol=0.0, abs_tol=1e-12)
                )
            else:
                matches = got == wanted
            if not matches:
                mismatches[f"{prefix}{key}"] = {"expected": wanted, "actual": got}

    compare("", metadata, expected_top_level)
    architecture = metadata.get("architecture")
    training = metadata.get("training")
    counts = metadata.get("source_counts")
    compare("architecture.", architecture if isinstance(architecture, Mapping) else {}, expected_architecture)
    compare("training.", training if isinstance(training, Mapping) else {}, expected_training)
    compare("source_counts.", counts if isinstance(counts, Mapping) else {}, expected_counts)
    if mismatches:
        raise ValueError(f"SEED pretraining checkpoint does not match the frozen recipe: {mismatches}")


def source_trial_balancing_weights(
    sessions: np.ndarray,
    trial_ids: np.ndarray,
) -> np.ndarray:
    sessions = np.asarray(sessions).astype(str)
    trial_ids = np.asarray(trial_ids, dtype=np.int64)
    if sessions.ndim != 1 or trial_ids.ndim != 1 or len(sessions) != len(trial_ids):
        raise ValueError("sessions and trial_ids must be aligned one-dimensional arrays")
    if not len(sessions):
        raise ValueError("cannot balance an empty SEED dataset")
    keys = np.asarray(
        [f"{session}\0{trial_id}" for session, trial_id in zip(sessions, trial_ids)],
        dtype=str,
    )
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if not len(unique):
        raise ValueError("SEED source-trial balancing found no groups")
    return (1.0 / counts[inverse]).astype(np.float64)


def fit_spatialtcn_seed_fixed_epochs(
    model: SpatialTCN,
    x: np.ndarray,
    y: np.ndarray,
    *,
    sessions: np.ndarray,
    trial_ids: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    training_seed: int,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if x.ndim != 3 or x.shape[1:] != (30, 2500):
        raise ValueError(f"SEED pretraining x must have shape (N, 30, 2500), got {x.shape}")
    if y.shape != (len(x),) or set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("SEED pretraining labels must be aligned binary values {0, 1}")
    for start in range(0, len(x), 64):
        if not np.isfinite(x[start : start + 64]).all():
            raise ValueError("SEED pretraining x contains non-finite values")
    if (
        epochs < 1
        or batch_size < 1
        or not math.isfinite(float(lr))
        or not math.isfinite(float(weight_decay))
        or lr <= 0
        or weight_decay < 0
        or training_seed < 0
    ):
        raise ValueError("invalid fixed-epoch SEED training hyperparameters")

    weights = source_trial_balancing_weights(sessions, trial_ids)
    if len(weights) != len(x):
        raise ValueError("SEED balancing weights do not align with x")
    torch.manual_seed(int(training_seed))
    torch.cuda.manual_seed_all(int(training_seed))
    np.random.seed(int(training_seed))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(int(training_seed))
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_rows = int(yb.numel())
            loss_sum += float(loss.detach().cpu()) * batch_rows
            correct += int((logits.argmax(dim=1) == yb).sum().detach().cpu())
            seen += batch_rows
        if seen != len(dataset):
            raise RuntimeError(f"SEED sampler produced {seen} rows, expected {len(dataset)}")
        row = {
            "epoch": float(epoch),
            "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen,
        }
        history.append(row)
        print(
            f"SEED pretrain epoch={epoch:03d} "
            f"loss={row['train_loss']:.6f} accuracy={row['train_accuracy']:.6f}",
            flush=True,
        )
    model.cpu()
    return history


__all__ = [
    "PRETRAIN_CHECKPOINT_SCHEMA_VERSION",
    "PRETRAIN_CHECKPOINT_TYPE",
    "SEED_BINARY_LABEL_POLICY",
    "PretrainedInitialization",
    "fit_spatialtcn_seed_fixed_epochs",
    "initialization_metadata",
    "load_pretrained_checkpoint",
    "save_pretrained_checkpoint",
    "source_trial_balancing_weights",
    "validate_initialization_for_candidates",
    "validate_seed_pretraining_recipe",
]

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.experiment_outputs import source_commit_sha
from seed_transfer.paths import DEFAULT_OUTPUT_DIR, DEFAULT_SEED_ROOT, resolve_path
from seed_transfer.pretraining import (
    SEED_BINARY_LABEL_POLICY,
    fit_spatialtcn_seed_fixed_epochs,
    initialization_metadata,
    load_pretrained_checkpoint,
    save_pretrained_checkpoint,
    validate_seed_pretraining_recipe,
)
from seed_transfer.raw_trials import build_seed_raw_trial_cache
from seed_transfer.seed_data import SEED_LABELS
from seed_transfer.torch_models import SpatialTCN


def _existing_dir(value: str, option: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{option} directory does not exist: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pretrain the frozen SpatialTCN on aligned SJTU SEED positive/neutral trials. "
            "SEED negative trials are explicitly excluded."
        )
    )
    parser.add_argument("--seed-root", type=lambda value: _existing_dir(value, "--seed-root"), default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--training-seed", type=int, default=7)
    parser.add_argument("--hidden-channels", type=int, default=48)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--pooling", choices=("mean", "attention", "mean+attention"), default="mean")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate and print an existing checkpoint without reading SEED or training",
    )
    return parser.parse_args()


def _validate_seed_arrays(data: dict[str, np.ndarray], meta: dict[str, object]) -> None:
    required = {"x", "y", "subjects", "sessions", "trial_ids"}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"SEED raw cache is missing arrays: {missing}")
    x = data["x"]
    y = data["y"]
    if x.ndim != 3 or x.shape[1:] != (30, 2500):
        raise ValueError(f"SEED raw cache must contain (N, 30, 2500), got {x.shape}")
    if y.shape != (len(x),) or set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("SEED raw cache labels must be exactly binary {0, 1}")
    for name in ("subjects", "sessions", "trial_ids"):
        if data[name].shape != (len(x),):
            raise ValueError(f"SEED raw cache {name} does not align with x")
    if len(set(data["subjects"].astype(str).tolist())) != 15:
        raise ValueError("Expected the standard SJTU SEED dataset with 15 subjects")
    if len(set(data["sessions"].astype(str).tolist())) != 45:
        raise ValueError("Expected the standard SJTU SEED dataset with 45 subject sessions")
    positive = int((y == 1).sum())
    neutral = int((y == 0).sum())
    if (len(y), positive, neutral) != (9990, 5130, 4860):
        raise ValueError(
            "Unexpected aligned SEED segment counts; expected "
            f"(9990, 5130 positive, 4860 neutral), got {(len(y), positive, neutral)}"
        )
    expected_trial_labels = {
        index: int(label)
        for index, label in enumerate(SEED_LABELS, start=1)
        if int(label) in (0, 1)
    }
    sessions = data["sessions"].astype(str)
    trial_ids = data["trial_ids"].astype(np.int64)
    for session in sorted(set(sessions.tolist())):
        mask = sessions == session
        actual_trials = set(trial_ids[mask].tolist())
        if actual_trials != set(expected_trial_labels):
            raise ValueError(
                f"SEED session {session} does not contain exactly the controlled positive/neutral trials"
            )
        for trial_id, expected_label in expected_trial_labels.items():
            labels = set(y[mask & (trial_ids == trial_id)].tolist())
            if labels != {expected_label}:
                raise ValueError(
                    f"SEED session {session} trial {trial_id} labels {labels} "
                    f"do not match expected {expected_label}"
                )
    if meta.get("label_policy") != SEED_BINARY_LABEL_POLICY:
        raise ValueError("SEED cache label policy is not positive/neutral with negative excluded")


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if args.validate_only:
        initialization = load_pretrained_checkpoint(checkpoint)
        if args.seed_root is not None:
            validate_seed_pretraining_recipe(
                initialization,
                seed_root=args.seed_root,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                training_seed=args.training_seed,
                hidden_channels=args.hidden_channels,
                blocks=args.blocks,
                dropout=args.dropout,
                pooling=args.pooling,
            )
        print(json.dumps(initialization_metadata(initialization), ensure_ascii=False, indent=2))
        return

    if checkpoint.exists() and not args.overwrite:
        raise FileExistsError(
            f"Pretraining checkpoint already exists: {checkpoint}; use --validate-only or --overwrite"
        )
    if args.epochs < 1 or args.batch_size < 1 or args.training_seed < 1:
        raise ValueError("epochs, batch-size, and training-seed must be positive")
    if (
        not math.isfinite(args.lr)
        or not math.isfinite(args.weight_decay)
        or not math.isfinite(args.dropout)
        or args.lr <= 0
        or args.weight_decay < 0
        or not 0 <= args.dropout < 1
    ):
        raise ValueError("invalid SEED pretraining lr/weight-decay/dropout")
    if args.hidden_channels not in {32, 48, 64} or args.blocks not in {2, 3}:
        raise ValueError("SpatialTCN hidden-channels/blocks are outside the controlled grid")
    seed_root = resolve_path(args.seed_root, DEFAULT_SEED_ROOT)
    if not seed_root.is_dir():
        raise FileNotFoundError(f"SEED root does not exist: {seed_root}")
    cache_dir = resolve_path(args.cache_dir, DEFAULT_OUTPUT_DIR)
    cache_path = build_seed_raw_trial_cache(
        seed_root=seed_root,
        output_dir=cache_dir,
        refresh=args.refresh_cache,
    )
    with np.load(cache_path, allow_pickle=False) as loaded:
        data = {key: loaded[key] for key in loaded.files if key != "meta"}
        meta = json.loads(str(loaded["meta"].item()))
    _validate_seed_arrays(data, meta)

    torch.manual_seed(int(args.training_seed))
    torch.cuda.manual_seed_all(int(args.training_seed))
    model = SpatialTCN(
        n_channels=30,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
        dropout=args.dropout,
        pooling=args.pooling,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(
        "SEED label policy: positive->1, neutral->0, negative->excluded; "
        "sampling is balanced by source session/trial"
    )
    history = fit_spatialtcn_seed_fixed_epochs(
        model,
        data["x"].astype(np.float32, copy=False),
        data["y"].astype(np.int64, copy=False),
        sessions=data["sessions"].astype(str),
        trial_ids=data["trial_ids"].astype(np.int64, copy=False),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        training_seed=args.training_seed,
        device=device,
    )
    y = data["y"].astype(np.int64, copy=False)
    metadata = {
        "source_dataset": "SJTU_SEED",
        "source_root": str(seed_root),
        "source_cache": str(cache_path),
        "source_inventory_sha256": meta.get("source_inventory_sha256"),
        "source_commit_sha": source_commit_sha(),
        "label_policy": SEED_BINARY_LABEL_POLICY,
        "preprocessing": meta.get("preprocessing"),
        "source_counts": {
            "segments": int(len(y)),
            "positive": int((y == 1).sum()),
            "neutral": int((y == 0).sum()),
            "subjects": len(set(data["subjects"].astype(str).tolist())),
            "sessions": len(set(data["sessions"].astype(str).tolist())),
        },
        "architecture": {
            "backbone": "spatialtcn",
            "sampling_rate": 250,
            "n_channels": 30,
            "n_classes": 2,
            "hidden_channels": int(args.hidden_channels),
            "blocks": int(args.blocks),
            "dropout": float(args.dropout),
            "pooling": str(args.pooling),
            "dilation_cycle": [1, 2, 4, 8],
            "active_dilations": [1, 2, 4, 8] * int(args.blocks),
            "temporal_kernel": 7,
        },
        "training": {
            "objective": "cross_entropy",
            "epoch_policy": "fixed_source_only_no_competition_label_selection",
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "training_seed": int(args.training_seed),
            "sampling": "inverse source session/trial segment count",
            "history": history,
        },
    }
    output = save_pretrained_checkpoint(
        checkpoint,
        state_dict=model.state_dict(),
        metadata=metadata,
        overwrite=args.overwrite,
    )
    initialization = load_pretrained_checkpoint(output)
    validate_seed_pretraining_recipe(
        initialization,
        seed_root=seed_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        training_seed=args.training_seed,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
        dropout=args.dropout,
        pooling=args.pooling,
    )
    sidecar = output.with_suffix(output.suffix + ".json")
    sidecar.write_text(
        json.dumps(initialization_metadata(initialization), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote SEED SpatialTCN checkpoint: {output}")
    print(f"checkpoint sha256: {initialization.sha256}")
    print(f"metadata: {sidecar}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.paths import DEFAULT_CONTEST_ROOT, DEFAULT_OUTPUT_DIR, PROJECT_ROOT, resolve_path
from seed_transfer.pretraining import load_pretrained_checkpoint, validate_initialization_for_candidates
from seed_transfer.prediction_artifacts import load_strict_prediction_artifact
from seed_transfer.raw_trials import build_contest_raw_trial_cache, build_public_raw_trial_cache
from seed_transfer.splits import load_split_manifest_bundle
from seed_transfer.strict_neural import StrictNeuralData, build_neural_candidates, run_strict_neural_experiment


def _csv(text: str, cast):
    values = [cast(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("comma-separated value list cannot be empty")
    return values


def _bool(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean: {value}")


def _existing_file(value: str, option: str) -> Path:
    text = value.strip()
    if not text:
        hint = " (is the referenced shell variable unset?)" if option == "--baseline-artifact" else ""
        raise argparse.ArgumentTypeError(f"{option} received an empty path{hint}")
    path = Path(text).expanduser().resolve()
    if path.is_dir():
        raise argparse.ArgumentTypeError(f"{option} must be a file, but is a directory: {path}")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"{option} file does not exist: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict nested raw-EEG EEGNet/SpatialTCN runner.")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument(
        "--manifest", required=True, type=lambda value: _existing_file(value, "--manifest")
    )
    parser.add_argument("--contest-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--strict-root", default=None)
    parser.add_argument(
        "--baseline-artifact",
        default=None,
        type=lambda value: _existing_file(value, "--baseline-artifact"),
    )
    parser.add_argument(
        "--initial-checkpoint",
        default=None,
        type=lambda value: _existing_file(value, "--initial-checkpoint"),
        help="source-only pretrained checkpoint used to reinitialize every strict fit",
    )
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--allow-transductive-subject-stats", action="store_true")
    parser.add_argument("--backbones", default="eegnet")
    parser.add_argument("--ea-modes", default="none")
    parser.add_argument("--sampling-rates", default="250")
    parser.add_argument("--loss-modes", default="ce")
    parser.add_argument("--lambda-ranks", default="0,0.1,0.25,0.5,1")
    parser.add_argument("--temperatures", default="0.5,1,2")
    parser.add_argument("--rank-starts", default="epoch1,late0.7,late0.8")
    parser.add_argument("--ea-shrinkages", default="0,0.01,0.05,0.1,0.2")
    parser.add_argument("--ea-trace-normalizations", default="true,false")
    parser.add_argument("--eigenvalue-floor", type=float, default=1e-6)
    parser.add_argument("--eegnet-dropouts", default="0.35")
    parser.add_argument("--spatial-hidden-channels", default="32,48,64")
    parser.add_argument("--spatial-blocks", default="2,3")
    parser.add_argument("--spatial-dropouts", default="0.3,0.4,0.5")
    parser.add_argument("--spatial-poolings", default="mean,attention,mean+attention")
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--no-progress", action="store_true", help="disable nested-CV and epoch progress output")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only outputs/strict/<experiment-id> if it already contains results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Load and validate all control artifacts before cache construction or training.
    bundle = load_split_manifest_bundle(args.manifest)
    baseline = (
        None
        if args.baseline_artifact is None
        else load_strict_prediction_artifact(args.baseline_artifact, manifest=bundle)
    )
    candidates = build_neural_candidates(
        backbones=_csv(args.backbones, str),
        ea_modes=_csv(args.ea_modes, str),
        sampling_rates=_csv(args.sampling_rates, int),
        loss_modes=_csv(args.loss_modes, str),
        lambda_ranks=_csv(args.lambda_ranks, float),
        temperatures=_csv(args.temperatures, float),
        rank_starts=_csv(args.rank_starts, str),
        ea_shrinkages=_csv(args.ea_shrinkages, float),
        ea_trace_normalizations=_csv(args.ea_trace_normalizations, _bool),
        eigenvalue_floor=args.eigenvalue_floor,
        eegnet_dropouts=_csv(args.eegnet_dropouts, float),
        spatial_hidden_channels=_csv(args.spatial_hidden_channels, int),
        spatial_blocks=_csv(args.spatial_blocks, int),
        spatial_dropouts=_csv(args.spatial_dropouts, float),
        spatial_poolings=_csv(args.spatial_poolings, str),
    )
    initialization = (
        None
        if args.initial_checkpoint is None
        else load_pretrained_checkpoint(args.initial_checkpoint)
    )
    if initialization is not None:
        validate_initialization_for_candidates(initialization, candidates)
        print(
            "validated source-only initialization: "
            f"{initialization.checkpoint_path} sha256={initialization.sha256}"
        )
    contest_root = resolve_path(args.contest_root, DEFAULT_CONTEST_ROOT)
    cache_dir = resolve_path(args.cache_dir, DEFAULT_OUTPUT_DIR)
    train_path = build_contest_raw_trial_cache(
        contest_root=contest_root, output_dir=cache_dir, refresh=args.refresh_cache
    )
    public_path = build_public_raw_trial_cache(
        contest_root=contest_root, output_dir=cache_dir, refresh=args.refresh_cache
    )
    with np.load(train_path, allow_pickle=False) as loaded:
        train = {key: loaded[key] for key in loaded.files}
    with np.load(public_path, allow_pickle=False) as loaded:
        public = {key: loaded[key] for key in loaded.files}
    data = StrictNeuralData(
        x=train["x"].astype(np.float32),
        y=train["y"].astype(np.int64),
        subjects=train["subjects"].astype(str),
        trial_ids=train["trial_ids"].astype(np.int64),
        public_x=public["x"].astype(np.float32),
        public_subjects=public["subjects"].astype(str),
        public_trial_ids=public["trial_ids"].astype(np.int64),
    )
    strict_root = (
        Path(args.strict_root).expanduser().resolve()
        if args.strict_root else PROJECT_ROOT / "outputs" / "strict"
    )
    print(f"strict candidates={len(candidates)}; no outer labels are exposed to neural fit/predict callbacks")
    result = run_strict_neural_experiment(
        data=data,
        bundle=bundle,
        candidates=candidates,
        experiment_id=args.experiment_id,
        strict_root=strict_root,
        baseline_artifact=baseline,
        allow_transductive_subject_stats=args.allow_transductive_subject_stats,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        bootstrap_iterations=args.bootstrap_iterations,
        show_progress=not args.no_progress,
        overwrite=args.overwrite,
        initialization=initialization,
    )
    print(json.dumps(result.summary, ensure_ascii=False, indent=2))
    print(f"wrote strict outputs: {strict_root / args.experiment_id}")


if __name__ == "__main__":
    main()

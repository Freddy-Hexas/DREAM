from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.contest_data import (
    load_contest_training_trials,
    load_public_test_trials,
)
from seed_transfer.experiment_outputs import (
    prepare_experiment_dir,
    source_commit_sha,
    write_strict_experiment_outputs,
)
from seed_transfer.features import trial_summary_features
from seed_transfer.paths import DEFAULT_CONTEST_ROOT, PROJECT_ROOT, resolve_path
from seed_transfer.prediction_artifacts import load_strict_prediction_artifact
from seed_transfer.splits import (
    create_split_manifest_bundle,
    load_split_manifest_bundle,
)
from seed_transfer.strict_statistical import (
    build_statistical_candidates,
    run_strict_statistical,
)


def _ints(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def _floats(text: str) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one number is required")
    return values


def _strings(text: str) -> list[str]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def _bool(value: str) -> bool:
    normalized = value.strip().lower()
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
    parser = argparse.ArgumentParser(
        description=(
            "Target-only strict nested statistical baseline with five independent "
            "single-offset user-wise Top-4 proxy tasks."
        )
    )
    parser.add_argument("--contest-root", type=str, default=None)
    parser.add_argument("--strict-root", type=str, default=None)
    parser.add_argument("--experiment-id", type=str, default="a0_statistical")
    parser.add_argument(
        "--split-manifest",
        type=lambda value: _existing_file(value, "--split-manifest"),
        default=None,
    )
    parser.add_argument("--split-seeds", type=_ints, default=_ints("2026,2031,2042"))
    parser.add_argument("--training-seeds", type=_ints, default=_ints("7"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--logreg-cs", type=_floats, default=_floats("0.1,0.3,1.0"))
    parser.add_argument("--exclude-extra-trees", action="store_true")
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument(
        "--ea-modes",
        type=_strings,
        default=_strings("none"),
        help="Default A0 is 'none'; optional strict ablations: ea-8 or ea-40 (diagnostic).",
    )
    parser.add_argument(
        "--ea-shrinkages", type=_floats, default=_floats("0,0.01,0.05,0.1,0.2")
    )
    parser.add_argument(
        "--ea-trace-normalizations",
        type=lambda text: _strings(text),
        default=_strings("true,false"),
        help="Comma-separated EA trace-normalization candidates selected inside inner CV.",
    )
    parser.add_argument("--eigenvalue-floor", type=float, default=1e-6)
    parser.add_argument("--allow-transductive-subject-stats", action="store_true")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument(
        "--baseline-artifact",
        type=lambda value: _existing_file(value, "--baseline-artifact"),
        default=None,
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--experiment-version", type=str, default="strict-a0-statistical-v1")
    parser.add_argument("--no-progress", action="store_true", help="disable feature and nested-CV progress output")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only outputs/strict/<experiment-id> if it already contains results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contest_root = resolve_path(args.contest_root, DEFAULT_CONTEST_ROOT)
    strict_root = (
        Path(args.strict_root).expanduser().resolve()
        if args.strict_root
        else PROJECT_ROOT / "outputs" / "strict"
    )
    train_trials = load_contest_training_trials(contest_root)
    public_trials = load_public_test_trials(contest_root)
    train_raw = np.stack([trial.x for trial in train_trials]).astype(np.float32)
    train_y = np.asarray([int(trial.y) for trial in train_trials], dtype=np.int64)
    train_subjects = np.asarray([trial.user_id for trial in train_trials], dtype=str)
    train_source_trial_ids = np.asarray([trial.trial_id for trial in train_trials], dtype=np.int64)
    public_raw = np.stack([trial.x for trial in public_trials]).astype(np.float32)
    public_subjects = np.asarray([trial.user_id for trial in public_trials], dtype=str)
    public_trial_ids = np.asarray([trial.trial_id for trial in public_trials], dtype=np.int64)

    if args.split_manifest is not None:
        manifest = load_split_manifest_bundle(args.split_manifest)
        if set(manifest.subjects) != set(train_subjects.tolist()):
            raise ValueError("Loaded split manifest subjects do not match contest training subjects")
    else:
        manifest = create_split_manifest_bundle(
            train_subjects,
            split_seeds=args.split_seeds,
            training_seeds=args.training_seeds,
            n_outer_folds=args.outer_folds,
            n_inner_folds=args.inner_folds,
        )

    candidates = build_statistical_candidates(
        logreg_cs=args.logreg_cs,
        include_extra_trees=not args.exclude_extra_trees,
        extra_trees_estimators=args.extra_trees_estimators,
        ea_modes=args.ea_modes,
        ea_shrinkages=args.ea_shrinkages,
        trace_normalizations=[_bool(value) for value in args.ea_trace_normalizations],
        eigenvalue_floor=args.eigenvalue_floor,
    )
    baseline = None
    if args.baseline_artifact is not None:
        baseline = load_strict_prediction_artifact(
            args.baseline_artifact, manifest=manifest
        )

    # Reserve or replace the experiment directory only after all control files
    # have been checked, but still before feature extraction and model fitting.
    experiment_dir = prepare_experiment_dir(
        args.experiment_id,
        strict_root=strict_root,
        allow_existing_empty=True,
        overwrite=args.overwrite,
    )

    def extractor(trial: np.ndarray) -> np.ndarray:
        return trial_summary_features(
            trial, fs=250.0, window_seconds=float(args.window_seconds)
        )

    result = run_strict_statistical(
        train_raw=train_raw,
        train_y=train_y,
        train_subjects=train_subjects,
        train_source_trial_ids=train_source_trial_ids,
        public_raw=public_raw,
        public_subjects=public_subjects,
        public_trial_ids=public_trial_ids,
        manifest=manifest,
        candidates=candidates,
        allow_transductive_subject_stats=args.allow_transductive_subject_stats,
        feature_extractor=extractor,
        feature_name=f"trial_summary_features_fs250_window{args.window_seconds:g}s",
        source_commit_sha=source_commit_sha(),
        experiment_version=args.experiment_version,
        baseline_artifact=baseline,
        bootstrap_iterations=args.bootstrap_iterations,
        show_progress=not args.no_progress,
    )
    config = {
        **vars(args),
        "split_manifest": None if args.split_manifest is None else str(args.split_manifest),
        "baseline_artifact": None if args.baseline_artifact is None else str(args.baseline_artifact),
        "target_only": True,
        "external_seed_data_used": False,
        "candidate_space": candidates,
        "split_manifest_fingerprint": manifest.fingerprint,
        "selected_public_refit_recipe": result.selected_refit_config,
    }
    notes = f"""# Strict statistical A0

This experiment is target-only and uses strict nested subject-wise CV. The primary
local proxy result is the mean across five independent single-offset Top-4 tasks;
it is local proxy evidence and is not a hidden-test claim.

Public refit recipe: `{result.selected_refit_config}`

The public recipe was selected only by nested outer-fold selection frequency. No
complete-OOF labels were used for refit recipe selection. Deterministic label-free
EA/feature matrices were cached by preprocessing configuration; StandardScaler and
the classifier were fitted anew on each allowed inner-train, outer-train, or final
full-refit training set.
"""
    paths = write_strict_experiment_outputs(
        experiment_dir,
        summary=result.summary,
        fold_rows=result.fold_rows,
        subject_rows=result.subject_rows,
        artifact=result.artifact,
        manifest=manifest,
        config=config,
        public_scores=result.public_scores,
        public_subjects=result.public_subjects,
        public_trial_ids=result.public_trial_ids,
        notes=notes,
    )
    print(f"strict A0 written to: {experiment_dir}")
    print(f"strict proxy mean accuracy: {result.summary['strict_nested_metrics']['accuracy_mean']:.6f}")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

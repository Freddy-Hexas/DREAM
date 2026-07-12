from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT
from .prediction_artifacts import save_strict_prediction_artifact
from .topk_metrics import rank_normalize_by_subject, top4_labels, validate_submission


REQUIRED_EXPERIMENT_FILES = (
    "summary.json",
    "fold_metrics.xlsx",
    "subject_metrics.xlsx",
    "strict_oof_predictions.npz",
    "public_submission.xlsx",
    "public_prediction_details.xlsx",
    "experiment_notes.md",
    "split_manifest.json",
    "config.json",
)


def source_commit_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return f"{sha}-dirty" if status.strip() else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown-working-tree"


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def manifest_to_dict(manifest: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(manifest, Mapping):
        return dict(manifest)
    if hasattr(manifest, "to_dict"):
        return dict(manifest.to_dict())
    raise TypeError("manifest must be a mapping or expose to_dict()")


def prepare_experiment_dir(
    experiment_id: str,
    *,
    strict_root: Path | None = None,
    allow_existing_empty: bool = True,
    overwrite: bool = False,
) -> Path:
    """Create a direct child experiment directory, optionally replacing it safely.

    ``overwrite`` is deliberately opt-in.  It removes only the validated experiment
    directory; path-like IDs, symlinks, and any path overlapping ``outputs/final``
    are rejected before deletion.
    """

    if not isinstance(experiment_id, str):
        raise TypeError("experiment_id must be a string")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", experiment_id):
        raise ValueError(
            "experiment_id must start with an ASCII letter or digit and contain "
            "only letters, digits, '.', '-', or '_'"
        )

    root = (
        Path(strict_root).expanduser().resolve()
        if strict_root is not None
        else (PROJECT_ROOT / "outputs" / "strict").resolve()
    )
    path = root / experiment_id
    if path.parent != root:
        raise ValueError("experiment_id must identify a direct child of strict_root")

    protected_final = (PROJECT_ROOT / "outputs" / "final").resolve()
    if (
        path == protected_final
        or path in protected_final.parents
        or protected_final in path.parents
    ):
        raise ValueError(f"Refusing to use protected output path: {path}")

    if path.exists():
        if path.is_symlink():
            raise ValueError(f"Refusing to use a symlink as an experiment directory: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Experiment path exists but is not a directory: {path}")
        if overwrite:
            shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=False)
            return path
        entries = list(path.iterdir())
        if entries or not allow_existing_empty:
            raise FileExistsError(
                f"Strict experiment directory already exists and will not be overwritten: {path}"
            )
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_strict_experiment_outputs(
    experiment_dir: Path,
    *,
    summary: Mapping[str, Any],
    fold_rows: Sequence[Mapping[str, Any]],
    subject_rows: Sequence[Mapping[str, Any]],
    artifact: Mapping[str, Any],
    manifest: Mapping[str, Any] | Any,
    config: Mapping[str, Any],
    public_scores: np.ndarray,
    public_subjects: np.ndarray,
    public_trial_ids: np.ndarray,
    notes: str,
) -> dict[str, Path]:
    """Write and validate the complete strict experiment output contract."""

    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    required_summary_sections = {
        "strict_nested_metrics",
        "descriptive_full_refit_metrics",
        "public_unlabeled_diagnostics",
    }
    missing_sections = sorted(required_summary_sections - set(summary))
    if missing_sections:
        raise ValueError("summary is missing required sections: " + ", ".join(missing_sections))

    public_scores = np.asarray(public_scores, dtype=np.float32).reshape(-1)
    public_subjects = np.asarray(public_subjects, dtype=str).reshape(-1)
    public_trial_ids = np.asarray(public_trial_ids, dtype=np.int64).reshape(-1)
    if not (len(public_scores) == len(public_subjects) == len(public_trial_ids)):
        raise ValueError("Public score/subject/trial arrays must have equal lengths")
    public_labels = top4_labels(public_scores, public_subjects, public_trial_ids, k=4)
    submission = pd.DataFrame(
        {
            "user_id": public_subjects,
            "trial_id": public_trial_ids,
            "Emotion_label": public_labels,
        },
        columns=["user_id", "trial_id", "Emotion_label"],
    )
    submission_summary = validate_submission(submission)
    public_rank = rank_normalize_by_subject(public_scores, public_subjects, public_trial_ids)
    details = submission.copy()
    details.insert(2, "score", public_scores)
    details.insert(3, "within_user_rank_score", public_rank)

    manifest_payload = manifest_to_dict(manifest)
    artifact_payload = dict(artifact)
    if not np.array_equal(np.asarray(artifact_payload["public_scores"]), public_scores):
        raise ValueError("Artifact public_scores do not match public output scores")
    if not np.array_equal(np.asarray(artifact_payload["public_subjects"]).astype(str), public_subjects):
        raise ValueError("Artifact public_subjects do not match public output rows")
    if not np.array_equal(np.asarray(artifact_payload["public_trial_ids"]).astype(np.int64), public_trial_ids):
        raise ValueError("Artifact public_trial_ids do not match public output rows")

    summary_payload = dict(summary)
    public_diagnostics = dict(summary_payload["public_unlabeled_diagnostics"])
    public_diagnostics.update(submission_summary)
    public_diagnostics["accuracy_available"] = False
    summary_payload["public_unlabeled_diagnostics"] = public_diagnostics

    paths = {
        "summary": experiment_dir / "summary.json",
        "fold_metrics": experiment_dir / "fold_metrics.xlsx",
        "subject_metrics": experiment_dir / "subject_metrics.xlsx",
        "artifact": experiment_dir / "strict_oof_predictions.npz",
        "submission": experiment_dir / "public_submission.xlsx",
        "public_details": experiment_dir / "public_prediction_details.xlsx",
        "notes": experiment_dir / "experiment_notes.md",
        "manifest": experiment_dir / "split_manifest.json",
        "config": experiment_dir / "config.json",
    }
    paths["summary"].write_text(
        json.dumps(json_safe(summary_payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(list(fold_rows)).to_excel(paths["fold_metrics"], index=False)
    pd.DataFrame(list(subject_rows)).to_excel(paths["subject_metrics"], index=False)
    save_strict_prediction_artifact(paths["artifact"], artifact_payload, manifest=manifest_payload)
    submission.to_excel(paths["submission"], index=False)
    details.to_excel(paths["public_details"], index=False)
    paths["notes"].write_text(notes.rstrip() + "\n", encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps(json_safe(manifest_payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["config"].write_text(
        json.dumps(json_safe(dict(config)), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    missing = [name for name in REQUIRED_EXPERIMENT_FILES if not (experiment_dir / name).is_file()]
    if missing:
        raise RuntimeError("Failed to write required strict outputs: " + ", ".join(missing))
    validate_submission(pd.read_excel(paths["submission"]))
    return paths


__all__ = [
    "REQUIRED_EXPERIMENT_FILES",
    "json_safe",
    "manifest_to_dict",
    "prepare_experiment_dir",
    "source_commit_sha",
    "write_strict_experiment_outputs",
]

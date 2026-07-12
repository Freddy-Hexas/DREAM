from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import resample_poly

from .channels import seed_to_contest_mapping
from .contest_data import load_contest_training_trials, load_public_test_trials
from .paths import DEFAULT_CONTEST_ROOT, DEFAULT_OUTPUT_DIR, DEFAULT_SEED_ROOT, ensure_dir
from .seed_data import SEED_LABELS, list_seed_raw_files


TARGET_FS = 250
TARGET_SECONDS = 10
TARGET_SAMPLES = TARGET_FS * TARGET_SECONDS
SEED_RAW_CACHE_SCHEMA_VERSION = 2
SEED_BINARY_LABEL_POLICY = {
    "positive": 1,
    "neutral": 0,
    "negative": "excluded",
}


def _seed_trial_variables(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    for name, shape, _ in whosmat(path):
        match = re.search(r"_eeg(\d+)$", name)
        if match and len(shape) == 2 and shape[0] == 62:
            out[int(match.group(1))] = name
    if len(out) < 15:
        raise RuntimeError(f"Expected 15 SEED trial variables in {path}, found {len(out)}")
    return out


def normalize_trials(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    x -= mean
    std = x.std(axis=-1, keepdims=True)
    std[std < 1e-6] = 1.0
    x /= std
    return x


def _seed_source_inventory(seed_root: Path, paths: list[Path]) -> tuple[list[dict[str, object]], str]:
    inventory: list[dict[str, object]] = []
    for path in paths:
        stat = path.stat()
        row: dict[str, object] = {
            "path": str(path.relative_to(seed_root)),
            "bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
        # Hash small control files (labels/channel order/stimulus metadata) by
        # content. Large session MAT files use path, size, and nanosecond mtime
        # to keep routine checkpoint validation from rereading the full corpus.
        if stat.st_size <= 10 * 1024 * 1024:
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory.append(row)
    encoded = json.dumps(inventory, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return inventory, hashlib.sha256(encoded).hexdigest()


def _validate_seed_label_file(seed_root: Path) -> Path:
    label_path = seed_root / "Preprocessed_EEG" / "label.mat"
    if not label_path.is_file():
        raise FileNotFoundError(f"SEED label file not found: {label_path}")
    payload = loadmat(label_path, variable_names=["label"])
    if "label" not in payload:
        raise KeyError(f"label variable not found in {label_path}")
    actual = np.asarray(payload["label"], dtype=np.int64).reshape(-1)
    if not np.array_equal(actual, SEED_LABELS):
        raise ValueError(
            f"SEED label order in {label_path} does not match the controlled trial mapping: "
            f"expected={SEED_LABELS.tolist()}, actual={actual.tolist()}"
        )
    return label_path


def seed_raw_source_inventory(
    seed_root: Path,
) -> tuple[list[Path], list[dict[str, object]], str]:
    seed_root = Path(seed_root).expanduser().resolve()
    source_files = list_seed_raw_files(seed_root, "Preprocessed_EEG")
    label_path = _validate_seed_label_file(seed_root)
    control_files = [
        path
        for path in (
            label_path,
            seed_root / "channel-order.xlsx",
            seed_root / "SEED_stimulation.xlsx",
        )
        if path.is_file()
    ]
    inventory, fingerprint = _seed_source_inventory(
        seed_root, [*source_files, *control_files]
    )
    return source_files, inventory, fingerprint


def _validate_seed_cache_provenance(
    cache_path: Path,
    *,
    seed_root: Path,
    inventory_sha256: str,
) -> None:
    try:
        with np.load(cache_path, allow_pickle=False) as loaded:
            meta = json.loads(str(loaded["meta"].item()))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not validate existing SEED raw cache {cache_path}: {exc}; rerun with --refresh-cache"
        ) from exc
    expected = {
        "cache_schema_version": SEED_RAW_CACHE_SCHEMA_VERSION,
        "seed_root": str(seed_root),
        "source_inventory_sha256": inventory_sha256,
        "label_policy": SEED_BINARY_LABEL_POLICY,
        "fs": TARGET_FS,
        "seconds": TARGET_SECONDS,
    }
    mismatches = {
        key: {"expected": value, "actual": meta.get(key)}
        for key, value in expected.items()
        if meta.get(key) != value
    }
    if mismatches:
        raise RuntimeError(
            f"Existing SEED raw cache provenance does not match the requested source: {mismatches}; "
            "rerun with --refresh-cache or use a dedicated cache directory"
        )


def build_seed_raw_trial_cache(
    *,
    seed_root: Path = DEFAULT_SEED_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    refresh: bool = False,
) -> Path:
    output_dir = ensure_dir(output_dir)
    cache_path = output_dir / "cache_seed_raw_trials_30x2500.npz"
    seed_root = Path(seed_root).expanduser().resolve()
    source_files, source_inventory, inventory_sha256 = seed_raw_source_inventory(seed_root)
    if cache_path.exists() and not refresh:
        _validate_seed_cache_provenance(
            cache_path,
            seed_root=seed_root,
            inventory_sha256=inventory_sha256,
        )
        return cache_path

    mapping = seed_to_contest_mapping()
    x_parts: list[np.ndarray] = []
    y_parts: list[int] = []
    subjects: list[str] = []
    sessions: list[str] = []
    trial_ids: list[int] = []

    for path in source_files:
        subject = path.stem.split("_", 1)[0]
        trial_vars = _seed_trial_variables(path)
        selected = [(idx, int(label)) for idx, label in enumerate(SEED_LABELS, start=1) if int(label) in (0, 1)]
        mat = loadmat(path, variable_names=[trial_vars[idx] for idx, _ in selected])
        for trial_idx, label in selected:
            arr = np.asarray(mat[trial_vars[trial_idx]], dtype=np.float32)[mapping.seed_indices, :]
            arr_250 = resample_poly(arr, up=5, down=4, axis=-1).astype(np.float32)
            n_segments = arr_250.shape[1] // TARGET_SAMPLES
            for segment_idx in range(n_segments):
                start = segment_idx * TARGET_SAMPLES
                stop = start + TARGET_SAMPLES
                x_parts.append(arr_250[:, start:stop])
                y_parts.append(label)
                subjects.append(subject)
                sessions.append(path.stem)
                trial_ids.append(trial_idx)

    x = normalize_trials(np.stack(x_parts))
    y = np.asarray(y_parts, dtype=np.int64)
    meta = {
        "cache_schema_version": SEED_RAW_CACHE_SCHEMA_VERSION,
        "source": "SEED Preprocessed_EEG positive/neutral only",
        "seed_root": str(seed_root),
        "source_files": source_inventory,
        "source_inventory_sha256": inventory_sha256,
        "label_policy": SEED_BINARY_LABEL_POLICY,
        "preprocessing": {
            "source_channels": 62,
            "target_channels": 30,
            "source_fs": 200,
            "target_fs": TARGET_FS,
            "resample_poly": {"up": 5, "down": 4},
            "segment_seconds": TARGET_SECONDS,
            "segment_samples": TARGET_SAMPLES,
            "normalization": "per-segment per-channel temporal z-score",
        },
        "shape": list(x.shape),
        "fs": TARGET_FS,
        "seconds": TARGET_SECONDS,
        "subjects": len(set(subjects)),
        "positive": int((y == 1).sum()),
        "neutral": int((y == 0).sum()),
    }
    np.savez_compressed(
        cache_path,
        x=x,
        y=y,
        subjects=np.asarray(subjects, dtype=str),
        sessions=np.asarray(sessions, dtype=str),
        trial_ids=np.asarray(trial_ids, dtype=np.int64),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    return cache_path


def build_contest_raw_trial_cache(
    *,
    contest_root: Path = DEFAULT_CONTEST_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    refresh: bool = False,
) -> Path:
    output_dir = ensure_dir(output_dir)
    cache_path = output_dir / "cache_contest_train_raw_trials_30x2500.npz"
    if cache_path.exists() and not refresh:
        return cache_path

    trials = load_contest_training_trials(contest_root)
    x = normalize_trials(np.stack([trial.x for trial in trials]))
    y = np.asarray([int(trial.y) for trial in trials], dtype=np.int64)
    subjects = np.asarray([trial.user_id for trial in trials], dtype=str)
    trial_ids = np.asarray([trial.trial_id for trial in trials], dtype=np.int64)
    meta = {
        "source": "contest training set",
        "shape": list(x.shape),
        "fs": TARGET_FS,
        "seconds": TARGET_SECONDS,
        "subjects": len(set(subjects.tolist())),
        "positive": int((y == 1).sum()),
        "neutral": int((y == 0).sum()),
    }
    np.savez_compressed(
        cache_path,
        x=x,
        y=y,
        subjects=subjects,
        trial_ids=trial_ids,
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    return cache_path


def build_public_raw_trial_cache(
    *,
    contest_root: Path = DEFAULT_CONTEST_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    refresh: bool = False,
) -> Path:
    output_dir = ensure_dir(output_dir)
    cache_path = output_dir / "cache_public_raw_trials_30x2500.npz"
    if cache_path.exists() and not refresh:
        return cache_path

    trials = load_public_test_trials(contest_root)
    x = normalize_trials(np.stack([trial.x for trial in trials]))
    subjects = np.asarray([trial.user_id for trial in trials], dtype=str)
    trial_ids = np.asarray([trial.trial_id for trial in trials], dtype=np.int64)
    meta = {
        "source": "contest public test set",
        "shape": list(x.shape),
        "fs": TARGET_FS,
        "seconds": TARGET_SECONDS,
        "subjects": len(set(subjects.tolist())),
    }
    np.savez_compressed(
        cache_path,
        x=x,
        subjects=subjects,
        trial_ids=trial_ids,
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    return cache_path


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}

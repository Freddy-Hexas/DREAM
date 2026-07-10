from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.features import BANDS, CONTEST_CHANNELS
from seed_transfer.model import binary_metrics
from seed_transfer.paths import DEFAULT_OUTPUT_DIR, ensure_dir, resolve_path


BAND_GROUPS = {
    "all": tuple(range(5)),
    "tabg": (1, 2, 3, 4),
    "abg": (2, 3, 4),
    "ab": (2, 3),
    "bg": (3, 4),
}


@dataclass(frozen=True)
class Config:
    k: int
    band_group: str
    feature_type: str
    norm_mode: str
    model_name: str
    dep_weight: float

    @property
    def name(self) -> str:
        return (
            f"k{self.k}_{self.band_group}_{self.feature_type}_"
            f"{self.norm_mode}_{self.model_name}_depw{self.dep_weight:g}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Data-driven functional channel clustering experts. Channel clusters are fit only on "
            "training subjects inside each fold, then cluster graph/local experts are selected by "
            "inner subject-wise OOF."
        )
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default="main")
    parser.add_argument("--outer-seeds", type=str, default="2026,2031,2042")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--cluster-ks", type=str, default="3,4,5,6")
    parser.add_argument("--band-groups", type=str, default="all,abg,bg")
    parser.add_argument("--feature-types", type=str, default="graph,summary,graph_summary,local_moe")
    parser.add_argument("--norm-modes", type=str, default="subject_center,subject_zscore")
    parser.add_argument("--models", type=str, default="logreg_c0.03,logreg_c0.1,hgb")
    parser.add_argument("--dep-weights", type=str, default="1.0,2.0")
    parser.add_argument("--cluster-mode", choices=["standard", "consensus"], default="standard")
    parser.add_argument(
        "--consensus-seeds",
        type=str,
        default="2026,2031,2042",
        help="Seeds used only for consensus channel atlas construction when --cluster-mode consensus.",
    )
    parser.add_argument(
        "--consensus-folds",
        type=int,
        default=4,
        help="Subject folds used to build consensus co-clustering atlases inside each training split.",
    )
    parser.add_argument("--top-n-configs", type=str, default="1,3,5")
    parser.add_argument(
        "--selected-top-n",
        type=int,
        default=1,
        help=(
            "Pre-specified top-N ensemble size used for the saved prediction branch. "
            "Other top-N values are reported only as diagnostics."
        ),
    )
    parser.add_argument("--weight-step", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--refresh-corr-cache", action="store_true")
    parser.add_argument("--topk-train", type=int, default=20)
    parser.add_argument("--topk-public", type=int, default=4)
    return parser.parse_args()


def require_sklearn():
    try:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("Install scikit-learn before running this script.") from exc
    return {
        "AgglomerativeClustering": AgglomerativeClustering,
        "ExtraTreesClassifier": ExtraTreesClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "LogisticRegression": LogisticRegression,
        "StandardScaler": StandardScaler,
    }


def is_dep_subjects(subjects: np.ndarray) -> np.ndarray:
    return np.asarray([str(subject).upper().startswith("DEP") for subject in subjects], dtype=bool)


def subject_folds(subjects: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    unique = np.asarray(sorted(set(subjects.tolist())), dtype=str)
    dep = unique[is_dep_subjects(unique)]
    hc = unique[~is_dep_subjects(unique)]
    rng = np.random.default_rng(seed)
    rng.shuffle(hc)
    rng.shuffle(dep)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for group in [hc, dep]:
        for idx, subject in enumerate(group):
            folds[idx % n_folds].append(str(subject))
    return [np.asarray(sorted(fold), dtype=str) for fold in folds]


def topk_by_subject(scores: np.ndarray, subjects: np.ndarray, k: int) -> np.ndarray:
    pred = np.zeros(len(scores), dtype=np.int64)
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        order = idx[np.argsort(scores[idx])[::-1]]
        pred[order[:k]] = 1
    return pred


def rank_by_subject(scores: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float32)
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        if len(idx) == 1:
            out[idx] = 0.5
            continue
        order = np.argsort(scores[idx])
        local = np.empty(len(idx), dtype=np.float32)
        local[order] = np.linspace(0.0, 1.0, len(idx), dtype=np.float32)
        out[idx] = local
    return out


def score_with_groups(y: np.ndarray, scores: np.ndarray, subjects: np.ndarray, k: int) -> dict[str, float]:
    pred = topk_by_subject(scores, subjects, k)
    dep_mask = is_dep_subjects(subjects)
    metrics = binary_metrics(y, pred, scores)
    metrics["hc_accuracy"] = float((pred[~dep_mask] == y[~dep_mask]).mean())
    metrics["dep_accuracy"] = float((pred[dep_mask] == y[dep_mask]).mean())
    return metrics


def video_and_offset(trial_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trial_ids = np.asarray(trial_ids, dtype=np.int64)
    video_id = np.where(trial_ids <= 20, (trial_ids - 1) // 5 + 1, (trial_ids - 21) // 5 + 5).astype(np.int64)
    offset = np.where(trial_ids <= 20, (trial_ids - 1) % 5, (trial_ids - 21) % 5).astype(np.int64)
    return video_id, offset


def proxy_from_offsets(
    scores: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    *,
    offsets: tuple[int, ...] = (1, 3, 4),
    weights: tuple[float, ...] = (0.4, 0.4, 0.2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    video_ids, offs = video_and_offset(trial_ids)
    total = None
    proxy_y = None
    proxy_subjects = None
    for offset, weight in zip(offsets, weights):
        rows = []
        rows_y = []
        rows_subjects = []
        for subject in sorted(set(subjects.tolist())):
            for video_id in range(1, 9):
                idx = np.where((subjects == subject) & (video_ids == video_id) & (offs == offset))[0]
                if len(idx) != 1:
                    raise ValueError(f"Expected one row for {subject} video {video_id} offset {offset}, got {len(idx)}")
                rows.append(float(scores[idx[0]]))
                rows_y.append(int(y[idx[0]]))
                rows_subjects.append(str(subject))
        rows = np.asarray(rows, dtype=np.float32)
        rows_y = np.asarray(rows_y, dtype=np.int64)
        rows_subjects = np.asarray(rows_subjects, dtype=str)
        ranked = rank_by_subject(rows, rows_subjects)
        if total is None:
            total = float(weight) * ranked
            proxy_y = rows_y
            proxy_subjects = rows_subjects
        else:
            if not np.array_equal(proxy_y, rows_y) or not np.array_equal(proxy_subjects, rows_subjects):
                raise ValueError("Proxy rows are not aligned across offsets")
            total += float(weight) * ranked
    assert total is not None and proxy_y is not None and proxy_subjects is not None
    return rank_by_subject(total, proxy_subjects), proxy_y, proxy_subjects


def load_raw_and_summary(output_dir: Path) -> dict[str, np.ndarray]:
    raw_train = output_dir / "cache_contest_train_raw_trials_30x2500.npz"
    raw_public = output_dir / "cache_public_raw_trials_30x2500.npz"
    summary_train = output_dir / "cache_contest_trial_summary.npz"
    summary_public = output_dir / "cache_public_trial_summary_from_raw.npz"
    for path in [raw_train, raw_public, summary_train, summary_public]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required cache: {path}")
    train_raw = np.load(raw_train, allow_pickle=True)
    public_raw = np.load(raw_public, allow_pickle=True)
    train_summary = np.load(summary_train, allow_pickle=True)
    public_summary = np.load(summary_public, allow_pickle=True)
    spans = [tuple(row) for row in train_summary["spans"].tolist()]
    trial_ids = np.asarray([int(row[1]) for row in spans], dtype=np.int64)
    if not np.array_equal(train_raw["y"].astype(np.int64), train_summary["y"].astype(np.int64)):
        raise ValueError("Raw and summary labels are not aligned")
    if not np.array_equal(train_raw["subjects"].astype(str), train_summary["subjects"].astype(str)):
        raise ValueError("Raw and summary subjects are not aligned")
    if not np.array_equal(train_raw["trial_ids"].astype(np.int64), trial_ids):
        raise ValueError("Raw and summary trial ids are not aligned")
    return {
        "raw_x": train_raw["x"].astype(np.float32),
        "y": train_raw["y"].astype(np.int64),
        "subjects": train_raw["subjects"].astype(str),
        "trial_ids": train_raw["trial_ids"].astype(np.int64),
        "summary_x": train_summary["x"].astype(np.float32),
        "public_raw_x": public_raw["x"].astype(np.float32),
        "public_subjects": public_raw["subjects"].astype(str),
        "public_trial_ids": public_raw["trial_ids"].astype(np.int64),
        "public_summary_x": public_summary["x"].astype(np.float32),
    }


def corr_from_signals(signals: np.ndarray) -> np.ndarray:
    centered = signals - signals.mean(axis=-1, keepdims=True)
    denom = np.sqrt(np.sum(centered * centered, axis=-1, keepdims=True))
    denom[denom < 1e-6] = 1.0
    normalized = centered / denom
    corr = np.einsum("nct,ndt->ncd", normalized, normalized, optimize=True)
    return np.clip(corr, -0.999, 0.999).astype(np.float32)


def build_corr_cube(x: np.ndarray, *, batch_size: int, verbose: bool) -> np.ndarray:
    n, c, _ = x.shape
    out = np.empty((n, len(BANDS), c, c), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = x[start:end].astype(np.float32, copy=False)
        if verbose:
            print(f"corr cache batch {start}:{end}", flush=True)
        for band_idx, (_, low, high) in enumerate(BANDS):
            sos = butter(4, [low, high], btype="bandpass", fs=250.0, output="sos")
            filtered = sosfiltfilt(sos, batch, axis=-1).astype(np.float32)
            corr = corr_from_signals(filtered)
            out[start:end, band_idx] = np.arctanh(corr).astype(np.float32)
    return out


def load_or_build_corr_cache(
    output_dir: Path,
    raw_x: np.ndarray,
    public_raw_x: np.ndarray,
    *,
    batch_size: int,
    refresh: bool,
) -> tuple[np.ndarray, np.ndarray]:
    train_cache = output_dir / "cache_contest_channel_fisher_corr_30ch_5bands.npz"
    public_cache = output_dir / "cache_public_channel_fisher_corr_30ch_5bands.npz"
    if train_cache.exists() and public_cache.exists() and not refresh:
        train = np.load(train_cache, allow_pickle=False)["corr"].astype(np.float32)
        public = np.load(public_cache, allow_pickle=False)["corr"].astype(np.float32)
        return train, public
    print("building contest channel Fisher-z correlation cache", flush=True)
    train_corr = build_corr_cube(raw_x, batch_size=batch_size, verbose=True)
    print("building public channel Fisher-z correlation cache", flush=True)
    public_corr = build_corr_cube(public_raw_x, batch_size=batch_size, verbose=True)
    np.savez_compressed(train_cache, corr=train_corr, bands=np.asarray([b[0] for b in BANDS], dtype=object))
    np.savez_compressed(public_cache, corr=public_corr, bands=np.asarray([b[0] for b in BANDS], dtype=object))
    return train_corr, public_corr


def canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    groups = []
    for lab in sorted(set(labels.tolist())):
        members = np.where(labels == lab)[0]
        groups.append((int(members.min()), members))
    out = np.zeros_like(labels, dtype=np.int64)
    for new_lab, (_, members) in enumerate(sorted(groups, key=lambda item: item[0])):
        out[members] = new_lab
    return out


def fit_functional_clusters(corr: np.ndarray, y: np.ndarray, indices: np.ndarray, *, k: int, band_group: str) -> np.ndarray:
    sk = require_sklearn()
    band_idx = np.asarray(BAND_GROUPS[band_group], dtype=np.int64)
    z = corr[indices][:, band_idx]
    strength = np.mean(np.abs(z), axis=(0, 1))
    y_sub = y[indices]
    if np.any(y_sub == 1) and np.any(y_sub == 0):
        pos = np.mean(z[y_sub == 1], axis=(0, 1))
        neg = np.mean(z[y_sub == 0], axis=(0, 1))
        delta = np.abs(pos - neg)
    else:
        delta = np.zeros_like(strength)
    affinity = 0.55 * strength + 0.45 * delta
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 1.0)
    scale = float(np.max(affinity))
    if scale > 1e-6:
        affinity = affinity / scale
    distance = 1.0 - affinity
    np.fill_diagonal(distance, 0.0)
    try:
        model = sk["AgglomerativeClustering"](n_clusters=k, metric="precomputed", linkage="average")
    except TypeError:
        model = sk["AgglomerativeClustering"](n_clusters=k, affinity="precomputed", linkage="average")
    labels = model.fit_predict(distance)
    return canonicalize_labels(labels)


def labels_to_coassociation(labels: np.ndarray) -> np.ndarray:
    coassoc = np.zeros((len(labels), len(labels)), dtype=np.float32)
    for lab in sorted(set(labels.tolist())):
        members = np.where(labels == lab)[0]
        coassoc[np.ix_(members, members)] = 1.0
    return coassoc


def cluster_from_coassociation(coassoc: np.ndarray, *, k: int) -> np.ndarray:
    sk = require_sklearn()
    coassoc = 0.5 * (coassoc + coassoc.T)
    np.fill_diagonal(coassoc, 1.0)
    distance = 1.0 - np.clip(coassoc, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    try:
        model = sk["AgglomerativeClustering"](n_clusters=k, metric="precomputed", linkage="average")
    except TypeError:
        model = sk["AgglomerativeClustering"](n_clusters=k, affinity="precomputed", linkage="average")
    return canonicalize_labels(model.fit_predict(distance))


def fit_consensus_functional_clusters(
    corr: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    indices: np.ndarray,
    *,
    k: int,
    band_group: str,
    seeds: list[int],
    n_folds: int,
) -> np.ndarray:
    coassoc = np.zeros((30, 30), dtype=np.float32)
    count = 0

    full_labels = fit_functional_clusters(corr, y, indices, k=k, band_group=band_group)
    coassoc += labels_to_coassociation(full_labels)
    count += 1

    local_subjects = subjects[indices]
    unique_subjects = np.asarray(sorted(set(local_subjects.tolist())), dtype=str)
    local_folds = max(2, min(int(n_folds), len(unique_subjects)))
    for seed in seeds:
        for heldout_subjects in subject_folds(local_subjects, local_folds, seed):
            sub_idx = indices[~np.isin(local_subjects, heldout_subjects)]
            if len(set(subjects[sub_idx].tolist())) < max(2, k):
                continue
            labels = fit_functional_clusters(corr, y, sub_idx, k=k, band_group=band_group)
            coassoc += labels_to_coassociation(labels)
            count += 1

    if count <= 0:
        return full_labels
    coassoc /= float(count)
    return cluster_from_coassociation(coassoc, k=k)


def cluster_members(labels: np.ndarray) -> list[np.ndarray]:
    return [np.where(labels == lab)[0].astype(np.int64) for lab in range(int(labels.max()) + 1)]


def summary_cluster_features(summary_x: np.ndarray, labels: np.ndarray, band_idx: np.ndarray) -> np.ndarray:
    k = int(labels.max()) + 1
    mean_cb = summary_x[:, 0:150].reshape(len(summary_x), 30, 5)
    std_cb = summary_x[:, 150:300].reshape(len(summary_x), 30, 5)
    med_cb = summary_x[:, 300:450].reshape(len(summary_x), 30, 5)
    parts: list[np.ndarray] = []
    for lab in range(k):
        members = np.where(labels == lab)[0]
        parts.extend(
            [
                mean_cb[:, members][:, :, band_idx].mean(axis=1),
                std_cb[:, members][:, :, band_idx].mean(axis=1),
                med_cb[:, members][:, :, band_idx].mean(axis=1),
            ]
        )
    sizes = np.asarray([(labels == lab).sum() / 30.0 for lab in range(k)], dtype=np.float32)
    size_block = np.repeat(sizes.reshape(1, -1), len(summary_x), axis=0)
    parts.append(size_block)
    return np.hstack(parts).astype(np.float32)


def graph_cluster_features(corr: np.ndarray, labels: np.ndarray, band_idx: np.ndarray) -> np.ndarray:
    members = cluster_members(labels)
    z = corr[:, band_idx]
    parts: list[np.ndarray] = []
    for ch in members:
        if len(ch) >= 2:
            upper = np.triu_indices(len(ch), k=1)
            parts.append(z[:, :, ch][:, :, :, ch][:, :, upper[0], upper[1]].mean(axis=2))
        else:
            parts.append(np.zeros((len(corr), len(band_idx)), dtype=np.float32))
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            parts.append(z[:, :, members[i]][:, :, :, members[j]].mean(axis=(2, 3)))
    for i, ch in enumerate(members):
        other = np.setdiff1d(np.arange(30), ch)
        if len(other):
            parts.append(np.abs(z[:, :, ch][:, :, :, other]).mean(axis=(2, 3)))
    return np.hstack(parts).astype(np.float32)


def local_cluster_feature_list(summary_x: np.ndarray, corr: np.ndarray, labels: np.ndarray, band_idx: np.ndarray) -> list[np.ndarray]:
    members = cluster_members(labels)
    mean_cb = summary_x[:, 0:150].reshape(len(summary_x), 30, 5)
    std_cb = summary_x[:, 150:300].reshape(len(summary_x), 30, 5)
    med_cb = summary_x[:, 300:450].reshape(len(summary_x), 30, 5)
    z = corr[:, band_idx]
    out: list[np.ndarray] = []
    for i, ch in enumerate(members):
        parts = [
            mean_cb[:, ch][:, :, band_idx].mean(axis=1),
            std_cb[:, ch][:, :, band_idx].mean(axis=1),
            med_cb[:, ch][:, :, band_idx].mean(axis=1),
        ]
        if len(ch) >= 2:
            upper = np.triu_indices(len(ch), k=1)
            parts.append(z[:, :, ch][:, :, :, ch][:, :, upper[0], upper[1]].mean(axis=2))
        else:
            parts.append(np.zeros((len(summary_x), len(band_idx)), dtype=np.float32))
        for j, other in enumerate(members):
            if i == j:
                continue
            parts.append(z[:, :, ch][:, :, :, other].mean(axis=(2, 3)))
        out.append(np.hstack(parts).astype(np.float32))
    return out


def make_features(summary_x: np.ndarray, corr: np.ndarray, labels: np.ndarray, cfg: Config) -> np.ndarray | list[np.ndarray]:
    band_idx = np.asarray(BAND_GROUPS[cfg.band_group], dtype=np.int64)
    if cfg.feature_type == "graph":
        return graph_cluster_features(corr, labels, band_idx)
    if cfg.feature_type == "summary":
        return summary_cluster_features(summary_x, labels, band_idx)
    if cfg.feature_type == "graph_summary":
        return np.hstack(
            [
                graph_cluster_features(corr, labels, band_idx),
                summary_cluster_features(summary_x, labels, band_idx),
            ]
        ).astype(np.float32)
    if cfg.feature_type == "local_moe":
        return local_cluster_feature_list(summary_x, corr, labels, band_idx)
    raise ValueError(f"Unknown feature type: {cfg.feature_type}")


def normalize_by_subject(x: np.ndarray, subjects: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return x.astype(np.float32, copy=True)
    out = np.empty_like(x, dtype=np.float32)
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        block = x[idx]
        mean = block.mean(axis=0, keepdims=True)
        if mode == "subject_center":
            out[idx] = block - mean
        elif mode == "subject_zscore":
            scale = block.std(axis=0, keepdims=True)
            scale[scale < 1e-6] = 1.0
            out[idx] = (block - mean) / scale
        else:
            raise ValueError(f"Unknown norm mode: {mode}")
    return out.astype(np.float32)


def sample_weight(y: np.ndarray, subjects: np.ndarray, dep_weight: float) -> np.ndarray:
    n = len(y)
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    weights = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg)).astype(np.float32)
    if dep_weight != 1.0:
        weights[is_dep_subjects(subjects)] *= float(dep_weight)
    weights /= max(float(weights.mean()), 1e-6)
    return weights.astype(np.float32)


def make_model(model_name: str, seed: int):
    sk = require_sklearn()
    if model_name.startswith("logreg_c"):
        c_value = float(model_name.replace("logreg_c", ""))
        return sk["LogisticRegression"](C=c_value, solver="lbfgs", max_iter=4000, random_state=seed)
    if model_name == "hgb":
        return sk["HistGradientBoostingClassifier"](
            max_iter=90,
            learning_rate=0.035,
            max_leaf_nodes=15,
            l2_regularization=0.25,
            random_state=seed,
        )
    if model_name == "extra_trees":
        return sk["ExtraTreesClassifier"](
            n_estimators=220,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_predict_matrix(
    x_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
    x_eval: np.ndarray,
    cfg: Config,
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    sk = require_sklearn()
    scaler = sk["StandardScaler"]()
    x_train_s = scaler.fit_transform(x_train)
    x_eval_s = scaler.transform(x_eval)
    model = make_model(cfg.model_name, seed)
    weights = sample_weight(y_train, subjects_train, cfg.dep_weight)
    try:
        model.fit(x_train_s, y_train, sample_weight=weights)
    except TypeError:
        model.fit(x_train_s, y_train)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x_eval_s)[:, 1].astype(np.float32)
    else:
        raw = model.decision_function(x_eval_s).astype(np.float32)
        scores = (1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))).astype(np.float32)
    return scores, {"scaler": scaler, "model": model}


def fit_predict_config(
    summary_x: np.ndarray,
    corr: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    cfg: Config,
    *,
    labels: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    train_features = make_features(summary_x[train_idx], corr[train_idx], labels, cfg)
    eval_features = make_features(summary_x[eval_idx], corr[eval_idx], labels, cfg)
    if cfg.feature_type != "local_moe":
        x_train = normalize_by_subject(train_features, subjects[train_idx], cfg.norm_mode)  # type: ignore[arg-type]
        x_eval = normalize_by_subject(eval_features, subjects[eval_idx], cfg.norm_mode)  # type: ignore[arg-type]
        return fit_predict_matrix(x_train, y[train_idx], subjects[train_idx], x_eval, cfg, seed=seed)

    train_list = train_features  # type: ignore[assignment]
    eval_list = eval_features  # type: ignore[assignment]
    local_scores = []
    bundles = []
    for cluster_id, (x_train_raw, x_eval_raw) in enumerate(zip(train_list, eval_list)):
        x_train = normalize_by_subject(x_train_raw, subjects[train_idx], cfg.norm_mode)
        x_eval = normalize_by_subject(x_eval_raw, subjects[eval_idx], cfg.norm_mode)
        scores, bundle = fit_predict_matrix(
            x_train,
            y[train_idx],
            subjects[train_idx],
            x_eval,
            cfg,
            seed=seed + cluster_id * 17,
        )
        local_scores.append(rank_by_subject(scores, subjects[eval_idx]))
        bundles.append(bundle)
    scores = np.mean(np.vstack(local_scores), axis=0).astype(np.float32)
    return scores, {"local_bundles": bundles}


def simplex_weights(n: int, step: float):
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-6:
        raise ValueError("--weight-step must divide 1.0")

    def rec(remaining: int, slots: int):
        if slots == 1:
            yield [remaining]
            return
        for value in range(remaining + 1):
            for tail in rec(remaining - value, slots - 1):
                yield [value] + tail

    for counts in rec(units, n):
        yield np.asarray(counts, dtype=np.float32) / float(units)


def best_weighted_combo(
    matrix: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    candidate_indices: list[int],
    *,
    k: int,
    step: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    sub = matrix[:, candidate_indices]
    best_scores = None
    best_weights = None
    best_metrics = None
    for weights in simplex_weights(sub.shape[1], step):
        scores = np.sum(sub * weights.reshape(1, -1), axis=1).astype(np.float32)
        metrics = score_with_groups(y, scores, subjects, k)
        if best_metrics is None or (
            metrics["accuracy"],
            metrics["dep_accuracy"],
            metrics["hc_accuracy"],
        ) > (
            best_metrics["accuracy"],
            best_metrics["dep_accuracy"],
            best_metrics["hc_accuracy"],
        ):
            best_scores = scores
            best_weights = weights.astype(np.float32)
            best_metrics = metrics
    assert best_scores is not None and best_weights is not None and best_metrics is not None
    return best_scores, best_weights, best_metrics


def select_config_combo(
    inner_matrix: np.ndarray,
    inner_y: np.ndarray,
    inner_subjects: np.ndarray,
    eval_matrix: np.ndarray,
    configs: list[Config],
    *,
    top_n: int,
    k: int,
    weight_step: float,
) -> tuple[np.ndarray, dict[str, object]]:
    accuracies = [
        score_with_groups(inner_y, inner_matrix[:, idx], inner_subjects, k)["accuracy"]
        for idx in range(inner_matrix.shape[1])
    ]
    chosen = list(np.argsort(accuracies)[::-1][:top_n])
    _, weights, inner_metrics = best_weighted_combo(
        inner_matrix,
        inner_y,
        inner_subjects,
        chosen,
        k=k,
        step=weight_step,
    )
    scores = np.sum(eval_matrix[:, chosen] * weights.reshape(1, -1), axis=1).astype(np.float32)
    return scores, {
        "chosen_configs": [configs[idx].name for idx in chosen],
        "chosen_indices": ",".join(str(idx) for idx in chosen),
        "weights": ",".join(f"{float(w):.3f}" for w in weights),
        "inner_accuracy": inner_metrics["accuracy"],
        "inner_hc_accuracy": inner_metrics["hc_accuracy"],
        "inner_dep_accuracy": inner_metrics["dep_accuracy"],
    }


def predict_config_matrix(
    summary_x: np.ndarray,
    corr: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    configs: list[Config],
    *,
    seed: int,
    cluster_mode: str,
    consensus_seeds: list[int],
    consensus_folds: int,
) -> tuple[np.ndarray, dict[tuple[int, str], np.ndarray]]:
    matrix = np.zeros((len(eval_idx), len(configs)), dtype=np.float32)
    cluster_cache: dict[tuple[int, str], np.ndarray] = {}
    for cfg_idx, cfg in enumerate(configs):
        key = (cfg.k, cfg.band_group)
        if key not in cluster_cache:
            if cluster_mode == "consensus":
                cluster_cache[key] = fit_consensus_functional_clusters(
                    corr,
                    y,
                    subjects,
                    train_idx,
                    k=cfg.k,
                    band_group=cfg.band_group,
                    seeds=consensus_seeds,
                    n_folds=consensus_folds,
                )
            else:
                cluster_cache[key] = fit_functional_clusters(corr, y, train_idx, k=cfg.k, band_group=cfg.band_group)
        labels = cluster_cache[key]
        scores, _ = fit_predict_config(
            summary_x,
            corr,
            y,
            subjects,
            train_idx,
            eval_idx,
            cfg,
            labels=labels,
            seed=seed + cfg_idx * 31,
        )
        matrix[:, cfg_idx] = scores
    return matrix, cluster_cache


def build_configs(args: argparse.Namespace) -> list[Config]:
    ks = [int(part.strip()) for part in args.cluster_ks.split(",") if part.strip()]
    band_groups = [part.strip() for part in args.band_groups.split(",") if part.strip()]
    feature_types = [part.strip() for part in args.feature_types.split(",") if part.strip()]
    norm_modes = [part.strip() for part in args.norm_modes.split(",") if part.strip()]
    model_names = [part.strip() for part in args.models.split(",") if part.strip()]
    dep_weights = [float(part.strip()) for part in args.dep_weights.split(",") if part.strip()]
    for group in band_groups:
        if group not in BAND_GROUPS:
            raise ValueError(f"Unknown band group: {group}")
    configs = []
    for k in ks:
        for band_group in band_groups:
            for feature_type in feature_types:
                for norm_mode in norm_modes:
                    for model_name in model_names:
                        for dep_weight in dep_weights:
                            configs.append(Config(k, band_group, feature_type, norm_mode, model_name, dep_weight))
    return configs


def cluster_description(labels: np.ndarray) -> dict[str, list[str]]:
    desc = {}
    for lab in range(int(labels.max()) + 1):
        desc[f"cluster_{lab}"] = [CONTEST_CHANNELS[idx] for idx in np.where(labels == lab)[0]]
    return desc


def main() -> None:
    args = parse_args()
    require_sklearn()
    output_dir = ensure_dir(resolve_path(args.output_dir, DEFAULT_OUTPUT_DIR))
    tag = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in args.tag.strip()) or "main"
    report_dir = ensure_dir(output_dir / f"functional_cluster_expert_{tag}")
    data = load_raw_and_summary(output_dir)
    corr, public_corr = load_or_build_corr_cache(
        output_dir,
        data["raw_x"],
        data["public_raw_x"],
        batch_size=args.batch_size,
        refresh=args.refresh_corr_cache,
    )
    configs = build_configs(args)
    top_n_values = [int(part.strip()) for part in args.top_n_configs.split(",") if part.strip()]
    if args.selected_top_n not in top_n_values:
        raise ValueError("--selected-top-n must be included in --top-n-configs")
    seeds = [int(part.strip()) for part in args.outer_seeds.split(",") if part.strip()]
    consensus_seeds = [int(part.strip()) for part in args.consensus_seeds.split(",") if part.strip()]
    y = data["y"]
    subjects = data["subjects"]
    trial_ids = data["trial_ids"]
    print(
        f"loaded raw={data['raw_x'].shape}, corr={corr.shape}, summary={data['summary_x'].shape}, configs={len(configs)}",
        flush=True,
    )

    seed_scores: list[np.ndarray] = []
    seed_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    selected_counter: Counter[str] = Counter()
    selected_counter_by_topn: dict[int, Counter[str]] = {top_n: Counter() for top_n in top_n_values}
    cluster_counter: defaultdict[str, Counter[str]] = defaultdict(Counter)
    base_oof_matrices: list[np.ndarray] = []

    for seed in seeds:
        print(f"\n=== outer seed {seed} ===", flush=True)
        seed_oof_by_topn = {top_n: np.zeros(len(y), dtype=np.float32) for top_n in top_n_values}
        fold_base_oof = np.zeros((len(y), len(configs)), dtype=np.float32)
        for fold_idx, val_subjects in enumerate(subject_folds(subjects, args.folds, seed), start=1):
            val_idx = np.where(np.isin(subjects, val_subjects))[0]
            train_idx = np.where(~np.isin(subjects, val_subjects))[0]
            print(
                f"seed={seed} fold={fold_idx}/{args.folds}: "
                f"train_subjects={len(set(subjects[train_idx].tolist()))} val_subjects={len(val_subjects)}",
                flush=True,
            )
            val_matrix, outer_clusters = predict_config_matrix(
                data["summary_x"],
                corr,
                y,
                subjects,
                train_idx,
                val_idx,
                configs,
                seed=seed + fold_idx * 10000,
                cluster_mode=args.cluster_mode,
                consensus_seeds=consensus_seeds,
                consensus_folds=args.consensus_folds,
            )
            fold_base_oof[val_idx] = val_matrix
            for key, labels in outer_clusters.items():
                cluster_counter[f"seed{seed}_fold{fold_idx}_k{key[0]}_{key[1]}"].update(
                    [";".join(",".join(cluster) for cluster in cluster_description(labels).values())]
                )

            train_subjects = subjects[train_idx]
            inner_matrix = np.zeros((len(train_idx), len(configs)), dtype=np.float32)
            for inner_idx, inner_val_subjects in enumerate(subject_folds(train_subjects, args.inner_folds, seed + fold_idx), start=1):
                inner_val_local = np.where(np.isin(train_subjects, inner_val_subjects))[0]
                inner_train_local = np.where(~np.isin(train_subjects, inner_val_subjects))[0]
                inner_val_idx = train_idx[inner_val_local]
                inner_train_idx = train_idx[inner_train_local]
                inner_pred, _ = predict_config_matrix(
                    data["summary_x"],
                    corr,
                    y,
                    subjects,
                    inner_train_idx,
                    inner_val_idx,
                    configs,
                    seed=seed + fold_idx * 10000 + inner_idx * 1000,
                    cluster_mode=args.cluster_mode,
                    consensus_seeds=consensus_seeds,
                    consensus_folds=args.consensus_folds,
                )
                inner_matrix[inner_val_local] = inner_pred
                print(f"  inner {inner_idx}/{args.inner_folds} done", flush=True)

            for top_n in top_n_values:
                scores, payload = select_config_combo(
                    inner_matrix,
                    y[train_idx],
                    train_subjects,
                    val_matrix,
                    configs,
                    top_n=top_n,
                    k=args.topk_train,
                    weight_step=args.weight_step,
                )
                seed_oof_by_topn[top_n][val_idx] = scores
                for name in payload["chosen_configs"]:
                    selected_counter.update([str(name)])
                    selected_counter_by_topn[top_n].update([str(name)])
                metrics = score_with_groups(y[val_idx], scores, subjects[val_idx], args.topk_train)
                fold_rows.append(
                    {
                        "seed": seed,
                        "fold": fold_idx,
                        "top_n": top_n,
                        **payload,
                        **metrics,
                    }
                )
                print(
                    f"  selected_top{top_n}: val={metrics['accuracy']:.4f} "
                    f"HC={metrics['hc_accuracy']:.4f} DEP={metrics['dep_accuracy']:.4f} "
                    f"inner={payload['inner_accuracy']:.4f}",
                    flush=True,
                )

        topn_metrics = []
        for top_n, scores in seed_oof_by_topn.items():
            metrics = score_with_groups(y, scores, subjects, args.topk_train)
            proxy_scores, proxy_y, proxy_subjects = proxy_from_offsets(scores, y, subjects, trial_ids)
            proxy_metrics = score_with_groups(proxy_y, proxy_scores, proxy_subjects, args.topk_public)
            topn_metrics.append((top_n, metrics, proxy_metrics, scores))
            seed_rows.append(
                {
                    "seed": seed,
                    "top_n": top_n,
                    "trial_accuracy": metrics["accuracy"],
                    "trial_hc_accuracy": metrics["hc_accuracy"],
                    "trial_dep_accuracy": metrics["dep_accuracy"],
                    "proxy_accuracy": proxy_metrics["accuracy"],
                    "proxy_hc_accuracy": proxy_metrics["hc_accuracy"],
                    "proxy_dep_accuracy": proxy_metrics["dep_accuracy"],
                }
            )
            print(
                f"seed={seed} top{top_n}: trial={metrics['accuracy']:.4f}, "
                f"proxy={proxy_metrics['accuracy']:.4f} HC={proxy_metrics['hc_accuracy']:.4f} "
                f"DEP={proxy_metrics['dep_accuracy']:.4f}",
                flush=True,
            )
        selected_scores = seed_oof_by_topn[args.selected_top_n]
        seed_scores.append(rank_by_subject(selected_scores, subjects))
        ranked_base = np.column_stack(
            [rank_by_subject(fold_base_oof[:, cfg_idx], subjects) for cfg_idx in range(fold_base_oof.shape[1])]
        ).astype(np.float32)
        base_oof_matrices.append(ranked_base)
        print(f"seed={seed} uses pre-specified top_n={args.selected_top_n} for seed-level averaging", flush=True)

    mean_scores = rank_by_subject(np.mean(np.vstack(seed_scores), axis=0), subjects)
    trial_metrics = score_with_groups(y, mean_scores, subjects, args.topk_train)
    proxy_scores, proxy_y, proxy_subjects = proxy_from_offsets(mean_scores, y, subjects, trial_ids)
    proxy_metrics = score_with_groups(proxy_y, proxy_scores, proxy_subjects, args.topk_public)
    print(
        f"\nmean selected scores: trial={trial_metrics['accuracy']:.4f}, "
        f"proxy={proxy_metrics['accuracy']:.4f} HC={proxy_metrics['hc_accuracy']:.4f} DEP={proxy_metrics['dep_accuracy']:.4f}",
        flush=True,
    )

    selected_counter_for_final = selected_counter_by_topn[args.selected_top_n]
    if not selected_counter_for_final:
        selected_counter_for_final = selected_counter
    selected_names = [name for name, _ in selected_counter_for_final.most_common(args.selected_top_n)]
    if not selected_names:
        raise RuntimeError("No configs were selected")
    selected_indices = [idx for idx, cfg in enumerate(configs) if cfg.name in selected_names]
    count_by_name = dict(selected_counter_for_final)
    full_weights = np.asarray(
        [float(count_by_name.get(name, 0)) for name in selected_names],
        dtype=np.float32,
    )
    if float(full_weights.sum()) <= 0:
        full_weights[:] = 1.0
    full_weights = full_weights / float(full_weights.sum())
    honest_base_mean = np.mean(np.stack(base_oof_matrices, axis=0), axis=0).astype(np.float32)
    honest_selected_scores = np.sum(honest_base_mean[:, selected_indices] * full_weights.reshape(1, -1), axis=1)
    honest_selected_metrics = score_with_groups(y, honest_selected_scores, subjects, args.topk_train)
    public_matrix = np.zeros((len(data["public_subjects"]), len(selected_indices)), dtype=np.float32)
    public_bundles = {}
    for out_col, cfg_idx in enumerate(selected_indices):
        cfg = configs[cfg_idx]
        if args.cluster_mode == "consensus":
            labels = fit_consensus_functional_clusters(
                corr,
                y,
                subjects,
                np.arange(len(y)),
                k=cfg.k,
                band_group=cfg.band_group,
                seeds=consensus_seeds,
                n_folds=args.consensus_folds,
            )
        else:
            labels = fit_functional_clusters(corr, y, np.arange(len(y)), k=cfg.k, band_group=cfg.band_group)
        scores, bundle = fit_predict_config(
            np.vstack([data["summary_x"], data["public_summary_x"]]),
            np.concatenate([corr, public_corr], axis=0),
            y,
            np.concatenate([subjects, data["public_subjects"]]),
            np.arange(len(y)),
            np.arange(len(y), len(y) + len(data["public_subjects"])),
            cfg,
            labels=labels,
            seed=999101 + cfg_idx,
        )
        public_matrix[:, out_col] = scores
        public_bundles[cfg.name] = bundle
    public_scores = np.sum(public_matrix * full_weights.reshape(1, -1), axis=1).astype(np.float32)
    public_rank = rank_by_subject(public_scores, data["public_subjects"])
    public_labels = topk_by_subject(public_scores, data["public_subjects"], args.topk_public)
    public_df = pd.DataFrame(
        {
            "user_id": data["public_subjects"],
            "trial_id": data["public_trial_ids"],
            "score": public_scores,
            "rank_probability": public_rank,
            "Emotion_label": public_labels,
        }
    )

    pred_path = output_dir / f"predictions_functional_cluster_expert_{tag}.npz"
    final_source = {
        "type": "frequent_nested_configs",
        "selected_top_n": args.selected_top_n,
        "selected_configs": selected_names,
        "selected_weights": [float(x) for x in full_weights],
        "honest_selected_config_trial_metrics": honest_selected_metrics,
        "cluster_mode": args.cluster_mode,
        "note": "contest_oof is mean rank of seed-wise nested OOF scores. Public weights are frequency weights from nested inner selections, not optimized on full-data self-predictions.",
    }
    np.savez_compressed(
        pred_path,
        contest_oof=mean_scores.astype(np.float32),
        contest_raw_scores=mean_scores.astype(np.float32),
        contest_y=y,
        contest_subjects=subjects,
        contest_trial_ids=trial_ids,
        public_probs=public_rank.astype(np.float32),
        public_raw_scores=public_scores.astype(np.float32),
        public_subjects=data["public_subjects"],
        public_trial_ids=data["public_trial_ids"],
        threshold=np.array([0.5], dtype=np.float32),
        final_source=np.asarray([json.dumps(final_source, ensure_ascii=False)], dtype=object),
        proxy_oof=proxy_scores.astype(np.float32),
        proxy_y=proxy_y,
        proxy_subjects=proxy_subjects,
    )
    public_df[["user_id", "trial_id", "Emotion_label"]].to_excel(
        report_dir / f"public_test_submission_functional_cluster_expert_{tag}_top4.xlsx",
        index=False,
    )
    public_df.to_excel(report_dir / f"public_test_prediction_details_functional_cluster_expert_{tag}_top4.xlsx", index=False)

    config_df = pd.DataFrame(
        [
            {
                "index": idx,
                "name": cfg.name,
                "k": cfg.k,
                "band_group": cfg.band_group,
                "feature_type": cfg.feature_type,
                "norm_mode": cfg.norm_mode,
                "model_name": cfg.model_name,
                "dep_weight": cfg.dep_weight,
            }
            for idx, cfg in enumerate(configs)
        ]
    )
    selected_df = pd.DataFrame(selected_counter.most_common(), columns=["config", "selected_count"])
    cluster_rows = []
    for key, counter in cluster_counter.items():
        cluster_rows.append({"fold_cluster_key": key, "cluster_signature": counter.most_common(1)[0][0]})
    with pd.ExcelWriter(report_dir / f"functional_cluster_expert_{tag}_report.xlsx") as writer:
        pd.DataFrame(seed_rows).to_excel(writer, sheet_name="seed_metrics", index=False)
        pd.DataFrame(fold_rows).to_excel(writer, sheet_name="fold_selection", index=False)
        pd.DataFrame([{"variant": "mean_seed_nested", **trial_metrics, **{f"proxy_{k}": v for k, v in proxy_metrics.items()}}]).to_excel(
            writer,
            sheet_name="mean_metrics",
            index=False,
        )
        selected_df.to_excel(writer, sheet_name="selected_frequency", index=False)
        config_df.to_excel(writer, sheet_name="configs", index=False)
        pd.DataFrame(cluster_rows).to_excel(writer, sheet_name="cluster_signatures", index=False)
        public_df.to_excel(writer, sheet_name="public_top4", index=False)

    joblib.dump(
        {
            "final_source": final_source,
            "public_bundles": public_bundles,
            "configs": configs,
            "args": vars(args),
        },
        report_dir / f"functional_cluster_expert_{tag}_models.joblib",
    )
    report = {
        "mean_seed_trial_metrics": trial_metrics,
        "mean_seed_proxy_metrics": proxy_metrics,
        "seed_metrics": seed_rows,
        "selected_frequency_top20": selected_counter.most_common(20),
        "final_source": final_source,
        "selected_top_n": args.selected_top_n,
        "public_positive_count": int((public_df["Emotion_label"] == 1).sum()),
        "public_neutral_count": int((public_df["Emotion_label"] == 0).sum()),
        "outputs": {
            "predictions": str(pred_path),
            "report": str(report_dir / f"functional_cluster_expert_{tag}_report.xlsx"),
            "submission": str(report_dir / f"public_test_submission_functional_cluster_expert_{tag}_top4.xlsx"),
            "model": str(report_dir / f"functional_cluster_expert_{tag}_models.joblib"),
        },
        "args": vars(args),
    }
    (report_dir / f"functional_cluster_expert_{tag}_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.paths import DEFAULT_OUTPUT_DIR, ensure_dir, resolve_path

from run_functional_cluster_expert import rank_by_subject, score_with_groups, subject_folds, topk_by_subject, video_and_offset


DEFAULT_CANDIDATES = (
    "base_ensemble=predictions_weighted_offset_source_ensemble_main_w0134.npz,"
    "global_fc=predictions_functional_cluster_blend_alpha_nested.npz,"
    "dep_gate=predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz,"
    "std_fc=predictions_functional_cluster_expert_focused_top3_v1.npz,"
    "cons_fc=predictions_functional_cluster_expert_consensus_top3_v1.npz,"
    "disease=predictions_disease_aware_ensemble.npz,"
    "supcon=predictions_supcon_mlp_main_h96.npz,"
    "eegnet_coral=predictions_eegnet_coral.npz,"
    "modma=predictions_modma_softgate.npz,"
    "video_proto=predictions_video_prototype_offset_main_proto.npz"
)


@dataclass(frozen=True)
class BoundaryConfig:
    source: str
    window: str
    alpha: float
    margin: float

    @property
    def complexity(self) -> int:
        if self.window == "none":
            return 0
        return {"pair45": 1, "ranks3_6": 2, "ranks2_7": 3}[self.window]

    @property
    def name(self) -> str:
        if self.window == "none":
            return "identity"
        return f"{self.window}:{self.source}:alpha{self.alpha:g}:margin{self.margin:g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Boundary-only reranking for the 8-trial Top-4 task. The base ranking is kept fixed "
            "except around the 4/5 boundary or a small boundary window."
        )
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default="main")
    parser.add_argument("--base-source", type=str, default="predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz")
    parser.add_argument("--candidate-sources", type=str, default=DEFAULT_CANDIDATES)
    parser.add_argument("--outer-seeds", type=str, default="2026,2031,2042")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--windows", type=str, default="pair45,ranks3_6")
    parser.add_argument("--alphas", type=str, default="0.25,0.5,0.75,1.0")
    parser.add_argument("--margins", type=str, default="0,0.05,0.1")
    parser.add_argument("--offsets", type=str, default="1,3,4")
    parser.add_argument("--offset-weights", type=str, default="0.4,0.4,0.2")
    parser.add_argument("--topk", type=int, default=4)
    return parser.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_sources(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, rel = part.split("=", 1)
        else:
            rel = part
            name = Path(part).stem.replace("predictions_", "")
        out[name.strip()] = rel.strip()
    if not out:
        raise ValueError("At least one candidate source is required")
    return out


def load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def proxy_from_contest(
    data,
    *,
    offsets: list[int],
    offset_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = data["contest_y"].astype(np.int64)
    subjects = data["contest_subjects"].astype(str)
    trial_ids = data["contest_trial_ids"].astype(np.int64)
    scores = data["contest_oof"].astype(np.float32)
    video_ids, offs = video_and_offset(trial_ids)
    total = None
    proxy_y = None
    proxy_subjects = None
    for local_idx, offset in enumerate(offsets):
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
            total = float(offset_weights[local_idx]) * ranked
            proxy_y = rows_y
            proxy_subjects = rows_subjects
        else:
            if not np.array_equal(proxy_y, rows_y) or not np.array_equal(proxy_subjects, rows_subjects):
                raise ValueError("Proxy rows are not aligned across offsets")
            total += float(offset_weights[local_idx]) * ranked
    assert total is not None and proxy_y is not None and proxy_subjects is not None
    return rank_by_subject(total, proxy_subjects), proxy_y, proxy_subjects


def load_source(path: Path, *, offsets: list[int], offset_weights: np.ndarray) -> dict[str, np.ndarray]:
    data = load_npz(path)
    files = set(data.files)
    if {"proxy_oof", "proxy_y", "proxy_subjects"}.issubset(files):
        proxy_scores = rank_by_subject(data["proxy_oof"].astype(np.float32), data["proxy_subjects"].astype(str))
        proxy_y = data["proxy_y"].astype(np.int64)
        proxy_subjects = data["proxy_subjects"].astype(str)
    elif {"weighted_proxy_scores", "weighted_proxy_y", "weighted_proxy_subjects"}.issubset(files):
        proxy_scores = rank_by_subject(data["weighted_proxy_scores"].astype(np.float32), data["weighted_proxy_subjects"].astype(str))
        proxy_y = data["weighted_proxy_y"].astype(np.int64)
        proxy_subjects = data["weighted_proxy_subjects"].astype(str)
    elif {"contest_oof", "contest_y", "contest_subjects", "contest_trial_ids"}.issubset(files):
        proxy_scores, proxy_y, proxy_subjects = proxy_from_contest(data, offsets=offsets, offset_weights=offset_weights)
    else:
        raise KeyError(f"{path.name} does not contain proxy or contest OOF fields")

    public_subjects = data["public_subjects"].astype(str)
    public_scores = rank_by_subject(data["public_probs"].astype(np.float32), public_subjects)
    return {
        "proxy": proxy_scores.astype(np.float32),
        "y": proxy_y,
        "subjects": proxy_subjects,
        "public": public_scores.astype(np.float32),
        "public_subjects": public_subjects,
        "public_trial_ids": data["public_trial_ids"].astype(np.int64),
    }


def align_public_scores(
    scores: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    target_subjects: np.ndarray,
    target_trial_ids: np.ndarray,
) -> np.ndarray:
    mapping = {(str(subject), int(trial_id)): float(score) for score, subject, trial_id in zip(scores, subjects, trial_ids)}
    return np.asarray([mapping[(str(subject), int(trial_id))] for subject, trial_id in zip(target_subjects, target_trial_ids)], dtype=np.float32)


def window_positions(window: str, k: int, n: int) -> np.ndarray:
    if window == "none":
        return np.asarray([], dtype=np.int64)
    if window == "pair45":
        start, end = k - 1, k + 1
    elif window == "ranks3_6":
        start, end = k - 2, k + 2
    elif window == "ranks2_7":
        start, end = k - 3, k + 3
    else:
        raise ValueError(f"Unknown window: {window}")
    start = max(0, start)
    end = min(n, end)
    return np.arange(start, end, dtype=np.int64)


def apply_boundary_config(base: np.ndarray, candidate: np.ndarray, subjects: np.ndarray, cfg: BoundaryConfig, *, topk: int) -> np.ndarray:
    if cfg.window == "none":
        return rank_by_subject(base, subjects)
    out = np.zeros(len(base), dtype=np.float32)
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        order = idx[np.argsort(base[idx])[::-1]]
        pos = window_positions(cfg.window, topk, len(order))
        final_order = order.copy()
        if len(pos) >= 2:
            win = order[pos]
            local = (1.0 - cfg.alpha) * base[win] + cfg.alpha * candidate[win]
            current_local = base[win]
            should_reorder = True
            if cfg.margin > 0:
                # Require the alternative local ordering to beat the current boundary by a minimum margin.
                alt_order = np.argsort(local)[::-1]
                cur_order = np.argsort(current_local)[::-1]
                should_reorder = bool(
                    not np.array_equal(alt_order, cur_order)
                    and float(np.max(local) - np.min(local)) >= cfg.margin
                )
            if should_reorder:
                final_order[pos] = win[np.argsort(local)[::-1]]
        values = np.linspace(1.0, 0.0, len(final_order), dtype=np.float32)
        out[final_order] = values
    return out


def build_configs(source_names: list[str], windows: list[str], alphas: list[float], margins: list[float]) -> list[BoundaryConfig]:
    configs = [BoundaryConfig("__base__", "none", 0.0, 0.0)]
    for window in windows:
        for source in source_names:
            for alpha in alphas:
                for margin in margins:
                    configs.append(BoundaryConfig(source, window, float(alpha), float(margin)))
    unique = {}
    for cfg in configs:
        unique[cfg.name] = cfg
    return list(unique.values())


def select_config(
    configs: list[BoundaryConfig],
    base: np.ndarray,
    matrix: dict[str, np.ndarray],
    y: np.ndarray,
    subjects: np.ndarray,
    train_mask: np.ndarray,
    *,
    topk: int,
) -> tuple[BoundaryConfig, dict[str, float]]:
    best_cfg = configs[0]
    best_metrics = None
    best_key = None
    for cfg in configs:
        candidate = base if cfg.window == "none" else matrix[cfg.source]
        scores = apply_boundary_config(base[train_mask], candidate[train_mask], subjects[train_mask], cfg, topk=topk)
        metrics = score_with_groups(y[train_mask], scores, subjects[train_mask], topk)
        key = (metrics["accuracy"], metrics["dep_accuracy"], metrics["hc_accuracy"], -cfg.complexity, -cfg.alpha)
        if best_key is None or key > best_key:
            best_key = key
            best_cfg = cfg
            best_metrics = metrics
    assert best_metrics is not None
    return best_cfg, best_metrics


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(resolve_path(args.output_dir, DEFAULT_OUTPUT_DIR))
    tag = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in args.tag.strip()) or "main"
    report_dir = ensure_dir(output_dir / f"boundary_window_reranker_{tag}")
    offsets = parse_int_list(args.offsets)
    offset_weights = np.asarray(parse_float_list(args.offset_weights), dtype=np.float32)
    if len(offset_weights) == 5:
        offset_weights = np.asarray([offset_weights[offset] for offset in offsets], dtype=np.float32)
    offset_weights = offset_weights / max(float(offset_weights.sum()), 1e-6)

    base_data = load_source(output_dir / args.base_source, offsets=offsets, offset_weights=offset_weights)
    y = base_data["y"]
    subjects = base_data["subjects"]
    base_scores = base_data["proxy"]
    public_subjects = base_data["public_subjects"]
    public_trial_ids = base_data["public_trial_ids"]
    base_public = base_data["public"]

    source_paths = parse_sources(args.candidate_sources)
    proxy_matrix: dict[str, np.ndarray] = {}
    public_matrix: dict[str, np.ndarray] = {}
    source_rows = []
    for name, rel_path in source_paths.items():
        data = load_source(output_dir / rel_path, offsets=offsets, offset_weights=offset_weights)
        if not np.array_equal(data["y"], y) or not np.array_equal(data["subjects"], subjects):
            raise ValueError(f"Proxy alignment mismatch: {rel_path}")
        proxy_matrix[name] = data["proxy"]
        public_matrix[name] = align_public_scores(
            data["public"],
            data["public_subjects"],
            data["public_trial_ids"],
            public_subjects,
            public_trial_ids,
        )
        metrics = score_with_groups(y, data["proxy"], subjects, args.topk)
        source_rows.append({"source": name, "path": rel_path, **metrics})
        print(f"source {name}: acc={metrics['accuracy']:.4f} HC={metrics['hc_accuracy']:.4f} DEP={metrics['dep_accuracy']:.4f}", flush=True)

    base_metrics = score_with_groups(y, base_scores, subjects, args.topk)
    configs = build_configs(
        list(proxy_matrix.keys()),
        [part.strip() for part in args.windows.split(",") if part.strip()],
        parse_float_list(args.alphas),
        parse_float_list(args.margins),
    )
    seeds = [int(part.strip()) for part in args.outer_seeds.split(",") if part.strip()]
    print(
        f"loaded proxy rows={len(y)}, subjects={len(set(subjects.tolist()))}, configs={len(configs)}, "
        f"base={base_metrics['accuracy']:.4f}",
        flush=True,
    )

    seed_scores = []
    seed_rows = []
    fold_rows = []
    selected = Counter()
    for seed in seeds:
        print(f"\n=== outer seed {seed} ===", flush=True)
        seed_oof = np.zeros(len(y), dtype=np.float32)
        for fold_idx, val_subjects in enumerate(subject_folds(subjects, args.folds, seed), start=1):
            val_mask = np.isin(subjects, val_subjects)
            train_mask = ~val_mask
            cfg, train_metrics = select_config(
                configs,
                base_scores,
                proxy_matrix,
                y,
                subjects,
                train_mask,
                topk=args.topk,
            )
            selected.update([cfg.name])
            candidate = base_scores if cfg.window == "none" else proxy_matrix[cfg.source]
            val_scores = apply_boundary_config(base_scores[val_mask], candidate[val_mask], subjects[val_mask], cfg, topk=args.topk)
            seed_oof[val_mask] = val_scores
            val_metrics = score_with_groups(y[val_mask], val_scores, subjects[val_mask], args.topk)
            fold_rows.append(
                {
                    "seed": seed,
                    "fold": fold_idx,
                    "selected_config": cfg.name,
                    "source": cfg.source,
                    "window": cfg.window,
                    "alpha": cfg.alpha,
                    "margin": cfg.margin,
                    "train_accuracy": train_metrics["accuracy"],
                    "train_hc_accuracy": train_metrics["hc_accuracy"],
                    "train_dep_accuracy": train_metrics["dep_accuracy"],
                    "accuracy": val_metrics["accuracy"],
                    "hc_accuracy": val_metrics["hc_accuracy"],
                    "dep_accuracy": val_metrics["dep_accuracy"],
                }
            )
            print(
                f"fold={fold_idx}/{args.folds} cfg={cfg.name} train={train_metrics['accuracy']:.4f} "
                f"val={val_metrics['accuracy']:.4f} HC={val_metrics['hc_accuracy']:.4f} DEP={val_metrics['dep_accuracy']:.4f}",
                flush=True,
            )
        seed_scores.append(rank_by_subject(seed_oof, subjects))
        seed_metrics = score_with_groups(y, seed_scores[-1], subjects, args.topk)
        seed_rows.append({"seed": seed, **seed_metrics})
        print(
            f"seed={seed}: accuracy={seed_metrics['accuracy']:.4f} "
            f"HC={seed_metrics['hc_accuracy']:.4f} DEP={seed_metrics['dep_accuracy']:.4f}",
            flush=True,
        )

    nested_scores = rank_by_subject(np.mean(np.vstack(seed_scores), axis=0), subjects)
    nested_metrics = score_with_groups(y, nested_scores, subjects, args.topk)
    frequent_name, frequent_count = selected.most_common(1)[0]
    config_by_name = {cfg.name: cfg for cfg in configs}
    frequent_cfg = config_by_name[frequent_name]
    frequent_candidate = base_scores if frequent_cfg.window == "none" else proxy_matrix[frequent_cfg.source]
    frequent_scores = apply_boundary_config(base_scores, frequent_candidate, subjects, frequent_cfg, topk=args.topk)
    frequent_metrics = score_with_groups(y, frequent_scores, subjects, args.topk)
    public_candidate = base_public if frequent_cfg.window == "none" else public_matrix[frequent_cfg.source]
    public_scores = apply_boundary_config(base_public, public_candidate, public_subjects, frequent_cfg, topk=args.topk)
    public_labels = topk_by_subject(public_scores, public_subjects, args.topk)
    public_df = pd.DataFrame(
        {
            "user_id": public_subjects,
            "trial_id": public_trial_ids,
            "score": public_scores,
            "Emotion_label": public_labels,
        }
    )

    pred_path = output_dir / f"predictions_boundary_window_reranker_{tag}.npz"
    np.savez_compressed(
        pred_path,
        proxy_oof=frequent_scores.astype(np.float32),
        nested_proxy_oof=nested_scores.astype(np.float32),
        proxy_y=y,
        proxy_subjects=subjects,
        public_probs=public_scores.astype(np.float32),
        public_subjects=public_subjects,
        public_trial_ids=public_trial_ids,
        public_labels=public_labels.astype(np.int64),
        base_source=np.asarray([args.base_source], dtype=object),
        candidate_sources=np.asarray([json.dumps(source_paths, ensure_ascii=False)], dtype=object),
        frequent_config=np.asarray([frequent_cfg.name], dtype=object),
    )
    public_df[["user_id", "trial_id", "Emotion_label"]].to_excel(
        report_dir / f"public_test_submission_boundary_window_reranker_{tag}_top4.xlsx",
        index=False,
    )
    public_df.to_excel(report_dir / f"public_test_prediction_details_boundary_window_reranker_{tag}_top4.xlsx", index=False)
    with pd.ExcelWriter(report_dir / f"boundary_window_reranker_{tag}_folds.xlsx") as writer:
        pd.DataFrame(source_rows).to_excel(writer, sheet_name="sources", index=False)
        pd.DataFrame(fold_rows).to_excel(writer, sheet_name="fold_selection", index=False)
        pd.DataFrame(seed_rows).to_excel(writer, sheet_name="seed_metrics", index=False)
        pd.DataFrame(selected.most_common(), columns=["config", "count"]).to_excel(writer, sheet_name="selected_frequency", index=False)
        public_df.to_excel(writer, sheet_name="public_top4", index=False)

    report = {
        "base_metrics": base_metrics,
        "nested_mean_rank_metrics": nested_metrics,
        "seed_metrics": seed_rows,
        "selected_frequency": selected.most_common(30),
        "frequent_config": frequent_cfg.name,
        "frequent_count": int(frequent_count),
        "frequent_full_proxy_metrics": frequent_metrics,
        "public_positive_count": int((public_labels == 1).sum()),
        "public_neutral_count": int((public_labels == 0).sum()),
        "outputs": {
            "predictions": str(pred_path),
            "submission": str(report_dir / f"public_test_submission_boundary_window_reranker_{tag}_top4.xlsx"),
            "details": str(report_dir / f"public_test_prediction_details_boundary_window_reranker_{tag}_top4.xlsx"),
            "folds": str(report_dir / f"boundary_window_reranker_{tag}_folds.xlsx"),
        },
        "args": vars(args),
    }
    (report_dir / f"boundary_window_reranker_{tag}_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

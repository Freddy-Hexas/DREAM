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

from run_functional_cluster_expert import rank_by_subject, score_with_groups, subject_folds, topk_by_subject


DEFAULT_BRANCHES = (
    "standard=predictions_functional_cluster_expert_focused_top3_v1.npz,"
    "consensus=predictions_functional_cluster_expert_consensus_top3_v1.npz"
)


@dataclass(frozen=True)
class GateConfig:
    branch: str
    rule: str
    alpha_low: float
    alpha_high: float
    dep_thr: float = 0.5
    disagree_thr: float = 0.25

    @property
    def complexity(self) -> int:
        return {
            "global": 0,
            "dep_linear": 1,
            "dep_split": 2,
            "dep_disagreement": 3,
        }[self.rule]

    @property
    def name(self) -> str:
        if self.rule == "global":
            return f"{self.branch}:global_a{self.alpha_high:g}"
        if self.rule == "dep_linear":
            return f"{self.branch}:dep_linear_low{self.alpha_low:g}_high{self.alpha_high:g}"
        if self.rule == "dep_split":
            return f"{self.branch}:dep_split_t{self.dep_thr:g}_low{self.alpha_low:g}_high{self.alpha_high:g}"
        if self.rule == "dep_disagreement":
            return (
                f"{self.branch}:dep_disagree_dt{self.dep_thr:g}_gt{self.disagree_thr:g}_"
                f"low{self.alpha_low:g}_high{self.alpha_high:g}"
            )
        raise ValueError(f"Unknown rule: {self.rule}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Nested subject-wise DEP-aware alpha gate for blending the weighted source ensemble "
            "with functional-connectivity residual branches."
        )
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default="main")
    parser.add_argument("--base-source", type=str, default="predictions_weighted_offset_source_ensemble_main_w0134.npz")
    parser.add_argument("--branches", type=str, default=DEFAULT_BRANCHES)
    parser.add_argument("--disease-source", type=str, default="predictions_modma_softgate.npz")
    parser.add_argument("--outer-seeds", type=str, default="2026,2031,2042")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--alpha-grid", type=str, default="0,0.2,0.35,0.5")
    parser.add_argument("--dep-thresholds", type=str, default="0.35,0.5")
    parser.add_argument("--disagree-thresholds", type=str, default="0.25,0.5")
    parser.add_argument("--topk", type=int, default=4)
    return parser.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def parse_branches(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, path = part.split("=", 1)
        else:
            path = part
            name = Path(path).stem.replace("predictions_functional_cluster_expert_", "")
        out[name.strip()] = path.strip()
    if not out:
        raise ValueError("At least one branch is required")
    return out


def load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def load_proxy_source(path: Path) -> dict[str, np.ndarray]:
    data = load_npz(path)
    required = ["proxy_oof", "proxy_y", "proxy_subjects", "public_probs", "public_subjects", "public_trial_ids"]
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(f"{path.name} missing keys: {missing}")
    return {
        "proxy": data["proxy_oof"].astype(np.float32),
        "y": data["proxy_y"].astype(np.int64),
        "subjects": data["proxy_subjects"].astype(str),
        "public": data["public_probs"].astype(np.float32),
        "public_subjects": data["public_subjects"].astype(str),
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
    aligned = []
    for subject, trial_id in zip(target_subjects, target_trial_ids):
        key = (str(subject), int(trial_id))
        if key not in mapping:
            raise KeyError(f"Missing public row {key}")
        aligned.append(mapping[key])
    return np.asarray(aligned, dtype=np.float32)


def subject_mean_values(row_subjects: np.ndarray, values: np.ndarray) -> dict[str, float]:
    out = {}
    for subject in sorted(set(row_subjects.tolist())):
        idx = np.where(row_subjects == subject)[0]
        out[str(subject)] = float(np.mean(values[idx]))
    return out


def proxy_disease_scores(disease_path: Path, target_subjects: np.ndarray) -> np.ndarray:
    data = load_npz(disease_path)
    train_subjects = data["contest_subjects"].astype(str)
    train_gate = data["gate_oof"].astype(np.float32)
    mean_by_subject = subject_mean_values(train_subjects, train_gate)
    return np.asarray([mean_by_subject[str(subject)] for subject in target_subjects], dtype=np.float32)


def public_disease_scores(disease_path: Path, target_subjects: np.ndarray) -> np.ndarray:
    data = load_npz(disease_path)
    public_subjects = data["public_subjects"].astype(str)
    public_gate = data["public_gate"].astype(np.float32)
    mean_by_subject = subject_mean_values(public_subjects, public_gate)
    return np.asarray([mean_by_subject[str(subject)] for subject in target_subjects], dtype=np.float32)


def topk_labels(scores: np.ndarray, subjects: np.ndarray, k: int) -> np.ndarray:
    return topk_by_subject(scores, subjects, k)


def subject_disagreement(base: np.ndarray, branch: np.ndarray, subjects: np.ndarray, k: int) -> dict[str, float]:
    base_pred = topk_labels(base, subjects, k)
    branch_pred = topk_labels(branch, subjects, k)
    out = {}
    for subject in sorted(set(subjects.tolist())):
        idx = np.where(subjects == subject)[0]
        out[str(subject)] = float(np.mean(base_pred[idx] != branch_pred[idx]))
    return out


def alpha_by_subject(
    cfg: GateConfig,
    row_subjects: np.ndarray,
    dep_by_subject: dict[str, float],
    disagree_by_subject: dict[str, float],
) -> np.ndarray:
    alpha = np.empty(len(row_subjects), dtype=np.float32)
    for idx, subject in enumerate(row_subjects):
        sub = str(subject)
        dep_score = float(dep_by_subject[sub])
        disagree = float(disagree_by_subject[sub])
        if cfg.rule == "global":
            value = cfg.alpha_high
        elif cfg.rule == "dep_linear":
            value = cfg.alpha_low + (cfg.alpha_high - cfg.alpha_low) * np.clip(dep_score, 0.0, 1.0)
        elif cfg.rule == "dep_split":
            value = cfg.alpha_high if dep_score >= cfg.dep_thr else cfg.alpha_low
        elif cfg.rule == "dep_disagreement":
            value = cfg.alpha_high if (dep_score >= cfg.dep_thr and disagree >= cfg.disagree_thr) else cfg.alpha_low
        else:
            raise ValueError(f"Unknown rule: {cfg.rule}")
        alpha[idx] = np.float32(value)
    return alpha


def apply_config(
    cfg: GateConfig,
    base: np.ndarray,
    branch: np.ndarray,
    subjects: np.ndarray,
    dep_by_subject: dict[str, float],
    disagree_by_subject: dict[str, float],
) -> np.ndarray:
    alpha = alpha_by_subject(cfg, subjects, dep_by_subject, disagree_by_subject)
    blended = (1.0 - alpha) * base.astype(np.float32) + alpha * branch.astype(np.float32)
    return rank_by_subject(blended, subjects)


def build_configs(branch_names: list[str], alpha_grid: list[float], dep_thresholds: list[float], disagree_thresholds: list[float]) -> list[GateConfig]:
    configs: list[GateConfig] = []
    for branch in branch_names:
        for alpha in alpha_grid:
            configs.append(GateConfig(branch=branch, rule="global", alpha_low=alpha, alpha_high=alpha))
        for low in alpha_grid:
            for high in alpha_grid:
                configs.append(GateConfig(branch=branch, rule="dep_linear", alpha_low=low, alpha_high=high))
                for dep_thr in dep_thresholds:
                    configs.append(GateConfig(branch=branch, rule="dep_split", alpha_low=low, alpha_high=high, dep_thr=dep_thr))
                    for disagree_thr in disagree_thresholds:
                        configs.append(
                            GateConfig(
                                branch=branch,
                                rule="dep_disagreement",
                                alpha_low=low,
                                alpha_high=high,
                                dep_thr=dep_thr,
                                disagree_thr=disagree_thr,
                            )
                        )
    unique = {}
    for cfg in configs:
        unique[cfg.name] = cfg
    return list(unique.values())


def select_config(
    configs: list[GateConfig],
    base: np.ndarray,
    branches: dict[str, np.ndarray],
    y: np.ndarray,
    subjects: np.ndarray,
    dep_by_subject: dict[str, float],
    disagree_by_branch: dict[str, dict[str, float]],
    train_mask: np.ndarray,
    *,
    topk: int,
) -> tuple[GateConfig, dict[str, float]]:
    best_cfg = configs[0]
    best_metrics = None
    best_key = None
    train_subjects = subjects[train_mask]
    for cfg in configs:
        scores = apply_config(
            cfg,
            base[train_mask],
            branches[cfg.branch][train_mask],
            train_subjects,
            dep_by_subject,
            disagree_by_branch[cfg.branch],
        )
        metrics = score_with_groups(y[train_mask], scores, train_subjects, topk)
        key = (
            metrics["accuracy"],
            metrics["dep_accuracy"],
            metrics["hc_accuracy"],
            -float(cfg.complexity),
        )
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
    report_dir = ensure_dir(output_dir / f"dep_aware_alpha_gate_{tag}")

    base_path = output_dir / args.base_source
    base_data = load_proxy_source(base_path)
    y = base_data["y"]
    subjects = base_data["subjects"]
    base_proxy = base_data["proxy"]
    public_subjects = base_data["public_subjects"]
    public_trial_ids = base_data["public_trial_ids"]
    base_public = base_data["public"]

    branch_paths = parse_branches(args.branches)
    branch_proxy: dict[str, np.ndarray] = {}
    branch_public: dict[str, np.ndarray] = {}
    for name, rel_path in branch_paths.items():
        data = load_proxy_source(output_dir / rel_path)
        if not np.array_equal(data["y"], y) or not np.array_equal(data["subjects"], subjects):
            raise ValueError(f"{rel_path}: proxy rows are not aligned with base source")
        branch_proxy[name] = data["proxy"]
        branch_public[name] = align_public_scores(
            data["public"],
            data["public_subjects"],
            data["public_trial_ids"],
            public_subjects,
            public_trial_ids,
        )

    disease_path = output_dir / args.disease_source
    dep_scores = proxy_disease_scores(disease_path, subjects)
    public_dep_scores = public_disease_scores(disease_path, public_subjects)
    dep_by_subject = subject_mean_values(subjects, dep_scores)
    public_dep_by_subject = subject_mean_values(public_subjects, public_dep_scores)

    disagree_by_branch = {
        name: subject_disagreement(base_proxy, scores, subjects, args.topk) for name, scores in branch_proxy.items()
    }
    public_disagree_by_branch = {
        name: subject_disagreement(base_public, scores, public_subjects, args.topk) for name, scores in branch_public.items()
    }

    configs = build_configs(
        sorted(branch_proxy),
        parse_float_list(args.alpha_grid),
        parse_float_list(args.dep_thresholds),
        parse_float_list(args.disagree_thresholds),
    )
    seeds = [int(part.strip()) for part in args.outer_seeds.split(",") if part.strip()]
    print(
        f"loaded proxy rows={len(y)}, subjects={len(set(subjects.tolist()))}, "
        f"branches={list(sorted(branch_proxy))}, configs={len(configs)}",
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
                base_proxy,
                branch_proxy,
                y,
                subjects,
                dep_by_subject,
                disagree_by_branch,
                train_mask,
                topk=args.topk,
            )
            selected.update([cfg.name])
            val_scores = apply_config(
                cfg,
                base_proxy[val_mask],
                branch_proxy[cfg.branch][val_mask],
                subjects[val_mask],
                dep_by_subject,
                disagree_by_branch[cfg.branch],
            )
            seed_oof[val_mask] = val_scores
            val_metrics = score_with_groups(y[val_mask], val_scores, subjects[val_mask], args.topk)
            fold_rows.append(
                {
                    "seed": seed,
                    "fold": fold_idx,
                    "selected_config": cfg.name,
                    "branch": cfg.branch,
                    "rule": cfg.rule,
                    "alpha_low": cfg.alpha_low,
                    "alpha_high": cfg.alpha_high,
                    "dep_thr": cfg.dep_thr,
                    "disagree_thr": cfg.disagree_thr,
                    "train_accuracy": train_metrics["accuracy"],
                    "train_hc_accuracy": train_metrics["hc_accuracy"],
                    "train_dep_accuracy": train_metrics["dep_accuracy"],
                    "accuracy": val_metrics["accuracy"],
                    "hc_accuracy": val_metrics["hc_accuracy"],
                    "dep_accuracy": val_metrics["dep_accuracy"],
                }
            )
            print(
                f"fold={fold_idx}/{args.folds} cfg={cfg.name} "
                f"train={train_metrics['accuracy']:.4f} val={val_metrics['accuracy']:.4f} "
                f"HC={val_metrics['hc_accuracy']:.4f} DEP={val_metrics['dep_accuracy']:.4f}",
                flush=True,
            )
        seed_rank = rank_by_subject(seed_oof, subjects)
        seed_scores.append(seed_rank)
        seed_metrics = score_with_groups(y, seed_rank, subjects, args.topk)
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
    frequent_scores = apply_config(
        frequent_cfg,
        base_proxy,
        branch_proxy[frequent_cfg.branch],
        subjects,
        dep_by_subject,
        disagree_by_branch[frequent_cfg.branch],
    )
    frequent_metrics = score_with_groups(y, frequent_scores, subjects, args.topk)
    public_scores = apply_config(
        frequent_cfg,
        base_public,
        branch_public[frequent_cfg.branch],
        public_subjects,
        public_dep_by_subject,
        public_disagree_by_branch[frequent_cfg.branch],
    )
    public_labels = topk_by_subject(public_scores, public_subjects, args.topk)
    public_df = pd.DataFrame(
        {
            "user_id": public_subjects,
            "trial_id": public_trial_ids,
            "score": public_scores,
            "Emotion_label": public_labels,
        }
    )

    pred_path = output_dir / f"predictions_dep_aware_alpha_gate_{tag}.npz"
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
        branch_sources=np.asarray([json.dumps(branch_paths, ensure_ascii=False)], dtype=object),
        disease_source=np.asarray([args.disease_source], dtype=object),
        frequent_config=np.asarray([frequent_cfg.name], dtype=object),
    )
    public_df[["user_id", "trial_id", "Emotion_label"]].to_excel(
        report_dir / f"public_test_submission_dep_aware_alpha_gate_{tag}_top4.xlsx",
        index=False,
    )
    public_df.to_excel(report_dir / f"public_test_prediction_details_dep_aware_alpha_gate_{tag}_top4.xlsx", index=False)
    with pd.ExcelWriter(report_dir / f"dep_aware_alpha_gate_{tag}_folds.xlsx") as writer:
        pd.DataFrame(fold_rows).to_excel(writer, sheet_name="fold_selection", index=False)
        pd.DataFrame(seed_rows).to_excel(writer, sheet_name="seed_metrics", index=False)
        pd.DataFrame(selected.most_common(), columns=["config", "count"]).to_excel(writer, sheet_name="selected_frequency", index=False)
        public_df.to_excel(writer, sheet_name="public_top4", index=False)

    report = {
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
            "submission": str(report_dir / f"public_test_submission_dep_aware_alpha_gate_{tag}_top4.xlsx"),
            "details": str(report_dir / f"public_test_prediction_details_dep_aware_alpha_gate_{tag}_top4.xlsx"),
            "folds": str(report_dir / f"dep_aware_alpha_gate_{tag}_folds.xlsx"),
        },
        "args": vars(args),
    }
    (report_dir / f"dep_aware_alpha_gate_{tag}_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

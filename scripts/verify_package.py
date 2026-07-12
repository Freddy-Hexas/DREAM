from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def require(path: str) -> Path:
    target = ROOT / path
    if not target.exists():
        raise FileNotFoundError(path)
    return target


def verify_competition_data() -> None:
    competition = require("data/competition")
    hc_files = list((competition / "训练集" / "正常人").glob("HC*timedata.mat"))
    dep_files = list((competition / "训练集" / "抑郁症患者").glob("DEP*timedata.mat"))
    test_files = list((competition / "公开测试集").glob("P_test*.mat"))
    if len(hc_files) != 40:
        raise AssertionError(f"Expected 40 HC files, found {len(hc_files)}")
    if len(dep_files) != 20:
        raise AssertionError(f"Expected 20 DEP files, found {len(dep_files)}")
    if len(test_files) != 10:
        raise AssertionError(f"Expected 10 public-test files, found {len(test_files)}")
    require("data/competition/测试结果模板.xlsx")
    require("data/competition/数据集说明文档f.pdf")


def verify_external_data_not_copied() -> None:
    forbidden_dirs = [
        ROOT / "data" / "SEED",
        ROOT / "data" / "SEED_EEG",
        ROOT / "data" / "MODMA",
        ROOT / "SEED",
        ROOT / "MODMA",
        ROOT / "SEED_train",
    ]
    present = [str(path.relative_to(ROOT)) for path in forbidden_dirs if path.exists()]
    if present:
        raise AssertionError("External dataset/source workspace directories should not be present: " + ", ".join(present))


def verify_final_submission() -> None:
    path = require("outputs/final/public_test_submission_boundary_window_reranker_depgate_pair45_std_confirm_v1_top4.xlsx")
    df = pd.read_excel(path)
    expected_columns = ["user_id", "trial_id", "Emotion_label"]
    if list(df.columns) != expected_columns:
        raise AssertionError(f"Unexpected columns: {list(df.columns)}")
    if len(df) != 80:
        raise AssertionError(f"Expected 80 rows, found {len(df)}")
    counts = df.groupby("user_id")["Emotion_label"].agg(["sum", "count"])
    if len(counts) != 10:
        raise AssertionError(f"Expected 10 users, found {len(counts)}")
    if not (counts["count"] == 8).all():
        raise AssertionError("Each user must have 8 rows")
    if not (counts["sum"] == 4).all():
        raise AssertionError("Each user must have exactly 4 positive labels")
    if int(df["Emotion_label"].sum()) != 40:
        raise AssertionError("Total positive labels must be 40")


def verify_legacy_descriptive_report_metrics() -> None:
    """Verify retained report bytes, not a strict nested-CV baseline."""
    summary_path = require("outputs/final/boundary_window_reranker_depgate_pair45_std_confirm_v1_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary["frequent_full_proxy_metrics"]
    expected = {
        "accuracy": 0.8333333333333334,
        "hc_accuracy": 0.875,
        "dep_accuracy": 0.75,
    }
    for key, value in expected.items():
        if abs(float(metrics[key]) - value) > 1e-12:
            raise AssertionError(f"{key} mismatch: {metrics[key]} != {value}")
    if summary["public_positive_count"] != 40 or summary["public_neutral_count"] != 40:
        raise AssertionError("Public submission label counts mismatch")


def verify_required_artifacts() -> None:
    required = [
        "README.md",
        "requirements.txt",
        "docs/report/报告提交.pdf",
        "docs/report/report_submit_extracted.txt",
        "docs/method/functional_cluster_method_summary.md",
        "docs/method/boundary_window_method_summary.md",
        "outputs/predictions_weighted_offset_source_ensemble_main_w0134.npz",
        "outputs/predictions_functional_cluster_expert_focused_top3_v1.npz",
        "outputs/predictions_dep_aware_alpha_gate_dep_standard_confirm_v2.npz",
        "outputs/predictions_boundary_window_reranker_depgate_pair45_std_confirm_v1.npz",
    ]
    for path in required:
        require(path)


def main() -> None:
    verify_competition_data()
    verify_external_data_not_copied()
    verify_final_submission()
    verify_legacy_descriptive_report_metrics()
    verify_required_artifacts()
    print("DREAM legacy package verification passed (0.8333 is descriptive, not strict A0).")


if __name__ == "__main__":
    main()

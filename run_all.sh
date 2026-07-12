#!/usr/bin/env bash
set -Eeuo pipefail

# DREAM strict target-only screening runner.
# Runs experiments sequentially and skips completed artifacts.
# Override paths before launch when needed, e.g.:
#   CONTEST_ROOT=/data/luxk/DREAM bash run_all_strict_screening.sh

DREAM_ROOT="${DREAM_ROOT:-/data/luxk/DREAM}"
CONTEST_ROOT="${CONTEST_ROOT:-$DREAM_ROOT/data/competition}"
STRICT_ROOT="${STRICT_ROOT:-$DREAM_ROOT/outputs/strict}"
MANIFEST="${MANIFEST:-$STRICT_ROOT/manifests/screening.json}"
SEED_ROOT="${SEED_ROOT:-/data/xf/DREAM_dataset/DREAM_external_datasets_SEED_EEG_MODMA/SEED_EEG}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export DREAM_ROOT CONTEST_ROOT STRICT_ROOT MANIFEST SEED_ROOT CUDA_VISIBLE_DEVICES

CONDA_SH="${CONDA_SH:-/data/luxk/anaconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-eeg_emotion}"

if [[ -f "$CONDA_SH" ]]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
else
  echo "[ERROR] Conda initialization script not found: $CONDA_SH" >&2
  exit 1
fi

cd "$DREAM_ROOT"

timestamp="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="$STRICT_ROOT/logs/run_all_$timestamp"
mkdir -p "$LOG_ROOT"

exec > >(tee -a "$LOG_ROOT/master.log") 2>&1

echo "[INFO] DREAM_ROOT=$DREAM_ROOT"
echo "[INFO] CONTEST_ROOT=$CONTEST_ROOT"
echo "[INFO] STRICT_ROOT=$STRICT_ROOT"
echo "[INFO] MANIFEST=$MANIFEST"
echo "[INFO] SEED_ROOT=$SEED_ROOT (not used by strict target-only runners)"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] LOG_ROOT=$LOG_ROOT"

require_file() {
  local path="$1"
  [[ -f "$path" ]] || {
    echo "[ERROR] Required file not found: $path" >&2
    exit 1
  }
}

require_dir() {
  local path="$1"
  [[ -d "$path" ]] || {
    echo "[ERROR] Required directory not found: $path" >&2
    exit 1
  }
}

require_artifact() {
  local exp_id="$1"
  local artifact="$STRICT_ROOT/$exp_id/strict_oof_predictions.npz"
  require_file "$artifact"
}

run_experiment() {
  local exp_id="$1"
  shift
  local artifact="$STRICT_ROOT/$exp_id/strict_oof_predictions.npz"
  local log_file="$LOG_ROOT/${exp_id}.log"

  if [[ -f "$artifact" ]]; then
    echo "[SKIP] $exp_id already completed: $artifact"
    return 0
  fi

  echo
  echo "================================================================"
  echo "[RUN] $exp_id"
  echo "================================================================"

  "$@" --overwrite 2>&1 | tee "$log_file"

  if [[ ! -f "$artifact" ]]; then
    echo "[ERROR] $exp_id finished without producing: $artifact" >&2
    exit 1
  fi

  echo "[DONE] $exp_id -> $artifact"
}

require_dir "$CONTEST_ROOT"
require_file "$MANIFEST"

# Adjust these checks only when your contest-root layout differs.
require_dir "$CONTEST_ROOT/训练集"
require_dir "$CONTEST_ROOT/公开测试集"

A0_STAT="$STRICT_ROOT/a0_statistical_screen/strict_oof_predictions.npz"
EEGNET_CE="$STRICT_ROOT/a0_eegnet_ce_screen/strict_oof_predictions.npz"
SPATIAL_CE="$STRICT_ROOT/a3_spatialtcn_ce_fixed/strict_oof_predictions.npz"
export A0_STAT EEGNET_CE SPATIAL_CE

# ---------------------------------------------------------------------------
# A0 statistical baseline. Existing valid artifact is skipped.
# ---------------------------------------------------------------------------
run_experiment a0_statistical_screen \
  python -u scripts/run_strict_baseline.py \
    --experiment-id a0_statistical_screen \
    --contest-root "$CONTEST_ROOT" \
    --split-manifest "$MANIFEST" \
    --ea-modes none \
    --logreg-cs 0.1,0.3,1.0 \
    --extra-trees-estimators 300

require_file "$A0_STAT"

# ---------------------------------------------------------------------------
# A0 EEGNet CE.
# ---------------------------------------------------------------------------
run_experiment a0_eegnet_ce_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a0_eegnet_ce_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$A0_STAT" \
    --backbones eegnet \
    --ea-modes none \
    --sampling-rates 250 \
    --loss-modes ce \
    --eegnet-dropouts 0.35 \
    --max-epochs 60 \
    --patience 12

require_file "$EEGNET_CE"

python scripts/validate_strict_artifact.py \
  --artifact "$EEGNET_CE" \
  --manifest "$MANIFEST" \
  --submission "$STRICT_ROOT/a0_eegnet_ce_screen/public_submission.xlsx"

# ---------------------------------------------------------------------------
# A1: EA.
# ---------------------------------------------------------------------------
run_experiment a1_statistical_ea8_screen \
  python -u scripts/run_strict_baseline.py \
    --experiment-id a1_statistical_ea8_screen \
    --contest-root "$CONTEST_ROOT" \
    --split-manifest "$MANIFEST" \
    --ea-modes ea-8 \
    --ea-shrinkages 0,0.01,0.05,0.1,0.2 \
    --ea-trace-normalizations true,false \
    --eigenvalue-floor 1e-6 \
    --allow-transductive-subject-stats \
    --baseline-artifact "$A0_STAT" \
    --logreg-cs 0.1,0.3,1.0 \
    --extra-trees-estimators 300

run_experiment a1_eegnet_ea8_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a1_eegnet_ea8_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones eegnet \
    --ea-modes ea-8 \
    --ea-shrinkages 0,0.01,0.05,0.1,0.2 \
    --ea-trace-normalizations true,false \
    --eigenvalue-floor 1e-6 \
    --allow-transductive-subject-stats \
    --sampling-rates 250 \
    --loss-modes ce \
    --eegnet-dropouts 0.35 \
    --max-epochs 60 \
    --patience 12

run_experiment a1_eegnet_ea40_diagnostic \
  python -u scripts/run_strict_neural.py \
    --experiment-id a1_eegnet_ea40_diagnostic \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones eegnet \
    --ea-modes ea-40 \
    --ea-shrinkages 0.01,0.05,0.1 \
    --ea-trace-normalizations true,false \
    --eigenvalue-floor 1e-6 \
    --allow-transductive-subject-stats \
    --sampling-rates 250 \
    --loss-modes ce \
    --eegnet-dropouts 0.35 \
    --max-epochs 60 \
    --patience 12

# ---------------------------------------------------------------------------
# A2: EEGNet ranking.
# ---------------------------------------------------------------------------
run_experiment a2_eegnet_ce_rank_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a2_eegnet_ce_rank_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones eegnet \
    --ea-modes none \
    --sampling-rates 250 \
    --loss-modes ce_rank \
    --lambda-ranks 0.1,0.25,0.5 \
    --temperatures 1 \
    --rank-starts epoch1,late0.8 \
    --eegnet-dropouts 0.35 \
    --max-epochs 60 \
    --patience 12

run_experiment a2_eegnet_rank_only_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a2_eegnet_rank_only_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones eegnet \
    --ea-modes none \
    --sampling-rates 250 \
    --loss-modes rank \
    --temperatures 0.5,1,2 \
    --eegnet-dropouts 0.35 \
    --max-epochs 60 \
    --patience 12

# ---------------------------------------------------------------------------
# A3: SpatialTCN.
# ---------------------------------------------------------------------------
run_experiment a3_spatialtcn_ce_fixed \
  python -u scripts/run_strict_neural.py \
    --experiment-id a3_spatialtcn_ce_fixed \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 125 \
    --loss-modes ce \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

require_file "$SPATIAL_CE"

run_experiment a3_spatialtcn_arch_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a3_spatialtcn_arch_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 125 \
    --loss-modes ce \
    --spatial-hidden-channels 32,48,64 \
    --spatial-blocks 2,3 \
    --spatial-dropouts 0.3,0.4,0.5 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

run_experiment a3_spatialtcn_fs_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a3_spatialtcn_fs_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 100,125,250 \
    --loss-modes ce \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

run_experiment a3_spatialtcn_pool_screen \
  python -u scripts/run_strict_neural.py \
    --experiment-id a3_spatialtcn_pool_screen \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$EEGNET_CE" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 125 \
    --loss-modes ce \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean,attention,mean+attention \
    --max-epochs 60 \
    --patience 12

# ---------------------------------------------------------------------------
# A4: SpatialTCN ablations and combination.
# ---------------------------------------------------------------------------
run_experiment a4_spatialtcn_ea8_ce \
  python -u scripts/run_strict_neural.py \
    --experiment-id a4_spatialtcn_ea8_ce \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$SPATIAL_CE" \
    --backbones spatialtcn \
    --ea-modes ea-8 \
    --ea-shrinkages 0.05 \
    --ea-trace-normalizations true \
    --allow-transductive-subject-stats \
    --sampling-rates 125 \
    --loss-modes ce \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

run_experiment a4_spatialtcn_rank \
  python -u scripts/run_strict_neural.py \
    --experiment-id a4_spatialtcn_rank \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$SPATIAL_CE" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 125 \
    --loss-modes ce_rank \
    --lambda-ranks 0.1,0.25,0.5 \
    --temperatures 1 \
    --rank-starts epoch1,late0.8 \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

run_experiment a4_spatialtcn_ea8_rank \
  python -u scripts/run_strict_neural.py \
    --experiment-id a4_spatialtcn_ea8_rank \
    --manifest "$MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --baseline-artifact "$SPATIAL_CE" \
    --backbones spatialtcn \
    --ea-modes ea-8 \
    --ea-shrinkages 0.05 \
    --ea-trace-normalizations true \
    --allow-transductive-subject-stats \
    --sampling-rates 125 \
    --loss-modes ce_rank \
    --lambda-ranks 0.1,0.25,0.5 \
    --temperatures 1 \
    --rank-starts epoch1,late0.8 \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean+attention \
    --max-epochs 60 \
    --patience 12

# ---------------------------------------------------------------------------
# A5: strict OOF stacking.
# ---------------------------------------------------------------------------
run_experiment a5_strict_stack_screen \
  python -u scripts/run_strict_stacking.py \
    --experiment-id a5_strict_stack_screen \
    --manifest "$MANIFEST" \
    --artifacts "$A0_STAT" "$EEGNET_CE" "$SPATIAL_CE" \
    --model-names statistical eegnet spatialtcn \
    --baseline-artifact "$A0_STAT" \
    --method coordinate \
    --grid-step 0.1 \
    --min-coordinate-step 0.025

python scripts/validate_strict_artifact.py \
  --artifact "$STRICT_ROOT/a5_strict_stack_screen/strict_oof_predictions.npz" \
  --manifest "$MANIFEST" \
  --submission "$STRICT_ROOT/a5_strict_stack_screen/public_submission.xlsx"

# ---------------------------------------------------------------------------
# Compact result overview.
# ---------------------------------------------------------------------------
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["STRICT_ROOT"])
experiment_ids = [
    "a0_statistical_screen",
    "a0_eegnet_ce_screen",
    "a1_statistical_ea8_screen",
    "a1_eegnet_ea8_screen",
    "a1_eegnet_ea40_diagnostic",
    "a2_eegnet_ce_rank_screen",
    "a2_eegnet_rank_only_screen",
    "a3_spatialtcn_ce_fixed",
    "a3_spatialtcn_arch_screen",
    "a3_spatialtcn_fs_screen",
    "a3_spatialtcn_pool_screen",
    "a4_spatialtcn_ea8_ce",
    "a4_spatialtcn_rank",
    "a4_spatialtcn_ea8_rank",
    "a5_strict_stack_screen",
]

print("\n===== STRICT SCREENING SUMMARY =====")
for exp_id in experiment_ids:
    path = root / exp_id / "summary.json"
    if not path.is_file():
        print(f"{exp_id:36s} MISSING")
        continue
    summary = json.loads(path.read_text(encoding="utf-8"))
    metrics = summary.get("strict_nested_metrics", {})
    accuracy = metrics.get("accuracy_mean")
    minimum = metrics.get("accuracy_min")
    delta = (metrics.get("baseline_comparison") or {}).get("accuracy_delta")
    print(
        f"{exp_id:36s} "
        f"accuracy_mean={accuracy!s:>8} "
        f"accuracy_min={minimum!s:>8} "
        f"delta={delta!s:>8}"
    )
PY

echo
echo "[SUCCESS] All strict screening experiments completed."
echo "[INFO] Logs: $LOG_ROOT"
echo "[INFO] Do not start final5 until screening parameters are reviewed and frozen."
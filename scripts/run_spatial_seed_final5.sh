#!/usr/bin/env bash
set -Eeuo pipefail

# Strict external-transfer Final5 pipeline:
#   SJTU SEED source-only CE pretraining
#   -> competition nested CE fine-tuning
#   -> competition nested CE+Rank fine-tuning
# The official public test set is used only for final unlabeled inference.

DREAM_ROOT="${DREAM_ROOT:-/data/luxk/DREAM}"
SEED_ROOT="${SEED_ROOT:-/data/xf/DREAM_dataset/DREAM_external_datasets_SEED_EEG_MODMA/SEED_EEG}"
CONTEST_ROOT="${CONTEST_ROOT:-/data/luxk/DREAM/data/competition}"
STRICT_ROOT="${STRICT_ROOT:-/data/luxk/DREAM/outputs/strict}"
FINAL_MANIFEST="${FINAL_MANIFEST:-/data/luxk/DREAM/outputs/strict/manifests/final_5seeds.json}"
SCREEN_RANK_SUMMARY="${SCREEN_RANK_SUMMARY:-/data/luxk/DREAM/outputs/strict/a4_spatialtcn_mean250_rank_screen/summary.json}"
CONDA_ENV="${CONDA_ENV:-eeg_emotion}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CONDA_SH="${CONDA_SH:-/data/luxk/anaconda3/etc/profile.d/conda.sh}"

SEED_CACHE_DIR="${SEED_CACHE_DIR:-$STRICT_ROOT/pretraining/seed_cache_v2}"
SEED_CHECKPOINT="${SEED_CHECKPOINT:-$STRICT_ROOT/pretraining/spatialtcn_seed_posneu_h48_b2_mean_e10_s7.pt}"
TARGET_CACHE_DIR="${TARGET_CACHE_DIR:-$STRICT_ROOT/pretraining/competition_cache}"
FINAL_LAMBDA_RANK="${FINAL_LAMBDA_RANK:-}"
FINAL_RANK_START="${FINAL_RANK_START:-}"
FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-}"

readonly CE_EXPERIMENT_ID="a6_spatialtcn_mean250_seed_ce_final5"
readonly RANK_EXPERIMENT_ID="a6_spatialtcn_mean250_seed_rank_final5"
readonly FINAL_SPLIT_SEEDS="2053,2064,2075,2086,2097"
readonly FINAL_MANIFEST_FINGERPRINT="4e1e4fca2e4ac12cf82731be7b4124adee792bc9c418f91a0f9f8d3541e3e696"
readonly PRETRAIN_EPOCHS="10"
readonly PRETRAIN_BATCH_SIZE="64"
readonly PRETRAIN_LR="0.001"
readonly PRETRAIN_WEIGHT_DECAY="0.001"
readonly PRETRAIN_SEED="7"

export CUDA_VISIBLE_DEVICES

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || die "Required file not found: $path"
}

require_dir() {
  local path="$1"
  [[ -d "$path" ]] || die "Required directory not found: $path"
}

require_dir "$DREAM_ROOT"
require_dir "$SEED_ROOT"
require_dir "$SEED_ROOT/Preprocessed_EEG"
require_dir "$CONTEST_ROOT/训练集"
require_dir "$CONTEST_ROOT/公开测试集"
require_file "$SCREEN_RANK_SUMMARY"
require_file "$DREAM_ROOT/scripts/pretrain_seed_spatialtcn.py"
require_file "$DREAM_ROOT/scripts/make_strict_split_manifest.py"
require_file "$DREAM_ROOT/scripts/run_strict_neural.py"
require_file "$DREAM_ROOT/scripts/validate_strict_artifact.py"

[[ -n "$FINAL_LAMBDA_RANK" ]] || die "Set FINAL_LAMBDA_RANK to one frozen top-frequency value"
[[ -n "$FINAL_RANK_START" ]] || die "Set FINAL_RANK_START to one frozen top-frequency value"
[[ -n "$FINAL_TEMPERATURE" ]] || die "Set FINAL_TEMPERATURE to one frozen top-frequency value"

[[ -f "$CONDA_SH" ]] || die "Conda initialization script not found: $CONDA_SH"
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"
PYTHON_BIN="$(command -v python || true)"
[[ -n "$PYTHON_BIN" ]] || die "Python not found after activating Conda environment: $CONDA_ENV"

cd "$DREAM_ROOT"

# Require the manual freeze to be one of the actual joint modes tied for the
# highest nested-selection frequency. Keys in this schema are serialized full
# recipe JSON objects, not ordinary hyperparameter field names.
"$PYTHON_BIN" - \
  "$SCREEN_RANK_SUMMARY" \
  "$FINAL_LAMBDA_RANK" \
  "$FINAL_RANK_START" \
  "$FINAL_TEMPERATURE" <<'PY'
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

path = Path(sys.argv[1])
try:
    selected = (float(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
except ValueError as exc:
    print(f"[ERROR] Frozen Rank values must be numeric/string/numeric: {exc}", file=sys.stderr)
    raise SystemExit(1)
if not math.isfinite(selected[0]) or not math.isfinite(selected[2]):
    print("[ERROR] Frozen Rank numeric values must be finite", file=sys.stderr)
    raise SystemExit(1)
try:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frequencies = payload["public_unlabeled_diagnostics"]["nested_selection_frequency"]
except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
    print(f"[ERROR] Could not parse Rank frequencies from {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)
if not isinstance(frequencies, dict) or not frequencies:
    print("[ERROR] nested_selection_frequency must be a non-empty object", file=sys.stderr)
    raise SystemExit(1)

counts: dict[tuple[float, str, float], int] = defaultdict(int)
expected_screen = {
    "backbone": "spatialtcn",
    "sampling_rate": 250,
    "pooling": "mean",
    "hidden_channels": 48,
    "blocks": 2,
    "dropout": 0.4,
    "ea_mode": "none",
    "loss_mode": "ce_rank",
}
for encoded, count in frequencies.items():
    try:
        recipe = json.loads(encoded)
        combo = (
            float(recipe["lambda_rank"]),
            str(recipe["rank_start"]),
            float(recipe["temperature"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[ERROR] Invalid serialized Rank recipe: {exc}", file=sys.stderr)
        raise SystemExit(1)
    recipe_mismatches = {
        key: {"expected": wanted, "actual": recipe.get(key)}
        for key, wanted in expected_screen.items()
        if recipe.get(key) != wanted
    }
    if recipe_mismatches:
        print(
            f"[ERROR] Rank summary contains a recipe outside the frozen screen: "
            f"{recipe_mismatches}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        print(f"[ERROR] Invalid Rank selection count: {count!r}", file=sys.stderr)
        raise SystemExit(1)
    counts[combo] += count

maximum = max(counts.values())
modes = sorted(combo for combo, count in counts.items() if count == maximum)
if selected not in modes:
    rendered = ", ".join(
        f"lambda={lam:g},start={start},temperature={temp:g}"
        for lam, start, temp in modes
    )
    print(
        f"[ERROR] Selected Rank tuple {selected!r} is not a top-frequency joint mode. "
        f"Choose exactly one of: {rendered}",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(
    f"[VALID] Frozen top-frequency Rank tuple: lambda={selected[0]:g} "
    f"start={selected[1]} temperature={selected[2]:g} count={maximum}"
)
PY

timestamp="$(date -u +%Y%m%d_%H%M%S)"
LOG_ROOT="${LOG_ROOT:-$STRICT_ROOT/logs/run_spatial_seed_final5_$timestamp}"
mkdir -p "$LOG_ROOT" "$SEED_CACHE_DIR" "$(dirname "$SEED_CHECKPOINT")" \
  "$(dirname "$FINAL_MANIFEST")" "$STRICT_ROOT" "$TARGET_CACHE_DIR"
exec > >(tee -a "$LOG_ROOT/master.log") 2>&1

echo "[INFO] DREAM_ROOT=$DREAM_ROOT"
echo "[INFO] SEED_ROOT=$SEED_ROOT"
echo "[INFO] CONTEST_ROOT=$CONTEST_ROOT"
echo "[INFO] FINAL_MANIFEST=$FINAL_MANIFEST"
echo "[INFO] SEED_CACHE_DIR=$SEED_CACHE_DIR"
echo "[INFO] SEED_CHECKPOINT=$SEED_CHECKPOINT"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] LOG_ROOT=$LOG_ROOT"
echo "[INFO] SEED labels: positive->1, neutral->0, negative->excluded"

if [[ ! -f "$FINAL_MANIFEST" ]]; then
  echo "[RUN] Creating frozen Final5 manifest"
  "$PYTHON_BIN" -u scripts/make_strict_split_manifest.py \
    --contest-root "$CONTEST_ROOT" \
    --split-seeds "$FINAL_SPLIT_SEEDS" \
    --training-seeds 7 \
    --outer-folds 5 \
    --inner-folds 3 \
    --output "$FINAL_MANIFEST"
else
  echo "[SKIP] Final5 manifest exists: $FINAL_MANIFEST"
fi

"$PYTHON_BIN" - "$FINAL_MANIFEST" "$FINAL_MANIFEST_FINGERPRINT" <<'PY'
import sys
from seed_transfer.splits import load_split_manifest_bundle

path = sys.argv[1]
bundle = load_split_manifest_bundle(path)
expected = ((2053, 2064, 2075, 2086, 2097), (7,), 5, 3, 5)
actual = (
    tuple(bundle.split_seeds), tuple(bundle.training_seeds),
    bundle.n_outer_folds, bundle.n_inner_folds, len(bundle.manifests),
)
if actual != expected:
    print(f"[ERROR] Not the frozen Final5 manifest: expected={expected}, actual={actual}", file=sys.stderr)
    raise SystemExit(1)
if bundle.fingerprint != sys.argv[2]:
    print(
        f"[ERROR] Final5 manifest fingerprint changed: "
        f"expected={sys.argv[2]}, actual={bundle.fingerprint}",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(f"[VALID] Final5 manifest fingerprint={bundle.fingerprint}")
PY

if [[ ! -f "$SEED_CHECKPOINT" ]]; then
  echo "[RUN] Source-only SJTU SEED SpatialTCN pretraining"
  "$PYTHON_BIN" -u scripts/pretrain_seed_spatialtcn.py \
    --seed-root "$SEED_ROOT" \
    --cache-dir "$SEED_CACHE_DIR" \
    --checkpoint "$SEED_CHECKPOINT" \
    --epochs "$PRETRAIN_EPOCHS" \
    --batch-size "$PRETRAIN_BATCH_SIZE" \
    --lr "$PRETRAIN_LR" \
    --weight-decay "$PRETRAIN_WEIGHT_DECAY" \
    --training-seed "$PRETRAIN_SEED" \
    --hidden-channels 48 \
    --blocks 2 \
    --dropout 0.4 \
    --pooling mean \
    2>&1 | tee "$LOG_ROOT/seed_spatialtcn_pretrain.log"
else
  echo "[CHECK] Reusing existing SEED checkpoint after schema/state validation"
  "$PYTHON_BIN" scripts/pretrain_seed_spatialtcn.py \
    --seed-root "$SEED_ROOT" \
    --checkpoint "$SEED_CHECKPOINT" \
    --epochs "$PRETRAIN_EPOCHS" \
    --batch-size "$PRETRAIN_BATCH_SIZE" \
    --lr "$PRETRAIN_LR" \
    --weight-decay "$PRETRAIN_WEIGHT_DECAY" \
    --training-seed "$PRETRAIN_SEED" \
    --hidden-channels 48 \
    --blocks 2 \
    --dropout 0.4 \
    --pooling mean \
    --validate-only
fi

CHECKPOINT_SHA="$(
  "$PYTHON_BIN" - "$SEED_CHECKPOINT" <<'PY'
import sys
from seed_transfer.pretraining import load_pretrained_checkpoint
print(load_pretrained_checkpoint(sys.argv[1]).sha256)
PY
)"
[[ "$CHECKPOINT_SHA" =~ ^[0-9a-f]{64}$ ]] || die "Could not resolve checkpoint SHA256"
echo "[VALID] SEED checkpoint sha256=$CHECKPOINT_SHA"

verify_frozen_config() {
  local config_path="$1"
  local loss_mode="$2"
  local lambda_rank="$3"
  local rank_start="$4"
  local temperature="$5"

  "$PYTHON_BIN" - \
    "$config_path" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature" "$CHECKPOINT_SHA" <<'PY'
import json
import math
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
candidates = payload.get("candidates")
if not isinstance(candidates, list) or len(candidates) != 1:
    print(f"[ERROR] {path} does not contain one frozen candidate", file=sys.stderr)
    raise SystemExit(1)
candidate = candidates[0]
expected = {
    "backbone": "spatialtcn", "ea_mode": "none", "sampling_rate": 250,
    "hidden_channels": 48, "blocks": 2, "dropout": 0.4, "pooling": "mean",
    "loss_mode": sys.argv[2], "lambda_rank": float(sys.argv[3]),
    "rank_start": sys.argv[4], "temperature": float(sys.argv[5]),
}
mismatches = {}
for key, wanted in expected.items():
    got = candidate.get(key)
    matches = (
        isinstance(got, (int, float)) and not isinstance(got, bool)
        and math.isclose(float(got), wanted, rel_tol=0.0, abs_tol=1e-12)
        if isinstance(wanted, float) else got == wanted
    )
    if not matches:
        mismatches[key] = {"expected": wanted, "actual": got}
pretraining = payload.get("external_pretraining")
expected_policy = {"positive": 1, "neutral": 0, "negative": "excluded"}

def check_pretraining(name, value):
    if not isinstance(value, dict):
        mismatches[name] = {"expected": "SJTU_SEED metadata", "actual": value}
        return
    if value.get("checkpoint_sha256") != sys.argv[6]:
        mismatches[f"{name}.checkpoint_sha256"] = {
            "expected": sys.argv[6], "actual": value.get("checkpoint_sha256")
        }
    if value.get("label_policy") != expected_policy:
        mismatches[f"{name}.label_policy"] = {
            "expected": expected_policy, "actual": value.get("label_policy")
        }

check_pretraining("config.external_pretraining", pretraining)
artifact_path = path.parent / "strict_oof_predictions.npz"
with np.load(artifact_path, allow_pickle=False) as loaded:
    artifact_model = json.loads(str(loaded["model_metadata"].item()))
if artifact_model.get("candidates") != candidates:
    mismatches["artifact.candidates"] = {
        "expected": candidates, "actual": artifact_model.get("candidates")
    }
check_pretraining("artifact.external_pretraining", artifact_model.get("external_pretraining"))

summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
diagnostics = summary.get("public_unlabeled_diagnostics")
if not isinstance(diagnostics, dict):
    mismatches["summary.public_unlabeled_diagnostics"] = {
        "expected": "object", "actual": diagnostics
    }
else:
    check_pretraining("summary.external_pretraining", diagnostics.get("external_pretraining"))
    recipe = diagnostics.get("recipe")
    if not isinstance(recipe, dict):
        mismatches["summary.recipe"] = {"expected": expected, "actual": recipe}
    else:
        for key, wanted in expected.items():
            got = recipe.get(key)
            matches = (
                isinstance(got, (int, float)) and not isinstance(got, bool)
                and math.isclose(float(got), wanted, rel_tol=0.0, abs_tol=1e-12)
                if isinstance(wanted, float) else got == wanted
            )
            if not matches:
                mismatches[f"summary.recipe.{key}"] = {"expected": wanted, "actual": got}
if mismatches:
    print(f"[ERROR] Existing experiment is not this frozen SEED transfer run: {mismatches}", file=sys.stderr)
    raise SystemExit(1)
PY
}

validate_experiment() {
  local experiment_id="$1"
  local loss_mode="$2"
  local lambda_rank="$3"
  local rank_start="$4"
  local temperature="$5"
  local output_dir="$STRICT_ROOT/$experiment_id"
  local filename
  for filename in \
    summary.json fold_metrics.xlsx subject_metrics.xlsx strict_oof_predictions.npz \
    public_submission.xlsx public_prediction_details.xlsx experiment_notes.md \
    split_manifest.json config.json; do
    require_file "$output_dir/$filename"
  done
  verify_frozen_config \
    "$output_dir/config.json" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
  "$PYTHON_BIN" scripts/validate_strict_artifact.py \
    --artifact "$output_dir/strict_oof_predictions.npz" \
    --manifest "$FINAL_MANIFEST" \
    --submission "$output_dir/public_submission.xlsx"
}

run_experiment() {
  local experiment_id="$1"
  local loss_mode="$2"
  local lambda_rank="$3"
  local rank_start="$4"
  local temperature="$5"
  shift 5
  local output_dir="$STRICT_ROOT/$experiment_id"
  local complete=1
  local filename
  for filename in \
    summary.json fold_metrics.xlsx subject_metrics.xlsx strict_oof_predictions.npz \
    public_submission.xlsx public_prediction_details.xlsx experiment_notes.md \
    split_manifest.json config.json; do
    [[ -f "$output_dir/$filename" ]] || complete=0
  done
  if ((complete)); then
    echo "[CHECK] Validating completed experiment: $experiment_id"
    validate_experiment "$experiment_id" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
    echo "[SKIP] Valid completed experiment: $experiment_id"
    return 0
  fi
  [[ ! -d "$output_dir" ]] || echo "[WARN] Replacing incomplete experiment: $output_dir"
  echo "[RUN] $experiment_id"
  "$@" --overwrite 2>&1 | tee "$LOG_ROOT/$experiment_id.log"
  validate_experiment "$experiment_id" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
  echo "[DONE] $experiment_id"
}

CE_DIR="$STRICT_ROOT/$CE_EXPERIMENT_ID"
CE_ARTIFACT="$CE_DIR/strict_oof_predictions.npz"
RANK_DIR="$STRICT_ROOT/$RANK_EXPERIMENT_ID"

run_experiment "$CE_EXPERIMENT_ID" ce 0 epoch1 1 \
  "$PYTHON_BIN" -u scripts/run_strict_neural.py \
    --experiment-id "$CE_EXPERIMENT_ID" \
    --manifest "$FINAL_MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --cache-dir "$TARGET_CACHE_DIR" \
    --refresh-cache \
    --strict-root "$STRICT_ROOT" \
    --initial-checkpoint "$SEED_CHECKPOINT" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 250 \
    --loss-modes ce \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean \
    --max-epochs 60 \
    --patience 12 \
    --lr 0.001 \
    --weight-decay 0.001 \
    --bootstrap-iterations 10000

require_file "$CE_ARTIFACT"

run_experiment "$RANK_EXPERIMENT_ID" ce_rank \
  "$FINAL_LAMBDA_RANK" "$FINAL_RANK_START" "$FINAL_TEMPERATURE" \
  "$PYTHON_BIN" -u scripts/run_strict_neural.py \
    --experiment-id "$RANK_EXPERIMENT_ID" \
    --manifest "$FINAL_MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --cache-dir "$TARGET_CACHE_DIR" \
    --strict-root "$STRICT_ROOT" \
    --initial-checkpoint "$SEED_CHECKPOINT" \
    --baseline-artifact "$CE_ARTIFACT" \
    --backbones spatialtcn \
    --ea-modes none \
    --sampling-rates 250 \
    --loss-modes ce_rank \
    --lambda-ranks "$FINAL_LAMBDA_RANK" \
    --rank-starts "$FINAL_RANK_START" \
    --temperatures "$FINAL_TEMPERATURE" \
    --spatial-hidden-channels 48 \
    --spatial-blocks 2 \
    --spatial-dropouts 0.4 \
    --spatial-poolings mean \
    --max-epochs 60 \
    --patience 12 \
    --lr 0.001 \
    --weight-decay 0.001 \
    --bootstrap-iterations 10000

"$PYTHON_BIN" - "$CE_DIR/summary.json" "$RANK_DIR/summary.json" <<'PY'
import json
import math
import sys
from pathlib import Path

ce = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["strict_nested_metrics"]
rank = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["strict_nested_metrics"]
comparison = rank.get("baseline_comparison")
if not isinstance(comparison, dict) or "accuracy_delta" not in comparison:
    print("[ERROR] SEED CE+Rank summary has no CE baseline comparison", file=sys.stderr)
    raise SystemExit(1)
expected_delta = float(rank["accuracy_mean"]) - float(ce["accuracy_mean"])
if not math.isclose(expected_delta, float(comparison["accuracy_delta"]), rel_tol=0.0, abs_tol=1e-12):
    print("[ERROR] SEED CE+Rank comparison is inconsistent with SEED CE", file=sys.stderr)
    raise SystemExit(1)
print(json.dumps({
    "seed_ce_accuracy_mean": ce["accuracy_mean"],
    "seed_ce_rank_accuracy_mean": rank["accuracy_mean"],
    "seed_ce_rank_vs_seed_ce": comparison,
}, ensure_ascii=False, indent=2))
PY

echo "[SUCCESS] Strict SJTU SEED -> competition SpatialTCN Final5 completed."
echo "[INFO] SEED CE artifact: $CE_ARTIFACT"
echo "[INFO] SEED CE+Rank artifact: $RANK_DIR/strict_oof_predictions.npz"

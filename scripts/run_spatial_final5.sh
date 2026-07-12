#!/usr/bin/env bash
set -Eeuo pipefail

# Frozen Final5 validation for the selected SpatialTCN architecture. The Rank
# hyperparameters are resolved from the screening selection frequencies unless
# all three FINAL_* values are supplied explicitly.

DREAM_ROOT="${DREAM_ROOT:-/data/luxk/DREAM}"
CONTEST_ROOT="${CONTEST_ROOT:-/data/luxk/DREAM/data/competition}"
STRICT_ROOT="${STRICT_ROOT:-/data/luxk/DREAM/outputs/strict}"
FINAL_MANIFEST="${FINAL_MANIFEST:-/data/luxk/DREAM/outputs/strict/manifests/final_5seeds.json}"
SCREEN_RANK_SUMMARY="${SCREEN_RANK_SUMMARY:-/data/luxk/DREAM/outputs/strict/a4_spatialtcn_mean250_rank_screen/summary.json}"
CONDA_ENV="${CONDA_ENV:-eeg_emotion}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_SH="${CONDA_SH:-/data/luxk/anaconda3/etc/profile.d/conda.sh}"
CACHE_DIR="${CACHE_DIR:-$DREAM_ROOT/outputs}"
FINAL_LAMBDA_RANK="${FINAL_LAMBDA_RANK:-}"
FINAL_RANK_START="${FINAL_RANK_START:-}"
FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-}"

readonly CE_EXPERIMENT_ID="a3_spatialtcn_mean250_ce_final5"
readonly RANK_EXPERIMENT_ID="a4_spatialtcn_mean250_rank_final5"
readonly FINAL_SPLIT_SEEDS="2053,2064,2075,2086,2097"
readonly FINAL_TRAINING_SEEDS="7"
readonly FINAL_OUTER_FOLDS="5"
readonly FINAL_INNER_FOLDS="3"

export DREAM_ROOT CONTEST_ROOT STRICT_ROOT FINAL_MANIFEST SCREEN_RANK_SUMMARY
export CONDA_ENV CUDA_VISIBLE_DEVICES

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
require_file "$DREAM_ROOT/scripts/make_strict_split_manifest.py"
require_file "$DREAM_ROOT/scripts/run_strict_neural.py"
require_file "$DREAM_ROOT/scripts/validate_strict_artifact.py"

[[ -f "$CONDA_SH" ]] || die "Conda initialization script not found: $CONDA_SH"
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"

PYTHON_BIN="$(command -v python || true)"
[[ -n "$PYTHON_BIN" ]] || die "Python was not found after activating Conda environment: $CONDA_ENV"

cd "$DREAM_ROOT"

# nested_selection_frequency is an object whose keys are JSON-serialized full
# recipes and whose values are selection counts. Project each parsed recipe to
# the three Rank fields and aggregate before looking for one unique mode.
if ! rank_tuple="$(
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

summary_path = Path(sys.argv[1])
overrides = {
    "lambda_rank": sys.argv[2].strip(),
    "rank_start": sys.argv[3].strip(),
    "temperature": sys.argv[4].strip(),
}

# These are the values actually present in the referenced Rank screen. Keeping
# the override domain inside that screen prevents an "override" from silently
# introducing an untested Final5 candidate.
allowed_lambdas = (0.25, 0.5)
allowed_rank_starts = ("epoch1", "late0.8")
allowed_temperatures = (1.0,)


def fail_resolution(message: str) -> None:
    print(f"[ERROR] {message}", file=sys.stderr)
    print(
        "[ERROR] Set all three overrides explicitly: "
        "FINAL_LAMBDA_RANK, FINAL_RANK_START, FINAL_TEMPERATURE.",
        file=sys.stderr,
    )
    raise SystemExit(2)


def parse_allowed_number(raw: object, *, name: str, allowed: tuple[float, ...]) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric: {raw!r}") from exc
    if not math.isfinite(value) or value not in allowed:
        raise ValueError(f"{name}={raw!r} is not one of {list(allowed)}")
    return value


all_overridden = all(overrides.values())
if all_overridden:
    selected: tuple[object, object, object] = (
        overrides["lambda_rank"],
        overrides["rank_start"],
        overrides["temperature"],
    )
else:
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        frequencies = payload["public_unlabeled_diagnostics"]["nested_selection_frequency"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        fail_resolution(f"Could not read Rank selection frequencies from {summary_path}: {exc}")

    if not isinstance(frequencies, dict) or not frequencies:
        fail_resolution(
            "public_unlabeled_diagnostics.nested_selection_frequency must be a non-empty object"
        )

    expected_screen_fields = {
        "backbone": "spatialtcn",
        "sampling_rate": 250,
        "pooling": "mean",
        "hidden_channels": 48,
        "blocks": 2,
        "dropout": 0.4,
        "ea_mode": "none",
        "loss_mode": "ce_rank",
    }
    joint_counts: dict[tuple[float, str, float], int] = defaultdict(int)
    for encoded_recipe, count in frequencies.items():
        if not isinstance(encoded_recipe, str):
            fail_resolution("Every nested-selection frequency key must be serialized JSON text")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            fail_resolution(
                f"Invalid nested-selection count for recipe {encoded_recipe!r}: {count!r}"
            )
        try:
            recipe = json.loads(encoded_recipe)
        except json.JSONDecodeError as exc:
            fail_resolution(f"A nested-selection recipe key is not valid JSON: {exc}")
        if not isinstance(recipe, dict):
            fail_resolution("Every parsed nested-selection recipe must be a JSON object")
        mismatches = {
            key: (recipe.get(key), expected)
            for key, expected in expected_screen_fields.items()
            if recipe.get(key) != expected
        }
        if mismatches:
            fail_resolution(
                "The screening frequencies contain a recipe outside the frozen SpatialTCN "
                f"search space: {mismatches}"
            )
        try:
            lambda_rank = parse_allowed_number(
                recipe["lambda_rank"], name="lambda_rank", allowed=allowed_lambdas
            )
            rank_start = recipe["rank_start"]
            temperature = parse_allowed_number(
                recipe["temperature"], name="temperature", allowed=allowed_temperatures
            )
        except (KeyError, ValueError) as exc:
            fail_resolution(f"Invalid Rank fields in a nested-selection recipe: {exc}")
        if rank_start not in allowed_rank_starts:
            fail_resolution(
                f"rank_start={rank_start!r} is not one of {list(allowed_rank_starts)}"
            )
        joint_counts[(lambda_rank, rank_start, temperature)] += count

    maximum = max(joint_counts.values())
    modes = sorted(combo for combo, count in joint_counts.items() if count == maximum)
    if len(modes) != 1:
        rendered = ", ".join(
            f"(lambda_rank={lam:g}, rank_start={start}, temperature={temp:g}, count={maximum})"
            for lam, start, temp in modes
        )
        fail_resolution(
            f"Rank selection is ambiguous in {summary_path}; {len(modes)} combinations "
            f"tie for the highest frequency: {rendered}"
        )
    selected = modes[0]

    # A partial override is safe only after a unique automatic mode exists.
    selected = (
        overrides["lambda_rank"] or selected[0],
        overrides["rank_start"] or selected[1],
        overrides["temperature"] or selected[2],
    )

try:
    final_lambda = parse_allowed_number(
        selected[0], name="FINAL_LAMBDA_RANK", allowed=allowed_lambdas
    )
    final_rank_start = str(selected[1])
    final_temperature = parse_allowed_number(
        selected[2], name="FINAL_TEMPERATURE", allowed=allowed_temperatures
    )
except ValueError as exc:
    print(f"[ERROR] Invalid frozen Rank override: {exc}", file=sys.stderr)
    raise SystemExit(2)

if final_rank_start not in allowed_rank_starts:
    print(
        f"[ERROR] FINAL_RANK_START={final_rank_start!r} is not one of "
        f"{list(allowed_rank_starts)}",
        file=sys.stderr,
    )
    raise SystemExit(2)

print(f"{final_lambda:g}\t{final_rank_start}\t{final_temperature:g}")
PY
)"; then
  exit 1
fi

IFS=$'\t' read -r FINAL_LAMBDA_RANK FINAL_RANK_START FINAL_TEMPERATURE <<<"$rank_tuple"
[[ -n "$FINAL_LAMBDA_RANK" && -n "$FINAL_RANK_START" && -n "$FINAL_TEMPERATURE" ]] \
  || die "Rank configuration resolution returned an incomplete result"
export FINAL_LAMBDA_RANK FINAL_RANK_START FINAL_TEMPERATURE

timestamp="$(date -u +%Y%m%d_%H%M%S)"
LOG_ROOT="${LOG_ROOT:-$STRICT_ROOT/logs/run_spatial_final5_$timestamp}"
mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/master.log") 2>&1

echo "[INFO] DREAM_ROOT=$DREAM_ROOT"
echo "[INFO] CONTEST_ROOT=$CONTEST_ROOT"
echo "[INFO] STRICT_ROOT=$STRICT_ROOT"
echo "[INFO] FINAL_MANIFEST=$FINAL_MANIFEST"
echo "[INFO] SCREEN_RANK_SUMMARY=$SCREEN_RANK_SUMMARY"
echo "[INFO] CONDA_ENV=$CONDA_ENV"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] Frozen Rank: lambda_rank=$FINAL_LAMBDA_RANK rank_start=$FINAL_RANK_START temperature=$FINAL_TEMPERATURE"
echo "[INFO] LOG_ROOT=$LOG_ROOT"

require_dir "$CONTEST_ROOT"
require_dir "$CONTEST_ROOT/训练集"
require_dir "$CONTEST_ROOT/公开测试集"
mkdir -p "$CACHE_DIR" "$(dirname "$FINAL_MANIFEST")" "$STRICT_ROOT"

if [[ ! -f "$FINAL_MANIFEST" ]]; then
  echo "[RUN] Creating frozen Final5 split manifest"
  "$PYTHON_BIN" -u scripts/make_strict_split_manifest.py \
    --contest-root "$CONTEST_ROOT" \
    --split-seeds "$FINAL_SPLIT_SEEDS" \
    --training-seeds "$FINAL_TRAINING_SEEDS" \
    --outer-folds "$FINAL_OUTER_FOLDS" \
    --inner-folds "$FINAL_INNER_FOLDS" \
    --output "$FINAL_MANIFEST"
else
  echo "[SKIP] Final5 manifest already exists: $FINAL_MANIFEST"
fi
require_file "$FINAL_MANIFEST"

"$PYTHON_BIN" - "$FINAL_MANIFEST" <<'PY'
import sys

from seed_transfer.splits import load_split_manifest_bundle

path = sys.argv[1]
try:
    bundle = load_split_manifest_bundle(path)
except Exception as exc:
    print(f"[ERROR] Invalid Final5 manifest {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)

expected = {
    "split_seeds": (2053, 2064, 2075, 2086, 2097),
    "training_seeds": (7,),
    "n_outer_folds": 5,
    "n_inner_folds": 3,
}
actual = {
    "split_seeds": tuple(bundle.split_seeds),
    "training_seeds": tuple(bundle.training_seeds),
    "n_outer_folds": bundle.n_outer_folds,
    "n_inner_folds": bundle.n_inner_folds,
}
if actual != expected or len(bundle.manifests) != 5:
    print(
        f"[ERROR] {path} is not the frozen Final5 manifest; "
        f"expected={expected} with 5 runs, actual={actual} "
        f"with {len(bundle.manifests)} runs",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(f"[VALID] Final5 manifest fingerprint={bundle.fingerprint}")
PY

verify_frozen_config() {
  local config_path="$1"
  local loss_mode="$2"
  local lambda_rank="$3"
  local rank_start="$4"
  local temperature="$5"

  "$PYTHON_BIN" - "$config_path" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature" <<'PY'
import json
import math
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = {
    "backbone": "spatialtcn",
    "sampling_rate": 250,
    "pooling": "mean",
    "hidden_channels": 48,
    "blocks": 2,
    "dropout": 0.4,
    "ea_mode": "none",
    "loss_mode": sys.argv[2],
    "lambda_rank": float(sys.argv[3]),
    "rank_start": sys.argv[4],
    "temperature": float(sys.argv[5]),
}
try:
    payload = json.loads(path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    print(f"[ERROR] Could not read experiment config {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)

candidates = payload.get("candidates")
if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
    print(
        f"[ERROR] {path} must contain exactly one frozen candidate; got {candidates!r}",
        file=sys.stderr,
    )
    raise SystemExit(1)

candidate = candidates[0]
mismatches = {}
for key, wanted in expected.items():
    got = candidate.get(key)
    if isinstance(wanted, float):
        matches = isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(
            float(got), wanted, rel_tol=0.0, abs_tol=1e-12
        )
    else:
        matches = got == wanted
    if not matches:
        mismatches[key] = {"expected": wanted, "actual": got}

training_expected = {
    "max_epochs": 60,
    "patience": 12,
    "lr": 0.001,
    "weight_decay": 0.001,
    "allow_transductive_subject_stats": False,
}
for key, wanted in training_expected.items():
    got = payload.get(key)
    if got != wanted:
        mismatches[key] = {"expected": wanted, "actual": got}

if mismatches:
    print(f"[ERROR] Existing output is not the requested frozen run: {mismatches}", file=sys.stderr)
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

  require_file "$output_dir/strict_oof_predictions.npz"
  require_file "$output_dir/public_submission.xlsx"
  require_file "$output_dir/summary.json"
  require_file "$output_dir/config.json"
  require_file "$output_dir/split_manifest.json"
  require_file "$output_dir/fold_metrics.xlsx"
  require_file "$output_dir/subject_metrics.xlsx"
  require_file "$output_dir/public_prediction_details.xlsx"
  require_file "$output_dir/experiment_notes.md"

  verify_frozen_config "$output_dir/config.json" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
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
  local log_file="$LOG_ROOT/$experiment_id.log"
  local -a required_outputs=(
    "$output_dir/strict_oof_predictions.npz"
    "$output_dir/public_submission.xlsx"
    "$output_dir/summary.json"
    "$output_dir/config.json"
    "$output_dir/split_manifest.json"
    "$output_dir/fold_metrics.xlsx"
    "$output_dir/subject_metrics.xlsx"
    "$output_dir/public_prediction_details.xlsx"
    "$output_dir/experiment_notes.md"
  )
  local complete=1
  local path
  for path in "${required_outputs[@]}"; do
    [[ -f "$path" ]] || complete=0
  done

  if ((complete)); then
    echo "[CHECK] Reusing completed experiment after validation: $experiment_id"
    validate_experiment "$experiment_id" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
    echo "[SKIP] Valid completed experiment: $experiment_id"
    return 0
  fi

  if [[ -d "$output_dir" ]]; then
    echo "[WARN] Replacing incomplete experiment directory: $output_dir"
  fi
  echo "[RUN] $experiment_id"
  "$@" --overwrite 2>&1 | tee "$log_file"

  validate_experiment "$experiment_id" "$loss_mode" "$lambda_rank" "$rank_start" "$temperature"
  echo "[DONE] $experiment_id -> $output_dir/strict_oof_predictions.npz"
}

CE_DIR="$STRICT_ROOT/$CE_EXPERIMENT_ID"
CE_ARTIFACT="$CE_DIR/strict_oof_predictions.npz"
RANK_DIR="$STRICT_ROOT/$RANK_EXPERIMENT_ID"

# Run the frozen SpatialTCN CE reference first. It intentionally has no
# screening artifact as a baseline.
run_experiment "$CE_EXPERIMENT_ID" ce 0 epoch1 1 \
  "$PYTHON_BIN" -u scripts/run_strict_neural.py \
    --experiment-id "$CE_EXPERIMENT_ID" \
    --manifest "$FINAL_MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --cache-dir "$CACHE_DIR" \
    --strict-root "$STRICT_ROOT" \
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

# Compare CE+Rank only with the CE artifact produced or validated above. Both
# runners receive the identical Final5 manifest, and the neural runner verifies
# that baseline provenance before any cache construction or training.
run_experiment "$RANK_EXPERIMENT_ID" ce_rank "$FINAL_LAMBDA_RANK" "$FINAL_RANK_START" "$FINAL_TEMPERATURE" \
  "$PYTHON_BIN" -u scripts/run_strict_neural.py \
    --experiment-id "$RANK_EXPERIMENT_ID" \
    --manifest "$FINAL_MANIFEST" \
    --contest-root "$CONTEST_ROOT" \
    --cache-dir "$CACHE_DIR" \
    --strict-root "$STRICT_ROOT" \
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

ce_path, rank_path = map(Path, sys.argv[1:])
try:
    ce_metrics = json.loads(ce_path.read_text(encoding="utf-8"))["strict_nested_metrics"]
    rank_metrics = json.loads(rank_path.read_text(encoding="utf-8"))["strict_nested_metrics"]
    comparison = rank_metrics["baseline_comparison"]
    ce_accuracy = float(ce_metrics["accuracy_mean"])
    rank_accuracy = float(rank_metrics["accuracy_mean"])
    reported_delta = float(comparison["accuracy_delta"])
except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
    print(f"[ERROR] Could not read the final CE/CE+Rank comparison: {exc}", file=sys.stderr)
    raise SystemExit(1)

if not math.isclose(rank_accuracy - ce_accuracy, reported_delta, rel_tol=0.0, abs_tol=1e-12):
    print(
        "[ERROR] CE+Rank baseline comparison is inconsistent with the Final5 CE summary: "
        f"rank-ce={rank_accuracy - ce_accuracy}, reported={reported_delta}",
        file=sys.stderr,
    )
    raise SystemExit(1)

print(
    json.dumps(
        {
            "ce_accuracy_mean": ce_accuracy,
            "ce_rank_accuracy_mean": rank_accuracy,
            "ce_rank_vs_ce": comparison,
        },
        ensure_ascii=False,
        indent=2,
    )
)
PY

echo "[SUCCESS] Frozen SpatialTCN Final5 CE and CE+Rank validation completed."
echo "[INFO] CE artifact: $CE_ARTIFACT"
echo "[INFO] CE+Rank artifact: $RANK_DIR/strict_oof_predictions.npz"

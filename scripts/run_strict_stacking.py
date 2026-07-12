from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.strict_stacking import run_stacking_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict non-negative stacking fitted separately on every parent-fold inner OOF set."
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, nargs="+", required=True)
    parser.add_argument("--model-names", nargs="+", default=None)
    parser.add_argument("--baseline-artifact", type=Path, default=None)
    parser.add_argument("--method", choices=["coordinate", "grid"], default="coordinate")
    parser.add_argument("--grid-step", type=float, default=0.1)
    parser.add_argument("--min-coordinate-step", type=float, default=0.025)
    parser.add_argument("--strict-root", type=Path, default=None)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--no-progress", action="store_true", help="disable per-fold stacking progress output")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only outputs/strict/<experiment-id> if it already contains results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = run_stacking_experiment(
        experiment_id=args.experiment_id,
        manifest_path=args.manifest,
        artifact_paths=args.artifacts,
        model_names=args.model_names,
        baseline_artifact=args.baseline_artifact,
        method=args.method,
        grid_step=args.grid_step,
        min_coordinate_step=args.min_coordinate_step,
        strict_root=args.strict_root,
        bootstrap_iterations=args.bootstrap_iterations,
        show_progress=not args.no_progress,
        overwrite=args.overwrite,
    )
    print(f"strict stacking outputs: {path}")


if __name__ == "__main__":
    main()

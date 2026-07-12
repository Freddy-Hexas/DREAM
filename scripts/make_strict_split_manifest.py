from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.contest_data import list_contest_training_files
from seed_transfer.paths import DEFAULT_CONTEST_ROOT, PROJECT_ROOT, resolve_path
from seed_transfer.splits import create_split_manifest_bundle, save_split_manifest_bundle


def _ints(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one integer seed is required")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic HC/DEP nested subject split manifests for strict experiments."
    )
    parser.add_argument("--contest-root", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--split-seeds", type=_ints, default=_ints("2026,2031,2042"))
    parser.add_argument("--training-seeds", type=_ints, default=_ints("7"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contest_root = resolve_path(args.contest_root, DEFAULT_CONTEST_ROOT)
    subjects = sorted(path.stem.replace("timedata", "") for path in list_contest_training_files(contest_root))
    bundle = create_split_manifest_bundle(
        subjects,
        split_seeds=args.split_seeds,
        training_seeds=args.training_seeds,
        n_outer_folds=args.outer_folds,
        n_inner_folds=args.inner_folds,
    )
    if args.output:
        path = Path(args.output).expanduser().resolve()
    else:
        split_tag = "-".join(map(str, args.split_seeds))
        training_tag = "-".join(map(str, args.training_seeds))
        path = PROJECT_ROOT / "outputs" / "strict" / "manifests" / f"s{split_tag}_t{training_tag}.json"
    save_split_manifest_bundle(bundle, path)
    print(f"saved strict split manifest: {path}")
    print(f"fingerprint: {bundle.fingerprint}")
    print(
        f"subjects={len(bundle.subjects)} split_seeds={list(bundle.split_seeds)} "
        f"training_seeds={list(bundle.training_seeds)} outer={bundle.n_outer_folds} inner={bundle.n_inner_folds}"
    )


if __name__ == "__main__":
    main()

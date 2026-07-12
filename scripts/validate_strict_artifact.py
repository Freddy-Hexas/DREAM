from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seed_transfer.prediction_artifacts import load_strict_prediction_artifact
from seed_transfer.splits import load_split_manifest, load_split_manifest_bundle
from seed_transfer.topk_metrics import validate_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a strict prediction artifact and submission.")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    return parser.parse_args()


def _load_manifest(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_type") == "split_manifest_bundle":
        return load_split_manifest_bundle(path)
    return load_split_manifest(path)


def main() -> None:
    args = parse_args()
    manifest = _load_manifest(args.manifest)
    artifact = load_strict_prediction_artifact(args.artifact, manifest=manifest)
    submission_summary = validate_submission(pd.read_excel(args.submission))
    print(
        json.dumps(
            {
                "artifact": str(args.artifact),
                "strict_oof_rows": int(len(artifact["strict_oof_scores"])),
                "manifest_fingerprint": manifest.fingerprint,
                "submission": submission_summary,
                "status": "valid",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

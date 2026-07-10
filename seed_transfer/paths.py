from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT

DEFAULT_SEED_ROOT = PROJECT_ROOT / "data" / "SEED_EEG"
DEFAULT_CONTEST_ROOT = PROJECT_ROOT / "data" / "competition"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default
    return Path(value).expanduser().resolve()

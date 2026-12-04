"""FaSim-Isaac root and env discovery."""

from __future__ import annotations

import os
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]


def default_fasim_root() -> Path:
    env = os.environ.get("FASIM_ISAAC_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (_PKG_ROOT.parent / "FaSim-Isaac").resolve()


def discover_envs(env_dir: Path) -> dict[str, Path]:
    """Map short env names to ``*.usda`` under ``env_dir`` (recursive)."""
    found: dict[str, Path] = {}
    if not env_dir.is_dir():
        return found
    for path in sorted(env_dir.rglob("*.usda")):
        rel = path.relative_to(env_dir).with_suffix("")
        key = rel.as_posix()
        found[key] = path
        if path.name not in {p.name for p in found.values() if p != path}:
            found.setdefault(path.stem, path)
    return found

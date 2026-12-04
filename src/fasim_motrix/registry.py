"""Discover robot profiles from ``configs/robots/*.yaml``."""

from __future__ import annotations

import os
from pathlib import Path

from fasim_motrix.profile import RobotProfile, load_profile_file

_PKG_DIR = Path(__file__).resolve().parent
# .../src/fasim_motrix → parents[1] = repo root (editable src layout)
_REPO_ROOT = _PKG_DIR.parents[1]


def default_robots_dir() -> Path:
    override = os.environ.get("FASIM_MOTRIX_ROBOTS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    candidates = [
        _REPO_ROOT / "configs" / "robots",
        _PKG_DIR / "configs" / "robots",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def iter_profile_paths(robots_dir: Path | None = None) -> list[Path]:
    root = robots_dir or default_robots_dir()
    if not root.is_dir():
        return []
    return sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml"))


def load_all_profiles(robots_dir: Path | None = None) -> dict[str, RobotProfile]:
    found: dict[str, RobotProfile] = {}
    for path in iter_profile_paths(robots_dir):
        profile = load_profile_file(path)
        if profile.key in found:
            raise ValueError(
                f"duplicate robot key {profile.key!r}: {found[profile.key].source_path} and {path}"
            )
        found[profile.key] = profile
    return found


def list_robots(robots_dir: Path | None = None) -> list[str]:
    return sorted(load_all_profiles(robots_dir))


def load_profile(key: str, robots_dir: Path | None = None) -> RobotProfile:
    profiles = load_all_profiles(robots_dir)
    if key not in profiles:
        known = ", ".join(profiles) or "(none)"
        raise SystemExit(f"unknown robot key {key!r}; known: {known}")
    return profiles[key]

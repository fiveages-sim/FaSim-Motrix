"""Structured startup and diagnostic logging for fasim-motrix."""

from __future__ import annotations

import os
import time

_T0 = time.perf_counter()


def is_debug() -> bool:
    """Return True when FASIM_MOTRIX_DEBUG enables verbose per-item startup logs."""
    return os.environ.get("FASIM_MOTRIX_DEBUG", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def elapsed() -> float:
    """Seconds elapsed since fasim-motrix startup."""
    return time.perf_counter() - _T0


def stage(name: str, message: str) -> None:
    """Print an aligned top-level phase line with elapsed time."""
    print(f"[fasim {elapsed():5.1f}s] {name:<7} {message}", flush=True)


def detail(key: str, message: str) -> None:
    """Print an indented detail line belonging to the current phase."""
    print(f"[fasim {elapsed():5.1f}s]   {key:<11} {message}", flush=True)


def debug(key: str, message: str) -> None:
    """Print an indented detail line only when FASIM_MOTRIX_DEBUG is enabled."""
    if is_debug():
        detail(key, message)

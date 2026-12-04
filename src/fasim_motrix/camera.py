"""Isaac Omniverse Perspective viewport → Motrix system camera."""

from __future__ import annotations

import math
from pathlib import Path


def read_isaac_perspective_camera(
    usd_path: Path,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Read Isaac Perspective eye/target from layer ``customLayerData``."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return None
    data = stage.GetRootLayer().customLayerData or {}
    persp = (data.get("cameraSettings") or {}).get("Perspective") or {}
    position = persp.get("position")
    target = persp.get("target")
    if position is None or target is None:
        return None
    try:
        pos = (float(position[0]), float(position[1]), float(position[2]))
        tgt = (float(target[0]), float(target[1]), float(target[2]))
    except (TypeError, ValueError, IndexError):
        return None
    return pos, tgt


def orbit_from_lookat(
    position: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[list[float], float, float, float] | None:
    """Convert eye/target to Motrix ``SystemCamera.set_view`` orbit parameters."""
    ox = position[0] - target[0]
    oy = position[1] - target[1]
    oz = position[2] - target[2]
    distance = math.sqrt(ox * ox + oy * oy + oz * oz)
    if distance < 1e-9:
        return None
    # Motrix orbit: eye = lookat - d*[cos(el)cos(az), cos(el)sin(az), sin(el)].
    # Negative elevation places the camera above ``lookat`` (Z-up).
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, -oz / distance))))
    azimuth = math.degrees(math.atan2(-oy, -ox))
    return [target[0], target[1], target[2]], distance, elevation, azimuth


def apply_isaac_camera(render, usd_path: Path) -> bool:
    """Apply Isaac authored Perspective view to the interactive system camera."""
    cam = read_isaac_perspective_camera(usd_path)
    if cam is None:
        return False
    orbit = orbit_from_lookat(*cam)
    if orbit is None:
        return False
    lookat, distance, elevation, azimuth = orbit
    render.system_camera.set_view(
        lookat=lookat, distance=distance, elevation=elevation, azimuth=azimuth
    )
    return True

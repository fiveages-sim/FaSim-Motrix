"""Isaac / USD physics timestep helpers."""

from __future__ import annotations

from pathlib import Path

from fasim_motrix import log


def read_usd_physics_hz(usd_path: Path, *, stage=None) -> float | None:
    """Return authored PhysicsScene steps/s, or None if unset.

    Prefer ``physxScene:timeStepsPerSecond``, then ``newton:timeStepsPerSecond``.
    FaSim Golf/G1 scenes typically author 200.
    """
    from pxr import Usd, UsdPhysics

    if stage is None:
        stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return None

    best: float | None = None
    for prim in stage.TraverseAll():
        is_scene = prim.GetTypeName() == "PhysicsScene" or prim.IsA(UsdPhysics.Scene)
        if not is_scene and "PhysicsScene" not in prim.GetName():
            continue
        for attr_name in (
            "physxScene:timeStepsPerSecond",
            "newton:timeStepsPerSecond",
        ):
            attr = prim.GetAttribute(attr_name)
            if attr is None or not attr.HasAuthoredValueOpinion():
                continue
            value = attr.Get()
            if value is None:
                continue
            hz = float(value)
            if hz > 0:
                best = hz
    return best


def apply_usd_physics_timestep(model, usd_path: Path, *, stage=None) -> float | None:
    """Set ``model.options.timestep`` from authored Isaac PhysicsScene Hz.

    Returns the applied Hz, or None when the stage has no usable value.
    """
    hz = read_usd_physics_hz(usd_path, stage=stage)
    if hz is None:
        return None
    dt = 1.0 / hz
    model.options.timestep = dt
    log.detail("physics", f"timestep <- Isaac {hz:g} Hz (dt={dt:g})")
    return hz

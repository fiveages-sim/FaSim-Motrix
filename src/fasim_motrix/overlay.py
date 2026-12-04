"""Thin USD overlays for FaSim variant selection."""

from __future__ import annotations

import tempfile
from pathlib import Path


def write_reference_overlay(usd_path: Path, *, work_dir: Path | None = None) -> Path:
    """Thin root reference so prepare/export stays in a writable temp dir."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {usd_path}")
    default = stage.GetDefaultPrim()
    prim_name = default.GetName() if default and default.IsValid() else "World"
    physics_ref = ""
    physics_scene = stage.GetPrimAtPath("/PhysicsScene")
    if physics_scene and physics_scene.IsValid() and prim_name == "World":
        physics_ref = f"""
def PhysicsScene "PhysicsScene" (
    prepend references = @{usd_path.as_posix()}@</PhysicsScene>
)
{{
}}
"""
    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="fasim_motrix_"))
    out = work_dir / f"{usd_path.stem}_overlay.usda"
    out.write_text(
        f"""#usda 1.0
(
    defaultPrim = "{prim_name}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{prim_name}" (
    prepend references = @{usd_path.as_posix()}@
)
{{
}}
{physics_ref}
"""
    )
    return out


def write_variant_overlay(
    usd_path: Path,
    *,
    variants: dict[str, str] | None = None,
    robot_prim_name: str | None = None,
    env_mode: bool = False,
    work_dir: Path | None = None,
) -> Path:
    """Reference ``usd_path`` with optional FaSim variant selections.

    Env scenes typically root as ``World``; overrides go on
    ``/World/<robot_prim_name>``. Robot-only USD roots as the robot prim.
    """
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {usd_path}")
    default = stage.GetDefaultPrim()
    root_name = (
        default.GetName()
        if default and default.IsValid()
        else ("World" if env_mode else (robot_prim_name or "Robot"))
    )
    robot_name = robot_prim_name or root_name

    variants = {k: v for k, v in (variants or {}).items() if v is not None}
    variant_block = "\n".join(f'        string {k} = "{v}"' for k, v in variants.items())

    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="fasim_motrix_"))
    out = work_dir / f"{usd_path.stem}_overlay.usda"

    # FaSim env USD keeps PhysicsScene at stage root (/PhysicsScene), outside
    # defaultPrim World. Referencing only World drops the authored
    # physxScene:timeStepsPerSecond (often 200 Hz) and Motrix falls back to 100 Hz.
    physics_ref = ""
    if root_name == "World" or env_mode:
        physics_scene = stage.GetPrimAtPath("/PhysicsScene")
        if physics_scene and physics_scene.IsValid():
            physics_ref = f"""
def PhysicsScene "PhysicsScene" (
    prepend references = @{usd_path.as_posix()}@</PhysicsScene>
)
{{
}}
"""

    if root_name == "World" or env_mode:
        if variants:
            contents = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World" (
    prepend references = @{usd_path.as_posix()}@
)
{{
    over "{robot_name}" (
        variants = {{
{variant_block}
        }}
    )
    {{
    }}
}}
{physics_ref}
"""
        else:
            if not physics_ref:
                return write_reference_overlay(usd_path, work_dir=work_dir)
            contents = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World" (
    prepend references = @{usd_path.as_posix()}@
)
{{
}}
{physics_ref}
"""
    else:
        if not variants:
            contents = f"""#usda 1.0
(
    defaultPrim = "{robot_name}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{robot_name}" (
    prepend references = @{usd_path.as_posix()}@
)
{{
}}
"""
        else:
            contents = f"""#usda 1.0
(
    defaultPrim = "{robot_name}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{robot_name}" (
    prepend references = @{usd_path.as_posix()}@
    variants = {{
{variant_block}
    }}
)
{{
}}
"""
    out.write_text(contents)
    return out

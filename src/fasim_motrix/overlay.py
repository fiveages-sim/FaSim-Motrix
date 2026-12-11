"""Thin USD overlays for FaSim variant selection."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path


def _resolve_robot_rel_segments(
    stage,
    root_name: str,
    robot_name: str,
    variant_keys: Iterable[str],
) -> list[str]:
    """Return path segments from the referenced root prim to ``robot_name``."""
    from pxr import Usd

    root_prim = stage.GetPrimAtPath(f"/{root_name}")
    if not root_prim or not root_prim.IsValid():
        default = stage.GetDefaultPrim()
        if default and default.IsValid():
            root_prim = default
    if not root_prim or not root_prim.IsValid():
        return [robot_name]

    root_path = root_prim.GetPath()
    direct = stage.GetPrimAtPath(root_path.AppendChild(robot_name))
    if direct and direct.IsValid():
        return [robot_name]

    keys = tuple(variant_keys)
    candidates: list[tuple[bool, int, str, list[str]]] = []
    for prim in Usd.PrimRange(root_prim):
        if prim == root_prim or prim.GetName() != robot_name:
            continue
        rel = prim.GetPath().MakeRelativePath(root_path).pathString
        segs = [s for s in rel.split("/") if s]
        if not segs:
            continue
        vsets = prim.GetVariantSets()
        has_variant = any(vsets.HasVariantSet(k) for k in keys)
        candidates.append((not has_variant, len(segs), rel, segs))

    if not candidates:
        return [robot_name]
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3]


def _render_nested_variant_over(
    segments: list[str],
    variants: dict[str, str],
    base_indent: int = 4,
) -> str:
    """Render nested ``over`` blocks ending in a variant selection block."""
    if not segments:
        raise ValueError("segments must be non-empty")

    lines: list[str] = []
    for depth, seg in enumerate(segments[:-1]):
        pad = " " * (base_indent + depth * 4)
        lines.append(f'{pad}over "{seg}"')
        lines.append(f"{pad}{{")

    leaf_pad = " " * (base_indent + (len(segments) - 1) * 4)
    inner_pad = leaf_pad + " " * 4
    attr_pad = leaf_pad + " " * 8
    lines.append(f'{leaf_pad}over "{segments[-1]}" (')
    lines.append(f"{inner_pad}variants = {{")
    for k, v in variants.items():
        lines.append(f'{attr_pad}string {k} = "{v}"')
    lines.append(f"{inner_pad}}}")
    lines.append(f"{leaf_pad})")
    lines.append(f"{leaf_pad}{{")
    lines.append(f"{leaf_pad}}}")

    for depth in range(len(segments) - 2, -1, -1):
        pad = " " * (base_indent + depth * 4)
        lines.append(f"{pad}}}")

    return "\n".join(lines)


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

    Env scenes typically root as ``World``; overrides target the matching robot
    prim relative to the referenced root (e.g. ``/World/<robot_prim_name>`` or
    nested ``/World/robot/<robot_prim_name>``). Robot-only USD roots as the
    robot prim.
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
            rel_segments = _resolve_robot_rel_segments(
                stage, root_name, robot_name, variants.keys()
            )
            over_block = _render_nested_variant_over(rel_segments, variants)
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
{over_block}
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

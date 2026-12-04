"""Collider remaps for Motrix contact support."""

from __future__ import annotations


def fix_unsupported_mesh_collisions(stage) -> int:
    """Remap mesh approximations Motrix cannot contact against convex tables."""
    from pxr import Sdf, Usd, UsdPhysics

    fixed = 0
    unsupported = {"sdf", "sphereFill", "sphereApproximation"}
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not UsdPhysics.MeshCollisionAPI(prim):
            continue
        attr = prim.GetAttribute("physics:approximation")
        if not attr:
            continue
        value = attr.Get()
        if value is None or str(value) not in unsupported:
            continue
        attr.Set("convexHull")
        if not attr.IsAuthored():
            prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set(
                "convexHull"
            )
        fixed += 1
        print(f"collision: {value} -> convexHull on {prim.GetPath()}")
    return fixed


def _is_collision_visual_path(path: str) -> bool:
    """True for any FaSim collision tree (``…/collisions/…``), not ``/visuals/``."""
    lower = path.lower()
    if "/collisions" not in lower:
        return False
    if "/visuals/" in lower:
        return False
    return True


# Back-compat aliases.
_is_chassis_collision_path = _is_collision_visual_path
_is_wheel_collision_path = _is_collision_visual_path


def mark_wheel_collisions_as_guide(stage) -> int:
    """Set ``purpose=guide`` on collision shapes so usd2msd uses visual group 3.

    FaSim often authors ``purpose=guide`` on the collision Xform, but child
    ``Sphere`` / ``Cylinder`` / mesh prims stay ``default`` and render as green
    hulls. Any prim under a ``/collisions`` tree is treated as collision-only.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    fixed = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
            continue
        path = str(prim.GetPath())
        if not _is_collision_visual_path(path):
            continue
        # Only collision shapes / wrappers under collisions/, not joint frames.
        if not (
            UsdPhysics.CollisionAPI(prim)
            or prim.GetName().startswith("mesh_")
            or prim.GetTypeName() in ("Sphere", "Cylinder", "Capsule", "Cube", "Cone", "Mesh")
        ):
            continue
        img = UsdGeom.Imageable(prim)
        purpose_attr = img.CreatePurposeAttr()
        if purpose_attr.Get() == UsdGeom.Tokens.guide:
            continue
        purpose_attr.Set(UsdGeom.Tokens.guide)
        fixed += 1
    if fixed:
        print(f"collision: mark purpose=guide on {fixed} collision prims")
    return fixed


def hide_wheel_collision_geoms(world, *, visual_group: int = 3) -> int:
    """Hide all ``/collisions`` geoms in the MSD world (visual group bucket)."""
    from fasim_motrix.joints import iter_links

    hidden = 0
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            geoms = list(link.geoms or [])
            changed = False
            for i, geom in enumerate(geoms):
                name = geom.name or ""
                if not _is_collision_visual_path(name):
                    continue
                visual = geom.visual
                if int(visual.group) == visual_group:
                    continue
                visual.group = visual_group
                geom.visual = visual
                geoms[i] = geom
                changed = True
                hidden += 1
            if changed:
                link.geoms = geoms
    if hidden:
        print(f"collision: hide {hidden} collision geoms (visual group={visual_group})")
    return hidden

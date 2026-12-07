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


def suppress_fixed_joint_collisions(stage) -> int:
    """Disable collision shapes on all but one body per fixed-joint component.

    Motrix does not filter self-collisions between rigidly connected bodies like
    PhysX articulation does.  Assets whose torso is split into several fixed
    chunks with overlapping collision meshes (Gento body_link1/2/3) therefore
    produce huge contact impulses on the first step.  Keep the heaviest body of
    each fixed component collidable and deactivate the other bodies' collision
    shapes; other (articulated) links are untouched.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    parent: dict[str, str] = {}

    def find(a: str) -> str:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    mass: dict[str, float] = {}
    bodies: set[str] = set()
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        path = str(prim.GetPath())
        bodies.add(path)
        attr = prim.GetAttribute("physics:mass")
        try:
            mass[path] = float(attr.Get()) if attr and attr.Get() is not None else 0.0
        except Exception:
            mass[path] = 0.0

    fixed = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.GetTypeName() != "PhysicsFixedJoint":
            continue
        joint = UsdPhysics.Joint(prim)
        targets = list(joint.GetBody0Rel().GetTargets()) + list(joint.GetBody1Rel().GetTargets())
        paths = [str(t) for t in targets if str(t) in bodies]
        if len(paths) < 2:
            continue
        union(paths[0], paths[1])
        fixed += 1

    comps: dict[str, list[str]] = {}
    for body in bodies:
        comps.setdefault(find(body), []).append(body)
    disabled = 0
    for members in comps.values():
        if len(members) < 2:
            continue
        rep = max(members, key=lambda b: mass.get(b, 0.0))
        for body in members:
            if body == rep:
                continue
            body_prim = stage.GetPrimAtPath(body)
            if not body_prim:
                continue
            for prim in Usd.PrimRange(body_prim):
                path = str(prim.GetPath())
                if "/collisions/" not in path or not prim.IsA(UsdGeom.Gprim):
                    continue
                prim.SetActive(False)
                disabled += 1
    if disabled:
        print(
            f"collision: suppress fixed-joint internal collisions on "
            f"{disabled} shapes ({fixed} fixed joints)"
        )
    return disabled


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


def suppress_link_collisions(stage, link_markers: tuple[str, ...]) -> int:
    """Deactivate collision shapes under links containing any marker."""
    from pxr import Usd

    markers = tuple(str(m) for m in link_markers if str(m))
    if not markers:
        return 0
    disabled = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsActive():
            continue
        path = str(prim.GetPath())
        if "/collisions/" not in path:
            continue
        if any(marker in path for marker in markers):
            prim.SetActive(False)
            disabled += 1
    if disabled:
        print(
            f"collision: suppress link collisions on {disabled} shapes "
            f"({', '.join(markers)})"
        )
    return disabled


def apply_usd_collision_groups(world, stage) -> int:
    """Translate USD PhysicsCollisionGroup into MSD collision masks.

    Isaac/PhysX uses ``CollectionAPI:colliders`` includes/excludes plus
    ``physics:filteredGroups``.  Motrix has no PhysX groups, but its
    collide_group/collide_with masks express the same filtering; links omitted
    from a group (e.g. dexterous-hand fingers) keep their self-collision.
    """
    from pxr import Usd

    from fasim_motrix.joints import iter_links

    definitions = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "PhysicsCollisionGroup" or not prim.IsActive():
            continue
        path = str(prim.GetPath())

        def _targets(rel_name: str) -> list[str]:
            rel = prim.GetRelationship(rel_name)
            return [str(t) for t in rel.GetTargets()] if rel else []

        definitions.append(
            {
                "path": path,
                "includes": _targets("collection:colliders:includes"),
                "excludes": _targets("collection:colliders:excludes"),
                "filtered": _targets("physics:filteredGroups"),
            }
        )
    if not definitions:
        return 0

    group_bit = {d["path"]: 1 << (i + 1) for i, d in enumerate(definitions)}
    all_mask = (1 << (len(definitions) + 1)) - 1
    # One collide group per link; later groups cannot override membership.
    link_group: dict[str, int] = {}
    link_filtered: dict[str, int] = {}
    for d in definitions:
        bit = group_bit[d["path"]]
        filtered = 0
        for target in d["filtered"]:
            if target in group_bit:
                filtered |= group_bit[target]
        for body in world.hierarchy.bodies:
            for link in iter_links(body.link):
                name = link.name or ""
                if any(name.startswith(p) for p in d["excludes"]):
                    continue
                if not any(name.startswith(p) for p in d["includes"]):
                    continue
                if name in link_group:
                    continue
                link_group[name] = bit
                link_filtered[name] = filtered

    geoms = 0
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            name = link.name or ""
            group = link_group.get(name, 0)
            filtered = link_filtered.get(name, 0)
            mask_with = all_mask & ~filtered if group else all_mask
            for geom in link.geoms or []:
                try:
                    geom.collision_mask.collide_group = group
                    geom.collision_mask.collide_with = mask_with
                    geoms += 1
                except Exception:
                    pass
    if geoms:
        print(
            f"collision: USD groups -> {len(definitions)} group(s), "
            f"{len(link_group)} links, {geoms} geoms"
        )
    return geoms

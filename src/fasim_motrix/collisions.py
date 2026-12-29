"""Collider remaps for Motrix contact support."""

from __future__ import annotations

import math

from fasim_motrix import log


def fix_unsupported_mesh_collisions(
    stage,
    *,
    sdf_approximation: str = "convexDecomposition",
) -> int:
    """Remap mesh approximations Motrix cannot pair with convex/mesh colliders."""
    from pxr import Sdf, Usd, UsdPhysics

    valid_sdf = {"convexDecomposition", "convexHull", "keep"}
    if sdf_approximation not in valid_sdf:
        raise ValueError(
            f"invalid sdf_approximation={sdf_approximation!r}; expected one of {sorted(valid_sdf)}"
        )

    fixed = 0
    # Motrix only pairs SDF colliders with SDF/primitives (not ConvexHull,
    # ConvexDecomposition, or InfinitePlane). Robot links and most props use
    # convexHull, so keeping SDF on containers like bowls/mugs causes them to
    # pass through robot hands and other props. Remapping SDF to
    # convexDecomposition preserves concavities while remaining compatible with
    # every collider type in MotrixSim.
    remap = {
        "sphereFill": "convexHull",
        "sphereApproximation": "convexHull",
    }
    if sdf_approximation != "keep":
        remap["sdf"] = sdf_approximation

    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not UsdPhysics.MeshCollisionAPI(prim):
            continue
        attr = prim.GetAttribute("physics:approximation")
        if not attr:
            continue
        value = attr.Get()
        if value is None or str(value) not in remap:
            continue
        target = remap[str(value)]
        attr.Set(target)
        if not attr.IsAuthored():
            prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set(
                target
            )
        fixed += 1
        print(f"collision: {value} -> {target} on {prim.GetPath()}")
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


def suppress_redundant_visual_collisions(stage) -> int:
    """Stop wheel and caster visual meshes from colliding beside their real colliders.

    A drive wheel authors both a cylinder collider and the visible tire mesh.
    Motrix turns every mesh on a rigid body into a collider, so the tire and the
    cylinder both touch the floor and the base chatters.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    disabled = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsValid() or not prim.IsA(UsdGeom.Gprim):
            continue
        path = str(prim.GetPath()).lower()
        if "/visuals/" not in path:
            continue
        if "wheel" not in path and "caster" not in path:
            continue
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
        disabled += 1
    if disabled:
        log.detail("collision", f"visual wheel/caster meshes non-colliding: {disabled}")
    return disabled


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


def bake_mesh_local_scales(stage) -> int:
    """Bake a Mesh prim's own non-unit scale into its points (prop bowl/mug)."""
    from pxr import Gf, Usd, UsdGeom

    baked = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        xf = UsdGeom.Xformable(prim).GetLocalTransformation()
        rot = xf.ExtractRotationMatrix()
        scales = [rot.GetRow(i).GetLength() for i in range(3)]
        if all(abs(float(v) - 1.0) < 1e-4 for v in scales):
            continue
        s = float(scales[0])
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        if pts:
            mesh.GetPointsAttr().Set([Gf.Vec3d(p[0] * s, p[1] * s, p[2] * s) for p in pts])
        UsdGeom.Xformable(prim).ClearXformOpOrder()
        baked += 1
    if baked:
        print(f"collision: baked local mesh scale on {baked} mesh(es)")
    return baked


def bake_prop_mesh_scales(stage) -> int:
    """Bake each prop's net link/mesh scale into link-local mesh points.

    Works per rigid body instead of assuming a global 0.01 factor.  Bottle has
    scale=100 * unitsResolve=0.01 (net 1) and stays untouched; apple/banana/lime
    and cup/bowl get their real net scale baked so visual and collider match.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    baked = 0
    for link in list(Usd.PrimRange(stage.GetPseudoRoot())):
        path = str(link.GetPath())
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or not link.IsActive():
            continue
        if "/epmty/" not in path or "FiveAges_W2" in path:
            continue
        if "NaturalBoston" in path:
            continue
        scale_ops = [
            op for op in UsdGeom.Xformable(link).GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeScale and op.Get() is not None
        ]
        link_nonunit = any(
            any(abs(float(c) - 1.0) > 1e-4 for c in op.Get()) for op in scale_ops
        )
        lw = cache.GetLocalToWorldTransform(link)
        rot = lw.ExtractRotationMatrix()
        link_scale = [rot.GetRow(i).GetLength() for i in range(3)]
        meshes = [n for n in Usd.PrimRange(link) if n.IsValid() and n.IsA(UsdGeom.Mesh) and n.IsActive()]
        if not meshes:
            continue
        needs = any(abs(float(link_scale[0]) - 1.0) > 1e-4 for _ in [0])
        for m in meshes:
            mw = cache.GetLocalToWorldTransform(m)
            mr = mw.ExtractRotationMatrix()
            if any(abs(float(mr.GetRow(i).GetLength()) - 1.0) > 1e-4 for i in range(3)):
                needs = True
        if not needs:
            continue
        trans = lw.ExtractTranslation()
        inv_rot = Gf.Rotation(lw.ExtractRotationQuat()).GetInverse()
        for m in meshes:
            mesh = UsdGeom.Mesh(m)
            pts = mesh.GetPointsAttr().Get()
            if not pts:
                continue
            mw = cache.GetLocalToWorldTransform(m)
            local_pts = []
            for p in pts:
                world = mw.Transform(Gf.Vec3d(p))
                local_pts.append(inv_rot.TransformDir(Gf.Vec3d(world) - trans))
            mesh.GetPointsAttr().Set(local_pts)
            UsdGeom.Xformable(m).ClearXformOpOrder()
        for op in UsdGeom.Xformable(link).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1, 1, 1))
        baked += 1
    if baked:
        print(f"collision: baked prop net scale on {baked} link(s)")
    return baked


def bake_prop_collision_meshes(stage) -> int:
    """Duplicate prop collision meshes into link-local baked colliders.

    Visual meshes are never touched.  For each prop collision mesh with a
    non-unit net world scale, copy its world-space points into a new guide mesh
    under the rigid link (using the link's rigid T/R), disable the original
    collider, and keep the authored approximation token.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    baked = 0
    for link in list(Usd.PrimRange(stage.GetPseudoRoot())):
        path = str(link.GetPath())
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or not link.IsActive():
            continue
        if "/epmty/" not in path or "FiveAges_W2" in path:
            continue
        if "NaturalBoston" in path:
            continue
        scale_ops = [
            op for op in UsdGeom.Xformable(link).GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeScale and op.Get() is not None
        ]
        link_nonunit = any(
            any(abs(float(c) - 1.0) > 1e-4 for c in op.Get()) for op in scale_ops
        )
        if link_nonunit:
            # net-scale-1 links destabilise when copied; keep them on their
            # authored colliders for now.
            continue
        lw = cache.GetLocalToWorldTransform(link)
        trans = lw.ExtractTranslation()
        inv_rot = Gf.Rotation(lw.ExtractRotationQuat()).GetInverse()
        for node in list(Usd.PrimRange(link)):
            if not node.IsValid() or not node.IsA(UsdGeom.Mesh) or not node.IsActive():
                continue
            if not node.HasAPI(UsdPhysics.CollisionAPI):
                continue
            mw = cache.GetLocalToWorldTransform(node)
            mr = mw.ExtractRotationMatrix()
            ws = [mr.GetRow(i).GetLength() for i in range(3)]
            if all(abs(float(v) - 1.0) < 1e-4 for v in ws) and not link_nonunit:
                continue
            mesh = UsdGeom.Mesh(node)
            pts = mesh.GetPointsAttr().Get()
            if not pts:
                continue
            name = str(node.GetPath()).strip("/").replace("/", "_")
            dst = UsdGeom.Mesh.Define(stage, f"{path}/baked_collisions/{name}")
            local_pts = []
            for p in pts:
                world = mw.Transform(Gf.Vec3d(p))
                local_pts.append(inv_rot.TransformDir(Gf.Vec3d(world) - trans))
            dst.GetPointsAttr().Set(local_pts)
            for attr_name in ("faceVertexCounts", "faceVertexIndices"):
                val = mesh.GetPrim().GetAttribute(attr_name).Get()
                if val is not None:
                    dst.GetPrim().CreateAttribute(attr_name, Sdf.ValueTypeNames.IntArray if attr_name.endswith("Indices") else Sdf.ValueTypeNames.IntArray).Set(val)
            UsdPhysics.CollisionAPI.Apply(dst.GetPrim())
            approx = node.GetAttribute("physics:approximation")
            if approx and approx.Get():
                dst.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set(approx.Get())
            UsdGeom.Imageable(dst).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI(node).CreateCollisionEnabledAttr().Set(False)
            baked += 1
        if link_nonunit:
            for op in scale_ops:
                op.Set(Gf.Vec3f(1, 1, 1))
        if link_nonunit:
            for op in scale_ops:
                op.Set(Gf.Vec3f(1, 1, 1))
    if baked:
        print(f"collision: baked prop collision meshes: {baked}")
    return baked


def add_world_bounding_box_colliders(stage) -> int:
    """Emit world-space Cube colliders for kinematic props' boundingCube shapes.

    Do not touch visuals or the table root's 0.01 scale: usd2msd drops the
    non-rigid link transform, so the authored TableTop boundingCube is misplaced.
    Reproduce only that box at its current world AABB, outside the scaled table
    subtree, and disable the original collision.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render"])
    baked = 0
    for link in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or not link.IsActive():
            continue
        kin = link.GetAttribute("physics:kinematicEnabled")
        if kin is None or not kin.Get():
            continue
        link_path = str(link.GetPath())
        for node in Usd.PrimRange(link):
            if not node.IsValid() or not node.IsA(UsdGeom.Gprim):
                continue
            if not node.HasAPI(UsdPhysics.CollisionAPI):
                continue
            approx_attr = node.GetAttribute("physics:approximation")
            approx = str(approx_attr.Get()) if approx_attr and approx_attr.Get() else ""
            if approx != "boundingCube" and not node.IsA(UsdGeom.Cube):
                continue
            r = bbox_cache.ComputeWorldBound(node).ComputeAlignedRange()
            if r.IsEmpty():
                continue
            center = (r.GetMin() + r.GetMax()) * 0.5
            size = r.GetMax() - r.GetMin()
            name = str(node.GetPath()).strip("/").replace("/", "_")
            cube = UsdGeom.Cube.Define(stage, f"/World/_world_colliders/{name}")
            cube.GetSizeAttr().Set(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(Gf.Vec3d(center))
            xf.AddScaleOp().Set(Gf.Vec3d(max(size[0], 1e-3), max(size[1], 1e-3), max(size[2], 1e-3)))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdGeom.Imageable(cube).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            try:
                UsdPhysics.CollisionAPI(node).CreateCollisionEnabledAttr().Set(False)
            except Exception:
                pass
            baked += 1
    if baked:
        print(f"collision: world bounding boxes: {baked}")
    return baked


def bake_kinematic_link_scales(stage) -> int:
    """Convert a kinematic link's authored collision shapes to link-local primitives.

    The table root has ``scale:unitsResolve = 0.01`` which usd2msd drops.  Keep
    authored visual meshes (scaled in place) but emit simple link-local Cube
    colliders from each collision prim's world AABB, so box collisions land on
    the table instead of drifting/shrinking.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render"])
    baked = 0
    for link in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or not link.IsActive():
            continue
        kin = link.GetAttribute("physics:kinematicEnabled")
        if kin is None or not kin.Get():
            continue
        lw = cache.GetLocalToWorldTransform(link)
        rot = lw.ExtractRotationMatrix()
        scales = [rot.GetRow(i).GetLength() for i in range(3)]
        if all(abs(float(v) - 1.0) < 1e-4 for v in scales):
            continue
        s = float(scales[0])
        inv_lw = lw.GetInverse()

        def nested_rigid(node):
            parent = node.GetParent()
            while parent and parent.IsValid() and parent != link:
                if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    return True
                parent = parent.GetParent()
            return False

        # collect collision bounds before changing transforms
        entries = []
        for node in Usd.PrimRange(link):
            if nested_rigid(node):
                continue
            if not node.IsValid() or not node.IsA(UsdGeom.Gprim):
                continue
            if not node.HasAPI(UsdPhysics.CollisionAPI):
                continue
            approx_attr = node.GetAttribute("physics:approximation")
            approx = str(approx_attr.Get()) if approx_attr and approx_attr.Get() else ""
            if approx != "boundingCube" and not node.IsA(UsdGeom.Cube):
                continue
            r = bbox_cache.ComputeWorldBound(node).ComputeAlignedRange()
            if r.IsEmpty():
                continue
            center = (r.GetMin() + r.GetMax()) * 0.5
            size = r.GetMax() - r.GetMin()
            # lw contains the ignored 0.01 scale; undo it for the unit-scale link.
            local = inv_lw.Transform(Gf.Vec3d(center)) * s
            entries.append((node, Gf.Vec3d(local), Gf.Vec3d(max(size[0], 1e-3), max(size[1], 1e-3), max(size[2], 1e-3))))

        # scale authored visuals (and originals) into the now unit-scale link
        for node in Usd.PrimRange(link):
            # Include nested rigid props: they inherit the table root 0.01 scale,
            # so baking it into their local transforms/geometry too keeps their
            # world size correct when the root scale is reset.
            if not node.IsValid() or node == link or not node.IsA(UsdGeom.Xformable):
                continue
            for op in UsdGeom.Xformable(node).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    t = op.Get()
                    if t is not None:
                        op.Set(Gf.Vec3d(t[0] * s, t[1] * s, t[2] * s))
            if node.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(node).GetPointsAttr().Get()
                if pts:
                    UsdGeom.Mesh(node).GetPointsAttr().Set(
                        [Gf.Vec3d(x[0] * s, x[1] * s, x[2] * s) for x in pts]
                    )
            elif node.IsA(UsdGeom.Cube):
                cube = UsdGeom.Cube(node)
                size = cube.GetSizeAttr().Get()
                if size is not None:
                    cube.GetSizeAttr().Set(size * s)
        for op in UsdGeom.Xformable(link).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1, 1, 1))

        link_path = str(link.GetPath())
        for i, (node, local, size) in enumerate(entries):
            cube = UsdGeom.Cube.Define(stage, f"{link_path}/colliders/primitive_{i}")
            cube.GetSizeAttr().Set(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(local)
            xf.AddScaleOp().Set(size)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdGeom.Imageable(cube).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            try:
                UsdPhysics.CollisionAPI(node).CreateCollisionEnabledAttr().Set(False)
            except Exception:
                pass
        baked += 1
    if baked:
        print(f"collision: baked kinematic link(s) with primitive boxes: {baked}")
    return baked


def bake_rigid_link_scales(stage) -> int:
    """Bake a dynamic link's uniform scale into descendant geometry."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    baked = 0
    for link in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or not link.IsActive():
            continue
        kin = link.GetAttribute("physics:kinematicEnabled")
        if kin is not None and kin.Get():
            continue
        xf = UsdGeom.Xformable(link).GetLocalTransformation()
        rot = xf.ExtractRotationMatrix()
        scales = [rot.GetRow(i).GetLength() for i in range(3)]
        if all(abs(float(v) - 1.0) < 1e-4 for v in scales):
            continue
        s = float(scales[0])
        for node in Usd.PrimRange(link):
            if not node.IsValid() or node == link or not node.IsA(UsdGeom.Xformable):
                continue
            has_scale = False
            for op in UsdGeom.Xformable(node).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    t = op.Get()
                    if t is not None:
                        op.Set(Gf.Vec3d(t[0] * s, t[1] * s, t[2] * s))
                elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    v = op.Get()
                    if v is not None:
                        op.Set(Gf.Vec3f(v[0] * s, v[1] * s, v[2] * s))
                        has_scale = True
            if not has_scale and node.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(node).GetPointsAttr().Get()
                if pts:
                    UsdGeom.Mesh(node).GetPointsAttr().Set(
                        [Gf.Vec3d(p[0] * s, p[1] * s, p[2] * s) for p in pts]
                    )
            elif not has_scale and node.IsA(UsdGeom.Cube):
                cube = UsdGeom.Cube(node)
                size = cube.GetSizeAttr().Get()
                if size is not None:
                    cube.GetSizeAttr().Set(size * s)
        for op in UsdGeom.Xformable(link).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1, 1, 1))
        baked += 1
    if baked:
        print(f"collision: baked rigid-link scale on {baked} link(s)")
    return baked


def bake_nonrigid_collision_meshes(stage) -> int:
    """Bake world transforms into static collision meshes with non-rigid scale.

    USD task assets often author a uniform ``xformOp:scale:unitsResolve`` on a
    static prop (e.g. the EastRural table).  usd2msd cannot represent non-rigid
    link transforms and ignores them, so the collision mesh ends up unscaled /
    displaced while the visual is correct.  Copy those meshes into a world-space
    ``/World/_baked_collisions`` scope with points baked to world coordinates,
    and deactivate the originals.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    scope = UsdGeom.Scope.Define(stage, "/World/_baked_collisions")
    baked = 0
    candidates = [
        p
        for p in Usd.PrimRange(stage.GetPseudoRoot())
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    for prim in candidates:
        if not prim.IsValid():
            continue
        path = str(prim.GetPath())
        if path.startswith("/World/_baked_collisions"):
            continue
        if "/GroundPlane/" in path or "CollisionPlane" in path or "/Environment/Geometry" in path:
            continue
        # Only static environment geometry: dynamic props (fruit, bottle) keep
        # their own rigid body / collision, otherwise baking would turn them into
        # static world colliders and hide their visuals.
        node = prim
        dynamic = False
        while node and node.IsValid():
            if node.HasAPI(UsdPhysics.RigidBodyAPI):
                kin = node.GetAttribute("physics:kinematicEnabled")
                # Kinematic props (table root) are static; their mesh children
                # still need the world transform baked.
                if kin is None or not kin.Get():
                    dynamic = True
                break
            node = node.GetParent()
        if dynamic:
            continue
        xf = cache.GetLocalToWorldTransform(prim)
        rot = xf.ExtractRotationMatrix()
        scales = [rot.GetRow(i).GetLength() for i in range(3)]
        if all(abs(float(v) - 1.0) < 1e-4 for v in scales):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if not points:
            continue
        name = str(prim.GetPath()).strip("/").replace("/", "_")
        world_pts = [xf.Transform(Gf.Vec3d(p)) for p in points]
        lo = Gf.Vec3d(1e9, 1e9, 1e9)
        hi = Gf.Vec3d(-1e9, -1e9, -1e9)
        for p in world_pts:
            lo = Gf.Vec3d(min(lo[0], p[0]), min(lo[1], p[1]), min(lo[2], p[2]))
            hi = Gf.Vec3d(max(hi[0], p[0]), max(hi[1], p[1]), max(hi[2], p[2]))
        size = Gf.Vec3d(max(hi[0] - lo[0], 1e-3), max(hi[1] - lo[1], 1e-3), max(hi[2] - lo[2], 1e-3))
        center = (lo + hi) * 0.5
        dst = UsdGeom.Cube.Define(stage, f"/World/_baked_collisions/{name}")
        dst.GetSizeAttr().Set(1.0)
        xf2 = UsdGeom.Xformable(dst)
        xf2.AddTranslateOp().Set(center)
        xf2.AddScaleOp().Set(size)
        UsdPhysics.CollisionAPI.Apply(dst.GetPrim())
        # Collision-only: never render the baked duplicate, otherwise it
        # z-fights with the original visual mesh (table material flicker).
        UsdGeom.Imageable(dst).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        baked += 1
    if baked:
        print(f"collision: baked {baked} non-rigid static mesh collision(s)")
    return baked


def bake_mesh_local_scales(stage) -> int:
    """Bake non-unit local Mesh scales into points.

    SimReady props (bowl/mug/banana) author ``scale = 0.01`` on the mesh prim
    under a rigid-body link.  usd2msd cannot represent that non-rigid transform
    for the collider, so the collision shape ends up 100x off; baking the local
    transform into the points (and clearing the xformOps) keeps visual and
    collision aligned while the rigid-body link pose stays authoritative.
    """
    from pxr import Gf, Usd, UsdGeom

    baked = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        path = str(prim.GetPath())
        if "/_baked_collisions/" in path:
            continue
        if "/GroundPlane/" in path or "CollisionPlane" in path or "/Environment/Geometry" in path:
            continue
        xf = UsdGeom.Xformable(prim).GetLocalTransformation()
        if xf is None:
            continue
        rot = xf.ExtractRotationMatrix()
        scales = [rot.GetRow(i).GetLength() for i in range(3)]
        if all(abs(float(v) - 1.0) < 1e-4 for v in scales):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        UsdGeom.Mesh(prim).GetPointsAttr().Set([xf.Transform(Gf.Vec3d(p)) for p in points])
        UsdGeom.Xformable(prim).ClearXformOpOrder()
        baked += 1
    if baked:
        print(f"collision: baked local mesh scale on {baked} mesh(es)")
    return baked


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
        log.detail("collision", f"hide {hidden} collision geoms (visual group={visual_group})")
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
    # Reserve bit 0 for ungrouped environment/props.  Some physics backends test
    # both directions ((a.group & b.with) && (b.group & a.with)); group 0 would
    # then never collide with a grouped robot.
    default_bit = 1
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
            group = link_group.get(name, default_bit)
            filtered = link_filtered.get(name, 0)
            mask_with = all_mask & ~filtered
            for geom in link.geoms or []:
                try:
                    mask = geom.collision_mask
                    # Preserve visual-only geoms (usd2msd marks them non_collidable 0/0);
                    # otherwise visual meshes on grouped links become colliders.
                    if int(mask.collide_group) == 0 and int(mask.collide_with) == 0:
                        continue
                    mask.collide_group = group
                    mask.collide_with = mask_with
                    geoms += 1
                except Exception:
                    pass
    if geoms:
        log.detail(
            "collision",
            f"USD groups -> {len(definitions)} group(s), "
            f"{len(link_group)} links, {geoms} geoms",
        )
    return geoms


def apply_physx_convex_limits(world, stage) -> int:
    """Configure Motrix CoACD cooking from PhysX hints and safe merge defaults.

    Motrix defaults ``CoACDConfig.merge`` to ``False``, which lets CoACD emit
    more parts than ``runtime_max_convex_hulls_per_mesh`` (64) and silently
    fall back to a single convex hull.  Enabling ``merge=True`` with headroom
    keeps ``convexDecomposition`` meshes (e.g. bowls/mugs) genuinely concave.
    """
    values = []
    has_acd = False
    unhinted_acd = False
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        approx = prim.GetAttribute("physics:approximation")
        is_acd = bool(approx and str(approx.Get()) == "convexDecomposition")
        if is_acd:
            has_acd = True
        attr = prim.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls")
        hinted = False
        if attr:
            try:
                value = int(attr.Get())
            except Exception:
                value = 0
            if value > 0:
                values.append(value)
                hinted = True
        if is_acd and not hinted:
            unhinted_acd = True
    if not values and not has_acd:
        return 0
    # PhysX hints are per mesh. Motrix has one scene-wide CoACD budget, so a
    # small finger hint (dex1 authors 3) must not fill the holes in an
    # unhinted rack plate.
    authored = max(values) if values else 0
    if values and unhinted_acd:
        # Rack plates are remapped from SDF and carry no hull hint. A 30 cm
        # plate with tube holes needs more pieces than a finger mesh's hint of 3.
        max_hulls = max(authored, 64)
    else:
        max_hulls = authored or 24
    runtime_cap = max(64, max_hulls * 2)
    try:
        opt = world.simulate_option
        coacd = opt.coacd_strategy
        coacd.merge = True
        coacd.max_convex_hull = max_hulls
        if not values or (values and unhinted_acd):
            coacd.threshold = 0.08
        opt.coacd_strategy = coacd
        opt.runtime_max_convex_hulls_per_mesh = runtime_cap
        world.simulate_option = opt
    except Exception:
        return 0
    if values:
        log.detail(
            "collision",
            f"PhysX maxConvexHulls={max_hulls} "
            f"({len(values)} meshes, merge=True, cap={runtime_cap}) -> Motrix CoACD",
        )
    else:
        log.detail(
            "collision",
            f"CoACD merge=True max_convex_hull={max_hulls} "
            f"threshold=0.08 cap={runtime_cap}",
        )
    return len(values)


def _plate_holes_xy(points, face_counts, face_indices, *, resolution: int = 160):
    """Return hole centers and radii in the plate's local XY plane."""
    import numpy as np

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    counts = np.asarray(face_counts, dtype=np.int32)
    indices = np.asarray(face_indices, dtype=np.int32)
    if len(pts) < 4 or len(counts) == 0:
        return []
    z_top = float(pts[:, 2].max())
    x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
        return []
    grid = np.zeros((resolution, resolution), dtype=np.uint8)
    offset = 0
    for count in counts:
        face = indices[offset : offset + int(count)]
        offset += int(count)
        if len(face) < 3:
            continue
        poly = pts[face]
        if float(poly[:, 2].mean()) < z_top - 0.002:
            continue
        ix0 = max(0, int((float(poly[:, 0].min()) - x0) / (x1 - x0) * (resolution - 1)))
        ix1 = min(resolution - 1, int((float(poly[:, 0].max()) - x0) / (x1 - x0) * (resolution - 1)) + 1)
        iy0 = max(0, int((float(poly[:, 1].min()) - y0) / (y1 - y0) * (resolution - 1)))
        iy1 = min(resolution - 1, int((float(poly[:, 1].max()) - y0) / (y1 - y0) * (resolution - 1)) + 1)
        grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = 1
    empty = grid == 0
    visited = np.zeros_like(empty, dtype=bool)
    holes = []
    for y in range(resolution):
        for x in range(resolution):
            if not empty[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            cells = []
            touches_border = False
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                if cy == 0 or cx == 0 or cy == resolution - 1 or cx == resolution - 1:
                    touches_border = True
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if (
                        0 <= ny < resolution
                        and 0 <= nx < resolution
                        and empty[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if touches_border or len(cells) < 6:
                continue
            xs = [x0 + c[1] / (resolution - 1) * (x1 - x0) for c in cells]
            ys = [y0 + c[0] / (resolution - 1) * (y1 - y0) for c in cells]
            span_x = max(xs) - min(xs)
            span_y = max(ys) - min(ys)
            radius = 0.5 * min(span_x, span_y)
            if radius < 0.004 or radius > 0.02:
                continue
            holes.append((float(sum(xs) / len(xs)), float(sum(ys) / len(ys)), float(radius)))
    return holes


def open_rack_plate_holes(stage, plate_name: str = "UpperPlate") -> int:
    """Replace a rack plate's filled convex collision with boxes around the holes.

    Motrix cooks ``convexDecomposition`` into convex pieces, and a convex piece
    cannot represent a 16 mm tube hole. ``approximation = none`` is also cooked
    as one convex collider, so it fills the hole too. The upper plate is the
    piece the tube passes through. Box colliders leave that hole open and still
    collide with the tube's convex hull. The authored mesh stays as the visual.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    opened = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or prim.GetName() != plate_name or not prim.IsA(UsdGeom.Mesh):
            continue
        named = False
        cursor = prim
        while cursor and cursor.IsValid() and not cursor.IsPseudoRoot():
            if cursor.GetName().startswith("test_tube_rack"):
                named = True
                break
            cursor = cursor.GetParent()
        if not named:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            continue
        holes = _plate_holes_xy(points, counts, indices)
        if len(holes) < 2:
            continue
        import numpy as np

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        xmin, ymin, zmin = pts.min(axis=0)
        xmax, ymax, zmax = pts.max(axis=0)
        radius = max(float(np.median([h[2] for h in holes])) + 0.002, 0.010)
        cy = float(np.median([h[1] for h in holes]))
        holes = sorted(holes, key=lambda h: h[0])
        zc = float((zmin + zmax) * 0.5)
        zh = float(max(zmax - zmin, 0.004))
        boxes: list[tuple[float, float, float, float, float, float]] = []
        rail_y0 = float(ymin)
        rail_y1 = cy - radius
        rail_y2 = cy + radius
        rail_y3 = float(ymax)
        if rail_y1 - rail_y0 > 0.001:
            boxes.append((float(xmin), rail_y0, float(xmax), rail_y1, zc, zh))
        if rail_y3 - rail_y2 > 0.001:
            boxes.append((float(xmin), rail_y2, float(xmax), rail_y3, zc, zh))
        edges = [float(xmin)]
        for hx, _hy, _hr in holes:
            edges.append(hx - radius)
            edges.append(hx + radius)
        edges.append(float(xmax))
        for i in range(0, len(edges) - 1, 2):
            x0, x1 = edges[i], edges[i + 1]
            if x1 - x0 > 0.001:
                boxes.append((x0, cy - radius, x1, cy + radius, zc, zh))
        if not boxes:
            continue
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
        # Boxes are in the plate's local space, so they stay children of the plate.
        parent = str(prim.GetPath())
        for i, (x0, y0, x1, y1, z_center, z_height) in enumerate(boxes):
            cube = UsdGeom.Cube.Define(stage, f"{parent}/colliders/box_{i}")
            cube.GetSizeAttr().Set(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) * 0.5, (y0 + y1) * 0.5, z_center))
            xf.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, z_height))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdGeom.Imageable(cube).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        opened += 1
        log.detail(
            "collision",
            f"open {len(holes)} hole(s) on {prim.GetPath()} "
            f"with {len(boxes)} box collider(s), radius={radius:.3f} m",
        )
    return opened


def seal_tabletop_seam(stage) -> int:
    """Join coplanar tabletop faces that meet on an unshared seam.

    The lab table top is split into two faces on one plane. Their shared
    boundary does not use the same vertices, so every camera flickers a black
    line along that crack. One quad at the same corners has no internal seam.
    """
    from pxr import Gf, UsdGeom, Vt

    sealed = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() != "Tabletop":
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        if not points or not counts or sum(counts) != len(indices):
            continue
        zmax = max(float(p[2]) for p in points)
        spans: list[tuple[int, int]] = []
        cursor = 0
        top_faces: list[int] = []
        for face_index, count in enumerate(counts):
            spans.append((cursor, cursor + count))
            ids = indices[cursor : cursor + count]
            cursor += count
            if count >= 3 and all(abs(float(points[i][2]) - zmax) <= 1e-4 for i in ids):
                top_faces.append(face_index)
        if len(top_faces) < 2:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for face_index in top_faces:
            start, stop = spans[face_index]
            for point_index in indices[start:stop]:
                xs.append(float(points[point_index][0]))
                ys.append(float(points[point_index][1]))
        corners = (
            (min(xs), min(ys)),
            (max(xs), min(ys)),
            (max(xs), max(ys)),
            (min(xs), max(ys)),
        )
        corner_ids: list[int] = []
        for x, y in corners:
            best_index = None
            best_distance = 1e-8
            for point_index, point in enumerate(points):
                if abs(float(point[2]) - zmax) > 1e-4:
                    continue
                distance = (float(point[0]) - x) ** 2 + (float(point[1]) - y) ** 2
                if distance <= best_distance:
                    best_index = point_index
                    best_distance = distance
            if best_index is None:
                break
            corner_ids.append(best_index)
        if len(corner_ids) != 4 or len(set(corner_ids)) != 4:
            continue
        normals_attr = mesh.GetNormalsAttr()
        normals = normals_attr.Get()
        # A normals array parallel to faceVertexIndices is per corner, even
        # when the interpolation token was not authored as faceVarying.
        rewrite_normals = normals is not None and len(normals) == len(indices)
        sample_z = float(normals[spans[top_faces[0]][0]][2]) if rewrite_normals else 1.0
        if sample_z < 0.0:
            corner_ids = [corner_ids[0], corner_ids[3], corner_ids[2], corner_ids[1]]
        drop = set(top_faces)
        new_counts: list[int] = []
        new_indices: list[int] = []
        new_normals: list = []
        for face_index, count in enumerate(counts):
            start, stop = spans[face_index]
            if face_index in drop:
                continue
            new_counts.append(count)
            new_indices.extend(indices[start:stop])
            if rewrite_normals:
                new_normals.extend(normals[start:stop])
        new_counts.append(4)
        new_indices.extend(corner_ids)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(new_counts))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(new_indices))
        if rewrite_normals:
            up = Gf.Vec3f(0.0, 0.0, -1.0 if sample_z < 0.0 else 1.0)
            new_normals.extend([up, up, up, up])
            normals_attr.Set(Vt.Vec3fArray(new_normals))
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if primvar and primvar.GetIndices() is not None and list(primvar.GetIndices()) == indices:
            primvar.SetIndices(Vt.IntArray(new_indices))
        sealed += 1
        log.detail(
            "visual",
            f"tabletop seam closed on {prim.GetPath()} ({len(top_faces)} faces -> 1 quad)",
        )
    return sealed


def settle_named_rigid_bodies(stage, prefixes: tuple[str, ...] = ("test_tube_rack",)) -> int:
    """Make named free rigid bodies kinematic so they stay where they were authored.

    The Sinopec racks are dynamic 0.28 kg bodies. After the SDF plates are
    rewritten for Motrix they rattle on the table. The tube task needs them
    to stay put. The tube itself is not included.
    """
    from pxr import Usd, UsdPhysics

    names: list[str] = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if not any(prim.GetName().startswith(prefix) for prefix in prefixes):
            continue
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        names.append(prim.GetName())
    if names:
        log.detail("collision", "kinematic " + ", ".join(names))
    return len(names)


def _default_impedance_contact_model(msd, *, stiffness: float = 2500.0, damping: float = 100.0):
    """Build Motrix's MuJoCo-style compliant contact model for inelastic collisions."""
    sd = msd.StiffnessDamping()
    sd.k = float(stiffness)
    sd.d = float(damping)
    imp = msd.Impedance()
    imp.d0 = 0.9
    imp.dmax = 0.95
    imp.width = 0.001
    imp.middle = 0.5
    imp.power = 2.0
    isp = msd.ImpedanceSpring()
    isp.spring = sd
    isp.impedance = imp
    return msd.ConstraintForceModel.impedance(isp)


def fix_zero_erp_contacts(
    world,
    *,
    erp: float = 0.2,
    stiffness: float = 2500.0,
    damping: float = 100.0,
) -> int:
    """Repair ``usd2msd`` zero-ERP ``ConstraintForceModel.hard`` contacts.

    ``usd2msd`` converts any USD collider with an authored ``physics:restitution``
    (and no compliant-contact stiffness) into ``ConstraintForceModel.hard(restitution, 0)``.
    With ``erp = 0``, resting rigid bodies slowly sink through floors/tables; on the
    other hand, forcing Baumgarte ``Hard(0, erp=0.2)`` onto zero-restitution multi-body
    stacks (like zero-clearance stacked crates) causes explosive depenetration impulses.

    For inelastic contacts (``bounciness <= 0``), convert to Motrix's native
    ``ConstraintForceModel.impedance`` spring-damper model.  For elastic contacts
    (``bounciness > 0``), keep ``ConstraintForceModel.hard`` with positive ``erp``.

    ``stiffness`` must stay high enough for heavy stacked props: at k=2500 a
    10 kg nested crate sinks ~4 mm into the one below and its lips jam, so
    lifting one end takes over twice the rigid-body force.
    """
    import motrixsim.msd as msd

    from fasim_motrix.joints import iter_links

    fixed_imp = 0
    fixed_hard = 0

    def _patch_geom(geom) -> None:
        nonlocal fixed_imp, fixed_hard
        pm = geom.physics_material
        cm = pm.contact_model
        if getattr(cm, "variant", None) != "hard":
            return
        val = cm.value if isinstance(cm.value, dict) else {}
        if float(val.get("erp", 0.0)) > 0.0:
            return
        bounciness = float(val.get("bounciness", 0.0))
        if bounciness <= 0.0:
            pm.contact_model = _default_impedance_contact_model(
                msd, stiffness=stiffness, damping=damping
            )
            fixed_imp += 1
        else:
            pm.contact_model = msd.ConstraintForceModel.hard(bounciness, float(erp))
            fixed_hard += 1
        geom.physics_material = pm

    for geom in world.hierarchy.geoms or []:
        _patch_geom(geom)
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            for geom in link.geoms or []:
                _patch_geom(geom)
    fixed = fixed_imp + fixed_hard
    if fixed:
        log.detail(
            "collision",
            f"zero-erp hard contacts -> impedance={fixed_imp} (k={stiffness:g}, d={damping:g}), "
            f"hard(erp={erp:g})={fixed_hard}",
        )
    return fixed


def fix_physx_contact_offsets(world, stage) -> int:
    """Clear speculative surface inflation caused by PhysX ``contactOffset``.

    ``usd2msd`` maps ``physxCollision:contactOffset`` onto ``geom.margin`` while
    leaving ``geom.gap = 0``. In Motrix/MuJoCo that shifts the hard contact
    surface outward by ``margin`` instead of treating ``contactOffset`` as a
    speculative broadphase band around ``physxCollision:restOffset`` (default 0).
    Restore ``geom.margin`` to the authored non-negative ``restOffset`` when
    ``gap == 0`` so precision clearances (e.g. handle recesses) remain accurate.
    """
    from fasim_motrix.joints import iter_links

    rest_offsets: dict[str, float] = {}
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        co_attr = prim.GetAttribute("physxCollision:contactOffset")
        if not co_attr or not co_attr.HasAuthoredValue():
            continue
        try:
            if float(co_attr.Get()) <= 0.0:
                continue
        except (TypeError, ValueError):
            continue
        rest_offset = 0.0
        ro_attr = prim.GetAttribute("physxCollision:restOffset")
        if ro_attr and ro_attr.HasAuthoredValue():
            try:
                rest_offset = max(0.0, float(ro_attr.Get()))
            except (TypeError, ValueError):
                rest_offset = 0.0
        rest_offsets[str(prim.GetPath())] = rest_offset

    if not rest_offsets:
        return 0

    fixed = 0

    def _patch_geom(geom) -> None:
        nonlocal fixed
        name = str(geom.name or "")
        if name not in rest_offsets or float(geom.gap) != 0.0:
            return
        target = rest_offsets[name]
        if abs(float(geom.margin) - target) > 1e-9:
            geom.margin = target
            geom.gap = 0.0
            fixed += 1

    for geom in world.hierarchy.geoms or []:
        _patch_geom(geom)
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            for geom in link.geoms or []:
                _patch_geom(geom)
    if fixed:
        log.detail(
            "collision",
            f"PhysX contactOffset inflation cleared on {fixed} geom(s)",
        )
    return fixed


_GRIPPER_FINGER_TOKENS = ("finger", "gripper_pad", "pad_left", "pad_right", "jaw")


def _is_gripper_finger_geom(link_name: str, geom_name: str) -> bool:
    combined = f"{link_name}/{geom_name}".lower()
    return any(tok in combined for tok in _GRIPPER_FINGER_TOKENS)


def tune_gripper_finger_contacts(
    world,
    *,
    stiffness: float | None = 25000.0,
    damping: float | None = 300.0,
    max_sliding_friction: float | None = 0.65,
    priority: int = 1,
) -> int:
    """Stiffen gripper finger contact impedance, cap sliding friction, and boost priority."""
    import motrixsim.msd as msd

    from fasim_motrix.joints import iter_links

    if (
        (stiffness is None or float(stiffness) <= 0.0)
        and (max_sliding_friction is None or float(max_sliding_friction) <= 0.0)
        and int(priority) <= 0
    ):
        return 0

    patched = 0
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            lname = str(link.name or "")
            for geom in link.geoms or []:
                cg = int(geom.collision_mask.collide_group)
                cw = int(geom.collision_mask.collide_with)
                if cg == 0 and cw == 0:
                    continue
                if not _is_gripper_finger_geom(lname, str(geom.name or "")):
                    continue
                pm = geom.physics_material
                geom_changed = False
                if (
                    stiffness is not None
                    and float(stiffness) > 0.0
                    and damping is not None
                    and float(damping) > 0.0
                ):
                    sd = msd.StiffnessDamping()
                    sd.k = float(stiffness)
                    sd.d = float(damping)
                    imp = msd.Impedance()
                    imp.d0 = 0.92
                    imp.dmax = 0.98
                    imp.width = 0.0005
                    imp.middle = 0.5
                    imp.power = 2.0
                    isp = msd.ImpedanceSpring()
                    isp.spring = sd
                    isp.impedance = imp
                    pm.contact_model = msd.ConstraintForceModel.impedance(isp)
                    geom_changed = True
                if max_sliding_friction is not None and float(max_sliding_friction) > 0.0:
                    fric = list(pm.friction or [])
                    if fric and float(fric[0]) > float(max_sliding_friction):
                        fric[0] = float(max_sliding_friction)
                        pm.friction = fric
                        geom_changed = True
                if geom_changed:
                    geom.physics_material = pm
                if int(priority) > 0 and int(geom.priority) < int(priority):
                    geom.priority = int(priority)
                    geom_changed = True
                if geom_changed:
                    patched += 1
    if patched:
        log.detail(
            "collision",
            f"tuned {patched} gripper finger geom(s) (k={stiffness}, d={damping}, max_fric={max_sliding_friction}, prio={priority})",
        )
    return patched


def simplify_small_convex_decomposition(stage, max_extent: float) -> int:
    """Use single convex hull for tiny ACD meshes.

    PhysX stores decomposition parameters, not the cooked hulls; Isaac still
    cooks at load. Tiny finger parts are faster and more robust as one hull.
    """
    if max_extent <= 0:
        return 0
    from pxr import Usd, UsdGeom

    changed = 0
    for prim in stage.Traverse():
        if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
            continue
        attr = prim.GetAttribute("physics:approximation")
        if not attr or attr.Get() != "convexDecomposition":
            continue
        mesh = UsdGeom.Mesh(prim)
        extent = mesh.GetExtentAttr().Get()
        if extent is None or len(extent) < 2:
            points = mesh.GetPointsAttr().Get()
            if not points:
                continue
            lo = [min(p[i] for p in points) for i in range(3)]
            hi = [max(p[i] for p in points) for i in range(3)]
            size = max(hi[i] - lo[i] for i in range(3))
        else:
            size = max(float(extent[1][i]) - float(extent[0][i]) for i in range(3))
        if size <= float(max_extent):
            attr.Set("convexHull")
            changed += 1
    if changed:
        print(
            f"collision: tiny ACD meshes -> convexHull on {changed} prims "
            f"(extent <= {max_extent:g} m)"
        )
    return changed


def bake_prop_unit_scale(stage, marker: str, factor: float) -> int:
    """Bake an asset's metersPerUnit (e.g. a 0.01 bottle) into its visual.

    The dynamic bottle link keeps cm-sized points/translation after flatten;
    usd2msd ignores the parent unit resolve, so only this prop renders 100x.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    baked = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if marker not in prim.GetName() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        meshes = [
            p
            for p in Usd.PrimRange(prim)
            if p.IsA(UsdGeom.Mesh) and p.IsActive()
        ]
        if not meshes:
            continue
        ext = UsdGeom.Mesh(meshes[0]).GetExtentAttr().Get()
        if ext and max(abs(float(ext[1][i]) - float(ext[0][i])) for i in range(3)) < 1.0:
            continue
        for mesh_prim in meshes:
            mesh = UsdGeom.Mesh(mesh_prim)
            pts = mesh.GetPointsAttr().Get()
            if pts:
                mesh.GetPointsAttr().Set(
                    [Gf.Vec3f(float(p[0]) * factor, float(p[1]) * factor, float(p[2]) * factor) for p in pts]
                )
            UsdGeom.Xformable(mesh_prim).ClearXformOpOrder()
        xf = UsdGeom.Xformable(prim)
        for op in xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                t = op.Get()
                op.Set(Gf.Vec3d(float(t[0]) * factor, float(t[1]) * factor, float(t[2]) * factor))
            elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(1, 1, 1))
        baked += 1
    if baked:
        print(f"visual: baked units x{factor:g} on {baked} {marker} prop(s)")
    return baked


def add_scaled_visual_duplicate(stage, marker: str, factor: float) -> int:
    """Render a correctly scaled prop without touching its collision mesh.

    The bottle asset is authored in cm and has one mesh serving both visual and
    collision.  Scaling that mesh destabilizes the dynamic body, so keep the
    original collision and add a scaled visual-only duplicate.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    cache = UsdGeom.XformCache()
    originals = [
        p
        for p in Usd.PrimRange(stage.GetPseudoRoot())
        if marker in str(p.GetPath())
        and p.IsA(UsdGeom.Mesh)
        and p.HasAPI(__import__("pxr").UsdPhysics.CollisionAPI)
    ]
    if not originals:
        return 0
    src = originals[0]
    src_mesh = UsdGeom.Mesh(src)
    points = src_mesh.GetPointsAttr().Get()
    if not points:
        return 0
    xf = cache.GetLocalToWorldTransform(src)
    scaled = [Gf.Vec3f(*(factor * v for v in xf.Transform(Gf.Vec3d(p)))) for p in points]
    root = "/World/_scaled_visual"
    parent = stage.GetPrimAtPath(root)
    if not parent:
        UsdGeom.Xform.Define(stage, root)
    name = "bottle"
    dst_path = f"{root}/{name}"
    old = stage.GetPrimAtPath(dst_path)
    if old:
        stage.RemovePrim(dst_path)
    dst = UsdGeom.Mesh.Define(stage, dst_path)
    dst.CreatePointsAttr(scaled)
    for attr_name in ("faceVertexCounts", "faceVertexIndices", "orientation", "subdivisionScheme", "doubleSided"):
        attr = src.GetAttribute(attr_name)
        if attr and attr.Get() is not None:
            dst.GetPrim().CreateAttribute(attr_name, attr.GetTypeName()).Set(attr.Get())
    for attr_name in ("primvars:normals", "primvars:normals:indices", "primvars:st", "primvars:st:indices"):
        attr = src.GetAttribute(attr_name)
        if attr and attr.Get() is not None:
            dst.GetPrim().CreateAttribute(attr_name, attr.GetTypeName()).Set(attr.Get())
    try:
        mat, _ = UsdShade.MaterialBindingAPI(src).ComputeBoundMaterial()
        if mat:
            UsdShade.MaterialBindingAPI(dst).Bind(mat)
    except Exception:
        pass
    UsdGeom.Imageable(src).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    print(f"visual: added scaled duplicate for {marker}")
    return 1


def _coacd_cache_root() -> Path | None:
    """Return on-disk cache root for CoACD decompositions, or None when disabled."""
    import os
    from pathlib import Path

    raw = os.environ.get("FASIM_MOTRIX_COACD_CACHE", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "motrixsim" / "fasim_coacd"


_SUPPORT_DIRS = None


def _fibonacci_support_dirs(n: int = 56):
    import numpy as np

    global _SUPPORT_DIRS
    if _SUPPORT_DIRS is not None and len(_SUPPORT_DIRS) == n:
        return _SUPPORT_DIRS
    dirs = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    k = max(0, n - len(dirs))
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(k):
        y = 1.0 - (i / float(max(k - 1, 1))) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        dirs.append([math.cos(theta) * r, y, math.sin(theta) * r])
    arr = np.asarray(dirs, dtype=np.float64)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    if n == 56:
        _SUPPORT_DIRS = arr
    return arr


def _geom_abs_scale(geom, asset):
    import numpy as np

    scale = np.ones(3, dtype=np.float64)
    mt = getattr(geom, "mesh_transform", None)
    variant = getattr(mt, "variant", None)
    if variant == "scale":
        scale *= np.abs(np.asarray(mt.value, dtype=np.float64).reshape(3))
    elif variant == "linear":
        mat = np.asarray(mt.value, dtype=np.float64).reshape(3, 3)
        scale *= np.linalg.norm(mat, axis=0)
    at = getattr(asset, "transform", None)
    lin = getattr(at, "linear", None)
    if lin is not None:
        mat = np.asarray(lin, dtype=np.float64).reshape(3, 3)
        scale *= np.linalg.norm(mat, axis=0)
    return np.maximum(scale, 1e-12)


def _quickhull_decimate_part(
    pts_raw,
    scale,
    *,
    min_vol: float = 2.0e-7,
    min_extent: float = 2.5e-4,
    eps: float = 1e-6,
):
    """Simplify a convex cluster to its 3D Quickhull over Fibonacci extreme points.

    Filters out parts whose scaled meter volume/extent would trigger MotrixSim
    ``VolumeTooSmall`` / fallback warnings while preserving the enclosing shape.
    Returns ``(verts_raw_f32, tris_i32)`` or ``None`` if degenerate.
    """
    import numpy as np

    pts_r = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3)
    if len(pts_r) < 4:
        return None
    pts_m = pts_r * np.asarray(scale, dtype=np.float64).reshape(1, 3)
    dirs = _fibonacci_support_dirs()
    idx = np.unique(np.argmax(dirs @ pts_m.T, axis=1))
    if len(idx) < 4:
        return None
    pm = pts_m[idx]
    pr = pts_r[idx]

    i0 = int(np.argmin(pm[:, 0]))
    d0 = np.linalg.norm(pm - pm[i0], axis=1)
    i1 = int(np.argmax(d0))
    if d0[i1] < 1e-4:
        return None
    u = (pm[i1] - pm[i0]) / d0[i1]
    d_line = np.linalg.norm(np.cross(pm - pm[i0], u), axis=1)
    i2 = int(np.argmax(d_line))
    if d_line[i2] < 1e-4:
        return None
    n012 = np.cross(pm[i1] - pm[i0], pm[i2] - pm[i0])
    n012_len = float(np.linalg.norm(n012))
    if n012_len < 1e-12:
        return None
    n012 /= n012_len
    d_plane = np.abs((pm - pm[i0]) @ n012)
    i3 = int(np.argmax(d_plane))
    if d_plane[i3] < 1e-4:
        return None

    tet = [i0, i1, i2, i3]
    center = pm[tet].mean(axis=0)
    faces: list[tuple[int, int, int]] = []
    for a, b, c in ((i0, i1, i2), (i0, i2, i3), (i0, i3, i1), (i1, i3, i2)):
        n = np.cross(pm[b] - pm[a], pm[c] - pm[a])
        if float(n @ (pm[a] - center)) < 0.0:
            b, c = c, b
        faces.append((a, b, c))

    used = set(tet)
    for _ in range(len(pm)):
        f_arr = np.asarray(faces, dtype=np.int32)
        n_vec = np.cross(pm[f_arr[:, 1]] - pm[f_arr[:, 0]], pm[f_arr[:, 2]] - pm[f_arr[:, 0]])
        ln = np.linalg.norm(n_vec, axis=1, keepdims=True)
        valid = ln[:, 0] > 1e-12
        n_unit = np.zeros_like(n_vec)
        n_unit[valid] = n_vec[valid] / ln[valid]
        dists = n_unit @ pm.T - np.einsum("ij,ij->i", n_unit, pm[f_arr[:, 0]])[:, None]
        for u_idx in used:
            dists[:, u_idx] = -1.0
        dists[~valid, :] = -1.0
        f_idx, p_idx = np.unravel_index(int(np.argmax(dists)), dists.shape)
        if dists[f_idx, p_idx] <= eps:
            break
        used.add(int(p_idx))
        vis_mask = valid & (
            np.einsum("ij,ij->i", n_unit, pm[p_idx][None, :] - pm[f_arr[:, 0]]) > 1e-9
        )
        if not np.any(vis_mask):
            continue
        keep = [faces[i] for i in range(len(faces)) if not vis_mask[i]]
        vis_edges: set[tuple[int, int]] = set()
        for i in np.nonzero(vis_mask)[0]:
            a, b, c = faces[i]
            vis_edges.add((a, b))
            vis_edges.add((b, c))
            vis_edges.add((c, a))
        for ue, ve in vis_edges:
            if (ve, ue) not in vis_edges:
                na = np.cross(pm[ve] - pm[ue], pm[p_idx] - pm[ue])
                if float(na @ (pm[ue] - center)) < 0.0:
                    keep.append((ve, ue, int(p_idx)))
                else:
                    keep.append((ue, ve, int(p_idx)))
        faces = keep

    f_arr = np.asarray(faces, dtype=np.int32)
    if f_arr.size == 0:
        return None
    vol = float(
        np.sum(
            np.abs(
                np.einsum(
                    "ij,ij->i",
                    pm[f_arr[:, 0]] - center,
                    np.cross(pm[f_arr[:, 1]] - center, pm[f_arr[:, 2]] - center),
                )
            )
        )
        / 6.0
    )
    used_verts = np.unique(f_arr)
    ext = pm[used_verts].max(axis=0) - pm[used_verts].min(axis=0)
    if vol < min_vol or float(ext.min()) < min_extent:
        return None
    uniq, inv = np.unique(f_arr.reshape(-1), return_inverse=True)
    return pr[uniq].astype(np.float32), inv.reshape(-1, 3).astype(np.int32)


def _usd_max_convex_hulls(stage, geom_name: str, default: int) -> int:
    if stage is None or not geom_name or not geom_name.startswith("/"):
        return default
    try:
        from pxr import UsdPhysics
    except Exception:
        return default
    prim = stage.GetPrimAtPath(geom_name)
    while prim and prim.IsValid():
        attr = prim.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls")
        if attr:
            try:
                val = int(attr.Get())
                if val > 0:
                    return val
            except Exception:
                pass
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            break
        prim = prim.GetParent()
    return default


def cache_coacd_convex_decompositions(
    world,
    *,
    stage=None,
    threshold: float = 0.1,
    max_convex_hull: int = 32,
    cache_dir=None,
) -> dict[str, int]:
    """Pre-decompose ``ConvexDecomposition`` meshes once and cache simplified hull OBJs.

    Uses per-mesh USD ``maxConvexHulls`` (falling back to ``max_convex_hull``),
    simplifies each decomposed cluster to its 3D extreme-point Quickhull, drops
    sub-threshold degenerate shards that cause MotrixSim ``VolumeTooSmall``
    warnings, and caches the resulting multi-object OBJs for fast ``world.build()``.
    """
    import hashlib
    import os
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import motrixsim as mx
    import motrixsim.msd as msd
    import numpy as np

    from fasim_motrix.joints import iter_links

    stats = {"meshes": 0, "geoms": 0, "cache_hits": 0, "cooked": 0}
    root = Path(cache_dir).expanduser() if cache_dir is not None else _coacd_cache_root()
    if root is None:
        return stats

    meshes = dict(world.assets.meshes or {})
    if not meshes:
        return stats

    def _iter_geom_lists():
        yield world.hierarchy.geoms or []
        for body in world.hierarchy.bodies:
            for link in iter_links(body.link):
                yield link.geoms or []

    # Key jobs by (raw_mesh_digest, scale_tag, max_hulls) so scaled/capped hulls isolate cleanly.
    mesh_job_key: dict[tuple[str, str], str] = {}
    mesh_digests: dict[str, str] = {}
    pending_jobs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, Path]] = {}
    cached_paths: dict[str, Path] = {}

    for geoms in _iter_geom_lists():
        for geom in geoms:
            if geom.collision_cooking != msd.MeshCollisionCookPolicy.ConvexDecomposition:
                continue
            mname = geom.mesh
            if not mname or mname not in meshes:
                continue
            gname = geom.name or ""
            if (mname, gname) in mesh_job_key:
                continue
            asset = meshes[mname]
            src = getattr(asset, "source", None)
            if getattr(src, "variant", None) != "buffer":
                continue
            md = src.value.get("data") if isinstance(src.value, dict) else None
            if md is None:
                continue
            verts = np.asarray(md.vertices, dtype=np.float32).reshape(-1, 3)
            tris = np.asarray(md.triangles, dtype=np.int32).reshape(-1, 3)
            if verts.size == 0 or tris.size == 0:
                continue
            digest = hashlib.sha1(verts.tobytes() + tris.tobytes()).hexdigest()[:16]
            scale = _geom_abs_scale(geom, asset)
            scale_tag = f"{scale[0]:.4g}_{scale[1]:.4g}_{scale[2]:.4g}"
            eff_max_hull = _usd_max_convex_hulls(stage, gname, int(max_convex_hull))
            job_key = f"{digest}_{scale_tag}_m{eff_max_hull}"
            mesh_job_key[(mname, gname)] = job_key
            mesh_digests[job_key] = digest
            if job_key in cached_paths or job_key in pending_jobs:
                continue
            cache_file = root / (
                f"v2_{digest}_s{scale_tag}_t{float(threshold):g}_m{eff_max_hull}.obj"
            )
            try:
                if cache_file.is_file() and cache_file.stat().st_size > 0:
                    cached_paths[job_key] = cache_file
                    stats["cache_hits"] += 1
                    continue
            except OSError:
                pass
            pending_jobs[job_key] = (verts, tris, scale, eff_max_hull, cache_file)

    if not mesh_job_key:
        return stats

    if pending_jobs:
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.detail("coacd", f"cache disabled ({exc})")
            return stats

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)

            def _decompose_one(item: tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, Path]]):
                job_key, (verts, tris, scale, eff_max_hull, cache_file) = item
                src_obj = tmp_root / f"{job_key}.obj"
                out_obj = tmp_root / f"{job_key}_convex.obj"
                lines = [f"v {float(v[0])} {float(v[1])} {float(v[2])}\n" for v in verts]
                lines.extend(
                    f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n" for t in tris
                )
                src_obj.write_text("".join(lines), encoding="utf-8")
                try:
                    report = mx.coacd.decompose(
                        str(src_obj),
                        threshold=float(threshold),
                        max_convex_hull=int(eff_max_hull),
                        output=str(out_obj),
                    )
                except Exception:
                    return job_key, None
                if not out_obj.is_file() or out_obj.stat().st_size == 0:
                    return job_key, None
                if not report.files or report.files[0].fatal_error:
                    return job_key, None
                mesh_reports = report.files[0].meshes or []
                if not mesh_reports or mesh_reports[0].skipped_reason or mesh_reports[0].part_count <= 0:
                    return job_key, None

                # Parse CoACD object blocks and decimate each hull in metric scale.
                parts: list[np.ndarray] = []
                cur_v: list[tuple[float, float, float]] = []
                for ln in out_obj.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("o "):
                        if cur_v:
                            parts.append(np.asarray(cur_v, dtype=np.float64))
                            cur_v = []
                    elif ln.startswith("v "):
                        _, vx, vy, vz = ln.split()[:4]
                        cur_v.append((float(vx), float(vy), float(vz)))
                if cur_v:
                    parts.append(np.asarray(cur_v, dtype=np.float64))

                decimated_lines: list[str] = []
                v_base = 1
                kept = 0
                for part in parts:
                    res = _quickhull_decimate_part(part, scale)
                    if res is None:
                        continue
                    v_hull, f_hull = res
                    decimated_lines.append(f"o part_{kept}\n")
                    decimated_lines.extend(
                        f"v {float(vx):.7g} {float(vy):.7g} {float(vz):.7g}\n"
                        for vx, vy, vz in v_hull
                    )
                    decimated_lines.extend(
                        f"f {int(fa) + v_base} {int(fb) + v_base} {int(fc) + v_base}\n"
                        for fa, fb, fc in f_hull
                    )
                    v_base += len(v_hull)
                    kept += 1
                if kept == 0:
                    return job_key, None

                tmp_target = cache_file.with_suffix(".obj.tmp")
                try:
                    tmp_target.write_text("".join(decimated_lines), encoding="utf-8")
                    os.replace(tmp_target, cache_file)
                except OSError:
                    try:
                        tmp_target.unlink()
                    except OSError:
                        pass
                    return job_key, None
                return job_key, cache_file

            if len(pending_jobs) == 1:
                results = [_decompose_one(next(iter(pending_jobs.items())))]
            else:
                with ThreadPoolExecutor(max_workers=min(len(pending_jobs), 8)) as pool:
                    results = list(pool.map(_decompose_one, pending_jobs.items()))
            for job_key, cache_file in results:
                if cache_file is not None:
                    cached_paths[job_key] = cache_file
                    stats["cooked"] += 1
            if stats["cooked"] > 0:
                try:
                    for legacy in root.glob("v1_*.obj"):
                        legacy.unlink()
                except OSError:
                    pass

    # Register cached multi-object OBJ MeshAssets for jobs that succeeded.
    acd_mesh_names: dict[tuple[str, str], str] = {}
    used_digests: set[str] = set()
    for (mname, gname), job_key in mesh_job_key.items():
        cache_file = cached_paths.get(job_key)
        if cache_file is None:
            continue
        acd_name = f"{mname}__coacd_{job_key}"
        if acd_name not in meshes:
            orig_asset = meshes[mname]
            asset = msd.MeshAsset()
            asset.source = msd.MeshSource.path(str(cache_file))
            asset.transform = orig_asset.transform
            meshes[acd_name] = asset
        acd_mesh_names[(mname, gname)] = acd_name
        used_digests.add(mesh_digests[job_key])

    if not acd_mesh_names:
        return stats

    def _rewrite_geoms(geoms):
        out = []
        changed = False
        for geom in geoms or []:
            acd_name = acd_mesh_names.get((geom.mesh or "", geom.name or ""))
            if (
                geom.collision_cooking != msd.MeshCollisionCookPolicy.ConvexDecomposition
                or acd_name is None
            ):
                out.append(geom)
                continue
            changed = True
            stats["geoms"] += 1
            is_collision_only = (geom.visual is None) or (int(geom.visual.group) == 3)
            if is_collision_only:
                geom.mesh = acd_name
                geom.collision_cooking = msd.MeshCollisionCookPolicy.ConvexHull
                out.append(geom)
                continue

            # Keep original geom for visuals + inertia; move collision to a hidden sibling.
            col_g = msd.Geometry()
            col_g.name = f"{geom.name}__coacd_col"
            col_g.shape = msd.ShapeType.Mesh
            col_g.mesh = acd_name
            col_g.mesh_transform = geom.mesh_transform
            col_g.position = geom.position
            col_g.orientation = geom.orientation
            col_g.collision_cooking = msd.MeshCollisionCookPolicy.ConvexHull
            col_mask = msd.CollisionMask()
            col_mask.collide_group = int(geom.collision_mask.collide_group)
            col_mask.collide_with = int(geom.collision_mask.collide_with)
            col_g.collision_mask = col_mask
            col_g.physics_material = geom.physics_material
            col_g.gap = geom.gap
            col_g.margin = geom.margin
            col_g.priority = geom.priority
            zero_inertial = msd.Inertia()
            zero_inertial.mass = 0.0
            col_g.inertial = zero_inertial
            vis = msd.GeomVisualAttrs()
            vis.group = 3
            col_g.visual = vis

            vis_mask = msd.CollisionMask()
            vis_mask.collide_group = 0
            vis_mask.collide_with = 0
            geom.collision_mask = vis_mask
            geom.collision_cooking = None

            out.append(geom)
            out.append(col_g)
        return out, changed

    world.assets.meshes = meshes
    world_geoms, world_changed = _rewrite_geoms(world.hierarchy.geoms)
    if world_changed:
        world.hierarchy.geoms = world_geoms
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            new_geoms, link_changed = _rewrite_geoms(link.geoms)
            if link_changed:
                link.geoms = new_geoms

    stats["meshes"] = len(used_digests)
    if stats["geoms"]:
        log.detail(
            "coacd",
            f"{stats['geoms']} geom(s) / {stats['meshes']} unique mesh(es) "
            f"(cache-hit={stats['cache_hits']}, cooked={stats['cooked']})",
        )
    return stats


def _mesh_scaled_bounds_and_volume(verts, tris, scale) -> tuple[float, float, float]:
    """Return ``(min_extent, max_extent, abs_signed_volume)`` in meters."""
    import numpy as np

    pts_m = np.asarray(verts, dtype=np.float64).reshape(-1, 3) * np.asarray(scale, dtype=np.float64).reshape(1, 3)
    if len(pts_m) < 4:
        return 0.0, 0.0, 0.0
    ext = pts_m.max(axis=0) - pts_m.min(axis=0)
    min_ext = float(ext.min())
    max_ext = float(ext.max())
    vol = 0.0
    if tris is not None and len(tris) > 0:
        t_arr = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        v0 = pts_m[t_arr[:, 0]]
        v1 = pts_m[t_arr[:, 1]]
        v2 = pts_m[t_arr[:, 2]]
        vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))
    return min_ext, max_ext, vol


def suppress_degenerate_collision_meshes(world) -> int:
    """Clear collision flags/cooking on visual-only or sub-threshold degenerate meshes."""
    import motrixsim.msd as msd
    import numpy as np

    from fasim_motrix.joints import iter_links

    meshes = world.assets.meshes or {}
    suppressed = 0
    min_convex_vol = 1.25e-7
    min_convex_ext = 2.0e-4

    def _check(geoms, *, is_static_world: bool) -> None:
        nonlocal suppressed
        for geom in geoms or []:
            cg = int(geom.collision_mask.collide_group)
            cw = int(geom.collision_mask.collide_with)
            if cg == 0 and cw == 0:
                if geom.collision_cooking is not None:
                    geom.collision_cooking = None
                continue
            if geom.shape != msd.ShapeType.Mesh or not geom.mesh or geom.mesh not in meshes:
                continue
            asset = meshes[geom.mesh]
            src = getattr(asset, "source", None)
            if getattr(src, "variant", None) != "buffer":
                continue
            md = src.value.get("data") if isinstance(src.value, dict) else None
            if md is None:
                continue
            verts = np.asarray(md.vertices, dtype=np.float64).reshape(-1, 3)
            tris = getattr(md, "triangles", None)
            scale = _geom_abs_scale(geom, asset)
            min_ext, max_ext, signed_vol = _mesh_scaled_bounds_and_volume(verts, tris, scale)
            # Large planar triangle-soup walls/ceilings (e.g. 6m architectural walls) are
            # valid static triangle colliders; never strip them via convex-thickness rules.
            if is_static_world and geom.collision_cooking is None and max_ext >= 0.5:
                continue
            is_valid = len(verts) >= 4 and min_ext >= min_convex_ext and (
                signed_vol >= min_convex_vol
                or _quickhull_decimate_part(
                    verts, scale, min_vol=min_convex_vol, min_extent=min_convex_ext
                )
                is not None
            )
            if not is_valid:
                vis_mask = msd.CollisionMask()
                vis_mask.collide_group = 0
                vis_mask.collide_with = 0
                geom.collision_mask = vis_mask
                geom.collision_cooking = None
                suppressed += 1

    _check(world.hierarchy.geoms, is_static_world=True)
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            _check(link.geoms, is_static_world=False)
    if suppressed:
        log.debug("collision", f"suppressed {suppressed} sub-threshold collision mesh(es)")
    return suppressed

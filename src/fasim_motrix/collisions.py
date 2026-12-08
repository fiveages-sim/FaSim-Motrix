"""Collider remaps for Motrix contact support."""

from __future__ import annotations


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
            # Thicken the thin tabletop slab downwards so SDF/convex props cannot
            # slowly tunnel through it; top surface stays at the same height.
            thick = max(float(size[2]), 0.20)
            center = Gf.Vec3d(center[0], center[1], center[2] - (thick - float(size[2])) * 0.5)
            size = Gf.Vec3d(size[0], size[1], thick)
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
        print(
            f"collision: USD groups -> {len(definitions)} group(s), "
            f"{len(link_group)} links, {geoms} geoms"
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
    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        approx = prim.GetAttribute("physics:approximation")
        if approx and str(approx.Get()) == "convexDecomposition":
            has_acd = True
        attr = prim.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls")
        if not attr:
            continue
        try:
            value = int(attr.Get())
        except Exception:
            continue
        if value > 0:
            values.append(value)
    if not values and not has_acd:
        return 0
    max_hulls = max(values) if values else 24
    runtime_cap = max(64, max_hulls * 2)
    try:
        opt = world.simulate_option
        coacd = opt.coacd_strategy
        coacd.merge = True
        coacd.max_convex_hull = max_hulls
        if not values:
            coacd.threshold = 0.08
        opt.coacd_strategy = coacd
        opt.runtime_max_convex_hulls_per_mesh = runtime_cap
        world.simulate_option = opt
    except Exception:
        return 0
    if values:
        print(
            f"collision: PhysX maxConvexHulls={max_hulls} "
            f"({len(values)} meshes, merge=True, cap={runtime_cap}) -> Motrix CoACD"
        )
    else:
        print(
            f"collision: CoACD merge=True max_convex_hull={max_hulls} "
            f"threshold=0.08 cap={runtime_cap}"
        )
    return len(values)


def fix_zero_erp_contacts(world, *, erp: float = 0.2) -> int:
    """Ensure ``ConstraintForceModel.hard`` contacts have positive ``erp``.

    ``usd2msd`` converts any USD collider with an authored ``physics:restitution``
    (and no compliant-contact stiffness) into ``ConstraintForceModel.hard(restitution, 0)``.
    With ``erp = 0``, contact penetration is never corrected by Baumgarte
    stabilization, so resting rigid bodies gradually sink through tables/floors.
    """
    import motrixsim.msd as msd

    from fasim_motrix.joints import iter_links

    fixed = 0

    def _patch_geom(geom) -> None:
        nonlocal fixed
        pm = geom.physics_material
        cm = pm.contact_model
        if getattr(cm, "variant", None) != "hard":
            return
        val = cm.value if isinstance(cm.value, dict) else {}
        if float(val.get("erp", 0.0)) > 0.0:
            return
        bounciness = float(val.get("bounciness", 0.0))
        pm.contact_model = msd.ConstraintForceModel.hard(bounciness, float(erp))
        geom.physics_material = pm
        fixed += 1

    for geom in world.hierarchy.geoms or []:
        _patch_geom(geom)
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            for geom in link.geoms or []:
                _patch_geom(geom)
    if fixed:
        print(f"collision: hard contact erp 0 -> {erp:g} on {fixed} geom(s)")
    return fixed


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

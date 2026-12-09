"""Isaac Grid ground fixes and Motrix infinite ground companion."""

from __future__ import annotations

from pathlib import Path

from fasim_motrix import log


def fix_isaac_grid_ground(stage) -> dict[str, int]:
    """Adapt Isaac Grid ``default_environment`` for MotrixSim."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stats = {
        "planes_disabled": 0,
        "uv_retiled": 0,
        "emission_disabled": 0,
        "lights_fixed": 0,
    }

    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if prim.IsPseudoRoot() or not prim.IsValid():
            continue
        path = str(prim.GetPath())

        if prim.IsA(UsdGeom.Plane) and UsdPhysics.CollisionAPI(prim):
            scale_attr = prim.GetAttribute("xformOp:scale")
            scale = scale_attr.Get() if scale_attr else None
            is_guide = "GroundPlane" in path or "CollisionPlane" in path
            is_isaac_scale = scale is not None and abs(float(scale[0]) - 0.01) < 1e-6
            if is_guide or is_isaac_scale:
                prim.SetActive(False)
                stats["planes_disabled"] += 1
                print(f"ground: deactivate Isaac CollisionPlane {path}")

        if prim.GetTypeName() == "SphereLight":
            legacy = prim.GetAttribute("intensity")
            api = prim.GetAttribute("inputs:intensity")
            if legacy and api:
                legacy_v = legacy.Get()
                api_v = api.Get()
                if (
                    legacy_v is not None
                    and api_v is not None
                    and float(legacy_v) > 10.0 * max(float(api_v), 1e-6)
                ):
                    api.Set(float(legacy_v))
                    legacy_r = prim.GetAttribute("radius")
                    api_r = prim.GetAttribute("inputs:radius")
                    if legacy_r and api_r and legacy_r.Get() is not None:
                        api_r.Set(float(legacy_r.Get()))
                    stats["lights_fixed"] += 1
                    print(
                        f"light: restore SphereLight intensity {float(api_v):g} -> "
                        f"{float(legacy_v):g} on {path}"
                    )

        if not prim.IsA(UsdGeom.Mesh):
            continue
        if "/Environment/Geometry" not in path:
            continue

        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not indices:
            continue

        sx = sy = 1.0
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                scale = op.Get()
                sx, sy = float(scale[0]), float(scale[1])
                break
        if max(abs(sx), abs(sy)) < 2.0:
            continue

        new_st = [
            Gf.Vec2f(float(points[idx][0]) * sx, float(points[idx][1]) * sy) for idx in indices
        ]
        primvars = UsdGeom.PrimvarsAPI(prim)
        st = primvars.GetPrimvar("st")
        if not st:
            st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray)
            st.SetInterpolation(UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray(new_st))

        shader_prim = None
        cursor = prim
        while cursor and cursor.IsValid() and not cursor.IsPseudoRoot():
            candidate = stage.GetPrimAtPath(cursor.GetPath().AppendPath("Looks/theGrid/Shader"))
            if candidate and candidate.IsValid():
                shader_prim = candidate
                break
            cursor = cursor.GetParent()
        if shader_prim and shader_prim.IsValid():
            shader = UsdShade.Shader(shader_prim)
            for token, value in (("project_uvw", False), ("world_or_object", False)):
                inp = shader.GetInput(token)
                if inp:
                    inp.Set(value)
            changed = False
            en = shader.GetInput("enable_emission")
            if en:
                en.Set(False)
                changed = True
            for token, value in (
                ("emissive_intensity", 0.0),
                ("specular_level", 0.05),
            ):
                inp = shader.GetInput(token)
                if inp:
                    inp.Set(value)
                    changed = True
            tint = shader.GetInput("diffuse_tint")
            if tint:
                tint.Set(Gf.Vec3f(0.35, 0.35, 0.35))
                changed = True
            for token in (
                "emissive_color_texture",
                "emissive_mask_texture",
            ):
                inp = shader.GetInput(token)
                if inp:
                    inp.Set(Sdf.AssetPath(""))
                    changed = True
            if changed:
                stats["emission_disabled"] += 1
                print(f"ground: tone down theGrid on {shader_prim.GetPath()}")

        stats["uv_retiled"] += 1
        print(f"ground: retile grid UVs on {path} (scale={sx:g}x{sy:g})")

    return stats


def scene_needs_infinite_ground(usd_path: Path, *, stage=None) -> bool:
    """True when the stage carries Isaac Grid ground that we remapped."""
    from pxr import Usd

    if stage is None:
        stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return False
    # Traverse inactive prims too: fix_isaac_grid_ground deactivates CollisionPlane during prepare.
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.PrimAllPrimsPredicate):
        path_l = str(prim.GetPath()).lower()
        if "groundplane/collisionplane" in path_l or path_l.endswith("/environment/geometry"):
            return True
    return False


def add_collision_only_ground(world, *, z: float = 0.0) -> None:
    """Install Motrix infinite ground without visual (avoids z-fight with grid)."""
    world.add_ground_plane(z)
    ground = world.hierarchy.geoms[-1]
    visual = ground.visual
    visual.group = 3
    ground.visual = visual
    log.detail("ground", f"infinite collision plane at z={z:g} (visual group=3)")

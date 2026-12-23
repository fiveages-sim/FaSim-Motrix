"""Material fixes for MotrixSim usd2msd."""

from __future__ import annotations

from pathlib import Path


def _shader_input(shader_prim, name, default=None):
    from pxr import UsdShade

    inp = UsdShade.Shader(shader_prim).GetInput(name)
    if inp:
        val = inp.Get()
        if val is not None:
            return val
    return default


def _as_float(val, default: float) -> float:
    """Convert shader scalar inputs without treating ``0.0`` as missing."""
    if val is None:
        return default
    return float(val)


def _as_vec3(val, default):
    from pxr import Gf

    if val is None:
        return Gf.Vec3f(*default)
    return Gf.Vec3f(*[float(x) for x in val])


def normalize_omnipbr_shader_ids(stage) -> int:
    """Ensure YCB-style ``@OmniPBR.mdl@`` shaders expose an OmniPBR id."""
    from pxr import Sdf, Usd, UsdShade

    fixed = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        sid = shader.GetIdAttr().Get() if shader.GetIdAttr() else None
        if sid:
            continue
        mdl = prim.GetAttribute("info:mdl:sourceAsset")
        asset = mdl.Get() if mdl else None
        path = str(getattr(asset, "path", asset) or "").replace("\\", "/")
        if Path(path).name != "OmniPBR.mdl" or "Looks/OmniPBR" not in str(prim.GetPath()):
            continue
        prim.CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("id")
        shader.CreateIdAttr("OmniPBR")
        fixed += 1
        print(f"material: set OmniPBR id on {prim.GetPath()}")
    return fixed


def convert_gltf_materials(stage) -> int:
    """Rewrite MDL ``gltf_material`` shaders for MotrixSim usd2msd.

    Non-emissive shaders become ``UsdPreviewSurface``. Shaders that author a
    non-zero ``emissive_factor`` become ``OmniPBR`` so ``emissive_intensity``
    (from ``emissive_strength``) is preserved — ``UsdPreviewSurface`` has no
    intensity channel, and baking strength into ``emissiveColor`` exceeds the
    ``0..1`` color range usd2msd enforces.
    """
    from pxr import Sdf, Usd, UsdShade

    converted = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsA(UsdShade.Shader):
            continue
        sub_attr = prim.GetAttribute("info:mdl:sourceAsset:subIdentifier")
        if not sub_attr or sub_attr.Get() != "gltf_material":
            continue

        base = _as_vec3(_shader_input(prim, "base_color_factor", None), (0.7, 0.7, 0.7))
        metallic = _as_float(_shader_input(prim, "metallic_factor", None), 0.0)
        roughness = _as_float(_shader_input(prim, "roughness_factor", None), 0.5)
        opacity = _as_float(_shader_input(prim, "base_alpha", None), 1.0)
        emissive_factor = _shader_input(prim, "emissive_factor", None)
        emissive_strength = _as_float(_shader_input(prim, "emissive_strength", None), 1.0)
        specular = _shader_input(prim, "specular_factor", None)

        emit = None
        if emissive_factor is not None:
            emit = _as_vec3(emissive_factor, (0.0, 0.0, 0.0))
            if max(float(c) for c in emit) <= 0.0:
                emit = None

        shader = UsdShade.Shader(prim)
        for attr_name in (
            "info:implementationSource",
            "info:mdl:sourceAsset",
            "info:mdl:sourceAsset:subIdentifier",
        ):
            attr = prim.GetAttribute(attr_name)
            if attr:
                attr.Clear()

        prim.CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("id")

        if emit is not None:
            # OmniPBR keeps color and intensity separate (Galbot LED strengths
            # are thousands of nits-scale units).
            shader.CreateIdAttr("OmniPBR")
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(base)
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                roughness
            )
            shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(opacity)
            if opacity < 1.0:
                shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(emit)
            shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(
                emissive_strength
            )
            if specular is not None:
                shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(
                    _as_float(specular, 0.5)
                )
        else:
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(base)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)

        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)

        parent = prim.GetParent()
        if parent and parent.IsA(UsdShade.Material):
            UsdShade.Material(parent).CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface"
            )
        converted += 1
    return converted


def bake_material_input_connections(stage) -> int:
    """Bake ``Material.inputs:*`` -> ``Shader.inputs:*`` connections.

    Some FaSim converters (Unitree Dex1, Slamtec chassis) author preview
    materials with shader inputs *connected* to Material prim inputs instead of
    direct values.  usd2msd does not resolve those connections, so the shader
    falls back to defaults (gripper/chassis render gray).  Copy the value onto
    the shader input and drop the connection.
    """
    from pxr import Usd, UsdGeom, UsdShade

    baked = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsA(UsdShade.Material):
            continue
        material = UsdShade.Material(prim)
        mat_inputs = {}
        for material_input in material.GetInputs():
            value = material_input.Get()
            if value is not None:
                mat_inputs[material_input.GetBaseName()] = value
        if not mat_inputs:
            continue
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(child)
            for shader_input in shader.GetInputs():
                attr = shader_input.GetAttr()
                if attr is None:
                    continue
                connections = attr.GetConnections()
                if not connections:
                    continue
                value = None
                for conn in connections:
                    if conn.GetPrimPath() != prim.GetPath():
                        continue
                    name = (conn.name or "").removeprefix("inputs:")
                    if name in mat_inputs:
                        value = mat_inputs[name]
                        break
                if value is None:
                    continue
                shader_input.Set(value)
                attr.ClearConnections()
                baked += 1
    return baked


def _has_surface_shader(mat) -> bool:
    for ctx in ("", "mdl"):
        try:
            shader, _, _ = mat.ComputeSurfaceSource(ctx)
            if shader and shader.GetPrim().IsValid():
                return True
        except Exception:
            continue
    return False


def _parse_omnisurface_mdl_params(mdl_path) -> dict[str, object]:
    """Extract constant parameters from an OmniSurface-wrapping MDL file."""
    import re
    from pathlib import Path

    path = Path(mdl_path)
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    if "::OmniSurface::OmniSurface" not in text and "OmniSurface(" not in text:
        return {}
    params: dict[str, object] = {"__is_omnisurface": True}
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*color\(\s*([^)]+)\)", text):
        parts = [p.strip().rstrip("fF") for p in match.group(2).split(",")]
        if len(parts) == 3:
            try:
                params[match.group(1)] = tuple(float(x) for x in parts)
            except ValueError:
                pass
        elif len(parts) == 1:
            try:
                v = float(parts[0])
                params[match.group(1)] = (v, v, v)
            except ValueError:
                pass
    for match in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(true|false|[+-]?\d+(?:\.\d+)?f?)\b",
        text,
    ):
        key, raw_val = match.group(1), match.group(2)
        if key in params:
            continue
        if raw_val in ("true", "false"):
            params[key] = raw_val == "true"
        else:
            try:
                params[key] = float(raw_val.rstrip("fF"))
            except ValueError:
                pass
    return params


def normalize_omnisurface_shaders(stage) -> int:
    """Convert unsupported OmniSurface MDL/shaders to OmniPBR approximations."""
    from pathlib import Path
    from pxr import Gf, Sdf, Usd, UsdShade

    converted = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        sub_attr = prim.GetAttribute("info:mdl:sourceAsset:subIdentifier")
        sub_id = sub_attr.Get() if sub_attr and sub_attr.HasAuthoredValue() else None
        id_attr = prim.GetAttribute("info:id")
        shader_id = id_attr.Get() if id_attr and id_attr.HasAuthoredValue() else None

        mdl_params: dict[str, object] = {}
        mdl_attr = prim.GetAttribute("info:mdl:sourceAsset")
        if mdl_attr and mdl_attr.HasAuthoredValue():
            asset_val = mdl_attr.Get()
            candidate = getattr(asset_val, "resolvedPath", "") or getattr(asset_val, "path", "")
            if candidate:
                mdl_params = _parse_omnisurface_mdl_params(Path(candidate))

        known_ids = {"OmniSurface", "OmniSurfaceLite", "Natural_Plastic_E"}
        if not mdl_params.get("__is_omnisurface") and sub_id not in known_ids and shader_id not in known_ids:
            continue

        diffuse = _as_vec3(
            _shader_input(prim, "diffuse_reflection_color", mdl_params.get("diffuse_reflection_color")),
            (0.95, 0.95, 0.92),
        )
        roughness = _as_float(
            _shader_input(prim, "specular_reflection_roughness", mdl_params.get("specular_reflection_roughness")),
            0.3,
        )
        metallic = _as_float(_shader_input(prim, "metalness", mdl_params.get("metalness")), 0.0)
        default_trans_enabled = sub_id == "Natural_Plastic_E" and "enable_specular_transmission" not in mdl_params
        default_trans_weight = 0.8 if default_trans_enabled else 0.0
        trans_enabled = bool(
            _shader_input(
                prim,
                "enable_specular_transmission",
                mdl_params.get("enable_specular_transmission", default_trans_enabled),
            )
        )
        trans_weight = _as_float(
            _shader_input(prim, "specular_transmission_weight", mdl_params.get("specular_transmission_weight")),
            default_trans_weight,
        )

        prim.CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("id")
        for prop in ("info:mdl:sourceAsset", "info:mdl:sourceAsset:subIdentifier"):
            if prim.HasProperty(prop):
                prim.RemoveProperty(prop)

        if trans_enabled and trans_weight > 0.0:
            glass_color = _as_vec3(
                _shader_input(prim, "specular_transmission_color", mdl_params.get("specular_transmission_color")),
                diffuse,
            )
            reflection_color = _as_vec3(
                _shader_input(prim, "specular_reflection_color", mdl_params.get("specular_reflection_color")),
                (1.0, 1.0, 1.0),
            )
            glass_ior = max(
                1.05,
                min(
                    2.5,
                    _as_float(
                        _shader_input(prim, "specular_reflection_ior", mdl_params.get("specular_reflection_ior")),
                        1.5,
                    ),
                ),
            )
            prim.CreateAttribute("info:id", Sdf.ValueTypeNames.Token).Set("OmniGlass")
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(glass_color[0]), float(glass_color[1]), float(glass_color[2]))
            )
            shader.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(reflection_color[0]), float(reflection_color[1]), float(reflection_color[2]))
            )
            shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(glass_ior)
            shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        else:
            prim.CreateAttribute("info:id", Sdf.ValueTypeNames.Token).Set("OmniPBR")
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(diffuse[0]), float(diffuse[1]), float(diffuse[2]))
            )
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.5)

        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        parent = prim.GetParent()
        if parent and parent.IsValid() and parent.IsA(UsdShade.Material):
            mat = UsdShade.Material(parent)
            surf_out = mat.CreateSurfaceOutput()
            if not surf_out.HasConnectedSource():
                surf_out.ConnectToSource(shader.ConnectableAPI(), "surface")
        converted += 1

    if converted:
        print(f"material: converted {converted} OmniSurface shader(s)")
    return converted


def fix_physics_only_material_bindings(stage) -> int:
    """Re-bind meshes whose all-purpose material is a PhysicsMaterial.

    Some SimReady props bind ``PhysicsMaterial`` as the all-purpose material
    (only friction, no surface shader), so the mesh renders untextured.  Keep
    the physics material as the physics-purpose binding and bind a sibling
    visual material for shading.
    """
    from pxr import Usd, UsdGeom, UsdShade

    fixed = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
            continue
        try:
            binding = UsdShade.MaterialBindingAPI(prim)
            mat, _ = binding.ComputeBoundMaterial()
        except Exception:
            continue
        if mat is None or not mat.GetPrim().IsValid():
            continue
        if _has_surface_shader(mat):
            continue
        mat_prim = mat.GetPrim()
        if "PhysicsMaterial" not in mat_prim.GetName() and not mat_prim.HasAPI("PhysicsMaterialAPI"):
            continue
        candidates = []
        scope = mat_prim.GetParent()
        while scope and scope.IsValid() and scope.GetPath() != "/":
            for child in Usd.PrimRange(scope):
                if child.IsA(UsdShade.Material) and child != mat_prim:
                    candidate = UsdShade.Material(child)
                    if _has_surface_shader(candidate):
                        candidates.append(candidate)
            if candidates:
                break
            scope = scope.GetParent()
        if not candidates:
            continue
        visual = next(
            (c for c in candidates if "Translucent" in c.GetPrim().GetName()),
            candidates[0],
        )
        for node in (prim, prim.GetParent(), prim.GetParent().GetParent() if prim.GetParent() else None):
            if node is None or not node.IsValid():
                continue
            try:
                node_binding = UsdShade.MaterialBindingAPI(node)
                node_mat, _ = node_binding.ComputeBoundMaterial()
                if node_mat is None or not node_mat.GetPrim().IsValid() or node_mat.GetPath() != mat.GetPath():
                    continue
                UsdShade.MaterialBindingAPI.Apply(node)
                node_binding = UsdShade.MaterialBindingAPI(node)
                node_binding.Bind(
                    visual,
                    bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                    materialPurpose="",
                )
                node_binding.Bind(mat, materialPurpose="physics")
                fixed += 1
            except Exception:
                continue
    if fixed:
        print(f"material: fixed {fixed} physics-only binding(s)")
    return fixed


def ensure_material_binding_api(stage) -> int:
    """Apply ``UsdShade.MaterialBindingAPI`` on prims with authored ``material:binding*`` rels."""
    from pxr import Usd, UsdShade

    applied = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.IsPseudoRoot() or prim.HasAPI(UsdShade.MaterialBindingAPI):
            continue
        has_binding = any(
            rel.GetName() == "material:binding"
            or rel.GetName().startswith("material:binding:")
            for rel in prim.GetRelationships()
        )
        if not has_binding:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim)
        applied += 1
    if applied:
        print(f"material: applied MaterialBindingAPI on {applied} prim(s)")
    return applied


def explode_instances(stage) -> int:
    """Clear ``instanceable`` so nested materials become editable after flatten."""
    from pxr import Usd

    total = 0
    for _ in range(16):
        changed = 0
        for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
            if prim.IsInstanceable():
                prim.SetInstanceable(False)
                changed += 1
        total += changed
        if changed == 0:
            break
    return total


def apply_preview_surface_transparency(world, stage) -> int:
    """Restore UsdPreviewSurface opacity that the importer drops.

    A glass shader with ``opacity`` 0.18 arrives as an opaque white material,
    so the test tube looks like solid plastic. Blend mode plus transmission
    lets light through the authored glass, privacy film, and partition panes.
    """
    import motrixsim.msd as msd
    from pxr import UsdShade

    authored: dict[str, tuple[float, float]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        if prim.GetAttribute("info:id").Get() != "UsdPreviewSurface":
            continue
        opacity = prim.GetAttribute("inputs:opacity").Get()
        if opacity is None or float(opacity) >= 0.98:
            continue
        ior = prim.GetAttribute("inputs:ior").Get()
        authored[str(prim.GetPath())] = (
            float(opacity),
            float(ior) if ior is not None else 1.5,
        )
    if not authored:
        return 0
    restored = 0
    for name, material in world.assets.materials.items():
        key = name[2:] if name.startswith(".#") else name
        if key not in authored:
            continue
        opacity, ior = authored[key]
        color = [float(channel) for channel in material.color]
        if len(color) < 4:
            color.extend([1.0] * (4 - len(color)))
        color[3] = opacity
        material.color = color
        material.alpha_mode = msd.AlphaMode.blend()
        material.transmission = max(0.0, min(1.0, 1.0 - opacity))
        material.ior = max(1.0, min(2.5, ior))
        restored += 1
    if restored:
        from fasim_motrix import log

        log.detail("visual", f"transparent preview surfaces: {restored}")
    return restored


def reduce_shadow_acne(world) -> int:
    """Keep ceiling lights from drawing black streaks on the table.

    The lab table top ripples by about 1.5 mm, and the imported rect lights
    cast shadows with no depth or normal bias into a 1024 map that covers the
    whole room. That self-shadows the tabletop. Screen-space GI is also on
    with only two rays and a 25 cm thickness, which smears the racks onto
    the wood.
    """
    from fasim_motrix import log

    tuned = 0
    for light in list(getattr(world.hierarchy, "lights", None) or []):
        if not light.cast_shadows:
            continue
        changed = False
        if light.shadow_depth_bias is None:
            light.shadow_depth_bias = 0.005
            changed = True
        if light.shadow_normal_bias is None:
            light.shadow_normal_bias = 1.0
            changed = True
        if changed:
            tuned += 1
    visual = world.visual
    if int(visual.dir_shadow_size) < 2048:
        visual.dir_shadow_size = 2048
    ssgi = visual.ssgi
    ssgi_was_on = bool(ssgi.active)
    if ssgi_was_on:
        ssgi.active = False
        visual.ssgi = ssgi
    if tuned or ssgi_was_on:
        extra = ", screen-space GI off" if ssgi_was_on else ""
        log.detail(
            "visual",
            f"shadow bias 5 mm on {tuned} light(s), "
            f"shadow map {int(visual.dir_shadow_size)}{extra}",
        )
    return tuned


def clamp_shader_colors(stage) -> int:
    """Clamp authored shader colors into 0..1.

    usd2msd converts linear RGB to sRGB and rejects any component outside
    that range. The Sinopec room bakes extra brightness into
    ``/World/room/lab_room`` LED ``emissiveColor`` (about 1.96, 1.92, 1.80),
    which becomes the color Motrix panics on. Intensity inputs stay as authored.
    """
    from pxr import Gf, Usd, UsdShade

    fixed = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        for inp in shader.GetInputs():
            name = inp.GetBaseName()
            if "color" not in name.lower() and "tint" not in name.lower():
                continue
            value = inp.Get()
            if value is None or isinstance(value, (str, bytes)):
                continue
            try:
                nums = [float(x) for x in value]
            except (TypeError, ValueError):
                continue
            if len(nums) < 3:
                continue
            clamped = [min(1.0, max(0.0, n)) for n in nums[:3]]
            if all(abs(a - b) <= 1e-6 for a, b in zip(clamped, nums[:3])):
                continue
            inp.Set(Gf.Vec3f(*clamped))
            fixed += 1
    if fixed:
        print(f"material: clamped {fixed} shader color(s) to 0..1")
    return fixed


def restore_collision_enabled(flat, source) -> int:
    """Restore ``physics:collisionEnabled`` overrides lost by flatten.

    Scene payloads often add collision APIs to a prop (e.g. TableTop) in an
    override layer; exploding/flattening can drop that enabled flag, which
    makes the table non-collidable.  Only restore an explicit True from the
    overlay; authored False stays disabled.
    """
    from pxr import Usd

    restored = 0
    for prim in Usd.PrimRange(flat.GetPseudoRoot()):
        src = source.GetPrimAtPath(prim.GetPath())
        if not src:
            continue
        src_attr = src.GetAttribute("physics:collisionEnabled")
        if not src_attr or src_attr.Get() is not True:
            continue
        attr = prim.GetAttribute("physics:collisionEnabled")
        if attr and attr.Get() is False:
            attr.Set(True)
            restored += 1
    if restored:
        print(f"collision: restored enabled=True on {restored} prim(s)")
    return restored

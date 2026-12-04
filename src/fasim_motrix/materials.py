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
    from pxr import Usd, UsdShade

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

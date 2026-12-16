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
    """Ensure ``@OmniPBR.mdl@`` shaders expose ``info:id = OmniPBR`` and surface output."""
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
        if Path(path).name.lower() != "omnipbr.mdl":
            continue
        prim.CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("id")
        shader.CreateIdAttr("OmniPBR")
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        parent = prim.GetParent()
        if parent and parent.IsValid() and parent.IsA(UsdShade.Material):
            mat = UsdShade.Material(parent)
            surf_out = mat.CreateSurfaceOutput()
            if not surf_out.HasConnectedSource():
                surf_out.ConnectToSource(shader.ConnectableAPI(), "surface")
        fixed += 1
    if fixed:
        print(f"material: set OmniPBR id on {fixed} shader(s)")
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


def _material_cache_root() -> Path | None:
    """Return on-disk cache root for baked material textures, or None when disabled."""
    import os

    raw = os.environ.get("FASIM_MOTRIX_MATERIAL_CACHE", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "motrixsim" / "fasim_materials"


def _srgb_to_linear(arr):
    import numpy as np

    a = np.asarray(arr, dtype=np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((np.maximum(a, 0.04045) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb_u8(arr):
    import numpy as np

    a = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(a <= 0.0031308, a * 12.92, 1.055 * (a ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _resolve_mdl_rel(mdl_path: Path, rel: str) -> Path | None:
    raw = str(rel or "").strip().replace("\\", "/")
    if not raw or raw.startswith("::"):
        return None
    p = (mdl_path.parent / raw).resolve()
    return p if p.is_file() else None


def _parse_omniue4_mdl(mdl_path: Path) -> dict[str, object] | None:
    """Parse parameter defaults and shader graph structure from an ``OmniUe4`` MDL file."""
    import re

    if not mdl_path.is_file():
        return None
    try:
        text = mdl_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    if not any(
        tok in text
        for tok in ("::OmniUe4Base(", "OmniUe4Base(", "::OmniUe4Translucent(", "::OmniUe4Subsurface(")
    ):
        return None

    m_export = re.search(r"\bexport\s+material\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", text)
    if not m_export:
        return None

    # Find matching closing paren of the material parameter list (ignoring nested parens).
    idx = m_export.end()
    depth = 1
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        idx += 1
    header = text[m_export.end() : idx - 1]
    body = text[idx:]

    defaults: dict[str, object] = {}
    for m in re.finditer(
        r'\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*texture_2d\(\s*"([^"]+)"\s*,\s*([^)]+)\)',
        header,
    ):
        resolved = _resolve_mdl_rel(mdl_path, m.group(2))
        if resolved is not None:
            defaults[m.group(1)] = ("tex", resolved, "srgb" in m.group(3).lower())

    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:float4|float3|color)\(\s*([^)]+)\)",
        header,
    ):
        parts = [p.strip().rstrip("fF") for p in m.group(2).split(",")]
        try:
            vals = tuple(float(x) for x in parts)
        except ValueError:
            continue
        if len(vals) == 1:
            vals = (vals[0], vals[0], vals[0])
        if len(vals) >= 3:
            defaults[m.group(1)] = vals

    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(true|false|[+-]?\d+(?:\.\d+)?f?)\b",
        header,
    ):
        key, raw_val = m.group(1), m.group(2)
        if key in defaults:
            continue
        if raw_val in ("true", "false"):
            defaults[key] = raw_val == "true"
        else:
            try:
                defaults[key] = float(raw_val.rstrip("fF"))
            except ValueError:
                pass

    inline_albedo: Path | None = None
    inline_normal: Path | None = None
    inline_orm: Path | None = None
    for m in re.finditer(r'texture_2d\(\s*"([^"]+)"\s*,\s*([^)]+)\)', body):
        resolved = _resolve_mdl_rel(mdl_path, m.group(1))
        if resolved is None:
            continue
        stem = resolved.stem.upper()
        if stem.endswith("_N") or "_N_" in stem:
            inline_normal = inline_normal or resolved
        elif stem.endswith("_ORM") or "_ORM_" in stem or "ROUGHNESS" in stem:
            inline_orm = inline_orm or resolved
        elif stem.endswith("_D") or "_D_" in stem or "srgb" in m.group(2).lower():
            inline_albedo = inline_albedo or resolved

    opacity_match = re.search(
        r"OpacityMask_mdl\s*=\s*.*?(?:-\s*([0-9.]+)f?\s*\))",
        body,
    )
    opacity_threshold = float(opacity_match.group(1)) if opacity_match else 0.3333
    m_rough = re.search(r"\bfloat\s+Roughness_mdl\s*=\s*([0-9.]+)f?\s*;", body)
    m_metal = re.search(r"\bfloat\s+Metallic_mdl\s*=\s*([0-9.]+)f?\s*;", body)

    return {
        "mdl_path": mdl_path,
        "defaults": defaults,
        "inline_albedo": inline_albedo,
        "inline_normal": inline_normal,
        "inline_orm": inline_orm,
        "has_rgba_part_mask": (
            "MaskSelection" in header
            and "Body" in body
            and ("Handle" in body or "Cap" in body)
        ),
        "has_color_mask_lerp": (
            "ColorAlbedo" in body and "MaskSelection" in body and "math::lerp" in body
        ),
        "has_overlay_text": "Text" in defaults and ">= 0.5" in body,
        "has_alpha_mask_tex": "AlphaSelection" in body and "OpacityMask_mdl" in body,
        "has_base_alpha_cutout": (
            "AlphaSelection" not in body
            and "OpacityMask_mdl" in body
            and ".w" in body
        ),
        "opacity_threshold": opacity_threshold,
        "emissive_expr": "EmissiveColor" in body and "EmissiveStrength" in body,
        "literal_roughness": float(m_rough.group(1)) if m_rough else None,
        "literal_metallic": float(m_metal.group(1)) if m_metal else None,
    }


def _resolve_usd_asset(val, stage, mdl_path: Path) -> Path | None:
    if val is None:
        return None
    if isinstance(val, tuple) and len(val) >= 2 and val[0] == "tex":
        return val[1] if isinstance(val[1], Path) and val[1].is_file() else None
    raw = str(getattr(val, "resolvedPath", "") or getattr(val, "path", "") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    if not p.is_absolute():
        for base in (mdl_path.parent,):
            cand = (base / raw).resolve()
            if cand.is_file():
                return cand
        root = stage.GetRootLayer().realPath
        if root:
            cand = (Path(root).parent / raw).resolve()
            if cand.is_file():
                return cand
    return None


def _file_fingerprint(path: Path | None) -> list:
    if path is None or not path.is_file():
        return []
    st = path.stat()
    return [str(path), st.st_mtime_ns, st.st_size]


def _load_rgb_u8(path: Path, *, max_side: int = 1024, target_size: tuple[int, int] | None = None):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if target_size is not None and rgb.size != target_size:
            rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
        elif target_size is None and max(rgb.size) > max_side:
            scale = max_side / float(max(rgb.size))
            rgb = rgb.resize(
                (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale)))),
                Image.Resampling.BILINEAR,
            )
        return np.asarray(rgb, dtype=np.uint8)


def _load_rgba_u8(path: Path, *, max_side: int = 1024, target_size: tuple[int, int] | None = None):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        if target_size is not None and rgba.size != target_size:
            rgba = rgba.resize(target_size, Image.Resampling.BILINEAR)
        elif target_size is None and max(rgba.size) > max_side:
            scale = max_side / float(max(rgba.size))
            rgba = rgba.resize(
                (max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale)))),
                Image.Resampling.BILINEAR,
            )
        return np.asarray(rgba, dtype=np.uint8)


def _write_cached_png(path: Path, arr_u8) -> Path:
    from PIL import Image

    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    Image.fromarray(arr_u8).save(tmp, format="PNG")
    tmp.replace(path)
    return path


def normalize_omniue4_shaders(stage, *, cache_dir: Path | None = None) -> int:
    """Convert Unreal-exported ``::OmniUe4Base`` MDL shaders to ``OmniPBR``.

    Evaluates common UE4 parameter graphs (``ColorAlbedo`` + ``MaskSelection``
    + ``AlbedoTexture``, multi-channel ``Body/Handle/Cap`` masks, packed
    ``MergeMapInput`` ORM textures, ``Text`` overlay signs, ``AlphaSelection``
    cutouts, tiling, and ``EmissiveColor/Strength``) and caches any derived
    textures so MotrixSim ``usd2msd`` imports textured PBR materials cleanly.
    """
    import hashlib
    import json
    import tempfile
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdShade

    root = cache_dir if cache_dir is not None else _material_cache_root()
    if root is None:
        root = Path(tempfile.mkdtemp(prefix="fasim_materials_"))

    parsed_cache: dict[Path, dict[str, object] | None] = {}
    baked_mem_cache: dict[str, dict[str, object]] = {}
    converted = 0

    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsValid() or not prim.IsA(UsdShade.Shader):
            continue
        mdl_attr = prim.GetAttribute("info:mdl:sourceAsset")
        if not mdl_attr or not mdl_attr.HasAuthoredValue():
            continue
        asset_val = mdl_attr.Get()
        candidate = str(getattr(asset_val, "resolvedPath", "") or getattr(asset_val, "path", "") or "").strip()
        if not candidate:
            continue
        mdl_path = Path(candidate).resolve()
        if mdl_path not in parsed_cache:
            parsed_cache[mdl_path] = _parse_omniue4_mdl(mdl_path)
        info = parsed_cache[mdl_path]
        if info is None:
            continue

        shader = UsdShade.Shader(prim)
        params: dict[str, object] = dict(info["defaults"])  # type: ignore[arg-type]
        for inp in shader.GetInputs():
            if inp.GetAttr().HasAuthoredValue():
                val = inp.Get()
                if val is not None:
                    params[inp.GetBaseName()] = val

        def _get_vec3(name: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
            val = params.get(name)
            if val is None:
                return default
            try:
                return (float(val[0]), float(val[1]), float(val[2]))
            except Exception:
                return default

        def _get_float(name: str, default: float) -> float:
            val = params.get(name)
            if val is None:
                return default
            try:
                return float(val)
            except Exception:
                return default

        def _get_tex(*names: str, fallback: Path | None = None) -> Path | None:
            for name in names:
                if name in params:
                    p = _resolve_usd_asset(params[name], stage, mdl_path)
                    if p is not None:
                        return p
            return fallback

        albedo_tex = _get_tex(
            "AlbedoTexture",
            "BaseColor_Texture",
            "TextureSelection",
            "DiffuseTexture",
            "BaseColorMap",
            fallback=info["inline_albedo"],  # type: ignore[arg-type]
        )
        mask_tex = _get_tex("MaskSelection")
        normal_tex = _get_tex(
            "MainNormalInput",
            "NormalMap",
            "NormalTexture",
            fallback=info["inline_normal"],  # type: ignore[arg-type]
        )
        orm_tex = _get_tex(
            "MergeMapInput",
            fallback=info["inline_orm"],  # type: ignore[arg-type]
        )
        text_tex = _get_tex("Text")
        alpha_tex = _get_tex("AlphaSelection")

        color_albedo = _get_vec3("ColorAlbedo", (0.5, 0.5, 0.5))
        base_tint = _get_vec3("BaseColor_Tint", (1.0, 1.0, 1.0))
        body_col = _get_vec3("Body", (0.128, 0.128, 0.128))
        handle_col = _get_vec3("Handle", (0.128, 0.128, 0.128))
        cap_col = _get_vec3("Cap", (0.128, 0.128, 0.128))
        desat = max(0.0, min(1.0, _get_float("Desaturation", 0.0)))
        r_min = _get_float("RoughnessMin", 0.1)
        r_max = _get_float("RoughnessMax", 0.9)

        tiling = params.get("MainTiling")
        if tiling is not None and hasattr(tiling, "__len__") and len(tiling) >= 2:
            uv_scale = (float(tiling[0]), float(tiling[1]))
        else:
            uv_scale = (_get_float("U_Tiling", 1.0), _get_float("V_Tiling", 1.0))

        cache_payload = {
            "v": 1,
            "mdl": str(mdl_path),
            "albedo": _file_fingerprint(albedo_tex),
            "mask": _file_fingerprint(mask_tex),
            "orm": _file_fingerprint(orm_tex),
            "text": _file_fingerprint(text_tex),
            "alpha": _file_fingerprint(alpha_tex),
            "color_albedo": color_albedo if info["has_color_mask_lerp"] else None,
            "rgba_parts": (
                [body_col, handle_col, cap_col] if info["has_rgba_part_mask"] else None
            ),
            "desat": desat,
            "r_minmax": (r_min, r_max),
            "has_overlay_text": bool(info["has_overlay_text"]),
            "has_color_mask_lerp": bool(info["has_color_mask_lerp"]),
            "has_rgba_part_mask": bool(info["has_rgba_part_mask"]),
        }
        mat_key = hashlib.sha1(
            json.dumps(cache_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

        if mat_key not in baked_mem_cache:
            derived: dict[str, object] = {}

            # 1. Albedo evaluation
            if info["has_rgba_part_mask"] and mask_tex is not None and albedo_tex is not None:
                m_rgba = _load_rgba_u8(mask_tex)
                h, w = m_rgba.shape[:2]
                alb = _srgb_to_linear(_load_rgb_u8(albedo_tex, target_size=(w, h)) / 255.0)
                m = m_rgba.astype(np.float32) / 255.0
                out_lin = np.zeros_like(alb)
                out_lin = out_lin * (1.0 - m[..., 0:1]) + np.asarray(body_col, np.float32) * m[..., 0:1]
                out_lin = out_lin * (1.0 - m[..., 1:2]) + np.asarray(handle_col, np.float32) * m[..., 1:2]
                out_lin = out_lin * (1.0 - m[..., 2:3]) + np.asarray(cap_col, np.float32) * m[..., 2:3]
                out_lin = out_lin * (1.0 - m[..., 3:4]) + alb * m[..., 3:4]
                out_path = _write_cached_png(root / f"{mat_key}_albedo.png", _linear_to_srgb_u8(out_lin))
                derived["diffuse_texture"] = out_path
                derived["diffuse_tint"] = (1.0, 1.0, 1.0)
            elif info["has_color_mask_lerp"] and mask_tex is not None and albedo_tex is not None:
                m_rgb = _load_rgb_u8(mask_tex)
                m_max = int(m_rgb.max())
                m_min = int(m_rgb.min())
                if m_max < 2:
                    derived["diffuse_color"] = color_albedo
                elif m_min > 253:
                    derived["diffuse_texture"] = albedo_tex
                    derived["diffuse_tint"] = (1.0, 1.0, 1.0)
                else:
                    h, w = m_rgb.shape[:2]
                    alb = _srgb_to_linear(_load_rgb_u8(albedo_tex, target_size=(w, h)) / 255.0)
                    mf = m_rgb.astype(np.float32) / 255.0
                    c_lin = np.asarray(color_albedo, dtype=np.float32).reshape(1, 1, 3)
                    out_lin = c_lin * (1.0 - mf) + alb * mf
                    out_path = _write_cached_png(
                        root / f"{mat_key}_albedo.png", _linear_to_srgb_u8(out_lin)
                    )
                    derived["diffuse_texture"] = out_path
                    derived["diffuse_tint"] = (1.0, 1.0, 1.0)
            elif info["has_overlay_text"] and text_tex is not None and albedo_tex is not None:
                base_u8 = _load_rgb_u8(albedo_tex)
                h, w = base_u8.shape[:2]
                txt_u8 = _load_rgb_u8(text_tex, target_size=(w, h))
                base_lin = _srgb_to_linear(base_u8 / 255.0)
                txt_lin = np.asarray(txt_u8, dtype=np.float32) / 255.0
                screen = 1.0 - 2.0 * (1.0 - txt_lin) * (1.0 - base_lin)
                mult = 2.0 * txt_lin * base_lin
                out_lin = np.where(txt_lin >= 0.5, screen, mult)
                out_path = _write_cached_png(
                    root / f"{mat_key}_albedo.png", _linear_to_srgb_u8(out_lin)
                )
                derived["diffuse_texture"] = out_path
                derived["diffuse_tint"] = (1.0, 1.0, 1.0)
            elif albedo_tex is not None:
                if desat > 1e-3:
                    alb_u8 = _load_rgb_u8(albedo_tex)
                    alb_lin = _srgb_to_linear(alb_u8 / 255.0)
                    lum = (alb_lin[..., 0] * 0.3 + alb_lin[..., 1] * 0.59 + alb_lin[..., 2] * 0.11)[
                        ..., None
                    ]
                    out_lin = alb_lin * (1.0 - desat) + lum * desat
                    out_path = _write_cached_png(
                        root / f"{mat_key}_albedo.png", _linear_to_srgb_u8(out_lin)
                    )
                    derived["diffuse_texture"] = out_path
                else:
                    derived["diffuse_texture"] = albedo_tex
                derived["diffuse_tint"] = base_tint
            elif info["emissive_expr"]:
                derived["diffuse_color"] = (0.0, 0.0, 0.0)
            elif "ColorAlbedo" in params:
                derived["diffuse_color"] = color_albedo
            else:
                derived["diffuse_color"] = _get_vec3("BaseColor", base_tint)

            # 2. Roughness & metallic from ORM (R=AO, G=Roughness, B=Metallic)
            if orm_tex is not None:
                orm = _load_rgb_u8(orm_tex)
                rough = np.clip(r_min + (r_max - r_min) * (orm[..., 1].astype(np.float32) / 255.0), 0.04, 1.0)
                metal = np.clip(orm[..., 2].astype(np.float32) / 255.0, 0.0, 1.0)
                if float(rough.std()) < 0.02:
                    derived["roughness_const"] = float(rough.mean())
                else:
                    r_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)
                    derived["roughness_tex"] = _write_cached_png(root / f"{mat_key}_r.png", r_u8)
                if float(metal.std()) < 0.02:
                    derived["metallic_const"] = float(metal.mean())
                else:
                    m_u8 = np.clip(np.rint(metal * 255.0), 0, 255).astype(np.uint8)
                    derived["metallic_tex"] = _write_cached_png(root / f"{mat_key}_m.png", m_u8)
            else:
                fallback_r = (
                    info["literal_roughness"]
                    if info["literal_roughness"] is not None
                    else 0.5
                )
                fallback_m = (
                    info["literal_metallic"]
                    if info["literal_metallic"] is not None
                    else 0.0
                )
                derived["roughness_const"] = max(0.04, min(1.0, _get_float("Roughness", float(fallback_r))))
                derived["metallic_const"] = max(0.0, min(1.0, _get_float("Metallic", float(fallback_m))))

            baked_mem_cache[mat_key] = derived

        derived = baked_mem_cache[mat_key]

        # Clear UE4 / MDL metadata & incompatible attributes cleanly.
        for prop_name in (
            "info:implementationSource",
            "info:mdl:sourceAsset",
            "info:mdl:sourceAsset:subIdentifier",
        ):
            if prim.HasProperty(prop_name):
                prim.RemoveProperty(prop_name)
        for inp in list(shader.GetInputs()):
            prim.RemoveProperty(inp.GetFullName())

        prim.CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("id")
        shader.CreateIdAttr("OmniPBR")

        if "diffuse_texture" in derived:
            diff_p = Path(str(derived["diffuse_texture"]))
            shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diff_p.as_posix()))
            tint = derived.get("diffuse_tint", (1.0, 1.0, 1.0))
            shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
        else:
            col = derived.get("diffuse_color", (0.5, 0.5, 0.5))
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))

        if "roughness_tex" in derived:
            shader.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(Path(str(derived["roughness_tex"])).as_posix())
            )
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(1.0)
        else:
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                float(derived.get("roughness_const", 0.5))
            )

        if "metallic_tex" in derived:
            shader.CreateInput("metallic_texture", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(Path(str(derived["metallic_tex"])).as_posix())
            )
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(1.0)
        else:
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(
                float(derived.get("metallic_const", 0.0))
            )

        shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.5)

        if normal_tex is not None:
            shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(normal_tex.as_posix())
            )

        if abs(uv_scale[0] - 1.0) > 1e-4 or abs(uv_scale[1] - 1.0) > 1e-4:
            shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(
                Gf.Vec2f(float(uv_scale[0]), float(uv_scale[1]))
            )

        if info["has_alpha_mask_tex"] and alpha_tex is not None:
            shader.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(alpha_tex.as_posix())
            )
            shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(
                float(info["opacity_threshold"])
            )
        elif info["has_base_alpha_cutout"]:
            shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(
                float(info["opacity_threshold"])
            )

        if info["emissive_expr"]:
            e_col = _get_vec3("EmissiveColor", (1.0, 1.0, 1.0))
            e_str = _get_float("EmissiveStrength", 1.0)
            if max(e_col) * e_str > 0.0:
                shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
                shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*e_col))
                shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(e_str)

        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        parent = prim.GetParent()
        if parent and parent.IsValid() and parent.IsA(UsdShade.Material):
            mat = UsdShade.Material(parent)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            mdl_out = mat.GetSurfaceOutput("mdl")
            if mdl_out:
                mdl_out.GetAttr().ClearConnections()

        converted += 1

    if converted:
        print(f"material: converted {converted} OmniUe4 shader(s)")
    return converted


def normalize_scaled_lights(stage) -> int:
    """Scale down excessive intensities on cm-scaled area/sphere lights.

    Unreal/Isaac environments authored in centimeters often carry ``scale=0.01``
    with very high ``inputs:intensity`` (e.g. ``400000``) tuned for Omniverse RTX
    tone-mapping; Motrix/Bevy imports the meter-scaled geometry while preserving raw
    lumens, blowing out floors and walls.
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    scaled = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if prim.GetTypeName() not in ("RectLight", "SphereLight", "DiskLight"):
            continue
        xf = cache.GetLocalToWorldTransform(prim)
        rot = xf.ExtractRotationMatrix()
        avg_scale = sum(float(rot.GetRow(i).GetLength()) for i in range(3)) / 3.0
        if avg_scale >= 0.1 or avg_scale <= 1e-6:
            continue
        inp = prim.GetAttribute("inputs:intensity")
        if not inp:
            continue
        val = inp.Get()
        if val is None or float(val) <= 10000.0:
            continue
        factor = max(0.15, min(1.0, avg_scale * 15.0))
        inp.Set(float(val) * factor)
        scaled += 1
    if scaled:
        print(f"light: normalized intensity on {scaled} scaled USD light(s)")
    return scaled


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

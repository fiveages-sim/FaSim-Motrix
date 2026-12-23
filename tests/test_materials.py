"""Material conversion, shader normalization, and MDL asset dependency tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fasim_motrix.assets import _mdl_texture_deps, dep_to_cache_url
from fasim_motrix.materials import (
    apply_preview_surface_transparency,
    clamp_shader_colors,
    convert_gltf_materials,
    ensure_material_binding_api,
    fix_physics_only_material_bindings,
    normalize_omnisurface_shaders,
    reduce_shadow_acne,
)


def test_clamp_shader_colors(tmp_path: Path) -> None:
    path = _write_stage(
        tmp_path,
        """
        def Material "LED"
        {
            def Shader "Principled_BSDF"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:emissiveColor = (1.96, 1.92, 1.8)
                float inputs:emissive_intensity = 5000
                token inputs:sourceColorSpace = "srgb"
            }
        }
        """,
    )
    stage = Usd.Stage.Open(str(path))
    assert clamp_shader_colors(stage) == 1
    color = stage.GetPrimAtPath("/Looks/LED/Principled_BSDF").GetAttribute(
        "inputs:emissiveColor"
    ).Get()
    assert [float(c) for c in color] == [1.0, 1.0, 1.0]
    intensity = stage.GetPrimAtPath("/Looks/LED/Principled_BSDF").GetAttribute(
        "inputs:emissive_intensity"
    ).Get()
    assert float(intensity) == 5000.0


def _write_stage(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "mats.usda"
    path.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "Looks"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Scope "Looks"\n{\n'
        f"{body}"
        "}\n"
    )
    return path


def _bind_mdl_shader(stage: Usd.Stage, mat_path: str, mdl_asset: str, sub_id: str) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.GetPrim().CreateAttribute("info:implementationSource", Sdf.ValueTypeNames.Token).Set("sourceAsset")
    shader.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(mdl_asset))
    shader.GetPrim().CreateAttribute("info:mdl:sourceAsset:subIdentifier", Sdf.ValueTypeNames.Token).Set(sub_id)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return mat


def test_mirror_roughness_zero_is_preserved(tmp_path: Path):
    path = _write_stage(
        tmp_path,
        """
    def Material "mirror_silver"
    {
        def Shader "mirror_silver"
        {
            token info:implementationSource = "sourceAsset"
            asset info:mdl:sourceAsset = @./materials/pbr.mdl@
            token info:mdl:sourceAsset:subIdentifier = "gltf_material"
            color3f inputs:base_color_factor = (0.7, 0.7, 0.7)
            float inputs:metallic_factor = 1
            float inputs:roughness_factor = 0
            float inputs:base_alpha = 1
            float inputs:emissive_strength = 10000
            token outputs:out
        }
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert convert_gltf_materials(stage) == 1
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Looks/mirror_silver/mirror_silver"))
    assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
    assert shader.GetInput("metallic").Get() == 1.0
    assert shader.GetInput("roughness").Get() == 0.0


def test_emissive_gltf_becomes_omnipbr(tmp_path: Path):
    path = _write_stage(
        tmp_path,
        """
    def Material "green_light"
    {
        def Shader "green_light"
        {
            token info:implementationSource = "sourceAsset"
            asset info:mdl:sourceAsset = @./materials/pbr.mdl@
            token info:mdl:sourceAsset:subIdentifier = "gltf_material"
            color3f inputs:base_color_factor = (0.14, 0.8, 0)
            color3f inputs:emissive_factor = (0.002677495, 1, 0.00028911492)
            float inputs:emissive_strength = 2749.7717
            float inputs:metallic_factor = 0
            float inputs:roughness_factor = 1
            float inputs:base_alpha = 1
            token outputs:out
        }
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert convert_gltf_materials(stage) == 1
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Looks/green_light/green_light"))
    assert shader.GetIdAttr().Get() == "OmniPBR"
    assert shader.GetInput("enable_emission").Get() is True
    assert abs(shader.GetInput("emissive_intensity").Get() - 2749.7717) < 1e-3
    color = shader.GetInput("emissive_color").Get()
    assert abs(color[1] - 1.0) < 1e-6


def test_emissive_strength_alone_does_not_enable_emission(tmp_path: Path):
    path = _write_stage(
        tmp_path,
        """
    def Material "plastic"
    {
        def Shader "plastic"
        {
            token info:implementationSource = "sourceAsset"
            asset info:mdl:sourceAsset = @./materials/pbr.mdl@
            token info:mdl:sourceAsset:subIdentifier = "gltf_material"
            color3f inputs:base_color_factor = (0.85, 0.85, 0.85)
            float inputs:emissive_strength = 10000
            float inputs:metallic_factor = 0
            float inputs:roughness_factor = 0.4
            float inputs:base_alpha = 1
            token outputs:out
        }
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert convert_gltf_materials(stage) == 1
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Looks/plastic/plastic"))
    assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
    assert not shader.GetInput("enable_emission")
    assert shader.GetInput("roughness").Get() == pytest.approx(0.4)


def test_fix_physics_only_material_bindings_preserves_cap_subset_and_physics(tmp_path: Path) -> None:
    stage_path = tmp_path / "bottle.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.Xform.Define(stage, "/World")
    bottle = UsdGeom.Xform.Define(stage, "/World/Bottle")
    UsdGeom.Scope.Define(stage, "/World/Bottle/Looks")

    cap_mat = _bind_mdl_shader(stage, "/World/Bottle/Looks/Plastic_Glossy_White_A", "Plastic_Glossy_White_A.mdl", "Plastic_Glossy_White_A")
    body_mat = _bind_mdl_shader(stage, "/World/Bottle/Looks/Natural_Plastic_Translucent_A", "Natural_Plastic_E.mdl", "Natural_Plastic_E")

    phys_mat = UsdShade.Material.Define(stage, "/World/Bottle/PhysicsMaterial")
    UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/World/Bottle/BodyMesh")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    body_subset = UsdGeom.Subset.Define(stage, "/World/Bottle/BodyMesh/M_Body")
    cap_subset = UsdGeom.Subset.Define(stage, "/World/Bottle/BodyMesh/M_Cap")

    # Simulate Isaac/epmty override: PhysicsMaterial bound as all-purpose on Xform & Mesh,
    # while cap subset binds its own glossy white material weakerThanDescendants.
    for node in (bottle.GetPrim(), mesh.GetPrim()):
        UsdShade.MaterialBindingAPI.Apply(node)
        UsdShade.MaterialBindingAPI(node).Bind(phys_mat)
    UsdShade.MaterialBindingAPI.Apply(cap_subset.GetPrim())
    UsdShade.MaterialBindingAPI(cap_subset.GetPrim()).Bind(
        cap_mat,
        bindingStrength=UsdShade.Tokens.weakerThanDescendants,
    )

    fixed = fix_physics_only_material_bindings(stage)
    assert fixed == 2

    mesh_visual, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    body_visual, _ = UsdShade.MaterialBindingAPI(body_subset.GetPrim()).ComputeBoundMaterial()
    cap_visual, _ = UsdShade.MaterialBindingAPI(cap_subset.GetPrim()).ComputeBoundMaterial()
    mesh_phys, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial(materialPurpose="physics")

    assert mesh_visual.GetPath() == body_mat.GetPath()
    assert body_visual.GetPath() == body_mat.GetPath()
    assert cap_visual.GetPath() == cap_mat.GetPath()
    assert mesh_phys.GetPath() == phys_mat.GetPath()


def test_normalize_omnisurface_shaders_converts_natural_plastic_e(tmp_path: Path) -> None:
    import motrixsim.msd as msd

    mdl_file = tmp_path / "Natural_Plastic_E.mdl"
    mdl_file.write_text(
        """mdl 1.6;
import ::OmniSurface::OmniSurface;
export material Natural_Plastic_E() = ::OmniSurface::OmniSurface(
    diffuse_reflection_color: color(0.9f, 0.92f, 0.95f),
    specular_reflection_color: color(1.0f, 1.0f, 1.0f),
    specular_reflection_ior: 2.0f,
    enable_specular_transmission: true,
    specular_transmission_weight: 0.8f,
    specular_reflection_roughness: 0.3f,
    metalness: 0.0f
);
""",
        encoding="utf-8",
    )
    mat_path = tmp_path / "mat.usda"
    stage = Usd.Stage.CreateNew(str(mat_path))
    UsdGeom.Xform.Define(stage, "/World")
    mat = _bind_mdl_shader(stage, "/World/Looks/Natural_Plastic_Translucent_A", str(mdl_file), "Natural_Plastic_E")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)

    converted = normalize_omnisurface_shaders(stage)
    assert converted == 1

    shader_prim = stage.GetPrimAtPath("/World/Looks/Natural_Plastic_Translucent_A/Shader")
    assert shader_prim.GetAttribute("info:id").Get() == "OmniGlass"
    assert not shader_prim.HasProperty("info:mdl:sourceAsset")
    assert not shader_prim.HasProperty("info:mdl:sourceAsset:subIdentifier")
    glass_color = shader_prim.GetAttribute("inputs:glass_color").Get()
    refl_color = shader_prim.GetAttribute("inputs:reflection_color").Get()
    assert abs(glass_color[0] - 0.9) < 1e-5
    assert abs(refl_color[0] - 1.0) < 1e-5
    assert abs(shader_prim.GetAttribute("inputs:frosting_roughness").Get() - 0.3) < 1e-5
    assert abs(shader_prim.GetAttribute("inputs:glass_ior").Get() - 2.0) < 1e-5
    surf_shader, _, _ = mat.ComputeSurfaceSource()
    assert surf_shader and surf_shader.GetPrim().GetPath() == shader_prim.GetPath()

    stage.GetRootLayer().Save()
    world = msd.from_file(str(mat_path))
    converted_mat = next(iter(world.assets.materials.values()))
    assert converted_mat.alpha_mode == msd.AlphaMode.blend()
    assert converted_mat.color[3] < 0.5
    assert converted_mat.both_side is False
    assert abs(converted_mat.roughness - 0.3) < 1e-5


def test_normalize_omnisurface_shaders_converts_opaque_to_omnipbr(tmp_path: Path) -> None:
    mdl_file = tmp_path / "Opaque_Plastic.mdl"
    mdl_file.write_text(
        """mdl 1.6;
import ::OmniSurface::OmniSurface;
export material Opaque_Plastic() = ::OmniSurface::OmniSurface(
    diffuse_reflection_color: color(0.4f, 0.5f, 0.6f),
    enable_specular_transmission: false,
    specular_transmission_weight: 0.0f,
    specular_reflection_roughness: 0.45f,
    metalness: 0.1f
);
""",
        encoding="utf-8",
    )
    stage = Usd.Stage.CreateNew(str(tmp_path / "opaque.usda"))
    mat = _bind_mdl_shader(stage, "/Looks/OpaquePlastic", str(mdl_file), "Opaque_Plastic")

    converted = normalize_omnisurface_shaders(stage)
    assert converted == 1

    shader_prim = stage.GetPrimAtPath("/Looks/OpaquePlastic/Shader")
    assert shader_prim.GetAttribute("info:id").Get() == "OmniPBR"
    assert not shader_prim.HasProperty("info:mdl:sourceAsset")
    assert not shader_prim.HasProperty("info:mdl:sourceAsset:subIdentifier")
    diffuse = shader_prim.GetAttribute("inputs:diffuse_color_constant").Get()
    assert abs(diffuse[0] - 0.4) < 1e-5
    assert abs(shader_prim.GetAttribute("inputs:reflection_roughness_constant").Get() - 0.45) < 1e-5
    assert abs(shader_prim.GetAttribute("inputs:metallic_constant").Get() - 0.1) < 1e-5
    surf_shader, _, _ = mat.ComputeSurfaceSource()
    assert surf_shader and surf_shader.GetPrim().GetPath() == shader_prim.GetPath()


def test_assets_allow_library_mdls_and_extract_mdl_textures(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    usd_local = cache_dir / "Assets/DigitalTwin/Assets/Warehouse/Storage/Bottles/Bottle.usd"
    usd_local.parent.mkdir(parents=True, exist_ok=True)
    host = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"

    assert dep_to_cache_url("OmniPBR.mdl", usd_local, cache_dir, host) is None
    assert dep_to_cache_url("OmniSurface.mdl", usd_local, cache_dir, host) is None
    assert (
        dep_to_cache_url(
            "../../../../Materials/Base/Plastics/Plastic_White_A.mdl",
            usd_local,
            cache_dir,
            host,
        )
        == f"{host}/Assets/DigitalTwin/Materials/Base/Plastics/Plastic_White_A.mdl"
    )

    mdl_file = tmp_path / "Plastic_White_A.mdl"
    mdl_file.write_text(
        'texture_2d("./Textures/T_Plastic_White_A_Albedo.png", ::tex::gamma_srgb)\n'
        'texture_2d("./Textures/T_Plastic_White_A_ORM.png", ::tex::gamma_linear)\n',
        encoding="utf-8",
    )
    assert _mdl_texture_deps(mdl_file) == [
        "./Textures/T_Plastic_White_A_Albedo.png",
        "./Textures/T_Plastic_White_A_ORM.png",
    ]


def test_ensure_material_binding_api_adds_missing_schema_and_is_idempotent() -> None:
    stage = Usd.Stage.CreateInMemory()
    mat = UsdShade.Material.Define(stage, "/Looks/Mat")
    mesh = UsdGeom.Mesh.Define(stage, "/World/TableTop")
    rel = mesh.GetPrim().CreateRelationship("material:binding", custom=False)
    rel.SetTargets([mat.GetPath()])
    phys_mesh = UsdGeom.Mesh.Define(stage, "/World/TableBase")
    phys_rel = phys_mesh.GetPrim().CreateRelationship("material:binding:physics", custom=False)
    phys_rel.SetTargets([mat.GetPath()])

    assert not mesh.GetPrim().HasAPI(UsdShade.MaterialBindingAPI)
    assert not phys_mesh.GetPrim().HasAPI(UsdShade.MaterialBindingAPI)

    assert ensure_material_binding_api(stage) == 2
    assert mesh.GetPrim().HasAPI(UsdShade.MaterialBindingAPI)
    assert phys_mesh.GetPrim().HasAPI(UsdShade.MaterialBindingAPI)
    assert ensure_material_binding_api(stage) == 0


def test_apply_preview_surface_transparency_restores_glass_opacity(tmp_path: Path) -> None:
    import motrixsim.msd as msd

    path = tmp_path / "glass.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    def _preview(path: str, color: tuple[float, float, float], opacity: float) -> None:
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/Principled_BSDF")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    _preview("/World/Glass", (0.96, 0.99, 1.0), 0.18)
    _preview("/World/Paint", (0.2, 0.2, 0.2), 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/GlassBody")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(
        UsdShade.Material(stage.GetPrimAtPath("/World/Glass"))
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreatePointsAttr(
        [(-0.01, -0.01, 0), (0.01, -0.01, 0), (0.01, 0.01, 0), (-0.01, 0.01, 0)]
    )
    stage.GetRootLayer().Save()
    world = msd.from_file(str(path))
    assert apply_preview_surface_transparency(world, stage) == 1
    glass = world.assets.materials[".#/World/Glass/Principled_BSDF"]
    assert glass.alpha_mode.variant == "blend"
    assert glass.color[3] == pytest.approx(0.18)
    assert glass.transmission == pytest.approx(0.82)
    assert glass.ior == pytest.approx(1.47)
    paint = world.assets.materials[".#/World/Paint/Principled_BSDF"]
    assert paint.alpha_mode.variant == "opaque"


def test_reduce_shadow_acne_biases_unbiased_lights_and_disables_ssgi() -> None:
    import motrixsim.msd as msd

    world = msd.World()
    light = msd.Light()
    light.cast_shadows = True
    world.hierarchy.lights = [light]
    ssgi = world.visual.ssgi
    ssgi.active = True
    world.visual.ssgi = ssgi

    assert reduce_shadow_acne(world) == 1
    assert world.hierarchy.lights[0].shadow_depth_bias == pytest.approx(0.005)
    assert world.hierarchy.lights[0].shadow_normal_bias == pytest.approx(1.0)
    assert int(world.visual.dir_shadow_size) >= 2048
    assert world.visual.ssgi.active is False
    assert reduce_shadow_acne(world) == 0

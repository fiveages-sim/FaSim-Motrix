"""Material conversion, shader normalization, and MDL asset dependency tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fasim_motrix.assets import (
    _mdl_texture_deps,
    cache_path_for_url,
    dep_to_cache_url,
    mount_fasim_cloud_assets,
    reference_asset_paths,
    resolve_fasim_rel_url,
)
from fasim_motrix.materials import (
    apply_preview_surface_transparency,
    clamp_shader_colors,
    convert_gltf_materials,
    reduce_shadow_acne,
    ensure_material_binding_api,
    fix_physics_only_material_bindings,
    normalize_omnipbr_shader_ids,
    normalize_omnisurface_shaders,
    normalize_omniue4_shaders,
    normalize_scaled_lights,
)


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


def test_normalize_omnipbr_shader_ids_handles_arbitrary_looks_paths(tmp_path: Path) -> None:
    stage = Usd.Stage.CreateInMemory()
    mat = _bind_mdl_shader(stage, "/World/Props/Bin/Looks/LabelSG", "OmniPBR.mdl", "OmniPBR")
    assert normalize_omnipbr_shader_ids(stage) == 1
    shader = stage.GetPrimAtPath("/World/Props/Bin/Looks/LabelSG/Shader")
    assert shader.GetAttribute("info:id").Get() == "OmniPBR"
    surf_shader, _, _ = mat.ComputeSurfaceSource()
    assert surf_shader and surf_shader.GetPrim().GetPath() == shader.GetPath()


def test_normalize_omniue4_shaders_converts_ue4_variants_and_loads_in_msd(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    import motrixsim.msd as msd

    tex_dir = tmp_path / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    # Write small deterministic PNGs: albedo (blueish), mask (half 0 / half 255),
    # blank mask, ORM (AO=255, Roughness varies 50..200, Metallic=180), normal, RGBA cutout.
    Image.fromarray(np.full((8, 8, 3), [40, 80, 200], dtype=np.uint8)).save(tex_dir / "T_Mix_D.png")
    mask = np.zeros((8, 8, 3), dtype=np.uint8)
    mask[:, 4:, :] = 255
    Image.fromarray(mask).save(tex_dir / "T_Mix_M.png")
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tex_dir / "T_Blank_M.png")
    orm = np.zeros((8, 8, 3), dtype=np.uint8)
    orm[..., 0] = 255
    orm[:4, :, 1] = 40
    orm[4:, :, 1] = 220
    orm[..., 2] = 180
    Image.fromarray(orm).save(tex_dir / "T_Mix_ORM.png")
    Image.fromarray(np.full((8, 8, 3), [128, 128, 255], dtype=np.uint8)).save(tex_dir / "T_Mix_N.png")
    part_mask = np.zeros((8, 8, 4), dtype=np.uint8)
    part_mask[:4, :, 0] = 255
    part_mask[4:, :, 3] = 255
    Image.fromarray(part_mask).save(tex_dir / "T_Part_M.png")
    alpha_mask = np.zeros((8, 8, 3), dtype=np.uint8)
    alpha_mask[:, 4:, :] = 255
    Image.fromarray(alpha_mask).save(tex_dir / "T_Cut_M.png")

    (tmp_path / "MI_ColorMask.mdl").write_text(
        """mdl 1.3;
using .::OmniUe4Base import *;
export material MI_ColorMask(
    float4 MainTiling = float4(1.0, 1.0, 0.0, 1.0),
    uniform texture_2d MainNormalInput = texture_2d("./Textures/T_Mix_N.png", ::tex::gamma_linear),
    float4 ColorAlbedo = float4(0.4, 0.1, 0.0, 1.0),
    uniform texture_2d AlbedoTexture = texture_2d("./Textures/T_Mix_D.png", ::tex::gamma_srgb),
    uniform texture_2d MaskSelection = texture_2d("./Textures/T_Mix_M.png", ::tex::gamma_linear),
    uniform texture_2d MergeMapInput = texture_2d("./Textures/T_Mix_ORM.png", ::tex::gamma_linear),
    float RoughnessMin = 0.1,
    float RoughnessMax = 0.9)
 = let {
    float2 Local0 = (float2(MainTiling.x, MainTiling.y) * float2(0.0, 0.0));
    float4 Local3 = tex::lookup_float4(MaskSelection, Local0, tex::wrap_repeat, tex::wrap_repeat);
    float4 Local2 = tex::lookup_float4(AlbedoTexture, Local0, tex::wrap_repeat, tex::wrap_repeat);
    float3 BaseColor_mdl = math::lerp(float3(ColorAlbedo.x, ColorAlbedo.y, ColorAlbedo.z), float3(Local2.x, Local2.y, Local2.z), float3(Local3.x, Local3.y, Local3.z));
 } in ::OmniUe4Base(base_color: BaseColor_mdl);
""",
        encoding="utf-8",
    )
    (tmp_path / "MI_PartMask.mdl").write_text(
        """mdl 1.3;
using .::OmniUe4Base import *;
export material MI_PartMask(
    float4 Body = float4(0.0, 0.2, 0.4, 1.0),
    float4 Handle = float4(0.1, 0.1, 0.1, 1.0),
    float4 Cap = float4(0.8, 0.8, 0.8, 1.0),
    uniform texture_2d MaskSelection = texture_2d("./Textures/T_Part_M.png", ::tex::gamma_linear),
    uniform texture_2d AlbedoTexture = texture_2d("./Textures/T_Mix_D.png", ::tex::gamma_srgb),
    uniform texture_2d MergeMapInput = texture_2d("./Textures/T_Mix_ORM.png", ::tex::gamma_linear))
 = let {
    float3 BaseColor_mdl = float3(Body.x, Handle.x, Cap.x);
 } in ::OmniUe4Base(base_color: BaseColor_mdl);
""",
        encoding="utf-8",
    )
    (tmp_path / "M_Cutout.mdl").write_text(
        """mdl 1.3;
using .::OmniUe4Base import *;
export material M_Cutout(
    uniform texture_2d AlbedoTexture = texture_2d("./Textures/T_Mix_D.png", ::tex::gamma_srgb),
    uniform texture_2d AlphaSelection = texture_2d("./Textures/T_Cut_M.png", ::tex::gamma_linear))
 = let {
    float4 Local4 = tex::lookup_float4(AlphaSelection, float2(0.0, 0.0), tex::wrap_repeat, tex::wrap_repeat);
    float OpacityMask_mdl = (Local4.x - 0.3333) < 0.0f ? 0.0f : 1.0f;
 } in ::OmniUe4Base(opacity: OpacityMask_mdl);
""",
        encoding="utf-8",
    )
    (tmp_path / "M_Glow.mdl").write_text(
        """mdl 1.3;
using .::OmniUe4Base import *;
export material M_Glow(
    float4 EmissiveColor = float4(0.3, 0.4, 0.5, 1.0),
    float EmissiveStrength = 10.0)
 = let {
    float3 Local0 = (float3(EmissiveColor.x, EmissiveColor.y, EmissiveColor.z) * EmissiveStrength);
 } in ::OmniUe4Base(emissive_color: Local0);
""",
        encoding="utf-8",
    )

    usda_path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")

    for i, (name, mdl, overrides) in enumerate(
        [
            ("MatMix", "MI_ColorMask.mdl", {"MainTiling": (Sdf.ValueTypeNames.Float4, (2.0, 3.0, 0.0, 1.0))}),
            ("MatBlank", "MI_ColorMask.mdl", {"MaskSelection": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(tex_dir / "T_Blank_M.png")))}),
            ("MatPart", "MI_PartMask.mdl", {}),
            ("MatCut", "M_Cutout.mdl", {}),
            ("MatGlow", "M_Glow.mdl", {}),
        ]
    ):
        cube = UsdGeom.Cube.Define(stage, f"/World/Cube_{i}")
        mat = _bind_mdl_shader(stage, f"/World/Looks/{name}", str(tmp_path / mdl), mdl.removesuffix(".mdl"))
        sh = UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}/Shader"))
        for k, (ty, val) in overrides.items():
            sh.CreateInput(k, ty).Set(val)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    cache_dir = tmp_path / "mat_cache"
    assert normalize_omniue4_shaders(stage, cache_dir=cache_dir) == 5

    sh_mix = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/MatMix/Shader"))
    assert sh_mix.GetIdAttr().Get() == "OmniPBR"
    assert tuple(sh_mix.GetInput("texture_scale").Get()) == pytest.approx((2.0, 3.0))
    sh_blank = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/MatBlank/Shader"))
    assert not sh_blank.GetInput("diffuse_texture")
    assert tuple(sh_blank.GetInput("diffuse_color_constant").Get()) == pytest.approx((0.4, 0.1, 0.0))

    stage.GetRootLayer().Save()
    world = msd.from_file(str(usda_path))
    mats = {k.rsplit("/", 2)[-2]: m for k, m in world.assets.materials.items()}
    assert mats["MatMix"].layers
    assert mats["MatPart"].layers
    assert mats["MatCut"].alpha_mode == msd.AlphaMode.mask(0.3333)
    assert mats["MatGlow"].emissive_intensity == pytest.approx(10.0)


def test_normalize_scaled_lights_reduces_cm_scaled_area_light(tmp_path: Path) -> None:
    from pxr import UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, "/World/Lamp")
    xf.AddScaleOp().Set((0.01, 0.01, 0.01))
    rect = UsdLux.RectLight.Define(stage, "/World/Lamp/RectLight")
    rect.CreateIntensityAttr().Set(400000.0)
    unscaled = UsdLux.RectLight.Define(stage, "/World/SunRect")
    unscaled.CreateIntensityAttr().Set(400000.0)

    assert normalize_scaled_lights(stage) == 1
    assert rect.GetIntensityAttr().Get() == pytest.approx(60000.0)
    assert unscaled.GetIntensityAttr().Get() == pytest.approx(400000.0)


def test_assets_resolve_http_deps_mdl_imports_and_remote_refs(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache"
    usd_local = cache_dir / "Assets/Isaac/6.2/Isaac/Props/test.usd"
    usd_local.parent.mkdir(parents=True, exist_ok=True)
    host = "https://assets.simready.cn"

    assert (
        dep_to_cache_url(
            "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/a.png",
            usd_local,
            cache_dir,
            host,
        )
        == "https://assets.simready.cn/Assets/a.png"
    )

    mdl_file = tmp_path / "Child.mdl"
    mdl_file.write_text(
        "using .::OmniUe4Base import *;\n"
        "using .::SharedHelper import *;\n"
        'texture_2d("./Textures/a.png", ::tex::gamma_srgb)\n',
        encoding="utf-8",
    )
    assert _mdl_texture_deps(mdl_file) == ["./Textures/a.png", "./SharedHelper.mdl"]

    local_ref_target = tmp_path / "downloaded.usd"
    local_ref_target.write_text("#usda 1.0\n", encoding="utf-8")
    monkeypatch.setenv("MOTRIX_ISAAC_ASSET_CACHE", str(cache_dir))
    monkeypatch.setattr(
        "fasim_motrix.assets.download_isaac_asset_tree",
        lambda url, cdir: local_ref_target,
    )

    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(stage, "/World/Prop").GetPrim()
    prim.GetReferences().AddReference("https://assets.simready.cn/Assets/Prop.usd")
    assert reference_asset_paths(prim) == ["https://assets.simready.cn/Assets/Prop.usd"]
    stats = mount_fasim_cloud_assets(stage)
    assert stats["https_rewritten"] == 1
    assert reference_asset_paths(prim) == [local_ref_target.as_posix()]


def test_resolve_fasim_rel_url_prefers_local_cache_before_http(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache"
    rel = "Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
    expected_url = "https://assets.simready.cn/Assets/Isaac/6.2/" + rel
    local_file = cache_path_for_url(expected_url, cache_dir)
    local_file.parent.mkdir(parents=True, exist_ok=True)
    local_file.write_text("#usda 1.0\n", encoding="utf-8")

    def _fail_http(*_args, **_kwargs):
        raise AssertionError("http_exists should not be called when cached file exists")

    monkeypatch.setattr("fasim_motrix.assets.http_exists", _fail_http)
    assert resolve_fasim_rel_url(rel, [], cache_dir=cache_dir) == expected_url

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

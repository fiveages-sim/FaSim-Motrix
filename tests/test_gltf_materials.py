"""gltf_material → UsdPreviewSurface / OmniPBR conversion."""

from __future__ import annotations

import pytest
from pathlib import Path

from fasim_motrix.materials import convert_gltf_materials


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


def test_mirror_roughness_zero_is_preserved(tmp_path: Path):
    from pxr import Usd, UsdShade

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
    from pxr import Usd, UsdShade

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
    from pxr import Usd, UsdShade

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

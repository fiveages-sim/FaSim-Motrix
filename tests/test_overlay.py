"""Tests for USD variant overlay generation on direct and nested robot prims."""

from __future__ import annotations

from pathlib import Path

from pxr import Usd

from fasim_motrix.overlay import write_variant_overlay


def _write_robot_usd(path: Path) -> None:
    path.write_text(
        """#usda 1.0
(
    defaultPrim = "FiveAges_W2"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "FiveAges_W2" (
    variants = {
        string Visual = "default"
    }
    prepend variantSets = ["Physics", "Visual"]
)
{
    variantSet "Physics" = {
        "none" {
        }
        "physx" {
            def Xform "PhysxTag" {}
        }
    }
    variantSet "Visual" = {
        "default" {}
        "anigon" {
            def Xform "AnigonTag" {}
        }
    }
}
""",
        encoding="utf-8",
    )


def test_overlay_direct_robot_prim(tmp_path: Path) -> None:
    robot = tmp_path / "robot.usda"
    _write_robot_usd(robot)

    scene = tmp_path / "direct_scene.usda"
    scene.write_text(
        f"""#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{{
    def "FiveAges_W2" (
        prepend payload = @{robot.as_posix()}@
        variants = {{
            string Visual = "anigon"
        }}
    )
    {{
    }}
}}
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    overlay = write_variant_overlay(
        scene,
        variants={"Physics": "physx"},
        robot_prim_name="FiveAges_W2",
        env_mode=True,
        work_dir=out_dir,
    )
    text = overlay.read_text(encoding="utf-8")
    assert '    over "FiveAges_W2" (' in text
    assert 'over "robot"' not in text

    stage = Usd.Stage.Open(str(overlay))
    prim = stage.GetPrimAtPath("/World/FiveAges_W2")
    assert prim.GetVariantSet("Physics").GetVariantSelection() == "physx"
    assert prim.GetVariantSet("Visual").GetVariantSelection() == "anigon"
    assert stage.GetPrimAtPath("/World/FiveAges_W2/PhysxTag").IsValid()
    assert stage.GetPrimAtPath("/World/FiveAges_W2/AnigonTag").IsValid()


def test_overlay_nested_robot_prim_via_payload(tmp_path: Path) -> None:
    robot = tmp_path / "robot.usda"
    _write_robot_usd(robot)

    mount_wrapper = tmp_path / "robot_v2.usda"
    mount_wrapper.write_text(
        f"""#usda 1.0
(
    defaultPrim = "robot"
)

def Xform "robot"
{{
    def "FiveAges_W2" (
        prepend payload = @{robot.as_posix()}@
        variants = {{
            string Visual = "anigon"
        }}
    )
    {{
    }}
}}
""",
        encoding="utf-8",
    )

    scene = tmp_path / "nested_scene.usda"
    scene.write_text(
        f"""#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{{
    def "robot" (
        prepend payload = @{mount_wrapper.as_posix()}@
    )
    {{
        over "FiveAges_W2" (
            variants = {{
                string Visual = "anigon"
            }}
        )
        {{
        }}
    }}
}}
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    overlay = write_variant_overlay(
        scene,
        variants={"Physics": "physx"},
        robot_prim_name="FiveAges_W2",
        env_mode=True,
        work_dir=out_dir,
    )
    text = overlay.read_text(encoding="utf-8")
    assert '    over "robot"\n    {\n        over "FiveAges_W2" (' in text

    stage = Usd.Stage.Open(str(overlay))
    prim = stage.GetPrimAtPath("/World/robot/FiveAges_W2")
    assert prim.GetVariantSet("Physics").GetVariantSelection() == "physx"
    assert prim.GetVariantSet("Visual").GetVariantSelection() == "anigon"
    assert stage.GetPrimAtPath("/World/robot/FiveAges_W2/PhysxTag").IsValid()
    assert stage.GetPrimAtPath("/World/robot/FiveAges_W2/AnigonTag").IsValid()


def test_overlay_tie_breaks_variant_owner_and_shallowest(tmp_path: Path) -> None:
    robot = tmp_path / "robot.usda"
    _write_robot_usd(robot)

    # Decoy at /World/a/FiveAges_W2 has no Physics variant; real one is deeper at /World/b/c/FiveAges_W2
    scene = tmp_path / "variant_owner.usda"
    scene.write_text(
        f"""#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{{
    def Xform "a"
    {{
        def Xform "FiveAges_W2" {{}}
    }}
    def Xform "b"
    {{
        def Xform "c"
        {{
            def "FiveAges_W2" (
                prepend payload = @{robot.as_posix()}@
            )
            {{
            }}
        }}
    }}
}}
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    overlay = write_variant_overlay(
        scene,
        variants={"Physics": "physx"},
        robot_prim_name="FiveAges_W2",
        env_mode=True,
        work_dir=out_dir,
    )
    text = overlay.read_text(encoding="utf-8")
    assert '    over "b"\n    {\n        over "c"\n        {\n            over "FiveAges_W2" (' in text

    # When multiple candidates own the variant set, prefer the shallowest path.
    scene_shallow = tmp_path / "shallowest.usda"
    scene_shallow.write_text(
        f"""#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{{
    def Xform "deep"
    {{
        def Xform "nest"
        {{
            def "FiveAges_W2" (
                prepend payload = @{robot.as_posix()}@
            )
            {{
            }}
        }}
    }}
    def Xform "mid"
    {{
        def "FiveAges_W2" (
            prepend payload = @{robot.as_posix()}@
        )
        {{
        }}
    }}
}}
""",
        encoding="utf-8",
    )

    out_dir_shallow = tmp_path / "out_shallow"
    out_dir_shallow.mkdir()
    overlay_shallow = write_variant_overlay(
        scene_shallow,
        variants={"Physics": "physx"},
        robot_prim_name="FiveAges_W2",
        env_mode=True,
        work_dir=out_dir_shallow,
    )
    text_shallow = overlay_shallow.read_text(encoding="utf-8")
    assert '    over "mid"\n    {\n        over "FiveAges_W2" (' in text_shallow


def test_overlay_fallback_when_robot_prim_missing(tmp_path: Path) -> None:
    scene = tmp_path / "empty_scene.usda"
    scene.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
)

def Xform "World"
{
}
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    overlay = write_variant_overlay(
        scene,
        variants={"Physics": "physx"},
        robot_prim_name="FiveAges_W2",
        env_mode=True,
        work_dir=out_dir,
    )
    text = overlay.read_text(encoding="utf-8")
    assert '    over "FiveAges_W2" (' in text

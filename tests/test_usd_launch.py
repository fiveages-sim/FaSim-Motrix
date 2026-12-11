from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from fasim_motrix.cli import _build_run_parser
from fasim_motrix.nav2 import build_nav2_launch_argv
from fasim_motrix.registry import load_all_profiles, load_profile
from fasim_motrix.ros2 import infer_ee_type_from_model
from fasim_motrix.session import resolve_usd_path
from fasim_motrix.usd_launch import (
    UsdNavigationConfig,
    infer_robot_profile_key_from_usd,
    is_world_env_usd,
    normalize_ee_type_key,
    read_usd_navigation_config,
    read_usd_ros2_control_config,
)

_TARGET_PROJECT_USD = Path(
    "/home/fiveages/libraries/FaSim-Isaac/environment/fa-project-usd"
    "/Fiveages/2026-11 Standard Moving Boxes/env/W2/default.usda"
)


@dataclass
class _DummyModel:
    joint_names: list[str]
    actuator_names: list[str]


def test_normalize_ee_type_key() -> None:
    assert normalize_ee_type_key("RG75") == "rg75"
    assert normalize_ee_type_key("AG2F90-C") == "AG2F90-C"
    assert normalize_ee_type_key("robotiq85") == "robotiq85"
    assert normalize_ee_type_key("None") == ""
    assert normalize_ee_type_key("") == ""


def test_synthetic_world_usd_launch_and_nav_configs(tmp_path: Path) -> None:
    map_yaml = tmp_path / "map" / "map.yaml"
    map_yaml.parent.mkdir(parents=True)
    map_yaml.write_text("image: map.pgm\nresolution: 0.05\n", encoding="utf-8")

    robot_layer = tmp_path / "robot.usda"
    robot_layer.write_text(
        """#usda 1.0
(
    defaultPrim = "FiveAges_W2"
)
def Xform "FiveAges_W2" (
    variants = {
        string EE = "RG75"
    }
    prepend variantSets = "EE"
)
{
    variantSet "EE" = {
        "RG75" {}
    }
    def "ROS2ControlLaunch" {
        custom string inputs:robot = "robot"
        custom string inputs:mode = "full_body"
        custom bool inputs:enableGripper = true
        custom bool inputs:enableArmsTargetManager = true
        custom string inputs:infoFile = "mobile_base_tcp"
    }
}
""",
        encoding="utf-8",
    )

    scene_usd = tmp_path / "scene.usda"
    scene_usd.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
)
def Xform "World" {
    def Xform "FiveAges_W2" (
        prepend payload = @./robot.usda@
    ) {}
    def "NavigationLaunch" {
        custom bool inputs:enabled = true
        custom asset inputs:map = @./map/map.yaml@
        custom string inputs:nav2Profile = "map_only"
        custom bool inputs:useRviz = false
        custom bool inputs:useSimTime = true
    }
}
""",
        encoding="utf-8",
    )

    assert is_world_env_usd(scene_usd) is True
    assert is_world_env_usd(robot_layer) is False

    profiles = load_all_profiles()
    assert infer_robot_profile_key_from_usd(scene_usd, profiles) == "fiveages_w2"

    ctrl = read_usd_ros2_control_config(scene_usd, robot_prim_name="FiveAges_W2")
    assert ctrl.robot == "fiveages_w2"
    assert ctrl.ee_type == "rg75"
    assert ctrl.mode == "full_body"
    assert ctrl.enable_gripper is True
    assert ctrl.enable_atm is True
    assert ctrl.info_file == "mobile_base_tcp"

    nav = read_usd_navigation_config(scene_usd, robot_prim_name="FiveAges_W2")
    assert nav.enabled is True
    assert nav.nav2_profile == "map_only"
    assert nav.map_path == str(map_yaml.resolve())
    assert nav.use_sim_time is True
    assert nav.use_rviz is False

    argv = build_nav2_launch_argv(nav, robot_stem="fiveages_w2")
    assert argv[:4] == ["ros2", "launch", "robot_common_launch", "navigation_isaac_gt.launch.py"]
    assert "robot:=fiveages_w2" in argv
    assert f"map:={map_yaml.resolve()}" in argv
    assert "nav2_profile:=map_only" in argv
    assert "use_sim_time:=true" in argv
    assert "use_rviz:=false" in argv


@pytest.mark.skipif(not _TARGET_PROJECT_USD.is_file(), reason="FaSim-Isaac target project not present")
def test_target_moving_boxes_usd_discovery() -> None:
    assert is_world_env_usd(_TARGET_PROJECT_USD) is True
    profiles = load_all_profiles()
    assert infer_robot_profile_key_from_usd(_TARGET_PROJECT_USD, profiles) == "fiveages_w2"

    ctrl = read_usd_ros2_control_config(_TARGET_PROJECT_USD, robot_prim_name="FiveAges_W2")
    assert ctrl.ee_type == "rg75"
    assert ctrl.mode == "full_body"
    assert ctrl.enable_gripper is True
    assert ctrl.enable_atm is True

    nav = read_usd_navigation_config(_TARGET_PROJECT_USD, robot_prim_name="FiveAges_W2")
    assert nav.enabled is True
    assert nav.nav2_profile == "map_only"
    assert nav.map_path.endswith("2026-11 Standard Moving Boxes/map/default/map.yaml")
    assert Path(nav.map_path).is_file()


def test_infer_ee_type_from_model_prefers_rg75(monkeypatch: pytest.MonkeyPatch) -> None:
    import fasim_motrix.ros2 as ros2_mod

    monkeypatch.setattr(ros2_mod, "_infer_ee_type_from_registry", lambda _model: "")
    # RG75 contains 'gripper_joint' in some variants; rg75 must win before ag2f90/gripper_joint.
    model = _DummyModel(
        joint_names=["/World/FiveAges_W2/Left_RG75/gripper_joint_rg75"],
        actuator_names=["/World/FiveAges_W2/Left_RG75/rg75_actuator"],
    )
    assert infer_ee_type_from_model(model) == "rg75"


def test_explicit_usd_overrides_profile_default_env(tmp_path: Path) -> None:
    scene_usd = tmp_path / "custom_scene.usda"
    scene_usd.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n', encoding="utf-8")

    profile = load_profile("fiveages_w2")
    args = _build_run_parser(profile).parse_args(["--usd", str(scene_usd)])
    resolved, env_mode = resolve_usd_path(profile, args)
    assert resolved == scene_usd.resolve()
    assert env_mode is True


def test_scene_needs_infinite_ground_detects_inactive_lowercase_collision_plane(
    tmp_path: Path,
) -> None:
    from fasim_motrix.ground import scene_needs_infinite_ground

    usd = tmp_path / "warehouse.usda"
    usd.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
)
def Xform "World" {
    def Xform "GroundPlane" {
        def Plane "collisionPlane" (
            active = false
        ) {}
    }
}
""",
        encoding="utf-8",
    )
    assert scene_needs_infinite_ground(usd) is True


def test_infer_agibot_g2_profile_not_hijacked_by_robot_variant(tmp_path: Path) -> None:
    g2_layer = tmp_path / "G2.usda"
    g2_layer.write_text(
        """#usda 1.0
(
    defaultPrim = "G2"
)
def Xform "G2" (
    variants = {
        string Robot = "robot"
    }
    prepend variantSets = "Robot"
)
{
    variantSet "Robot" = {
        "robot" {}
    }
}
""",
        encoding="utf-8",
    )
    scene_usd = tmp_path / "scene_g2.usda"
    scene_usd.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
)
def Xform "World" {
    def "G2" (
        prepend payload = @./G2.usda@
        variants = {
            string Robot = "robot"
        }
    ) {}
}
""",
        encoding="utf-8",
    )
    profiles = load_all_profiles()
    assert infer_robot_profile_key_from_usd(scene_usd, profiles) == "agibot_g2"



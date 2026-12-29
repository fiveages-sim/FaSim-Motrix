"""Unit tests for Motrix gripper actuator normalization and finger contact tuning."""

from __future__ import annotations

import motrixsim.msd as msd
import pytest

from pathlib import Path

from fasim_motrix.collisions import tune_gripper_finger_contacts
from fasim_motrix.joints import normalize_gripper_actuators
from fasim_motrix.profile import apply_scene_profile_overlay, profile_from_dict
from fasim_motrix.spec import RobotSpec


def _make_actuator(
    joint_path: str,
    *,
    kp: float,
    kv: float,
    ctrl_upper: float,
    ctrl_lower: float = 0.0,
) -> msd.Actuator:
    act = msd.Actuator()
    act.name = f"{joint_path}_actuator"
    act.target = msd.ActuatorTarget.joint(joint_path)
    param = msd.PositionParam()
    param.kp = kp
    param.damping_value = kv
    param.damping_type = msd.DampingType.Kv
    param.implicit_stiffness = True
    act.actuator_type = msd.ActuatorType.position(param)
    act.ctrlrange = msd.Range(ctrl_lower, ctrl_upper)
    return act


def test_normalize_gripper_actuators_caps_linear_gripper_only() -> None:
    world = msd.World()
    left_grip = _make_actuator(
        "/World/W2/Left_Arm/RG75/joints/left_gripper_joint",
        kp=60000.0,
        kv=6000.0,
        ctrl_upper=0.038372,
    )
    mujoco_grip = _make_actuator(
        "/World/W2/Right_Arm/RG75/joints/right_gripper_joint",
        kp=100.0,
        kv=10.0,
        ctrl_upper=0.038372,
    )
    rotary_arm = _make_actuator(
        "/World/W2/Left_Arm/joints/left_joint1",
        kp=60000.0,
        kv=6000.0,
        ctrl_lower=-3.14,
        ctrl_upper=3.14,
    )
    world.actuators = [left_grip, mujoco_grip, rotary_arm]

    # Disabled when knobs are None/<=0
    assert normalize_gripper_actuators(world, max_kp=None, max_kv=None) == 0

    changed = normalize_gripper_actuators(world, max_kp=8000.0, max_kv=150.0)
    assert changed == 1

    p_left = world.actuators[0].actuator_type.value
    assert p_left.kp == pytest.approx(8000.0)
    assert p_left.damping_value == pytest.approx(150.0)
    assert p_left.implicit_stiffness is True

    p_mj = world.actuators[1].actuator_type.value
    assert p_mj.kp == pytest.approx(100.0)
    assert p_mj.damping_value == pytest.approx(10.0)

    p_arm = world.actuators[2].actuator_type.value
    assert p_arm.kp == pytest.approx(60000.0)
    assert p_arm.damping_value == pytest.approx(6000.0)


def test_tune_gripper_finger_contacts_updates_finger_pads_only() -> None:
    xml = """
    <mujoco>
      <worldbody>
        <body name="/World/W2/Right_Arm/link7/tcp/RG75/left_finger" pos="0 0 0.2">
          <geom name="pad_left_col" type="box" size="0.01 0.01 0.01" friction="1.0 0.005 0.0001"/>
          <geom name="pad_left_vis" type="box" size="0.01 0.01 0.01" contype="0" conaffinity="0" friction="1.0 0.005 0.0001"/>
        </body>
        <body name="/World/crates/crate_blue_04" pos="0 0 0.5">
          <freejoint name="crate_free"/>
          <inertial pos="0 0 0" mass="10.0" diaginertia="0.1 0.1 0.1"/>
          <geom name="WallPosX" type="box" size="0.1 0.1 0.1" friction="0.6 0.003 0.00006"/>
        </body>
      </worldbody>
    </mujoco>
    """
    world = msd.from_str(xml, "mjcf")

    patched = tune_gripper_finger_contacts(
        world,
        stiffness=25000.0,
        damping=300.0,
        max_sliding_friction=0.65,
        priority=1,
    )
    assert patched == 1

    finger_col, finger_vis = world.hierarchy.bodies[0].link.geoms
    crate_wall = world.hierarchy.bodies[1].link.geoms[0]

    assert finger_col.priority == 1
    assert finger_col.physics_material.friction[0] == pytest.approx(0.65)
    assert finger_col.physics_material.contact_model.variant == "impedance"
    assert finger_col.physics_material.contact_model.value.spring.k == pytest.approx(25000.0)
    assert finger_col.physics_material.contact_model.value.spring.d == pytest.approx(300.0)

    # Visual-only finger geom and non-finger crate geom are untouched
    assert finger_vis.priority == 0
    assert finger_vis.physics_material.friction[0] == pytest.approx(1.0)
    assert crate_wall.priority == 0
    assert crate_wall.physics_material.friction[0] == pytest.approx(0.6)


def test_profile_contact_and_gripper_sections_override_spec_defaults() -> None:
    defaults = RobotSpec()
    plain = profile_from_dict({"key": "plain"}).to_spec(Path("/tmp"))
    assert plain.contact_stiffness == defaults.contact_stiffness
    assert plain.gripper_max_kp == defaults.gripper_max_kp
    assert plain.gripper_max_friction == defaults.gripper_max_friction

    spec = profile_from_dict(
        {
            "key": "tuned",
            "contact": {"stiffness": 25000, "damping": 300},
            "gripper": {"max_kp": 60000, "max_kv": 1500, "max_friction": 0.8},
            "mimic": {"spring_stiffness": 1.0e5},
        }
    ).to_spec(Path("/tmp"))
    assert spec.contact_stiffness == pytest.approx(25000.0)
    assert spec.contact_damping == pytest.approx(300.0)
    assert spec.gripper_max_kp == pytest.approx(60000.0)
    assert spec.gripper_max_kv == pytest.approx(1500.0)
    assert spec.gripper_max_friction == pytest.approx(0.8)
    assert spec.gripper_contact_stiffness == defaults.gripper_contact_stiffness
    assert spec.mimic_spring_stiffness == pytest.approx(1.0e5)
    assert spec.mimic_spring_damping == defaults.mimic_spring_damping


def test_scene_overlay_overrides_only_the_opened_w2_scene(tmp_path: Path) -> None:
    scene = tmp_path / "project" / "env" / "scene.usda"
    scene.parent.mkdir(parents=True)
    scene.write_text("#usda 1.0\n", encoding="utf-8")
    (tmp_path / "project" / "motrix_profile.yaml").write_text(
        "contact:\n  stiffness: 25000\n  damping: 300\n"
        "gripper:\n  max_kp: 60000\n  max_kv: 1500\n  max_friction: 0.8\n",
        encoding="utf-8",
    )
    base = profile_from_dict({"key": "fiveages_w2"})
    tuned = apply_scene_profile_overlay(base, scene).to_spec(Path("/tmp"))
    assert tuned.contact_stiffness == pytest.approx(25000.0)
    assert tuned.contact_damping == pytest.approx(300.0)
    assert tuned.gripper_max_kp == pytest.approx(60000.0)
    assert tuned.gripper_max_kv == pytest.approx(1500.0)
    assert tuned.gripper_max_friction == pytest.approx(0.8)

    other = profile_from_dict({"key": "fiveages_w2"})
    untouched = apply_scene_profile_overlay(other, tmp_path / "elsewhere" / "scene.usda")
    assert untouched.contact_stiffness is None
    assert untouched.gripper_max_kp is None

    other_robot = apply_scene_profile_overlay(profile_from_dict({"key": "unitree_g1d"}), scene)
    assert other_robot.contact_stiffness is None

"""Chassis pose / mecanum helpers (no ROS / Motrix required)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fasim_motrix.chassis import (
    _slew,
    _yaw_deg_from_quat_wxyz,
    apply_isaac_mecanum_wheels,
    build_mecanum_jacobian,
    chassis_config_from_dict,
    footprint_pose_from_base,
    read_isaac_mecanum_wheels_from_usd,
    _yaw_from_quat_xyzw,
)


def test_footprint_offset_identity_quat():
    base = np.array([1.0, 2.0, 0.3])
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    pos, q = footprint_pose_from_base(base, quat, (0.0, 0.0, -0.028166))
    assert np.allclose(pos, [1.0, 2.0, 0.3 - 0.028166])
    assert np.allclose(q, quat)


def test_yaw_from_quat():
    q = np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    assert abs(_yaw_from_quat_xyzw(q) - math.pi / 2) < 1e-6


def test_chassis_config_mecanum_defaults():
    cfg = chassis_config_from_dict({"enabled": True, "mecanum": True})
    assert cfg.mecanum is True
    assert cfg.virtual_omni is False
    assert cfg.wheel_radius == 0.1


def test_slew_respects_max_delta():
    assert _slew(0.0, 1.0, 0.2) == 0.2
    assert _slew(0.0, -1.0, 0.2) == -0.2
    assert _slew(0.5, 0.55, 0.2) == 0.55


def test_galbot_mecanum_forward_command_symmetric():
    """+vx should spin diagonal omni wheels with opposing signs (45° mounts)."""
    J = build_mecanum_jacobian(
        wheel_positions=(
            (0.176493, 0.176493, 0.071834),
            (-0.176493, 0.176493, 0.071834),
            (-0.176493, -0.176493, 0.071834),
            (0.176493, -0.176493, 0.071834),
        ),
        wheel_yaws_deg=(-135.0, -45.0, 45.0, 135.0),
        mecanum_angles_deg=(90.0, 90.0, 90.0, 90.0),
        wheel_radius=0.1,
    )
    assert J.shape == (4, 3)
    w = J @ np.array([0.2, 0.0, 0.0])
    # Pure +vx: wheels 1&2 same, 3&4 opposite (45° corner omni layout).
    assert abs(w[0] - w[1]) < 1e-6
    assert abs(w[2] - w[3]) < 1e-6
    assert abs(w[0] + w[2]) < 1e-6
    assert np.linalg.norm(w) > 1e-3


def test_galbot_mecanum_spin_in_place():
    J = build_mecanum_jacobian(
        wheel_positions=(
            (0.176493, 0.176493, 0.071834),
            (-0.176493, 0.176493, 0.071834),
            (-0.176493, -0.176493, 0.071834),
            (0.176493, -0.176493, 0.071834),
        ),
        wheel_yaws_deg=(-135.0, -45.0, 45.0, 135.0),
        mecanum_angles_deg=(90.0, 90.0, 90.0, 90.0),
        wheel_radius=0.1,
    )
    w = J @ np.array([0.0, 0.0, 0.5])
    assert np.linalg.norm(w) > 1e-3


def test_yaw_deg_from_galbot_wheel_quat():
    # physics.usda wheel1_joint localRot0
    assert abs(_yaw_deg_from_quat_wxyz(0.38268343, 0.0, 0.0, -0.9238795) + 135.0) < 1e-3


def test_apply_isaac_mecanum_wheels_overrides_config():
    from fasim_motrix.chassis import IsaacMecanumWheels

    cfg = chassis_config_from_dict({"enabled": True, "mecanum": True})
    wheels = IsaacMecanumWheels(
        joint_names=("wheelA_joint", "wheelB_joint"),
        positions=((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
        yaws_deg=(0.0, 180.0),
        mecanum_angles_deg=(45.0, 45.0),
        radii=(0.05, 0.06),
    )
    out = apply_isaac_mecanum_wheels(cfg, wheels)
    assert out.wheel_joint_suffixes == ("wheelA_joint", "wheelB_joint")
    assert out.wheel_radii == (0.05, 0.06)
    assert out.mecanum_angles_deg == (45.0, 45.0)


def test_read_isaac_mecanum_from_physics_usda():
    physics = (
        Path("/home/fiveages/libraries/FaSim-Isaac")
        / "robots/humanoid/Galbot/G1/components/Chassis/payloads/Physics/physics.usda"
    )
    if not physics.is_file():
        pytest.skip("FaSim-Isaac physics.usda not available")
    wheels = read_isaac_mecanum_wheels_from_usd(physics)
    assert len(wheels.joint_names) == 4
    assert wheels.joint_names == (
        "wheel1_joint",
        "wheel2_joint",
        "wheel3_joint",
        "wheel4_joint",
    )
    assert all(abs(a - 90.0) < 1e-6 for a in wheels.mecanum_angles_deg)
    assert all(abs(r - 0.1) < 1e-6 for r in wheels.radii)
    assert abs(wheels.yaws_deg[0] + 135.0) < 1e-2
    assert abs(wheels.yaws_deg[1] + 45.0) < 1e-2
    assert abs(wheels.yaws_deg[2] - 45.0) < 1e-2
    assert abs(wheels.yaws_deg[3] - 135.0) < 1e-2
    J = build_mecanum_jacobian(
        wheel_positions=wheels.positions,
        wheel_yaws_deg=wheels.yaws_deg,
        mecanum_angles_deg=wheels.mecanum_angles_deg,
        wheel_radius=wheels.radii,
        wheel_axis=wheels.wheel_axis,
        up_axis=wheels.up_axis,
    )
    w = J @ np.array([0.2, 0.0, 0.0])
    assert abs(w[0] - w[1]) < 1e-6
    assert abs(w[2] - w[3]) < 1e-6

"""Chassis pose / mecanum helpers (no ROS / Motrix required)."""

from __future__ import annotations

import math
import os
import socket
import subprocess
from pathlib import Path

import numpy as np

from fasim_motrix.chassis import (
    ChassisHostHandle,
    _slew,
    _yaw_deg_from_quat_wxyz,
    apply_isaac_mecanum_wheels,
    build_mecanum_jacobian,
    chassis_config_from_dict,
    footprint_pose_from_base,
    world_twist_to_body_twist,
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


def test_chassis_host_handle_close_and_take(tmp_path: Path):
    sock_path = tmp_path / "a.sock"
    err_path = tmp_path / "a.sock.err"
    err_path.write_text("err", encoding="utf-8")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(sock_path))
    sock.listen(1)
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)

    handle = ChassisHostHandle(
        sock_path=str(sock_path),
        err_path=str(err_path),
        listen=sock,
        proc=proc,
    )
    # take() transfers ownership so close() becomes a no-op.
    taken_sock, taken_err, taken_listen, taken_proc = handle.take()
    handle.close()
    assert taken_proc.poll() is None
    assert Path(taken_sock).exists()
    assert Path(taken_err).exists()

    # Re-wrapping in a fresh handle and calling close() terminates proc and unlinks files.
    reowned = ChassisHostHandle(
        sock_path=taken_sock,
        err_path=taken_err,
        listen=taken_listen,
        proc=taken_proc,
    )
    reowned.close()
    assert taken_proc.poll() is not None
    assert not sock_path.exists()
    assert not err_path.exists()
    assert os.fspath(sock_path) == taken_sock


def _quat_z(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)], dtype=np.float64)


def test_world_twist_to_body_twist_rotations_and_lever_arm():
    # yaw = 0: world and body coincide
    q0 = _quat_z(0.0)
    lb, ab = world_twist_to_body_twist(q0, q0, (0.0, 0.0, 0.0), [0.5, -0.2, 0.0], [0.0, 0.0, 0.4])
    assert np.allclose(lb, [0.5, -0.2, 0.0], atol=1e-6)
    assert np.allclose(ab, [0.0, 0.0, 0.4], atol=1e-6)

    # yaw = +90 deg: moving +Y_world corresponds to +vx_body
    qp = _quat_z(math.pi / 2)
    lb, _ = world_twist_to_body_twist(qp, qp, (0.0, 0.0, 0.0), [0.0, 0.8, 0.0], [0.0, 0.0, 0.0])
    assert np.allclose(lb, [0.8, 0.0, 0.0], atol=1e-6)

    # yaw = -90 deg: facing -Y_world and moving -Y_world -> body_vx > 0
    qn = _quat_z(-math.pi / 2)
    lb, _ = world_twist_to_body_twist(qn, qn, (0.0, 0.0, 0.0), [0.0, -0.6, 0.0], [0.0, 0.0, 0.0])
    assert np.allclose(lb, [0.6, 0.0, 0.0], atol=1e-6)

    # yaw = 180 deg: moving -X_world corresponds to +vx_body
    qpi = _quat_z(math.pi)
    lb, ab_pi = world_twist_to_body_twist(qpi, qpi, (0.0, 0.0, 0.0), [-0.7, 0.1, 0.0], [0.0, 0.0, 0.3])
    assert np.allclose(lb, [0.7, -0.1, 0.0], atol=1e-6)
    assert np.allclose(ab_pi, [0.0, 0.0, 0.3], atol=1e-6)

    # Non-zero offset_xyz lever arm: ang x offset = [0, 0, 2] x [1, 0, 0] = [0, 2, 0]
    lb_off, ab_off = world_twist_to_body_twist(
        q0, q0, (1.0, 0.0, 0.0), [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]
    )
    assert np.allclose(lb_off, [0.0, 2.0, 0.0], atol=1e-6)
    assert np.allclose(ab_off, [0.0, 0.0, 2.0], atol=1e-6)


def test_chassis_config_parses_swerve_hysteresis_and_auto_center():
    cfg = chassis_config_from_dict(
        {
            "enabled": True,
            "swerve": True,
            "swerve_auto_center": False,
            "swerve_flip_hysteresis": 0.15,
            "swerve_steer_rate": 10.0,
        }
    )
    assert cfg.swerve is True
    assert cfg.swerve_auto_center is False
    assert abs(cfg.swerve_flip_hysteresis - 0.15) < 1e-9
    assert abs(cfg.swerve_steer_rate - 10.0) < 1e-9

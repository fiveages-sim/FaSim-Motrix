"""Chassis bridge: Motrix ↔ Isaac-like TF/odom/cmd_vel.

Drive modes:
- ``mecanum`` (default for Galbot): Isaac HolonomicController-style IK → wheel
  joint velocity commands (``set_dof_vel`` + zero motor torque).
- ``virtual_omni``: accel-limited floating-base twist (no wheel IK).

Mecanum geometry prefers Isaac USD attrs (``isaacmecanumwheel:*`` +
``physics:localPos0`` / ``localRot0``), same as ``HolonomicRobotUsdSetup``.
YAML hardcodes are only a fallback when the stage has no such joints.

ROS I/O runs in ``chassis_bridge_host.py`` (system Python + rclpy) over a Unix socket.
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fasim_motrix import log
from fasim_motrix.ros2 import (
    die_with_parent_preexec,
    host_bash,
    resolve_host_ros_env,
    resolve_ros2_setup,
)

# Galbot Golf / Foxtrot OmniChassis fallback (Physics/physics.usda), used only
# when the prepared USD has no isaacmecanumwheel joints.
_GALBOT_WHEEL_POSITIONS = (
    (0.176493, 0.176493, 0.071834),
    (-0.176493, 0.176493, 0.071834),
    (-0.176493, -0.176493, 0.071834),
    (0.176493, -0.176493, 0.071834),
)
_GALBOT_WHEEL_YAWS_DEG = (-135.0, -45.0, 45.0, 135.0)  # about base Z
_GALBOT_MECANUM_ANGLES_DEG = (90.0, 90.0, 90.0, 90.0)  # isaacmecanumwheel:angle
_GALBOT_WHEEL_RADIUS = 0.1
_GALBOT_WHEEL_RADII = (_GALBOT_WHEEL_RADIUS,) * 4
_GALBOT_WHEEL_JOINT_SUFFIXES = (
    "wheel1_joint",
    "wheel2_joint",
    "wheel3_joint",
    "wheel4_joint",
)


@dataclass(frozen=True)
class IsaacMecanumWheels:
    """Geometry scanned from USD (Isaac ``HolonomicRobotUsdSetup`` parity)."""

    joint_names: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]
    yaws_deg: tuple[float, ...]
    mecanum_angles_deg: tuple[float, ...]
    radii: tuple[float, ...]
    wheel_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __bool__(self) -> bool:
        return len(self.joint_names) > 0


@dataclass
class ChassisConfig:
    """Per-robot chassis / TF settings (Isaac Galbot parity defaults)."""

    enabled: bool = False
    base_link_suffix: str = "Chassis/base_link"
    # Optional wheel-IK frame; Isaac DifferentialController targets base_link
    # while ROS odometry publishes base_footprint.
    drive_link_suffix: str = ""
    world_frame: str = "world"
    odom_frame: str = "odom"
    base_frame: str = "base_footprint"
    # base_link → base_footprint in the base frame (Isaac ROS_Odometry).
    footprint_offset_xyz: tuple[float, float, float] = (0.0, 0.0, -0.028166)
    # base_link -> base_footprint fixed rotation (roll, pitch, yaw degrees).
    footprint_offset_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmd_vel_topic: str = "cmd_vel"
    odom_topic: str = "odom"
    # Drive: mecanum > differential > virtual_omni.
    mecanum: bool = False
    differential: bool = False
    swerve: bool = False
    virtual_omni: bool = True
    # Prefer isaacmecanumwheel:* from prepared USD when True (Isaac OmniGraph path).
    mecanum_from_usd: bool = True
    # Differential drive geometry: left/right wheel joint velocities are
    # ``sign * side_sign * (vx ± wz * sep / 2) / radius``.
    wheel_separation: float = 0.4
    # Positive wheel velocity moves the robot forward (+x) for the FaSim G1D/H1
    # wheel axes; flip per robot if the USD axis convention differs.
    wheel_cmd_sign: float = 1.0
    # Convert drive-wheel actuators to Motorix velocity servos at model build
    # (USD only authors force drives; velocity servos are needed for turning).
    wheel_velocity_gain: float = 50.0
    wheel_side_signs: tuple[float, float] = (1.0, 1.0)
    # Use joint axes/link positions in the selected base frame (AIDAL 90°).
    differential_axis_aware: bool = False
    caster_steer_frictionloss: float = 0.0
    max_linear_speed: float = 0.5
    max_angular_speed: float = 0.5
    max_wheel_speed: float = 25.0  # rad/s
    linear_accel: float = 1.2  # m/s^2 slew on body cmd (both modes)
    angular_accel: float = 2.0  # rad/s^2
    cmd_tau: float = 0.12  # s
    yaw_rate_only: bool = True
    wheel_radius: float = _GALBOT_WHEEL_RADIUS
    wheel_radii: tuple[float, ...] = _GALBOT_WHEEL_RADII
    wheel_positions: tuple[tuple[float, float, float], ...] = _GALBOT_WHEEL_POSITIONS
    wheel_yaws_deg: tuple[float, ...] = _GALBOT_WHEEL_YAWS_DEG
    mecanum_angles_deg: tuple[float, ...] = _GALBOT_MECANUM_ANGLES_DEG
    wheel_joint_suffixes: tuple[str, ...] = _GALBOT_WHEEL_JOINT_SUFFIXES
    steer_joint_suffixes: tuple[str, ...] = ()
    swerve_wheel_positions: tuple[tuple[float, float], ...] = ()
    swerve_linear_gain: float = 14.28
    swerve_angular_gain: float = 1.04
    swerve_flip_velocity_scale: float = 0.35
    swerve_steer_rate: float = 2.0  # rad/s steering slew limit
    swerve_wheel_accel: float = 8.0  # rad/s^2 wheel-speed slew
    swerve_steer_limit_deg: float = 90.0
    swerve_max_steer_deg: float = 150.0
    swerve_steer_blend: bool = True
    swerve_auto_center: bool = True
    swerve_center_rate: float = 2.0  # rad/s when cmd_vel is zero
    swerve_flip_hysteresis: float = 0.0  # rad margin before flipping wheel 180 deg
    wheel_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Optional motor torque assist on top of set_dof_vel (usually leave 0).
    wheel_vel_kp: float = 0.0
    # Decimate odom/TF socket publishing (Hz); 0 publishes every physics step.
    state_publish_hz: float = 100.0


def chassis_config_from_dict(raw: dict[str, Any] | None) -> ChassisConfig:
    raw = raw or {}
    offset = raw.get("footprint_offset_xyz")
    if offset is None and raw.get("footprint_offset_z") is not None:
        offset = (0.0, 0.0, float(raw["footprint_offset_z"]))
    if offset is None:
        offset = (0.0, 0.0, -0.028166)

    def _tuples3(key: str, default: tuple) -> tuple[tuple[float, float, float], ...]:
        val = raw.get(key)
        if not val:
            return default
        return tuple((float(p[0]), float(p[1]), float(p[2])) for p in val)

    def _floats(key: str, default: tuple) -> tuple[float, ...]:
        val = raw.get(key)
        if not val:
            return default
        return tuple(float(x) for x in val)

    def _vec3(key: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
        val = raw.get(key)
        if not val:
            return default
        return (float(val[0]), float(val[1]), float(val[2]))

    mecanum = bool(raw.get("mecanum", False))
    differential = bool(raw.get("differential", False))
    swerve = bool(raw.get("swerve", False))
    # If a wheel drive mode is requested and virtual_omni not explicitly set,
    # prefer wheels; virtual_omni stays the fallback.
    if "virtual_omni" in raw:
        virtual_omni = bool(raw.get("virtual_omni"))
    else:
        virtual_omni = not (mecanum or differential or swerve)

    wheel_radius = float(raw.get("wheel_radius", _GALBOT_WHEEL_RADIUS))
    if "wheel_radii" in raw and raw.get("wheel_radii"):
        wheel_radii = tuple(float(x) for x in raw["wheel_radii"])
    else:
        n = len(raw.get("wheel_positions") or _GALBOT_WHEEL_POSITIONS)
        wheel_radii = (wheel_radius,) * max(1, n)

    return ChassisConfig(
        enabled=bool(raw.get("enabled", False)),
        base_link_suffix=str(raw.get("base_link_suffix") or "Chassis/base_link"),
        world_frame=str(raw.get("world_frame") or "world"),
        odom_frame=str(raw.get("odom_frame") or "odom"),
        base_frame=str(raw.get("base_frame") or "base_footprint"),
        footprint_offset_xyz=(float(offset[0]), float(offset[1]), float(offset[2])),
        footprint_offset_rpy=_vec3("footprint_offset_rpy", (0.0, 0.0, 0.0)),
        cmd_vel_topic=str(raw.get("cmd_vel_topic") or "cmd_vel"),
        odom_topic=str(raw.get("odom_topic") or "odom"),
        mecanum=mecanum,
        differential=differential,
        swerve=swerve,
        virtual_omni=virtual_omni,
        mecanum_from_usd=bool(raw.get("mecanum_from_usd", True)),
        max_linear_speed=float(raw.get("max_linear_speed", 0.5)),
        max_angular_speed=float(raw.get("max_angular_speed", 0.5)),
        max_wheel_speed=float(raw.get("max_wheel_speed", 25.0)),
        linear_accel=float(raw.get("linear_accel", 1.2)),
        angular_accel=float(raw.get("angular_accel", 2.0)),
        cmd_tau=float(raw.get("cmd_tau", 0.12)),
        yaw_rate_only=bool(raw.get("yaw_rate_only", True)),
        wheel_radius=wheel_radius,
        wheel_radii=wheel_radii,
        wheel_positions=_tuples3("wheel_positions", _GALBOT_WHEEL_POSITIONS),
        wheel_yaws_deg=_floats("wheel_yaws_deg", _GALBOT_WHEEL_YAWS_DEG),
        mecanum_angles_deg=_floats("mecanum_angles_deg", _GALBOT_MECANUM_ANGLES_DEG),
        wheel_joint_suffixes=tuple(
            str(s) for s in (raw.get("wheel_joint_suffixes") or _GALBOT_WHEEL_JOINT_SUFFIXES)
        ),
        steer_joint_suffixes=tuple(
            str(s) for s in (raw.get("steer_joint_suffixes") or ())
        ),
        swerve_wheel_positions=tuple(
            (float(p[0]), float(p[1]))
            for p in (raw.get("swerve_wheel_positions") or ())
        ),
        swerve_linear_gain=float(raw.get("swerve_linear_gain", 14.28)),
        swerve_angular_gain=float(raw.get("swerve_angular_gain", 1.04)),
        swerve_flip_velocity_scale=float(
            raw.get("swerve_flip_velocity_scale", 0.35)
        ),
        swerve_steer_rate=float(raw.get("swerve_steer_rate", 2.0)),
        swerve_wheel_accel=float(raw.get("swerve_wheel_accel", 8.0)),
        swerve_steer_limit_deg=float(raw.get("swerve_steer_limit_deg", 90.0)),
        swerve_max_steer_deg=float(raw.get("swerve_max_steer_deg", 150.0)),
        swerve_steer_blend=bool(raw.get("swerve_steer_blend", True)),
        swerve_auto_center=bool(raw.get("swerve_auto_center", True)),
        swerve_center_rate=float(raw.get("swerve_center_rate", 2.0)),
        swerve_flip_hysteresis=float(raw.get("swerve_flip_hysteresis", 0.0)),
        wheel_axis=_vec3("wheel_axis", (1.0, 0.0, 0.0)),
        up_axis=_vec3("up_axis", (0.0, 0.0, 1.0)),
        wheel_vel_kp=float(raw.get("wheel_vel_kp", 0.0)),
        wheel_separation=float(raw.get("wheel_separation", 0.4)),
        wheel_cmd_sign=float(raw.get("wheel_cmd_sign", 1.0)),
        wheel_side_signs=(
            float((raw.get("wheel_side_signs") or [1.0, 1.0])[0]),
            float((raw.get("wheel_side_signs") or [1.0, 1.0])[1]),
        ),
        differential_axis_aware=bool(raw.get("differential_axis_aware", False)),
        caster_steer_frictionloss=float(
            raw.get("caster_steer_frictionloss", 0.0)
        ),
        wheel_velocity_gain=float(raw.get("wheel_velocity_gain", 50.0)),
        state_publish_hz=float(raw.get("state_publish_hz", 100.0)),
    )


def _yaw_deg_from_quat_wxyz(w: float, x: float, y: float, z: float) -> float:
    """XYZ-euler yaw in degrees (Isaac ``quat_to_euler_xyz`` yaw)."""
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _axis_token_to_vec(token: str | None) -> tuple[float, float, float]:
    axis = {
        "X": (1.0, 0.0, 0.0),
        "Y": (0.0, 1.0, 0.0),
        "Z": (0.0, 0.0, 1.0),
    }
    return axis.get((token or "X").upper(), (1.0, 0.0, 0.0))


def _iter_isaac_mecanum_joint_prims(stage):
    """Yield composed prims that author ``isaacmecanumwheel:angle``."""
    from pxr import Usd

    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        attr = prim.GetAttribute("isaacmecanumwheel:angle")
        if attr and attr.Get() is not None:
            yield prim


def _iter_isaac_mecanum_joint_specs(layer):
    """Yield Sdf prim specs with ``isaacmecanumwheel:angle`` (overlay fragments).

    Physics payload layers often use ``over`` parents, so composed
    ``Usd.PrimRange`` is empty when the fragment is opened alone — walk the
    Sdf layer instead (same attrs Isaac's HolonomicRobotUsdSetup reads).
    """
    from pxr import Sdf

    def walk(prim_spec) -> Any:
        if "isaacmecanumwheel:angle" in prim_spec.properties:
            yield prim_spec
        for child in prim_spec.nameChildren.values():
            yield from walk(child)

    yield from walk(layer.pseudoRoot)


def _quat_wxyz_from_sdf(value) -> tuple[float, float, float, float]:
    """Normalize Gf.Quat* / sequence to wxyz."""
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        imag = value.GetImaginary()
        return (float(value.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
    # USD often authors quat as (w, x, y, z)
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def read_isaac_mecanum_wheels_from_usd(usd_path: Path | str) -> IsaacMecanumWheels:
    """Scan USD for ``isaacmecanumwheel:*`` joints (Isaac UsdSetup parity).

    Uses joint-local ``physics:localPos0`` / ``localRot0`` relative to body0
    (base), which matches Isaac's body-relative vectors when ``comPrim`` is
    ``base_link`` and the chassis pose is identity.
    """
    from pxr import Sdf, Usd, UsdGeom

    path = Path(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"chassis: failed to open USD for mecanum scan: {path}")

    names: list[str] = []
    positions: list[tuple[float, float, float]] = []
    yaws: list[float] = []
    angles: list[float] = []
    radii: list[float] = []
    wheel_axis = (1.0, 0.0, 0.0)

    joints = list(_iter_isaac_mecanum_joint_prims(stage))
    if joints:
        for prim in joints:
            names.append(prim.GetName())
            angles.append(float(prim.GetAttribute("isaacmecanumwheel:angle").Get()))
            rad_attr = prim.GetAttribute("isaacmecanumwheel:radius")
            radii.append(
                float(rad_attr.Get())
                if rad_attr and rad_attr.Get() is not None
                else _GALBOT_WHEEL_RADIUS
            )
            pos_attr = prim.GetAttribute("physics:localPos0")
            pos = pos_attr.Get() if pos_attr else None
            if pos is None:
                positions.append((0.0, 0.0, 0.0))
            else:
                positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
            rot_attr = prim.GetAttribute("physics:localRot0")
            rot = rot_attr.Get() if rot_attr else None
            if rot is None:
                yaws.append(0.0)
            else:
                w, x, y, z = _quat_wxyz_from_sdf(rot)
                yaws.append(_yaw_deg_from_quat_wxyz(w, x, y, z))
        axis_attr = joints[-1].GetAttribute("physics:axis")
        wheel_axis = _axis_token_to_vec(axis_attr.Get() if axis_attr else "X")
    else:
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            layer = stage.GetRootLayer()
        specs = list(_iter_isaac_mecanum_joint_specs(layer))
        for spec in specs:
            names.append(spec.name)
            angle_attr = spec.properties.get("isaacmecanumwheel:angle")
            angles.append(float(angle_attr.default) if angle_attr is not None else 90.0)
            rad_attr = spec.properties.get("isaacmecanumwheel:radius")
            radii.append(
                float(rad_attr.default)
                if rad_attr is not None and rad_attr.default is not None
                else _GALBOT_WHEEL_RADIUS
            )
            pos_attr = spec.properties.get("physics:localPos0")
            pos = pos_attr.default if pos_attr is not None else None
            if pos is None:
                positions.append((0.0, 0.0, 0.0))
            else:
                positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
            rot_attr = spec.properties.get("physics:localRot0")
            rot = rot_attr.default if rot_attr is not None else None
            if rot is None:
                yaws.append(0.0)
            else:
                w, x, y, z = _quat_wxyz_from_sdf(rot)
                yaws.append(_yaw_deg_from_quat_wxyz(w, x, y, z))
        if specs:
            axis_attr = specs[-1].properties.get("physics:axis")
            token = axis_attr.default if axis_attr is not None else "X"
            wheel_axis = _axis_token_to_vec(str(token) if token is not None else "X")

    if not names:
        return IsaacMecanumWheels(
            joint_names=(),
            positions=(),
            yaws_deg=(),
            mecanum_angles_deg=(),
            radii=(),
        )

    up_token = UsdGeom.GetStageUpAxis(stage)
    # Overlay fragments may not compose metadata; fall back to layer upAxis.
    if not up_token:
        up_token = stage.GetRootLayer().HasInfo("upAxis") and stage.GetRootLayer().GetInfo("upAxis") or "Z"
    up_axis = _axis_token_to_vec(str(up_token))

    return IsaacMecanumWheels(
        joint_names=tuple(names),
        positions=tuple(positions),
        yaws_deg=tuple(yaws),
        mecanum_angles_deg=tuple(angles),
        radii=tuple(radii),
        wheel_axis=wheel_axis,
        up_axis=up_axis,
    )


def apply_isaac_mecanum_wheels(config: ChassisConfig, wheels: IsaacMecanumWheels) -> ChassisConfig:
    """Overlay USD-scanned mecanum geometry onto a chassis config."""
    if not wheels:
        return config
    return replace(
        config,
        wheel_joint_suffixes=wheels.joint_names,
        wheel_positions=wheels.positions,
        wheel_yaws_deg=wheels.yaws_deg,
        mecanum_angles_deg=wheels.mecanum_angles_deg,
        wheel_radii=wheels.radii,
        wheel_radius=float(wheels.radii[0]),
        wheel_axis=wheels.wheel_axis,
        up_axis=wheels.up_axis,
    )


def _slew(current: float, target: float, max_delta: float) -> float:
    if max_delta <= 0.0:
        return target
    err = target - current
    if abs(err) <= max_delta:
        return target
    return current + math.copysign(max_delta, err)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = (float(x) for x in a)
    bx, by, bz, bw = (float(x) for x in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_rotate(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(c) for c in q_xyzw]
    qv = np.array([x, y, z], dtype=np.float64)
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (w * uv + uuv)


def _yaw_from_quat_xyzw(q_xyzw: np.ndarray) -> float:
    x, y, z, w = [float(c) for c in q_xyzw]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_rpy_deg(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = (math.radians(float(v)) for v in rpy)
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )


def footprint_pose_from_base(
    base_xyz: np.ndarray,
    base_quat_xyzw: np.ndarray,
    offset_xyz: tuple[float, float, float],
    offset_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    offset = np.asarray(offset_xyz, dtype=np.float64)
    pos = np.asarray(base_xyz, dtype=np.float64) + _quat_rotate(base_quat_xyzw, offset)
    q = _quat_mul(base_quat_xyzw, _quat_from_rpy_deg(offset_rpy))
    return pos, q


def world_twist_to_body_twist(
    base_quat_xyzw: np.ndarray,
    foot_quat_xyzw: np.ndarray,
    offset_xyz: tuple[float, float, float],
    lin_world: np.ndarray,
    ang_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert world-frame base_link linear/angular velocity into child_frame_id (body) twist."""
    lin_w = np.asarray(lin_world, dtype=np.float64).reshape(3)
    ang_w = np.asarray(ang_world, dtype=np.float64).reshape(3)
    off = np.asarray(offset_xyz, dtype=np.float64).reshape(3)
    if np.any(off != 0.0):
        offset_w = _quat_rotate(base_quat_xyzw, off)
        lin_foot_w = lin_w + np.cross(ang_w, offset_w)
    else:
        lin_foot_w = lin_w
    fq = np.asarray(foot_quat_xyzw, dtype=np.float64).reshape(4)
    inv_foot_q = np.array([-fq[0], -fq[1], -fq[2], fq[3]], dtype=np.float64)
    return _quat_rotate(inv_foot_q, lin_foot_w), _quat_rotate(inv_foot_q, ang_w)


def build_mecanum_jacobian(
    *,
    wheel_positions: tuple[tuple[float, float, float], ...],
    wheel_yaws_deg: tuple[float, ...],
    mecanum_angles_deg: tuple[float, ...],
    wheel_radius: float | Sequence[float],
    wheel_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Isaac HolonomicController map: ``wheel_w = J @ [vx, vy, wz]`` (body frame).

    ``mecanum_angles_deg`` is β (isaacmecanumwheel:angle); γ = β − 90°,
    ``ai = Rot(up, γ) di``, ``φ̇ = ai·(vc + ω×r) / (ρ cos γ)``.
    """
    up = np.asarray(up_axis, dtype=np.float64)
    up = up / max(1e-9, np.linalg.norm(up))
    wa = np.asarray(wheel_axis, dtype=np.float64)
    rows: list[np.ndarray] = []
    n = len(wheel_positions)
    if not (len(wheel_yaws_deg) == n == len(mecanum_angles_deg)):
        raise ValueError("wheel_positions / yaws / mecanum_angles length mismatch")
    radii = np.asarray(wheel_radius, dtype=np.float64).reshape(-1)
    if radii.size == 1:
        radii = np.full(n, float(radii[0]), dtype=np.float64)
    elif radii.size != n:
        raise ValueError("wheel_radius length must be 1 or match wheel count")
    for pos, yaw_deg, beta_deg, rho in zip(
        wheel_positions, wheel_yaws_deg, mecanum_angles_deg, radii
    ):
        r = np.asarray(pos, dtype=np.float64)
        yaw = math.radians(float(yaw_deg))
        c, s = math.cos(yaw), math.sin(yaw)
        # R_z(yaw) * wheel_axis
        si = np.array([c * wa[0] - s * wa[1], s * wa[0] + c * wa[1], wa[2]], dtype=np.float64)
        sn = np.linalg.norm(si)
        si = si / sn if sn > 1e-9 else np.array([1.0, 0.0, 0.0])
        di = np.cross(si, up)
        dn = np.linalg.norm(di)
        di = di / dn if dn > 1e-9 else np.array([1.0, 0.0, 0.0])
        gamma = math.radians(float(beta_deg) - 90.0)
        cg, sg = math.cos(gamma), math.sin(gamma)
        ai = np.array(
            [cg * di[0] - sg * di[1], sg * di[0] + cg * di[1], di[2]], dtype=np.float64
        )
        denom = float(rho) * max(1e-6, abs(math.cos(gamma)))
        # ai·vc + ai·(ωzẑ × r) = aix vx + aiy vy + (aiy rx − aix ry) wz
        rows.append(
            np.array(
                [ai[0] / denom, ai[1] / denom, (ai[1] * r[0] - ai[0] * r[1]) / denom],
                dtype=np.float64,
            )
        )
    return np.stack(rows, axis=0)


def resolve_base_link(model, suffix: str):
    suffix = (suffix or "base_link").strip()
    names = list(model.link_names)
    exact = [n for n in names if n.endswith(suffix) or n.endswith("/" + suffix.lstrip("/"))]
    if len(exact) == 1:
        return model.get_link(exact[0])
    if len(exact) > 1:
        chassis = [n for n in exact if "Chassis" in n or "chassis" in n]
        pick = chassis[0] if len(chassis) == 1 else exact[0]
        print(f"chassis: ambiguous base_link matches {exact}; using {pick}")
        return model.get_link(pick)
    bare = [n for n in names if n == suffix or n.endswith("/" + Path(suffix).name)]
    if len(bare) == 1:
        return model.get_link(bare[0])
    raise RuntimeError(
        f"chassis: no link matching suffix {suffix!r}; "
        f"candidates={[n for n in names if 'base' in n.lower()][:12]}"
    )


def resolve_floating_base(model, base_link):
    body = base_link.body
    fb = getattr(body, "floatingbase", None)
    if fb is not None:
        return fb
    fbs = list(getattr(model, "floating_bases", []) or [])
    if len(fbs) == 1:
        return fbs[0]
    return None


def resolve_joints(model, suffixes: tuple[str, ...]):
    names = list(model.joint_names)
    out = []
    for suffix in suffixes:
        hits = [n for n in names if n.endswith(suffix) or n.endswith("/" + suffix)]
        if len(hits) != 1:
            raise RuntimeError(f"chassis: expected one joint for {suffix!r}, got {hits}")
        out.append(model.get_joint(hits[0]))
    return out


def resolve_wheel_actuators(model, suffixes: tuple[str, ...]):
    joint_names = list(model.joint_names)
    actuator_names = list(model.actuator_names)
    joints = []
    actuators = []
    for suffix in suffixes:
        jhits = [n for n in joint_names if n.endswith(suffix) or n.endswith("/" + suffix)]
        if len(jhits) != 1:
            raise RuntimeError(f"chassis: expected one joint for {suffix!r}, got {jhits}")
        jname = jhits[0]
        joint = model.get_joint(jname)
        ahits = [
            n
            for n in actuator_names
            if n == jname + "_actuator"
            or n.endswith("/" + suffix + "_actuator")
            or n.endswith(suffix + "_actuator")
        ]
        if not ahits:
            # Fallback: unique actuator whose target is this joint.
            ahits = [n for n in actuator_names if suffix in n and "passive" not in n]
        if len(ahits) != 1:
            raise RuntimeError(
                f"chassis: expected one actuator for {suffix!r}, got {ahits}"
            )
        joints.append(joint)
        actuators.append(model.get_actuator(ahits[0]))
    return joints, actuators


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, 15)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _unlink_silent(path: str) -> None:
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


@dataclass
class ChassisHostHandle:
    """Prestarted ``chassis_bridge_host.py`` subprocess + bound listening socket."""

    sock_path: str = ""
    err_path: str = ""
    listen: socket.socket | None = None
    proc: subprocess.Popen | None = None

    def take(self) -> tuple[str, str, socket.socket, subprocess.Popen]:
        if self.listen is None or self.proc is None:
            raise RuntimeError("chassis: prestarted host already consumed or closed")
        out = (self.sock_path, self.err_path, self.listen, self.proc)
        self.sock_path = ""
        self.err_path = ""
        self.listen = None
        self.proc = None
        return out

    def close(self) -> None:
        if self.listen is not None:
            try:
                self.listen.close()
            except OSError:
                pass
            self.listen = None
        _stop_proc(self.proc)
        self.proc = None
        _unlink_silent(self.sock_path)
        self.sock_path = ""
        _unlink_silent(self.err_path)
        self.err_path = ""


def prestart_chassis_host(
    config: ChassisConfig,
    *,
    setup_bash: Path | None = None,
    namespace: str = "",
) -> ChassisHostHandle:
    """Bind Unix socket and spawn ``chassis_bridge_host.py`` in the background."""
    resolved_setup = setup_bash or resolve_ros2_setup("")
    ns = (namespace or "").strip().strip("/")
    fd, path = tempfile.mkstemp(prefix="fasim_chassis_", suffix=".sock")
    os.close(fd)
    os.unlink(path)
    err_path = path + ".err"
    listen: socket.socket | None = None
    proc: subprocess.Popen | None = None
    try:
        listen = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listen.bind(path)
        listen.listen(1)
        listen.settimeout(15.0)

        host_py = Path(__file__).resolve().with_name("chassis_bridge_host.py")
        args = [
            "/usr/bin/python3",
            str(host_py),
            "--socket",
            path,
            "--world-frame",
            config.world_frame,
            "--odom-frame",
            config.odom_frame,
            "--base-frame",
            config.base_frame,
            "--cmd-vel-topic",
            config.cmd_vel_topic,
            "--odom-topic",
            config.odom_topic,
        ]
        if ns:
            args.extend(["--namespace", ns])
        args.extend(["--ros-args", "-p", "use_sim_time:=true"])
        err_f = open(err_path, "w", encoding="utf-8")
        try:
            try:
                ros_env = resolve_host_ros_env(resolved_setup)
                proc = subprocess.Popen(
                    args,
                    env=ros_env,
                    stdout=subprocess.DEVNULL,
                    stderr=err_f,
                    start_new_session=True,
                    preexec_fn=die_with_parent_preexec(),
                )
            except Exception:
                inner = "exec " + subprocess.list2cmdline(args)
                cmd = host_bash(resolved_setup, inner)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=err_f,
                    start_new_session=True,
                    preexec_fn=die_with_parent_preexec(),
                )
        finally:
            err_f.close()
        return ChassisHostHandle(
            sock_path=path,
            err_path=err_path,
            listen=listen,
            proc=proc,
        )
    except BaseException:
        if listen is not None:
            try:
                listen.close()
            except OSError:
                pass
        _stop_proc(proc)
        _unlink_silent(path)
        _unlink_silent(err_path)
        raise


class ChassisBridge:
    """Sim-side chassis: cmd_vel → drive + stream footprint pose to the ROS host."""

    def __init__(
        self,
        model,
        data,
        config: ChassisConfig,
        *,
        setup_bash: Path | None = None,
        namespace: str = "",
        usd_path: Path | str | None = None,
        log_summary: bool = True,
        prestarted_host: ChassisHostHandle | None = None,
    ):
        self._sock_path = ""
        self._err_path = ""
        self._listen: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        if prestarted_host is not None:
            self._sock_path, self._err_path, self._listen, self._proc = (
                prestarted_host.take()
            )
        try:
            self._init_bridge(
                model,
                data,
                config,
                setup_bash=setup_bash,
                namespace=namespace,
                usd_path=usd_path,
                log_summary=log_summary,
            )
        except BaseException:
            self.close()
            raise

    def _init_bridge(
        self,
        model,
        data,
        config: ChassisConfig,
        *,
        setup_bash: Path | None = None,
        namespace: str = "",
        usd_path: Path | str | None = None,
        log_summary: bool = True,
    ) -> None:
        if config.mecanum and config.mecanum_from_usd and usd_path is not None:
            wheels = read_isaac_mecanum_wheels_from_usd(usd_path)
            if wheels:
                config = apply_isaac_mecanum_wheels(config, wheels)
                print(
                    f"chassis: mecanum from USD ({len(wheels.joint_names)} joints) "
                    f"{list(wheels.joint_names)} radii={list(wheels.radii)} "
                    f"β={list(wheels.mecanum_angles_deg)} "
                    f"yaw_deg={[round(y, 3) for y in wheels.yaws_deg]}"
                )
            else:
                print(
                    f"chassis: mecanum_from_usd=True but no isaacmecanumwheel joints "
                    f"in {usd_path}; using YAML/defaults"
                )
        self.config = config
        self._log_summary = bool(log_summary)
        self.model = model
        self.data = data
        self.namespace = (namespace or "").strip().strip("/")
        self.base_link = resolve_base_link(model, config.base_link_suffix)
        self.drive_link = (
            resolve_base_link(model, config.drive_link_suffix)
            if config.drive_link_suffix
            else self.base_link
        )
        self.floating_base = resolve_floating_base(model, self.base_link)
        if config.virtual_omni and self.floating_base is None:
            raise RuntimeError("chassis: virtual_omni requested but no FloatingBase found")
        self._wheel_joints = []
        self._wheel_actuators = []
        self._steer_joints = []
        self._steer_actuators = []
        self._swerve_wheels = []
        self._swerve_prev_pos = [0.0, 0.0, 0.0, 0.0]
        self._swerve_prev_vel = [0.0, 0.0, 0.0, 0.0]
        self._swerve_prev_cmd_vel = [0.0, 0.0, 0.0, 0.0]
        self._swerve_has_prev = False
        self._mecanum_J: np.ndarray | None = None
        if config.differential:
            self._wheel_joints, self._wheel_actuators = resolve_wheel_actuators(
                model, config.wheel_joint_suffixes
            )
        if config.swerve:
            self._wheel_joints, self._wheel_actuators = resolve_wheel_actuators(
                model, config.wheel_joint_suffixes
            )
            self._steer_joints, self._steer_actuators = resolve_wheel_actuators(
                model, config.steer_joint_suffixes
            )
            if len(self._steer_joints) != len(self._wheel_joints):
                raise RuntimeError(
                    "chassis: swerve needs one steer joint per wheel: "
                    f"{len(self._steer_joints)} vs {len(self._wheel_joints)}"
                )
            self._swerve_wheels = self._build_swerve_wheels()
        elif config.mecanum:
            self._wheel_joints, self._wheel_actuators = resolve_wheel_actuators(
                model, config.wheel_joint_suffixes
            )
            self._mecanum_J = build_mecanum_jacobian(
                wheel_positions=config.wheel_positions,
                wheel_yaws_deg=config.wheel_yaws_deg,
                mecanum_angles_deg=config.mecanum_angles_deg,
                wheel_radius=config.wheel_radii or config.wheel_radius,
                wheel_axis=config.wheel_axis,
                up_axis=config.up_axis,
            )
        self._cmd = np.zeros(3, dtype=np.float64)
        self._cmd_filt = np.zeros(3, dtype=np.float64)
        self._cmd_slew = np.zeros(3, dtype=np.float64)
        self._last_sim_t: float | None = None
        self._last_pub_sim_t: float | None = None
        self._buf = bytearray()
        self._setup_bash = setup_bash or resolve_ros2_setup("")
        self._wheel_geometry = self._build_wheel_geometry()
        self._apply_caster_damping()
        self._start_host()

    def _start_host(self) -> None:
        if self._listen is None or self._proc is None:
            handle = prestart_chassis_host(
                self.config,
                setup_bash=self._setup_bash,
                namespace=self.namespace,
            )
            self._sock_path, self._err_path, self._listen, self._proc = handle.take()
        err_path = self._err_path
        try:
            self._conn, _ = self._listen.accept()
            self._conn.setblocking(False)
        except (socket.timeout, TimeoutError) as exc:
            err = ""
            try:
                err = Path(err_path).read_text(encoding="utf-8", errors="replace") if err_path else ""
            except OSError:
                pass
            self.close()
            raise RuntimeError(
                f"chassis: host node did not connect within timeout.\n{err}"
            ) from exc
        finally:
            if self._listen is not None:
                try:
                    self._listen.close()
                except OSError:
                    pass
                self._listen = None
            _unlink_silent(self._err_path)
            self._err_path = ""
        if self.config.mecanum:
            mode = "mecanum"
        elif self.config.swerve:
            mode = "swerve"
        elif self.config.differential:
            mode = "differential"
        elif self.config.virtual_omni:
            mode = "virtual_omni"
        else:
            mode = "tf_only"
        self.summary = (
            f"{mode} ({len(self._wheel_joints)} wheels, {self.base_link.name} -> "
            f"{self.config.world_frame}/{self.config.odom_frame}/"
            f"{self.config.base_frame}, cmd_vel={self.config.cmd_vel_topic}, "
            f"pid={self._proc.pid if self._proc else '?'})"
        )
        if self._log_summary:
            log.detail("chassis", self.summary)

    def _read_cmds(self) -> None:
        if self._conn is None:
            return
        try:
            while True:
                chunk = self._conn.recv(4096)
                if not chunk:
                    break
                self._buf.extend(chunk)
        except BlockingIOError:
            pass
        except OSError:
            return
        while True:
            nl = self._buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(self._buf[:nl])
            del self._buf[: nl + 1]
            if not line.strip():
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            cmd = msg.get("cmd")
            if cmd is not None and len(cmd) >= 3:
                lim_v = abs(self.config.max_linear_speed)
                lim_w = abs(self.config.max_angular_speed)
                self._cmd[0] = max(-lim_v, min(lim_v, float(cmd[0])))
                self._cmd[1] = max(-lim_v, min(lim_v, float(cmd[1])))
                self._cmd[2] = max(-lim_w, min(lim_w, float(cmd[2])))

    def _send_state(self, sim_t: float, pose7: np.ndarray, twist6: np.ndarray) -> None:
        if self._conn is None:
            return
        payload = {
            "t": float(sim_t),
            "p": [float(x) for x in pose7],
            "v": [float(x) for x in twist6],
        }
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._conn.sendall(data)
        except OSError as exc:
            print(f"chassis: socket send failed: {exc}")

    def _build_wheel_geometry(self):
        if not self._wheel_joints or not self.config.differential_axis_aware:
            return None
        try:
            base_pose = np.asarray(self.base_link.get_pose(self.data), dtype=np.float64).reshape(-1)
            drive_pose = np.asarray(self.drive_link.get_pose(self.data), dtype=np.float64).reshape(-1)
            bq = base_pose[3:7]
            dq = drive_pose[3:7]
            inv_b = np.array([-bq[0], -bq[1], -bq[2], bq[3]], dtype=np.float64)
            self._drive_from_base_q = _quat_mul(
                np.array([-dq[0], -dq[1], -dq[2], dq[3]], dtype=np.float64), bq
            )
            inv_d = np.array([-dq[0], -dq[1], -dq[2], dq[3]], dtype=np.float64)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            geo = []
            for joint in self._wheel_joints:
                link = joint.link
                pose = np.asarray(link.get_pose(self.data), dtype=np.float64).reshape(-1)
                axis = np.asarray(joint.axis, dtype=np.float64).reshape(-1)
                axis_world = _quat_rotate(pose[3:7], axis)
                axis_base = _quat_rotate(inv_d, axis_world)
                d = np.cross(axis_base, up)
                norm = float(np.linalg.norm(d))
                if norm < 1e-9:
                    return None
                d /= norm
                r = _quat_rotate(inv_d, pose[:3] - drive_pose[:3])
                geo.append((d, r))
            return geo
        except Exception as exc:
            print(f"chassis: axis-aware wheel geometry unavailable: {exc}")
            return None

    def _build_swerve_wheels(self):
        drive_pose = np.asarray(self.drive_link.get_pose(self.data), dtype=np.float64).reshape(-1)
        dq = drive_pose[3:7]
        inv_d = np.array([-dq[0], -dq[1], -dq[2], dq[3]], dtype=np.float64)
        configured = list(self.config.swerve_wheel_positions)
        out = []
        for i, (steer, wheel, actuator) in enumerate(
            zip(self._steer_joints, self._wheel_joints, self._wheel_actuators)
        ):
            if i < len(configured):
                r = np.array([configured[i][0], configured[i][1], 0.0])
            else:
                pose = np.asarray(wheel.link.get_pose(self.data), dtype=np.float64).reshape(-1)
                r = _quat_rotate(inv_d, pose[:3] - drive_pose[:3])
            out.append((r, steer, wheel, actuator))
        return out

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def _apply_swerve(self, dt: float) -> None:
        """Isaac ROS_Steering_Controller kinematics (4WS4WD)."""
        vx = float(self._cmd_slew[0])
        vy = float(self._cmd_slew[1])
        omega_cmd = float(self._cmd_slew[2])
        omega = omega_cmd * float(self.config.swerve_angular_gain)
        flip = max(0.0, min(1.0, float(self.config.swerve_flip_velocity_scale)))
        pos = [0.0, 0.0, 0.0, 0.0]
        vel = [0.0, 0.0, 0.0, 0.0]
        for i, (r, steer, wheel, actuator) in enumerate(self._swerve_wheels):
            x_i, y_i = float(r[0]), float(r[1])
            vxi = vx - omega * y_i
            vyi = vy + omega * x_i
            angle = math.atan2(vyi, vxi)
            speed = math.hypot(vxi, vyi)
            if speed < 1e-6:
                pos[i] = self._swerve_prev_pos[i] if self._swerve_has_prev else 0.0
                vel[i] = 0.0
                continue
            a = self._wrap_pi(angle)
            b = self._wrap_pi(angle + math.pi)
            ref = self._swerve_prev_pos[i] if self._swerve_has_prev else 0.0
            da = abs(self._wrap_pi(a - ref))
            db = abs(self._wrap_pi(b - ref))
            hyst = max(0.0, float(self.config.swerve_flip_hysteresis))
            if db < da - hyst:
                pos[i], vel[i] = b, -speed
            else:
                pos[i], vel[i] = a, speed
            # Never park a wheel near +/-180 deg: the Linkhou steering
            # linkage locks there.  (angle-180, -v) is the same motion and
            # keeps the wheel in the usable range.
            max_abs = math.radians(max(0.0, float(self.config.swerve_max_steer_deg)))
            if abs(pos[i]) > max_abs:
                pos[i] = self._wrap_pi(pos[i] + math.pi)
                vel[i] = -vel[i]
            if (
                self._swerve_has_prev
                and abs(self._swerve_prev_vel[i]) > 1e-6
                and abs(vel[i]) > 1e-6
                and self._swerve_prev_vel[i] * vel[i] < 0
                and flip < 1.0
            ):
                vel[i] *= flip
        gain = float(self.config.swerve_linear_gain)
        centering = math.hypot(vx, vy) < 1e-4 and abs(omega_cmd) < 1e-4
        if centering:
            vel = [0.0, 0.0, 0.0, 0.0]
            if self.config.swerve_auto_center:
                pos = [0.0, 0.0, 0.0, 0.0]
            else:
                pos = list(self._swerve_prev_pos) if self._swerve_has_prev else [0.0] * 4
        if centering and self.config.swerve_auto_center:
            # Vehicle is stopped: returning the steering to zero cannot scrub
            # the tires, so let the position actuator center immediately.
            max_step = 0.0
        else:
            max_step = max(0.0, float(self.config.swerve_steer_rate)) * max(
                1e-4, float(dt)
            )
        for i, (_, steer, wheel, actuator) in enumerate(self._swerve_wheels):
            steer_act = self._steer_actuators[i]
            current = float(
                np.asarray(steer.get_dof_pos(self.data), dtype=np.float64).reshape(-1)[0]
            )
            delta = self._wrap_pi(pos[i] - current)
            if max_step > 0.0:
                delta = max(-max_step, min(max_step, delta))
            steer_act.set_ctrl(self.data, current + delta)
            target = vel[i] * gain
            max_dv = max(0.0, float(self.config.swerve_wheel_accel)) * max(
                1e-4, float(dt)
            )
            prev_cmd = self._swerve_prev_cmd_vel[i]
            if max_dv > 0.0:
                target = prev_cmd + max(-max_dv, min(max_dv, target - prev_cmd))
            actuator.set_ctrl(self.data, target)
            self._swerve_prev_cmd_vel[i] = target
        self._swerve_prev_pos = pos
        self._swerve_prev_vel = vel
        self._swerve_has_prev = True

    def _apply_caster_damping(self) -> None:
        val = float(self.config.caster_steer_frictionloss)
        if val <= 0:
            return
        for name in self.model.joint_names:
            short = name.rsplit("/", 1)[-1]
            if "caster" not in short or "steer" not in short:
                continue
            try:
                joint = self.model.get_joint(name)
                joint.set_frictionloss_override(self.data, [val])
            except Exception:
                pass

    def apply_and_publish(self, sim_t: float) -> None:
        self._read_cmds()
        dt = 0.01
        if self._last_sim_t is not None:
            dt = max(1e-4, float(sim_t) - float(self._last_sim_t))
        self._last_sim_t = float(sim_t)
        self._filter_and_slew_cmd(dt)
        if self.config.mecanum and self._mecanum_J is not None:
            self._apply_mecanum()
        elif self.config.swerve:
            self._apply_swerve(dt)
        elif self.config.differential:
            self._apply_differential()
        elif self.config.virtual_omni:
            self._apply_virtual_omni(dt)

        pub_hz = float(getattr(self.config, "state_publish_hz", 0.0))
        sim_t_f = float(sim_t)
        should_publish = (
            pub_hz <= 0.0
            or self._last_pub_sim_t is None
            or sim_t_f < self._last_pub_sim_t
            or (sim_t_f - self._last_pub_sim_t) >= (1.0 / pub_hz) - 1e-6
        )
        if not should_publish:
            return
        self._last_pub_sim_t = sim_t_f

        pose = np.asarray(self.base_link.get_pose(self.data), dtype=np.float64)
        foot_xyz, foot_q = footprint_pose_from_base(
            pose[:3],
            pose[3:7],
            self.config.footprint_offset_xyz,
            self.config.footprint_offset_rpy,
        )
        lin = np.asarray(self.base_link.get_linear_velocity(self.data), dtype=np.float64)
        ang = np.asarray(self.base_link.get_angular_velocity(self.data), dtype=np.float64)
        lin_body, ang_body = world_twist_to_body_twist(
            pose[3:7],
            foot_q,
            self.config.footprint_offset_xyz,
            lin[:3],
            ang[:3],
        )
        self._send_state(
            sim_t_f,
            np.concatenate([foot_xyz, foot_q]),
            np.concatenate([lin_body, ang_body]),
        )

    def _filter_and_slew_cmd(self, dt: float) -> None:
        tau = max(0.0, float(self.config.cmd_tau))
        if tau <= 1e-6:
            self._cmd_filt[:] = self._cmd
        else:
            alpha = 1.0 - math.exp(-dt / tau)
            self._cmd_filt += alpha * (self._cmd - self._cmd_filt)
        dv = max(0.0, float(self.config.linear_accel)) * dt
        dw = max(0.0, float(self.config.angular_accel)) * dt
        self._cmd_slew[0] = _slew(float(self._cmd_slew[0]), float(self._cmd_filt[0]), dv)
        self._cmd_slew[1] = _slew(float(self._cmd_slew[1]), float(self._cmd_filt[1]), dv)
        self._cmd_slew[2] = _slew(float(self._cmd_slew[2]), float(self._cmd_filt[2]), dw)

    def _apply_differential(self) -> None:
        """Diff-drive IK: [vx, wz] → left/right wheel angular velocity."""
        radius = float(self.config.wheel_radius)
        if radius <= 1e-9:
            radius = 0.1
        half = float(self.config.wheel_separation) * 0.5
        vx, vy, wz = (float(x) for x in self._cmd_slew[:3])
        if getattr(self, "_drive_from_base_q", None) is not None:
            v_drive = _quat_rotate(
                self._drive_from_base_q, np.array([vx, vy, 0.0], dtype=np.float64)
            )
            vx, vy = float(v_drive[0]), float(v_drive[1])
        sign = float(self.config.wheel_cmd_sign)
        side = self.config.wheel_side_signs
        if self._wheel_geometry is not None:
            targets = []
            for i, (d, r) in enumerate(self._wheel_geometry):
                v_cx = vx - wz * float(r[1])
                v_cy = vy + wz * float(r[0])
                w_des = (v_cx * float(d[0]) + v_cy * float(d[1])) / radius
                targets.append(sign * float(side[i]) * w_des)
        else:
            v_left = vx - wz * half
            v_right = vx + wz * half
            targets = [
                sign * float(side[0]) * v_left / radius,
                sign * float(side[1]) * v_right / radius,
            ]
        lim = abs(float(self.config.max_wheel_speed))
        kp = float(self.config.wheel_vel_kp)
        for w_des, joint, actuator in zip(targets, self._wheel_joints, self._wheel_actuators):
            if lim > 0:
                w_des = max(-lim, min(lim, w_des))
            # Drive-wheel actuators are Motorix velocity servos (converted at
            # build_model from the USD force drives); ctrl = target wheel rad/s.
            actuator.set_ctrl(self.data, w_des)

    def _apply_mecanum(self) -> None:
        assert self._mecanum_J is not None
        body_twist = self._cmd_slew  # [vx, vy, wz] in base frame
        wheel_w = self._mecanum_J @ body_twist
        lim = abs(float(self.config.max_wheel_speed))
        if lim > 0:
            wheel_w = np.clip(wheel_w, -lim, lim)
        kp = float(self.config.wheel_vel_kp)
        for w_cmd, joint, actuator in zip(wheel_w, self._wheel_joints, self._wheel_actuators):
            w_des = float(w_cmd)
            # Velocity command (Isaac ArticulationController velocityCommand parity).
            joint.set_dof_vel(self.data, np.array([w_des], dtype=np.float32))
            if kp > 0.0:
                w_meas = float(np.asarray(joint.get_dof_vel(self.data)).reshape(-1)[0])
                actuator.set_ctrl(self.data, float(np.clip(kp * (w_des - w_meas), -50.0, 50.0)))
            else:
                actuator.set_ctrl(self.data, 0.0)

    def _apply_virtual_omni(self, dt: float) -> None:
        vx, vy, wz = (
            float(self._cmd_slew[0]),
            float(self._cmd_slew[1]),
            float(self._cmd_slew[2]),
        )
        pose = np.asarray(self.base_link.get_pose(self.data), dtype=np.float64)
        yaw = _yaw_from_quat_xyzw(pose[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        tgt_vx_w = c * vx - s * vy
        tgt_vy_w = s * vx + c * vy
        fb = self.floating_base
        cur_lin = np.asarray(fb.get_global_linear_velocity(self.data), dtype=np.float64).reshape(-1)
        cur_ang = np.asarray(fb.get_local_angular_velocity(self.data), dtype=np.float64).reshape(-1)
        cur_vx = float(cur_lin[0]) if cur_lin.size >= 1 else 0.0
        cur_vy = float(cur_lin[1]) if cur_lin.size >= 2 else 0.0
        cur_vz = float(cur_lin[2]) if cur_lin.size >= 3 else 0.0
        cur_wx = float(cur_ang[0]) if cur_ang.size >= 1 else 0.0
        cur_wy = float(cur_ang[1]) if cur_ang.size >= 2 else 0.0
        cur_wz = float(cur_ang[2]) if cur_ang.size >= 3 else 0.0
        dv = max(0.0, float(self.config.linear_accel)) * dt
        dw = max(0.0, float(self.config.angular_accel)) * dt
        new_vx = _slew(cur_vx, tgt_vx_w, dv)
        new_vy = _slew(cur_vy, tgt_vy_w, dv)
        new_wz = _slew(cur_wz, wz, dw)
        fb.set_global_linear_velocity(
            self.data, np.array([new_vx, new_vy, cur_vz], dtype=np.float32)
        )
        if self.config.yaw_rate_only:
            fb.set_local_angular_velocity(
                self.data, np.array([cur_wx, cur_wy, new_wz], dtype=np.float32)
            )
        else:
            fb.set_local_angular_velocity(
                self.data, np.array([0.0, 0.0, new_wz], dtype=np.float32)
            )

    def reset_state(self) -> None:
        """Clear slew/filter/swerve state and drain stale cmd_vel after sim reset."""
        self._cmd[:] = 0.0
        self._cmd_filt[:] = 0.0
        self._cmd_slew[:] = 0.0
        self._last_sim_t = None
        self._last_pub_sim_t = None
        self._swerve_prev_pos = [0.0, 0.0, 0.0, 0.0]
        self._swerve_prev_vel = [0.0, 0.0, 0.0, 0.0]
        self._swerve_prev_cmd_vel = [0.0, 0.0, 0.0, 0.0]
        self._swerve_has_prev = False
        self._buf.clear()
        if self._conn is not None:
            try:
                while True:
                    chunk = self._conn.recv(4096)
                    if not chunk:
                        break
            except BlockingIOError:
                pass
            except OSError:
                pass

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self._listen is not None:
            try:
                self._listen.close()
            except OSError:
                pass
            self._listen = None
        _stop_proc(self._proc)
        self._proc = None
        _unlink_silent(self._sock_path)
        self._sock_path = ""
        _unlink_silent(self._err_path)
        self._err_path = ""
        time.sleep(0.05)

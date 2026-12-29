"""Robot YAML profile → RobotSpec / Ros2Profile."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fasim_motrix.chassis import ChassisConfig, chassis_config_from_dict
from fasim_motrix.spec import PrepareOptions, RobotSpec


@dataclass
class Ros2Profile:
    """Per-robot fields for in-process ``motrix_emit_control`` / CM setup."""

    robot: str = ""
    mode: str = "demo"
    namespace: str = ""
    # Fixed EE / type string (Golf). Empty → resolve via type_from / CLI / infer.
    type: str = ""
    left_type: str = ""
    right_type: str = ""
    # "ee" = use CLI --ee / ros2_type / model infer; "" = use ``type`` only.
    type_from: str = ""
    # true | false | "auto"
    enable_gripper: bool | str = "auto"
    default_joints: list[str] = field(default_factory=list)
    gripper_joint: str = "gripper_joint"
    info_file: str = ""


@dataclass
class RobotProfile:
    """Registered robot entry loaded from ``configs/robots/*.yaml``."""

    key: str
    label: str = ""
    robot_usd: str = ""
    env_dir: str = ""
    robot_prim_name: str = "Robot"
    default_env: str | None = None
    variant_defaults: dict[str, str] = field(default_factory=dict)
    variant_env_overrides: dict[str, str] = field(default_factory=dict)
    variant_cli: list[str] = field(default_factory=list)
    # Per-variant argparse choices, e.g. {EE_Left: [dex1, dex3, none]}.
    variant_choices: dict[str, list[str]] = field(default_factory=dict)
    ee_choices: list[str] = field(default_factory=list)
    # Dual-EE robots: {"left": "EE_Left", "right": "EE_Right"} enables --ee alias.
    ee_variant_sets: dict[str, str] = field(default_factory=dict)
    # Default PiP camera order for this robot.
    pip_cameras: list[str] = field(default_factory=list)
    physics_hz: float | None = None
    # Named initial joint positions (e.g. waist lift height) applied at startup.
    initial_joint_positions: dict[str, float] = field(default_factory=dict)
    wheel_collision_pad: float = 0.0
    sdf_approximation: str = "convexDecomposition"
    simplify_small_convex_decomposition: float = 0.0
    disable_self_collision_links: tuple[str, ...] = ()
    suppress_fixed_collisions: bool = False
    suppress_link_collisions: tuple[str, ...] = ()
    mimic_spring_stiffness: float | None = None
    mimic_spring_damping: float | None = None
    # ``contact:`` / ``gripper:`` sections; None keeps the RobotSpec default.
    contact_stiffness: float | None = None
    contact_damping: float | None = None
    gripper_max_kp: float | None = None
    gripper_max_kv: float | None = None
    gripper_contact_stiffness: float | None = None
    gripper_contact_damping: float | None = None
    gripper_max_friction: float | None = None
    ros2: Ros2Profile = field(default_factory=Ros2Profile)
    chassis: ChassisConfig = field(default_factory=ChassisConfig)
    source_path: Path | None = None

    def to_spec(self, fasim_root: Path) -> RobotSpec:
        root = fasim_root.resolve()
        robot_usd = (root / self.robot_usd).resolve() if self.robot_usd else None
        env_dir = (root / self.env_dir).resolve() if self.env_dir else None
        physics_overrides = {
            name: getattr(self, name)
            for name in (
                "mimic_spring_stiffness",
                "mimic_spring_damping",
                "contact_stiffness",
                "contact_damping",
                "gripper_max_kp",
                "gripper_max_kv",
                "gripper_contact_stiffness",
                "gripper_contact_damping",
                "gripper_max_friction",
            )
            if getattr(self, name) is not None
        }
        return RobotSpec(
            name=self.key,
            fasim_root=root,
            robot_usd=robot_usd,
            env_dir=env_dir,
            robot_prim_name=self.robot_prim_name,
            variant_defaults=dict(self.variant_defaults),
            variant_env_overrides=dict(self.variant_env_overrides),
            physics_hz=self.physics_hz,
            prepare=PrepareOptions(
                wheel_collision_pad=self.wheel_collision_pad,
                sdf_approximation=self.sdf_approximation,
                suppress_fixed_collisions=self.suppress_fixed_collisions,
                suppress_link_collisions=tuple(self.suppress_link_collisions),
                simplify_small_convex_decomposition=self.simplify_small_convex_decomposition,
            ),
            wheel_velocity_joints=(
                tuple(self.chassis.wheel_joint_suffixes)
                if (self.chassis.differential or self.chassis.swerve)
                else ()
            ),
            wheel_velocity_gain=float(self.chassis.wheel_velocity_gain),
            disable_self_collision_links=tuple(self.disable_self_collision_links),
            **physics_overrides,
        )


def _parse_ros2(raw: dict[str, Any] | None) -> Ros2Profile:
    raw = raw or {}
    enable = raw.get("enable_gripper", "auto")
    if isinstance(enable, str) and enable.lower() in ("true", "false"):
        enable = enable.lower() == "true"
    return Ros2Profile(
        robot=str(raw.get("robot") or ""),
        mode=str(raw.get("mode") or "demo"),
        namespace=str(raw.get("namespace") or ""),
        type=str(raw.get("type") or ""),
        left_type=str(raw.get("left_type") or ""),
        right_type=str(raw.get("right_type") or ""),
        type_from=str(raw.get("type_from") or ""),
        enable_gripper=enable,
        default_joints=[str(j) for j in (raw.get("default_joints") or [])],
        gripper_joint=str(raw.get("gripper_joint") or "gripper_joint"),
        info_file=str(raw.get("info_file") or ""),
    )


def _opt_float(data: dict[str, Any], section: str, key: str) -> float | None:
    raw = data.get(section)
    if not isinstance(raw, dict) or raw.get(key) is None:
        return None
    return float(raw[key])


def profile_from_dict(data: dict[str, Any], *, source_path: Path | None = None) -> RobotProfile:
    key = str(data.get("key") or "").strip()
    if not key:
        raise ValueError(f"robot profile missing key: {source_path or data!r}")
    default_env = data.get("default_env", None)
    if default_env is not None:
        default_env = str(default_env)
    return RobotProfile(
        key=key,
        label=str(data.get("label") or key),
        robot_usd=str(data.get("robot_usd") or ""),
        env_dir=str(data.get("env_dir") or ""),
        robot_prim_name=str(data.get("robot_prim_name") or "Robot"),
        default_env=default_env,
        variant_defaults={str(k): str(v) for k, v in (data.get("variant_defaults") or {}).items()},
        variant_env_overrides={
            str(k): str(v) for k, v in (data.get("variant_env_overrides") or {}).items()
        },
        variant_cli=[str(v) for v in (data.get("variant_cli") or [])],
        variant_choices={
            str(k): [str(x) for x in (vals or [])]
            for k, vals in (data.get("variant_choices") or {}).items()
        },
        ee_choices=[str(v) for v in (data.get("ee_choices") or [])],
        ee_variant_sets={
            str(k): str(v) for k, v in (data.get("ee_variant_sets") or {}).items()
        },
        pip_cameras=[str(v) for v in (data.get("pip_cameras") or [])],
        physics_hz=(float(data["physics_hz"]) if data.get("physics_hz") is not None else None),
        initial_joint_positions={
            str(k): float(v)
            for k, v in (data.get("initial_joint_positions") or {}).items()
        },
        wheel_collision_pad=float(
            (data.get("prepare") or {}).get("wheel_collision_pad") or 0.0
        ),
        sdf_approximation=str(
            (data.get("prepare") or {}).get("sdf_approximation")
            or "convexDecomposition"
        ),
        simplify_small_convex_decomposition=float(
            (data.get("prepare") or {}).get(
                "simplify_small_convex_decomposition"
            )
            or 0.0
        ),
        disable_self_collision_links=tuple(
            str(v)
            for v in (
                (data.get("prepare") or {}).get("disable_self_collision_links")
                or data.get("disable_self_collision_links")
                or []
            )
        ),
        suppress_fixed_collisions=bool(
            (data.get("prepare") or {}).get("suppress_fixed_collisions", False)
        ),
        suppress_link_collisions=tuple(
            str(v)
            for v in (
                (data.get("prepare") or {}).get("suppress_link_collisions") or []
            )
        ),
        mimic_spring_stiffness=_opt_float(data, "mimic", "spring_stiffness"),
        mimic_spring_damping=_opt_float(data, "mimic", "spring_damping"),
        contact_stiffness=_opt_float(data, "contact", "stiffness"),
        contact_damping=_opt_float(data, "contact", "damping"),
        gripper_max_kp=_opt_float(data, "gripper", "max_kp"),
        gripper_max_kv=_opt_float(data, "gripper", "max_kv"),
        gripper_contact_stiffness=_opt_float(data, "gripper", "contact_stiffness"),
        gripper_contact_damping=_opt_float(data, "gripper", "contact_damping"),
        gripper_max_friction=_opt_float(data, "gripper", "max_friction"),
        ros2=_parse_ros2(data.get("ros2")),
        chassis=chassis_config_from_dict(data.get("chassis")),
        source_path=source_path,
    )


def load_profile_file(path: Path) -> RobotProfile:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"robot profile must be a mapping: {path}")
    return profile_from_dict(data, source_path=path)


_SCENE_OVERLAY_NAME = "motrix_profile.yaml"
_SCENE_OVERLAY_FIELDS = (
    ("contact", "stiffness", "contact_stiffness"),
    ("contact", "damping", "contact_damping"),
    ("gripper", "max_kp", "gripper_max_kp"),
    ("gripper", "max_kv", "gripper_max_kv"),
    ("gripper", "contact_stiffness", "gripper_contact_stiffness"),
    ("gripper", "contact_damping", "gripper_contact_damping"),
    ("gripper", "max_friction", "gripper_max_friction"),
)


def find_scene_profile_overlay(usd_path: Path | None) -> Path | None:
    """Return the nearest ``motrix_profile.yaml`` above a scene USD, if any."""
    if usd_path is None:
        return None
    start = Path(usd_path).expanduser().resolve()
    folder = start.parent if start.suffix else start
    for parent in (folder, *folder.parents):
        candidate = parent / _SCENE_OVERLAY_NAME
        if candidate.is_file():
            return candidate
    return None


def apply_scene_profile_overlay(profile: RobotProfile, usd_path: Path | None) -> RobotProfile:
    """Apply a scene-local contact/gripper overlay without changing the shared robot profile."""
    from dataclasses import replace

    import yaml

    overlay_path = find_scene_profile_overlay(usd_path)
    if overlay_path is None or profile.key != "fiveages_w2":
        return profile
    data = yaml.safe_load(overlay_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"scene Motrix overlay must be a mapping: {overlay_path}")
    updates: dict[str, float] = {}
    for section, key, field_name in _SCENE_OVERLAY_FIELDS:
        value = _opt_float(data, section, key)
        if value is not None:
            updates[field_name] = value
    if not updates:
        return profile
    print(f"[fasim] scene profile overlay {overlay_path}", flush=True)
    return replace(profile, **updates)

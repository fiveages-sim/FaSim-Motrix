"""Robot / prepare configuration for FaSim → Motrix loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PrepareOptions:
    """Toggles for the USD prepare pipeline."""

    mount_cloud_assets: bool = True
    remount_non_rigid_joints: bool = True
    convert_gltf_materials: bool = True
    normalize_omnipbr_ids: bool = True
    # Bake Material.inputs:* -> Shader.inputs:* connections (Dex1 / Slamtec).
    bake_material_inputs: bool = True
    fix_mesh_collisions: bool = True
    # How to remap USD ``physics:approximation = "sdf"`` for Motrix compatibility:
    # "convexDecomposition" (preserves concavities & collides with convexHull/primitives),
    # "convexHull" (single convex hull), or "keep" (leave as "sdf").
    sdf_approximation: str = "convexDecomposition"
    simplify_small_convex_decomposition: float = 0.0
    hide_wheel_collision_visuals: bool = True
    import_usd_cameras: bool = True
    # Motrix otherwise derives near clip from scene bounds; zooming the system
    # camera into a large FaSim scene clips the robot the same way wrist cams do.
    disable_near_clip: bool = True
    fix_isaac_grid: bool = True
    # Motrix-only contact pad for drive-wheel collision cylinders (meters).
    wheel_collision_pad: float = 0.0
    # Suppress collisions between rigidly (fixed-joint) connected bodies; keeps
    # only the heaviest body in each fixed component collidable. Motrix does not
    # filter articulation self-collisions like PhysX, so overlapping body chunks
    # (e.g. Gento body_link1/2/3) otherwise blow up the first step.
    suppress_fixed_collisions: bool = False
    # Deactivate collision shapes under links whose path contains any string.
    suppress_link_collisions: tuple[str, ...] = ()


@dataclass
class RobotSpec:
    """Per-robot / per-scene load configuration.

    ``variant_defaults`` is an arbitrary FaSim variantSet → selection map
    (CR5 uses EE/Physics/ROS; Galbot G1 uses Robot/Chassis/Sensor/…).
    """

    name: str = ""
    fasim_root: Path | None = None
    robot_usd: Path | None = None
    env_dir: Path | None = None
    robot_prim_name: str = "Robot"
    variant_defaults: dict[str, str] = field(default_factory=dict)
    # Env-mode overrides applied on top of the scene's authored variant
    # selections (CLI variants still win). e.g. {Sensor: sensors, EE_Left: dex1}.
    variant_env_overrides: dict[str, str] = field(default_factory=dict)
    # Force Motrix timestep when USD/env does not author PhysicsScene (e.g. 200).
    physics_hz: float | None = None
    # Convert these actuated joints into velocity-servo actuators (differential
    # drive wheels) so cmd / wheel speeds can overcome caster scrub torque.
    wheel_velocity_joints: tuple[str, ...] = ()
    wheel_velocity_gain: float = 50.0
    disable_self_collision_links: tuple[str, ...] = ()
    mimic_spring_stiffness: float = 5.0e4
    mimic_spring_damping: float = 1.0e3
    convert_mimic: bool = True
    # Impedance used for USD zero-erp inelastic contacts (props, crates, robot links).
    contact_stiffness: float = 2500.0
    contact_damping: float = 100.0
    gripper_max_kp: float | None = 8000.0
    gripper_max_kv: float | None = 150.0
    gripper_contact_stiffness: float | None = 25000.0
    gripper_contact_damping: float | None = 300.0
    gripper_max_friction: float | None = 0.65
    gripper_contact_priority: int = 1
    prepare: PrepareOptions = field(default_factory=PrepareOptions)

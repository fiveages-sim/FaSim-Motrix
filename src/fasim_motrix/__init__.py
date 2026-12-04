"""FaSim-Isaac → MotrixSim bridge."""

from fasim_motrix.camera import apply_isaac_camera
from fasim_motrix.overlay import write_reference_overlay, write_variant_overlay
from fasim_motrix.paths import default_fasim_root, discover_envs
from fasim_motrix.pipeline import build_model, load_prepared, prepare_usd
from fasim_motrix.profile import RobotProfile, Ros2Profile
from fasim_motrix.registry import list_robots, load_profile
from fasim_motrix.spec import PrepareOptions, RobotSpec

__all__ = [
    "PrepareOptions",
    "RobotProfile",
    "RobotSpec",
    "Ros2Profile",
    "apply_isaac_camera",
    "build_model",
    "default_fasim_root",
    "discover_envs",
    "list_robots",
    "load_prepared",
    "load_profile",
    "prepare_usd",
    "write_reference_overlay",
    "write_variant_overlay",
]

__version__ = "0.1.0"

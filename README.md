# fasim-motrix

FaSim-Isaac USD → MotrixSim bridge: prepared scenes, robot profiles, and a
Python/ROS 2 runner.

## Setup

```bash
uv sync --extra dev
export FASIM_ISAAC_ROOT=/path/to/FaSim-Isaac   # default: ../FaSim-Isaac
```

Python is pinned to 3.12 in `pyproject.toml` so in-process Jazzy `rclpy` works.

## Use

```bash
uv run fasim-motrix list
uv run fasim-motrix run --robot galbot_golf --seconds 2
uv run fasim-motrix run --robot galbot_golf --ros2-control   # source ROS Jazzy + ros2_ws first
uv run fasim-motrix run --help
```

Add a robot by dropping a YAML profile in `configs/robots/`; its contract is
enforced by `tests/test_profiles.py`.

## Startup & Runtime Mechanisms

- **Cached host ROS 2 env (`ros2.resolve_host_ros_env`)**: Sources `/opt/ros/jazzy/setup.bash` + workspace `setup.bash` once per `(setup_bash, ROS_DOMAIN_ID, ...)` key via `env -0` and caches the dict in-process for `emit_control`, `chassis_bridge_host`, Nav2 readiness checks, and `ros2 launch` (automatically falls back to `host_bash()` on failure).
- **Transitive robot-scoped emit cache (`ros2._emit_dependency_fingerprint`, v2)**: When `robot` is given, hashes only `motrix_ros2_control`, `robot_common_launch`, `{robot}_*_description`, and packages discovered transitively via `$(find <pkg>)` / `package: <pkg>_description` references instead of walking all unrelated `*_description` packages.
- **Parallel host prestart (`session.py`, `nav2.py`)**: Before `load_prepared()`, starts both `prestart_chassis_host()` and `Nav2HostProcess(..., async_start=True)` in parallel with model loading and ROS 2 controller setup; `wait_started()` syncs startup state and `stop()` cancels cleanly without orphan processes.
- **Swerve chassis bridge (`chassis.py`)**: Transforms `/odom` world twists into `base_footprint` body frame via `world_twist_to_body_twist()` (including `footprint_offset_xyz` lever arm) and supports `swerve_flip_hysteresis` to suppress 180° flip chatter while keeping PD-controlled steer actuators at `swerve_steer_rate: 0.0`.

## Tests

```bash
make check   # compileall + pytest
```

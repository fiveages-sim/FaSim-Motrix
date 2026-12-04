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

## Tests

```bash
make check   # compileall + pytest
```

"""Unit tests for session render presets, batched ROS 2 sync, and chassis decimation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fasim_motrix.chassis import ChassisBridge, ChassisConfig
from fasim_motrix.cli import _build_run_parser
from fasim_motrix.profile import RobotProfile
from fasim_motrix.ros2 import (
    apply_commands_from_buffers,
    build_ros2_joint_maps,
    sync_state_to_buffers,
)
from fasim_motrix.session import _resolve_render_fps, _resolve_render_quality


def test_resolve_render_quality_and_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FASIM_MOTRIX_RENDER_QUALITY", raising=False)
    monkeypatch.delenv("FASIM_MOTRIX_RENDER_FPS", raising=False)

    assert _resolve_render_quality(SimpleNamespace()) == "quality"
    assert _resolve_render_fps(SimpleNamespace()) == 60.0

    monkeypatch.setenv("FASIM_MOTRIX_RENDER_QUALITY", "performance")
    monkeypatch.setenv("FASIM_MOTRIX_RENDER_FPS", "30")
    assert _resolve_render_quality(SimpleNamespace()) == "performance"
    assert _resolve_render_fps(SimpleNamespace()) == 30.0

    args = SimpleNamespace(render_quality="quality", render_fps=45.0)
    assert _resolve_render_quality(args) == "quality"
    assert _resolve_render_fps(args) == 45.0

    with pytest.raises(ValueError, match="unknown render quality"):
        _resolve_render_quality(SimpleNamespace(render_quality="ultra"))

    assert _resolve_render_fps(SimpleNamespace(render_fps=1000.0)) == 240.0


def test_cli_parses_render_quality_and_fps() -> None:
    profile = RobotProfile(key="test_bot", label="Test", robot_usd="robots/test.usda")
    parser = _build_run_parser(profile)
    args = parser.parse_args(["--render-quality", "performance", "--render-fps", "30"])
    assert args.render_quality == "performance"
    assert args.render_fps == 30.0


def test_ros2_batch_sync_and_apply_preserves_other_actuators() -> None:
    class FakeJoint:
        num_dof_pos = 1
        num_dof_vel = 1

        def __init__(self, pos_idx: int, vel_idx: int) -> None:
            self.dof_pos_index = pos_idx
            self.dof_vel_index = vel_idx

        def get_dof_pos(self, _data):  # pragma: no cover - batch path should avoid this
            raise AssertionError("slow per-joint get_dof_pos called")

        def get_dof_vel(self, _data):  # pragma: no cover - batch path should avoid this
            raise AssertionError("slow per-joint get_dof_vel called")

    class FakeActuator:
        def __init__(self, idx: int) -> None:
            self.index = idx

        def set_ctrl(self, _data, _val: float) -> None:  # pragma: no cover
            raise AssertionError("slow per-actuator set_ctrl called")

    class FakeModel:
        joint_names = ["j0", "j1"]
        actuator_names = ["j0", "j1"]

        def __init__(self) -> None:
            self._joints = {"j0": FakeJoint(2, 1), "j1": FakeJoint(5, 4)}
            self._acts = {"j0": FakeActuator(0), "j1": FakeActuator(2)}

        def get_joint(self, name: str):
            return self._joints[name]

        def get_actuator(self, name: str):
            return self._acts[name]

    class FakeData:
        def __init__(self) -> None:
            self.dof_pos = np.array([0.0, 0.0, 1.25, 0.0, 0.0, -0.75], dtype=np.float32)
            self.dof_vel = np.array([0.0, 0.4, 0.0, 0.0, -0.2, 0.0], dtype=np.float32)
            # Slot 1 is a wheel actuator that must stay untouched.
            self._ctrls = np.array([0.0, 9.5, 0.0], dtype=np.float32)
            self.setter_calls = 0

        @property
        def actuator_ctrls(self) -> np.ndarray:
            return self._ctrls.copy()

        @actuator_ctrls.setter
        def actuator_ctrls(self, value: np.ndarray) -> None:
            self.setter_calls += 1
            self._ctrls = np.array(value, dtype=np.float32, copy=True)

    mapping = build_ros2_joint_maps(FakeModel(), ["j0", "j1"])
    buffers = {
        "j0": {"pos_state": [0.0], "vel_state": [0.0], "eff_state": [0.0], "pos_cmd": [0.33]},
        "j1": {"pos_state": [0.0], "vel_state": [0.0], "eff_state": [0.0], "pos_cmd": [float("nan")]},
    }
    data = FakeData()

    sync_state_to_buffers(mapping, buffers, data)
    assert buffers["j0"]["pos_state"][0] == pytest.approx(1.25)
    assert buffers["j0"]["vel_state"][0] == pytest.approx(0.4, abs=1e-6)
    assert buffers["j1"]["pos_state"][0] == pytest.approx(-0.75)
    assert buffers["j1"]["vel_state"][0] == pytest.approx(-0.2, abs=1e-6)

    apply_commands_from_buffers(mapping, buffers, data)
    assert data.setter_calls == 1
    assert data._ctrls[0] == pytest.approx(0.33, abs=1e-6)
    assert data._ctrls[1] == pytest.approx(9.5, abs=1e-6)
    assert data._ctrls[2] == pytest.approx(-0.75, abs=1e-6)
    assert buffers["j1"]["pos_cmd"][0] == pytest.approx(-0.75)


def test_ros2_sync_and_apply_fallback_without_batch_indices() -> None:
    calls: list[tuple[str, float]] = []

    class LegacyJoint:
        def get_dof_pos(self, _data):
            return np.array([0.5])

        def get_dof_vel(self, _data):
            return np.array([-0.1])

    class LegacyActuator:
        def set_ctrl(self, _data, val: float) -> None:
            calls.append(("ctrl", val))

    mapping = {
        "j0": {"joint": LegacyJoint(), "actuator": LegacyActuator()},
    }
    buffers = {
        "j0": {"pos_state": [0.0], "vel_state": [0.0], "eff_state": [0.0], "pos_cmd": [0.9]},
    }
    data = SimpleNamespace()
    sync_state_to_buffers(mapping, buffers, data)
    assert buffers["j0"]["pos_state"][0] == pytest.approx(0.5)
    assert buffers["j0"]["vel_state"][0] == pytest.approx(-0.1)

    apply_commands_from_buffers(mapping, buffers, data)
    assert calls == [("ctrl", 0.9)]


def test_chassis_state_publish_decimation() -> None:
    bridge = ChassisBridge.__new__(ChassisBridge)
    bridge.config = ChassisConfig(
        enabled=True,
        mecanum=False,
        differential=False,
        swerve=False,
        virtual_omni=False,
        state_publish_hz=50.0,
        footprint_offset_xyz=(0.0, 0.0, 0.0),
        footprint_offset_rpy=(0.0, 0.0, 0.0),
    )
    bridge.data = None
    bridge.base_link = SimpleNamespace(
        get_pose=lambda _d: np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        get_linear_velocity=lambda _d: np.zeros(3),
        get_angular_velocity=lambda _d: np.zeros(3),
    )
    bridge._conn = None
    bridge._listen = None
    bridge._proc = None
    bridge._sock_path = ""
    bridge._err_path = ""
    bridge._buf = bytearray()
    bridge._cmd = np.zeros(3)
    bridge._cmd_filt = np.zeros(3)
    bridge._cmd_slew = np.zeros(3)
    bridge._last_sim_t = None
    bridge._last_pub_sim_t = None
    bridge._swerve_prev_pos = [0.0] * 4
    bridge._swerve_prev_vel = [0.0] * 4
    bridge._swerve_prev_cmd_vel = [0.0] * 4
    bridge._swerve_has_prev = False

    published_t: list[float] = []
    bridge._send_state = lambda t, _p, _v: published_t.append(t)

    # At 200 Hz (0.005s step) with 50 Hz publish, 0.005 publishes immediately,
    # 0.010/0.015/0.020 are skipped, 0.025 publishes (+0.020s).
    for sim_t in (0.005, 0.010, 0.015, 0.020, 0.025, 0.030):
        bridge.apply_and_publish(sim_t)
    assert published_t == pytest.approx([0.005, 0.025])

    # Reset clears decimation so next step publishes right away.
    bridge.reset_state()
    bridge.apply_and_publish(0.005)
    assert published_t == pytest.approx([0.005, 0.025, 0.005])
    assert ChassisConfig().state_publish_hz == pytest.approx(100.0)

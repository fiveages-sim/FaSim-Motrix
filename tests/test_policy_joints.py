"""Policy joint payload names, without ROS or a live renderer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fasim_motrix.policy_joints import MISSING_FROM_JOINT_STATES, POLICY_JOINT_TOPIC, policy_joint_payload


class _FakeModel:
    joint_names = [
        "Left_Wheel_Joint",
        "rl_caster_wheel_joint",
        "left_gripper_joint",
        "left_gripper_joint1",
    ]
    joint_dof_pos_indices = [0, 1, 2, 3]
    actuator_names: list[str] = []


def test_policy_joint_topic_is_stable() -> None:
    assert POLICY_JOINT_TOPIC == "/policy_joint_states"


def test_missing_joint_states_are_the_training_only_channels() -> None:
    assert "rl_caster_wheel_joint" in MISSING_FROM_JOINT_STATES
    assert "left_gripper_joint1" in MISSING_FROM_JOINT_STATES
    assert "left_gripper_joint" not in MISSING_FROM_JOINT_STATES
    assert len(MISSING_FROM_JOINT_STATES) == 12


def test_policy_joint_payload_keeps_caster_and_mimic_values() -> None:
    data = SimpleNamespace(
        dof_pos=np.array([0.01, 0.446, -0.02, -0.02], dtype=np.float64),
        dof_vel=np.array([0.0, 0.1, 0.0, 0.0], dtype=np.float64),
    )
    names, positions, velocities = policy_joint_payload(_FakeModel(), data)
    assert names == list(_FakeModel.joint_names)
    assert positions[1] == pytest.approx(0.446)
    assert positions[3] == pytest.approx(-0.02)
    assert velocities[1] == pytest.approx(0.1)

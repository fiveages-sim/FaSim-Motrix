"""Publish the full G1D articulation for ACT inference.

Training ``observation.state`` records all 32 Motrix joints, including the
fixed chassis wheels, caster wheels, and Dex1 mimic fingers. ``/joint_states``
only carries the 20 ros2_control joints, so inference used to fill the other
12 with 0. Two caster-wheel channels sit near 0.45 and 0.21 in every episode;
zeroing them moves the policy off the grasp and lift.
"""

from __future__ import annotations

import time
from typing import Any

from fasim_motrix import log
from fasim_motrix.sdg_record import robot_joint_state

POLICY_JOINT_TOPIC = "/policy_joint_states"
_PUBLISH_HZ = 50.0

# Present in the Motrix articulation and the training state, absent from
# /joint_states because the control URDF locks the chassis and omits the
# mimic finger.
MISSING_FROM_JOINT_STATES: tuple[str, ...] = (
    "Left_Wheel_Joint",
    "Right_Wheel_Joint",
    "fl_caster_swivel_joint",
    "fl_caster_wheel_joint",
    "fr_caster_swivel_joint",
    "fr_caster_wheel_joint",
    "rl_caster_swivel_joint",
    "rl_caster_wheel_joint",
    "rr_caster_swivel_joint",
    "rr_caster_wheel_joint",
    "left_gripper_joint1",
    "right_gripper_joint1",
)


def policy_joint_payload(model: Any, data: Any) -> tuple[list[str], list[float], list[float]]:
    """Return leaf joint names plus position and velocity for the policy state."""
    names, pos, _cmd = robot_joint_state(model, data)
    q = pos.reshape(-1)
    indices = [int(i) for i in model.joint_dof_pos_indices]
    vel_all = getattr(data, "dof_vel", None)
    velocities: list[float] = []
    if vel_all is None:
        velocities = [0.0] * len(names)
    else:
        import numpy as np

        v = np.asarray(vel_all, dtype=np.float64).reshape(-1)
        for index in indices:
            velocities.append(float(v[index]) if 0 <= index < v.size else 0.0)
    return names, [float(x) for x in q], velocities


class PolicyJointBridge:
    """Publish articulation joints that ``/joint_states`` leaves out."""

    def __init__(self, model: Any, publish_hz: float = _PUBLISH_HZ) -> None:
        self._model = model
        self._period = 1.0 / max(float(publish_hz), 1.0)
        self._node: Any = None
        self._pub: Any = None
        self._msg_cls: Any = None
        self._last_publish = 0.0
        self._warned = False

    def start(self) -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState

        if not rclpy.ok():
            rclpy.init()
        node = Node("fasim_motrix_policy_joints")
        self._node = node
        self._msg_cls = JointState
        self._pub = node.create_publisher(JointState, POLICY_JOINT_TOPIC, 10)
        log.detail("joints", f"ros {POLICY_JOINT_TOPIC}")

    def poll(self, data: Any) -> None:
        if self._node is None or self._pub is None or self._msg_cls is None:
            return
        now = time.monotonic()
        if now - self._last_publish < self._period:
            return
        try:
            names, positions, velocities = policy_joint_payload(self._model, data)
        except Exception as exc:
            if not self._warned:
                log.detail("joints", f"policy joint publish skipped: {exc}")
                self._warned = True
            return
        msg = self._msg_cls()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = names
        msg.position = positions
        msg.velocity = velocities
        self._pub.publish(msg)
        self._last_publish = now

    def close(self) -> None:
        node = self._node
        self._node = None
        self._pub = None
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass

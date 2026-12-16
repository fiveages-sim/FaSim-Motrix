"""In-viewer ROS control backend (Python 3.12 + in-process rclpy).

Minimal FSM / WBC surface used by the Control tab:

=======  =====================  ============================
Area     Read                   Write
=======  =====================  ============================
FSM      ``get_fsm_state()``    ``send_fsm`` / ``switch_pose``
Mode     ``wbc_ui_snapshot()``  ``send_mode(str)``
=======  =====================  ============================
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

from fasim_motrix import log

logger = logging.getLogger(__name__)

# Body / head dropdown options (command strings published on /mode_command).
_BODY_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("BODY_FREE", "has_body_free"),  # always available; flag unused
    ("BODY_RELATIVE", "has_body_relative_constraint"),
    ("BODY_TRACKING", "body_tracking_ee_enabled"),
    ("BODY_LOCK", "has_waist_lock"),
    ("BODY_CUSTOM_LOCK", "has_custom_joint_lock"),
)
_HEAD_MODE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("HEAD_DISABLE", "has_head_disable"),
    ("HEAD_TRACKING", "head_tracking_ee_enabled"),
    ("HEAD_GAZE", "head_midpoint_gaze_enabled"),
    ("HEAD_FORWARD", "has_head_coupling"),
)

_FSM_LABELS = {
    1: "HOME",
    2: "HOLD",
    3: "OCS2",
    4: "MOVEJ",
    5: "COMPLIANCE",
}

FSM_HOME = 1
FSM_HOLD = 2
FSM_OCS2 = 3
FSM_MOVEJ = 4
FSM_COMPLIANCE = 5

_JOINT_CATEGORIES = ("body", "head", "left_arm", "right_arm")


def wbc_body_mode_options(cap: Any) -> list[str]:
    """Body modes the controller advertises (BODY_FREE is always safe)."""
    out = ["BODY_FREE"]
    for command, flag in _BODY_MODE_OPTIONS[1:]:
        if cap is None or bool(getattr(cap, flag, True)):
            out.append(command)
    return out


def wbc_head_mode_options(cap: Any) -> list[str]:
    """Head modes the controller advertises.

    Before the capability message arrives only HEAD_DISABLE is known safe;
    HEAD_TRACKING appears only when ``head_tracking_ee_enabled`` is true
    (controller task config has ``headTrackingEE.activate``).
    """
    out = ["HEAD_DISABLE"]
    if cap is None:
        return out
    for command, flag in _HEAD_MODE_OPTIONS[1:]:
        if bool(getattr(cap, flag, False)):
            out.append(command)
    return out

_FA_PY_CANDIDATES = (
    Path(__file__).resolve().parents[3] / "fa-py-libraries" / "ros2_robot_interface",
    Path.home() / "libraries" / "fa-py-libraries" / "ros2_robot_interface",
    Path("/home/fiveages/libraries/fa-py-libraries/ros2_robot_interface"),
)


def fsm_label(state: int | None) -> str:
    if state is None:
        return "—"
    return _FSM_LABELS.get(int(state), f"UNKNOWN({state})")


def ensure_ros2_robot_interface_importable() -> None:
    """Prefer an editable sibling checkout of ros2_robot_interface."""
    try:
        import ros2_robot_interface  # noqa: F401

        return
    except ImportError:
        pass
    for root in _FA_PY_CANDIDATES:
        if (root / "ros2_robot_interface").is_dir():
            s = str(root)
            if s in sys.path:
                sys.path.remove(s)
            sys.path.insert(0, s)
            return
    # Last resort: leave ImportError for the caller.


TELEOP_CHASSIS = "Chassis"
TELEOP_LEFT_ARM = "Left arm"
TELEOP_RIGHT_ARM = "Right arm"
TELEOP_BODY = "Body"
TELEOP_HEAD = "Head"


class Ros2ControlBackend:
    """Owns one in-process ``ROS2RobotInterface`` for the Motrix Control tab."""

    def __init__(
        self,
        interface: Any,
        *,
        chassis_enabled: bool = False,
        mobile_base: bool | None = None,
        world_frame: str = "world",
        base_frame: str = "base_footprint",
        left_ee_frame: str = "",
        right_ee_frame: str = "",
        body_frame: str = "",
        head_frame: str = "",
        joint_limits: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self._iface = interface
        self._lock = threading.Lock()
        self._chassis_enabled = bool(chassis_enabled)
        self._mobile_base = (
            self._chassis_enabled if mobile_base is None else bool(mobile_base)
        )
        self._world_frame = str(world_frame or "world")
        self._base_frame = str(base_frame or "base_footprint")
        self._ee_frames = {
            "left": str(left_ee_frame or ""),
            "right": str(right_ee_frame or ""),
        }
        self._body_frame = str(body_frame or "")
        self._head_frame = str(head_frame or "")
        self._joint_limits = dict(joint_limits or {})
        self._cmd_vel_pub = None
        self._gripper_percent: dict[str, float] = {}
        self._last_cap_log: tuple | None = None
        self._last_targets: dict[str, tuple[float, ...] | None] = {}

    @classmethod
    def connect(
        cls,
        *,
        namespace: str = "",
        node_name: str = "fasim_motrix_control_ui",
        gripper_enabled: bool = True,
        chassis_enabled: bool = False,
        mobile_base: bool | None = None,
        world_frame: str = "world",
        base_frame: str = "base_footprint",
        left_ee_frame: str = "",
        right_ee_frame: str = "",
        body_frame: str = "",
        head_frame: str = "",
        joint_limits: dict[str, tuple[float, float]] | None = None,
        setup_bash: Any = None,  # unused; kept for call-site compat
    ) -> Ros2ControlBackend:
        del setup_bash
        ensure_ros2_robot_interface_importable()
        from ros2_robot_interface import ROS2RobotInterface, ROS2RobotInterfaceConfig

        ns = (namespace or "").strip().strip("/")
        # Newer ros2_robot_interface accepts sync_controller_params /
        # connect_ready_timeout; older pins (e.g. feature/uv) do not.
        config_kwargs: dict[str, Any] = {
            "node_name": node_name,
            "namespace": ns,
            "topic_prefix": ns,
            "gripper_enabled": bool(gripper_enabled),
            "joint_state_timeout": 3.0,
            "nav_enabled": False,
            "sync_controller_params": False,
            "connect_ready_timeout": 0.05,
        }
        known = {item.name for item in fields(ROS2RobotInterfaceConfig)}
        config = ROS2RobotInterfaceConfig(
            **{key: value for key, value in config_kwargs.items() if key in known}
        )
        iface = ROS2RobotInterface(config)
        iface.connect()
        log.detail(
            "ros2-ui",
            f"connected ROS2RobotInterface "
            f"(node={config.node_name!r}, ns={ns or '/'}, py={sys.version.split()[0]})",
        )
        return cls(
            iface,
            chassis_enabled=chassis_enabled,
            mobile_base=mobile_base,
            world_frame=world_frame,
            base_frame=base_frame,
            left_ee_frame=left_ee_frame,
            right_ee_frame=right_ee_frame,
            body_frame=body_frame,
            head_frame=head_frame,
            joint_limits=joint_limits,
        )

    @property
    def interface(self) -> Any:
        return self._iface

    @property
    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return self._joint_limits

    @property
    def twist_frame(self) -> str:
        """Frame of the non-stamped arm Twist (WBC reference frame)."""
        return "World" if self._mobile_base else "Base"

    @property
    def is_connected(self) -> bool:
        return bool(getattr(self._iface, "is_connected", False))

    def poll(self) -> None:
        """No-op: interface spin thread updates caches."""

    def close(self) -> None:
        try:
            self.send_cmd_vel(0.0, 0.0, 0.0)
            self.send_arm_velocity("left", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            self.send_arm_velocity("right", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            self.send_body_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            self.send_head_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        except Exception:
            pass
        iface = self._iface
        if iface is None:
            return
        try:
            if getattr(iface, "is_connected", False):
                iface.disconnect()
        except Exception as exc:
            print(f"ros2-ui: disconnect failed: {exc}")
        self._iface = None
        self._cmd_vel_pub = None

    def _bg(self, label: str, fn) -> None:
        """Run one interface call off the render thread.

        Do not hold ``_lock`` here: ``send_fsm_command`` sleeps for the FSM
        settle time and ``send_mode_command`` sleeps for the mode settle time.
        Holding the lock across those sleeps used to block the UI thread's
        teleop publishes (cmd_vel / arm twist) for up to 0.3 s right after an
        FSM click. rclpy publishers are safe to call from worker threads.
        """

        def _run() -> None:
            try:
                fn()
            except Exception as exc:
                logger.exception("ros2-ui %s failed", label)
                print(f"ros2-ui: {label} failed: {exc}")

        threading.Thread(target=_run, name=f"fasim-motrix-{label}", daemon=True).start()

    def get_fsm_state(self) -> int | None:
        try:
            return int(self._iface.get_fsm_state())
        except Exception:
            return None

    def send_fsm(self, command: int) -> None:
        self._bg(f"fsm-{command}", lambda: self._iface.send_fsm_command(int(command)))

    def switch_pose(self) -> None:
        """HOME-only Home↔Rest toggle: command 100, then 0 after 0.1s (viser/RViz)."""

        def _run() -> None:
            try:
                # sleep outside _lock so teleop publishes never wait on settle.
                self._iface.send_fsm_command(100)
                time.sleep(0.1)
                self._iface.send_fsm_command(0)
            except Exception as exc:
                logger.exception("ros2-ui switch_pose failed")
                print(f"ros2-ui: switch_pose failed: {exc}")

        threading.Thread(target=_run, name="fasim-motrix-switch-pose", daemon=True).start()

    def send_mode(self, command: str) -> None:
        cmd = str(command)
        self._bg(f"mode-{cmd}", lambda: self._iface.send_mode_command(cmd))

    @property
    def is_wbc(self) -> bool:
        return bool(getattr(self._iface, "is_wbc", False))

    @property
    def wbc_state(self) -> Any:
        return getattr(self._iface, "wbc_state", None)

    @property
    def wbc_capability(self) -> Any:
        return getattr(self._iface, "wbc_capability", None)

    def wbc_ui_snapshot(self) -> dict[str, Any] | None:
        """Flatten WBC capability + current_state for the Control tab."""
        if not self.is_wbc:
            return None
        try:
            from arms_ros2_control_msgs.msg import WbcCurrentState
        except ImportError:
            return {"waiting": True}

        state = self.wbc_state
        cap = self.wbc_capability
        if state is None:
            return {"waiting": True}

        def _cap(flag: str, default: bool = True) -> bool:
            if cap is None:
                return default
            return bool(getattr(cap, flag, default))

        body_options = wbc_body_mode_options(cap)
        head_options = wbc_head_mode_options(cap)
        if cap is not None:
            cap_key = (
                tuple(body_options),
                tuple(head_options),
                str(getattr(cap, "has_waist_lock", "")),
            )
            if cap_key != self._last_cap_log:
                self._last_cap_log = cap_key
                log.detail(
                    "ros2-ui",
                    "WBC body modes=" + ",".join(body_options)
                    + " head modes=" + ",".join(head_options)
                    + (
                        " (HEAD_TRACKING unavailable: controller task config)"
                        if "HEAD_TRACKING" not in head_options
                        else ""
                    ),
                )

        body_mode = "BODY_FREE"
        for command, expected in (
            ("BODY_FREE", WbcCurrentState.BODY_FREE),
            ("BODY_RELATIVE", WbcCurrentState.BODY_VERTICAL),
            ("BODY_TRACKING", WbcCurrentState.BODY_TRACKING),
            ("BODY_LOCK", WbcCurrentState.BODY_LOCKED),
            ("BODY_CUSTOM_LOCK", WbcCurrentState.BODY_CUSTOM_LOCKED),
        ):
            if state.body_state == expected:
                body_mode = command
                break

        head_mode = "HEAD_DISABLE"
        for command, expected in (
            ("HEAD_DISABLE", WbcCurrentState.HEAD_DISABLED),
            ("HEAD_TRACKING", WbcCurrentState.HEAD_TRACKING),
            ("HEAD_GAZE", WbcCurrentState.HEAD_GAZE),
            ("HEAD_FORWARD", WbcCurrentState.HEAD_FORWARD),
        ):
            if state.head_state == expected:
                head_mode = command
                break

        def _to_base(pose: Any, frame_id: Any) -> Any:
            """Normalize controller targets into the OCS2 base frame.

            The gizmo composes them with the live Motrix base-link pose, which is
            reliable even when a fixed-base robot has no ``world`` TF frame.
            """
            if pose is None:
                return None
            source = str(frame_id or "").strip().lstrip("/")
            target = str(self._base_frame or "base_footprint").strip().lstrip("/")
            if not source or source == target:
                return pose
            fn = getattr(self._iface, "transform_pose", None)
            if fn is None:
                return pose
            try:
                transformed = fn(pose, source, target)
            except Exception:
                return pose
            return transformed if transformed is not None else pose

        def _pose7(pose: Any) -> tuple[float, ...] | None:
            if pose is None:
                return None
            p = pose.position
            q = pose.orientation
            return (
                float(p.x), float(p.y), float(p.z),
                float(q.x), float(q.y), float(q.z), float(q.w),
            )

        def _cached_target(key: str, pose: Any) -> tuple[float, ...] | None:
            # send_relative()/send_velocity() clear the interface's target cache;
            # keep the last published target so the gizmo does not jump back to
            # the wrist link between commands.
            value = _pose7(pose)
            if value is not None:
                self._last_targets[key] = value
                return value
            return self._last_targets.get(key)

        targets: dict[str, tuple[float, ...] | None] = {}
        for side in ("left", "right"):
            handler = self.arm_handler(side)
            getter = getattr(handler, "get_target_pose", None) if handler else None
            frame_getter = getattr(handler, "get_target_frame_id", None) if handler else None
            try:
                pose = getter() if getter else None
                frame = frame_getter() if frame_getter else None
            except Exception:
                pose, frame = None, None
            targets[f"{side}_arm"] = _cached_target(
                f"{side}_arm", _to_base(pose, frame)
            )
        try:
            body_getter = getattr(self._iface, "get_body_current_target_pose", None)
            body_pose = body_getter() if body_getter else None
            body_frame = getattr(self._iface, "body_current_target_pose_frame_id", None)
        except Exception:
            body_pose, body_frame = None, None
        targets["body"] = _cached_target("body", _to_base(body_pose, body_frame))
        try:
            head_pose = getattr(self._iface, "head_current_target_pose", None)
            head_frame = getattr(self._iface, "head_current_target_pose_frame_id", None)
        except Exception:
            head_pose, head_frame = None, None
        targets["head"] = _cached_target("head", _to_base(head_pose, head_frame))

        return {
            "waiting": False,
            "base_unlocked": state.base_state == WbcCurrentState.BASE_UNLOCKED,
            "left_arm": state.left_arm_state == WbcCurrentState.ARM_ENABLED,
            "right_arm": state.right_arm_state == WbcCurrentState.ARM_ENABLED,
            "bimanual": state.bimanual_state == WbcCurrentState.BIMANUAL_COUPLED,
            "home_joint": bool(state.home_joint_reference_enabled),
            "body_mode": body_mode,
            "head_mode": head_mode,
            "body_options": body_options,
            "head_options": head_options,
            "has_base": _cap("has_mobile_base"),
            "has_bimanual": _cap("has_bimanual_coupling"),
            "has_home": _cap("has_home_joint_reference"),
            "targets": targets,
            "targets_frame": "base",
        }

    # --- Gripper / dexterous hand ------------------------------------------

    def gripper_handler(self, side: str) -> Any | None:
        if side == "left":
            return getattr(self._iface, "left_gripper_handler", None)
        if side == "right":
            return getattr(self._iface, "right_gripper_handler", None)
        return None

    def gripper_is_open(self, side: str) -> bool | None:
        handler = self.gripper_handler(side)
        if handler is None:
            return None
        return bool(getattr(handler, "is_open", False))

    def send_gripper(self, side: str, open_: bool) -> None:
        handler = self.gripper_handler(side)
        if handler is None:
            print(f"ros2-ui: no {side} gripper handler")
            return
        value = 1 if open_ else 0
        self._gripper_percent[side] = 1.0 if open_ else 0.0
        self._bg(f"gripper-{side}", lambda: handler.send_target_command(value))

    def gripper_percent_available(self, side: str) -> bool:
        """True when the gripper exposes the 0..1 ``target_percent`` topic."""
        handler = self.gripper_handler(side)
        return handler is not None and getattr(handler, "target_percent_pub", None) is not None

    def send_gripper_percent(self, side: str, percent: float) -> None:
        """Continuous gripper opening: 0.0 = closed, 1.0 = open."""
        handler = self.gripper_handler(side)
        if handler is None:
            print(f"ros2-ui: no {side} gripper handler")
            return
        value = min(1.0, max(0.0, float(percent)))
        self._gripper_percent[side] = value
        self._bg(
            f"gripper-pct-{side}",
            lambda: handler.send_position_percent(value),
        )

    def has_hand_controller(self, side: str) -> bool:
        attr = (
            "left_hand_joint_controller_pub"
            if side == "left"
            else "right_hand_joint_controller_pub"
        )
        return getattr(self._iface, attr, None) is not None

    def categorized_joints(self) -> dict[str, Any] | None:
        try:
            return self._iface.get_joint_state(categorized=True)
        except Exception:
            return None

    def joint_category_positions(self, category: str) -> list[float] | None:
        state = self.categorized_joints()
        if not state:
            return None
        block = state.get(category) or {}
        positions = block.get("positions")
        if positions is None:
            return None
        return [float(x) for x in positions]

    def joint_ui_snapshot(self) -> dict[str, dict[str, Any]]:
        """Categorized joint names/positions for the MOVEJ command panel."""
        state = self.categorized_joints()
        if not state:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for cat, label in (
            ("body", "Body"),
            ("head", "Head"),
            ("left_arm", "Left arm"),
            ("right_arm", "Right arm"),
        ):
            block = state.get(cat) or {}
            names = [str(n) for n in (block.get("names") or [])]
            positions = [float(x) for x in (block.get("positions") or [])]
            if names:
                out[cat] = {
                    "label": label,
                    "names": names,
                    "positions": positions,
                }
        return out

    def send_joint_commands(self, category: str, positions: list[float]) -> None:
        """Publish a joint-position group command (MOVEJ)."""
        vals = [float(x) for x in positions]
        if not vals:
            return
        if category == "left_arm":
            handler = self.arm_handler("left")
            if handler is not None:
                self._bg("joints-left", lambda: handler.send_joint_positions(vals))
                return
        if category == "right_arm":
            handler = self.arm_handler("right")
            if handler is not None:
                self._bg("joints-right", lambda: handler.send_joint_positions(vals))
                return
        if category == "body":
            self._bg(
                "joints-body",
                lambda: self._iface.send_body_joint_positions(vals),
            )
            return
        if category == "head":
            self._bg(
                "joints-head",
                lambda: self._iface.send_head_joint_positions(vals),
            )
            return
        print(f"ros2-ui: unknown joint category {category!r}")

    def send_hand_positions(self, side: str, positions: list[float]) -> None:
        vals = [float(x) for x in positions]
        if side == "left":
            self._bg(
                "hand-left",
                lambda: self._iface.send_left_hand_joint_positions(vals),
            )
        elif side == "right":
            self._bg(
                "hand-right",
                lambda: self._iface.send_right_hand_joint_positions(vals),
            )
        else:
            print(f"ros2-ui: unknown hand side {side!r}")

    def send_hand_preset(self, side: str, open_: bool) -> None:
        """Dexterous-hand open/close via joint targets (0=open, 1=close heuristic)."""
        cat = f"{side}_hand"
        current = self.joint_category_positions(cat)
        if current is None:
            # Fall back to a fixed 6-DoF hand if state is not ready yet.
            n = 6
        else:
            n = max(len(current), 1)
        target = [0.0] * n if open_ else [1.0] * n
        self.send_hand_positions(side, target)

    def send_ee(self, side: str, open_: bool) -> None:
        """Open/close gripper if present, else dexterous-hand preset."""
        if self.gripper_handler(side) is not None:
            self.send_gripper(side, open_)
            return
        if self.has_hand_controller(side):
            self.send_hand_preset(side, open_)
            return
        print(f"ros2-ui: no EE controller for {side}")

    def ee_ui_snapshot(self) -> dict[str, Any]:
        """Per-side gripper/hand availability for the Control tab."""
        sides: dict[str, Any] = {}
        for side, label_grip, label_hand in (
            ("left", "Left Gripper", "Left Hand"),
            ("right", "Right Gripper", "Right Hand"),
        ):
            if self.gripper_handler(side) is not None:
                is_open = self.gripper_is_open(side)
                percent = self._gripper_percent.get(side)
                if percent is None and is_open is not None:
                    percent = 1.0 if is_open else 0.0
                sides[side] = {
                    "kind": "gripper",
                    "label": label_grip,
                    "is_open": is_open,
                    "percent": percent,
                    "percent_available": self.gripper_percent_available(side),
                }
            elif self.has_hand_controller(side):
                pos = self.joint_category_positions(f"{side}_hand")
                is_open = None
                if pos:
                    is_open = (sum(pos) / len(pos)) < 0.5
                sides[side] = {
                    "kind": "hand",
                    "label": label_hand,
                    "is_open": is_open,
                    "dof": len(pos) if pos else None,
                }
        return {"sides": sides, "available": bool(sides)}

    def send_joint_positions(self, category: str, positions: list[float]) -> None:
        if category == "left_hand":
            self.send_hand_positions("left", positions)
        elif category == "right_hand":
            self.send_hand_positions("right", positions)
        else:
            print(f"ros2-ui: joint send not exposed for category {category!r}")

    def waist_enabled(self) -> bool:
        try:
            return self._iface.get_waist_lifting_enabled() is True
        except Exception:
            return False

    def send_waist_relative(self, dx: float = 0.0, dz: float = 0.0, dphi: float = 0.0) -> None:
        print("ros2-ui: waist not exposed in FSM-first panel yet")

    # --- Keyboard teleop (cmd_vel / arm twist) ------------------------------

    def arm_handler(self, side: str) -> Any | None:
        if side == "left":
            return getattr(self._iface, "left_arm_handler", None)
        if side == "right":
            return getattr(self._iface, "right_arm_handler", None)
        return None

    def _ensure_cmd_vel_pub(self) -> bool:
        if self._cmd_vel_pub is not None:
            return True
        if not self._chassis_enabled:
            return False
        node = getattr(self._iface, "robot_node", None)
        if node is None:
            return False
        try:
            from geometry_msgs.msg import Twist

            self._cmd_vel_pub = node.create_publisher(Twist, "cmd_vel", 10)
            log.debug("ros2-ui", "teleop cmd_vel publisher ready")
            return True
        except Exception as exc:
            print(f"ros2-ui: cmd_vel publisher failed: {exc}")
            return False

    def teleop_target_options(self) -> list[str]:
        """Targets valid for the live FSM / WBC / chassis setup."""
        opts: list[str] = []
        if self._ensure_cmd_vel_pub():
            opts.append(TELEOP_CHASSIS)

        if self.get_fsm_state() != FSM_OCS2:
            return opts

        wbc = self.wbc_ui_snapshot() if self.is_wbc else None
        for side, label in (("left", TELEOP_LEFT_ARM), ("right", TELEOP_RIGHT_ARM)):
            handler = self.arm_handler(side)
            if handler is None or getattr(handler, "twist_pub", None) is None:
                continue
            if wbc is not None and not wbc.get(f"{side}_arm", False):
                continue
            opts.append(label)
        if (
            wbc is not None
            and self.body_teleop_available()
            and wbc.get("body_mode") not in (None, "BODY_FREE")
        ):
            opts.append(TELEOP_BODY)
        if (
            wbc is not None
            and wbc.get("head_mode") == "HEAD_TRACKING"
            and self.head_teleop_available()
        ):
            opts.append(TELEOP_HEAD)
        return opts

    def body_teleop_available(self) -> bool:
        return getattr(self._iface, "body_target_twist_pub", None) is not None

    def _resolve_body_frame_id(self, frame: str | None) -> str:
        name = (frame or "Base").strip().lower()
        if name in ("body", "ee", "local", "tool", "tcp"):
            return self._body_frame or self._base_frame
        if name in ("world", "global", "odom"):
            return self._world_frame
        return self._base_frame

    def send_body_relative(
        self,
        dx: float,
        dy: float,
        dz: float,
        dyaw: float = 0.0,
        droll: float = 0.0,
        dpitch: float = 0.0,
        *,
        frame: str = "Base",
    ) -> None:
        """One body Cartesian jog step (body mode is auto-switched to TRACKING)."""
        frame_id = self._resolve_body_frame_id(frame)
        self._bg(
            "body-relative",
            lambda: self._iface.send_body_relative(
                float(dx),
                float(dy),
                float(dz),
                float(droll),
                float(dpitch),
                float(dyaw),
                frame_id=frame_id,
            ),
        )

    def send_body_velocity(
        self,
        linear: tuple[float, float, float],
        angular: tuple[float, float, float],
        *,
        frame: str | None = None,
    ) -> None:
        """Publish body Cartesian velocity via ``body_target/twist`` or ``/twist/stamped``."""
        if self._iface is None:
            return
        frame_id = ""
        if frame is not None and frame.strip().lower() != self.twist_frame.lower():
            frame_id = self._resolve_body_frame_id(frame)

        def _publish() -> None:
            if frame_id:
                self._iface.send_body_velocity(linear, angular, frame_id=frame_id)
            else:
                self._iface.send_body_velocity(linear, angular)

        is_nonzero = any(abs(float(v)) >= 1e-9 for v in (*linear, *angular))
        wbc_state = getattr(self._iface, "wbc_state", None)
        body_tracking_state = getattr(self._iface, "BODY_MODE_TO_STATE", {}).get(
            "BODY_TRACKING"
        )
        needs_switch = (
            is_nonzero
            and body_tracking_state is not None
            and (
                wbc_state is None
                or getattr(wbc_state, "body_state", None) != body_tracking_state
            )
        )
        if needs_switch:
            self._bg("body-velocity", _publish)
            return
        try:
            with self._lock:
                _publish()
        except Exception as exc:
            print(f"ros2-ui: body velocity failed: {exc}")

    def head_teleop_available(self) -> bool:
        """True when the interface exposes ``head_target/twist``."""
        return getattr(self._iface, "head_target_twist_pub", None) is not None

    def _resolve_head_frame_id(self, frame: str | None) -> str:
        name = (frame or "Base").strip().lower()
        if name in ("head", "ee", "local", "tool", "tcp"):
            return (
                self._head_frame
                or getattr(
                    getattr(self._iface, "config", None),
                    "head_marker_link_name",
                    "",
                )
                or "head_link2"
            )
        if name in ("world", "global", "odom"):
            return self._world_frame
        return self._base_frame

    def send_head_relative(
        self,
        dx: float,
        dy: float,
        dz: float,
        dyaw: float = 0.0,
        droll: float = 0.0,
        dpitch: float = 0.0,
        *,
        frame: str = "Base",
    ) -> None:
        """One head Cartesian jog step via ``head_target/relative``."""
        if self._iface is None:
            return
        frame_id = self._resolve_head_frame_id(frame)
        self._bg(
            "head-relative",
            lambda: self._iface.send_head_relative(
                float(dx),
                float(dy),
                float(dz),
                float(droll),
                float(dpitch),
                float(dyaw),
                frame_id=frame_id,
            ),
        )

    def send_head_velocity(
        self,
        linear: tuple[float, float, float],
        angular: tuple[float, float, float],
        *,
        frame: str | None = None,
    ) -> None:
        """Publish head Cartesian velocity via ``head_target/twist`` or ``/twist/stamped``."""
        if self._iface is None:
            return
        frame_id = ""
        if frame is not None and frame.strip().lower() != self.twist_frame.lower():
            frame_id = self._resolve_head_frame_id(frame)
        try:
            with self._lock:
                if frame_id:
                    self._iface.send_head_velocity(linear, angular, frame_id=frame_id)
                else:
                    self._iface.send_head_velocity(linear, angular)
        except Exception as exc:
            print(f"ros2-ui: head velocity failed: {exc}")

    def send_cmd_vel(self, vx: float, vy: float, wz: float) -> None:
        """Publish chassis Twist on ``cmd_vel`` (call from the UI thread each frame)."""
        if not self._ensure_cmd_vel_pub():
            return
        from geometry_msgs.msg import Twist

        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        try:
            with self._lock:
                self._cmd_vel_pub.publish(msg)
        except Exception as exc:
            print(f"ros2-ui: cmd_vel publish failed: {exc}")

    def _resolve_arm_frame_id(self, side: str, frame: str | None) -> str:
        name = (frame or "Base").strip().lower()
        if name in ("ee", "tool", "tcp"):
            return self._ee_frames.get(side) or f"{side}_eef"
        if name in ("world", "global", "odom"):
            return self._world_frame
        return self._base_frame

    def send_arm_relative(
        self,
        side: str,
        dx: float,
        dy: float,
        dz: float,
        dyaw: float = 0.0,
        droll: float = 0.0,
        dpitch: float = 0.0,
        *,
        frame: str = "Base",
    ) -> None:
        """One arm Cartesian jog via ``<side>_target/relative`` (TwistStamped).

        The controller transforms ``header.frame_id`` into its base frame with
        TF, so no manual rotation is needed here. ``frame`` maps to:
        Base -> base_footprint, EE -> <side>_eef, World -> world.
        """
        handler = self.arm_handler(side)
        if handler is None:
            return
        frame_id = self._resolve_arm_frame_id(side, frame)
        self._bg(
            f"arm-relative-{side}",
            lambda: handler.send_relative(
                float(dx),
                float(dy),
                float(dz),
                float(droll),
                float(dpitch),
                float(dyaw),
                frame_id=frame_id,
            ),
        )

    def send_arm_velocity(
        self,
        side: str,
        linear: tuple[float, float, float],
        angular: tuple[float, float, float],
        *,
        frame: str | None = None,
    ) -> None:
        """Publish arm Cartesian velocity via ``*/twist`` or ``*/twist/stamped``.

        When ``frame`` is ``None`` (e.g. zero-latch on stop) or matches
        ``self.twist_frame`` (controller base frame), publishes unstamped
        ``Twist`` on ``<side>_target/twist``. Otherwise resolves ``frame``
        (``Base``, ``EE``, ``World``) to a TF ``frame_id`` and publishes
        ``TwistStamped`` on ``<side>_target/twist/stamped``.
        """
        handler = self.arm_handler(side)
        if handler is None:
            return
        frame_id = ""
        if frame is not None and frame.strip().lower() != self.twist_frame.lower():
            frame_id = self._resolve_arm_frame_id(side, frame)
        try:
            with self._lock:
                if frame_id:
                    handler.send_velocity(linear, angular, frame_id=frame_id)
                else:
                    handler.send_velocity(linear, angular)
        except Exception as exc:
            print(f"ros2-ui: {side} arm velocity failed: {exc}")

__all__ = [
    "Ros2ControlBackend",
    "ensure_ros2_robot_interface_importable",
    "fsm_label",
    "FSM_HOME",
    "FSM_HOLD",
    "FSM_OCS2",
    "FSM_MOVEJ",
    "TELEOP_CHASSIS",
    "TELEOP_LEFT_ARM",
    "TELEOP_RIGHT_ARM",
    "TELEOP_BODY",
    "TELEOP_HEAD",
    "wbc_body_mode_options",
    "wbc_head_mode_options",
    "_JOINT_CATEGORIES",
]

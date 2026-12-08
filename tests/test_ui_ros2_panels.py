"""Unit tests for Control-tab helpers (no ROS / RenderApp)."""

from __future__ import annotations

from fasim_motrix.ui_ros2_backend import (
    FSM_HOLD,
    FSM_HOME,
    FSM_MOVEJ,
    FSM_OCS2,
)
from fasim_motrix.ui_ros2_panels import (
    Ros2ControlPanel,
    _fsm_action_options,
    _wbc_should_rebuild,
)


class FakeActions:
    """Stand-in for ui.ToggleGroupState (is_changed / value / setters)."""

    def __init__(self, options=()):
        self.options = list(options)
        self.value: list[str] = []
        self._changed = False
        self.cleared: list[list[str]] = []

    def is_changed(self):
        changed, self._changed = self._changed, False
        return changed

    def click(self, label):
        self.value = [label]
        self._changed = True

    def set_value(self, value):
        assert all(v in self.options for v in value)
        self.value = list(value)
        self._changed = True
        self.cleared.append(list(value))

    def set_options(self, options, *, value=None):
        assert value is None or all(v in options for v in value)
        self.options = list(options)
        self.value = list(value or [])
        self._changed = True


class FakeBackend:
    def __init__(self):
        self.fsm_calls: list[int] = []
        self.pose_calls = 0
        self.ee_calls: list[tuple[str, bool]] = []
        self.body_calls: list[tuple[float, float, float, float]] = []
        self.body_vel_calls: list[tuple] = []
        self.head_vel_calls: list[tuple] = []
        self.arm_calls: list[tuple] = []
        self.arm_rel_calls: list[tuple] = []
        self.mode_calls: list[str] = []
        self.joint_calls: list[tuple[str, list[float]]] = []
        self.twist_frame = "Base"  # fixed-base test default

    def send_fsm(self, command):
        self.fsm_calls.append(command)

    def switch_pose(self):
        self.pose_calls += 1

    def send_ee(self, side, open_):
        self.ee_calls.append((side, bool(open_)))

    def send_mode(self, command):
        self.mode_calls.append(str(command))

    def send_joint_commands(self, category, positions):
        self.joint_calls.append((str(category), [float(p) for p in positions]))

    def send_body_relative(
        self, dx, dy, dz, dyaw=0.0, droll=0.0, dpitch=0.0, **kwargs
    ):
        self.body_calls.append((dx, dy, dz, dyaw, droll, dpitch))

    def send_body_velocity(self, linear, angular, **kwargs):
        self.body_vel_calls.append((linear, angular, kwargs.get("frame")))

    def send_head_velocity(self, linear, angular, **kwargs):
        self.head_vel_calls.append((linear, angular, kwargs.get("frame")))

    def send_cmd_vel(self, *args):
        pass

    def send_arm_velocity(self, side, linear, angular, **kwargs):
        self.arm_calls.append((side, linear, angular, kwargs.get("frame")))

    def send_arm_relative(
        self,
        side,
        dx,
        dy,
        dz,
        dyaw=0.0,
        droll=0.0,
        dpitch=0.0,
        *,
        frame="Base",
    ):
        self.arm_rel_calls.append(
            (side, dx, dy, dz, dyaw, droll, dpitch, frame)
        )


def _panel(fsm, actions):
    backend = FakeBackend()
    ui_state = {"ready": True, "fsm": fsm, "show_wbc": False, "wbc": None, "ee": None, "teleop_options": []}
    panel = Ros2ControlPanel(
        backend,
        {"fsm_actions": actions},
        render=None,
        frames={},
        ui_state=ui_state,
    )
    return panel, backend


class StaleActions:
    """Handle replaced by a Frame rebuild (Motrix raises ReferenceError)."""

    @property
    def options(self):
        raise ReferenceError("element replaced")

    value = []

    def is_changed(self):
        raise ReferenceError("element replaced")

    def set_value(self, value):
        raise ReferenceError("element replaced")

    def set_options(self, options, *, value=None):
        raise ReferenceError("element replaced")


class FakeSelect:
    def __init__(self, options, value):
        self.options = list(options)
        self.value = value
        self._changed = False

    def is_changed(self):
        changed, self._changed = self._changed, False
        return changed

    def set_options(self, options, *, value=None):
        self.options = list(options)
        if value is not None:
            self.value = value
        self._changed = True

    def set_value(self, value):
        assert value in self.options
        self.value = value
        self._changed = True

    def click(self, value):
        assert value in self.options
        self.value = value
        self._changed = True


class FakeTextInput:
    def __init__(self, value, *, submitted=False):
        self.value = value
        self.submitted = submitted

    def is_submitted(self):
        return self.submitted


class FakeButton:
    def __init__(self):
        self.clicked = False

    def is_clicked(self):
        clicked, self.clicked = self.clicked, False
        return clicked

    def click(self):
        self.clicked = True


def test_fsm_action_options():
    assert _fsm_action_options(False, FSM_HOLD) == ()
    assert _fsm_action_options(True, None) == ()
    assert _fsm_action_options(True, FSM_HOLD) == ("HOME", "OCS2", "MOVEJ")
    assert _fsm_action_options(True, FSM_HOME) == ("HOLD", "Switch pose")
    assert _fsm_action_options(True, FSM_OCS2) == ("HOLD",)
    assert _fsm_action_options(True, FSM_MOVEJ) == ("HOLD",)
    # Unknown / unsupported states expose no actions.
    assert _fsm_action_options(True, 99) == ()


def test_fsm_actions_ignores_labels_invalid_for_state():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)

    actions.click("OCS2")  # stale label, not valid in OCS2
    panel._poll_fsm_actions()

    assert backend.fsm_calls == []
    assert actions.value == []


def test_stale_fsm_action_handle_does_not_raise():
    panel, backend = _panel(FSM_HOLD, StaleActions())

    panel._poll_fsm_actions()  # must not raise
    panel._apply_fsm_actions()  # must not raise
    assert backend.fsm_calls == []


def test_wbc_should_rebuild_only_on_first_show():
    # HOLD→OCS2 first time: construct the panel.
    assert _wbc_should_rebuild(show_wbc=True, widgets_mounted=False) is True
    # Subsequent HOLD→OCS2: keep existing CheckboxGroup/Select widgets.
    assert _wbc_should_rebuild(show_wbc=True, widgets_mounted=True) is False
    # OCS2→HOLD: do not tear the panel down (that would hitch on the way back).
    assert _wbc_should_rebuild(show_wbc=False, widgets_mounted=True) is False
    assert _wbc_should_rebuild(show_wbc=False, widgets_mounted=False) is False


def test_head_mode_options_follow_controller_capability():
    from types import SimpleNamespace

    from fasim_motrix.ui_ros2_backend import wbc_head_mode_options

    # Galbot Golf: task config has no headTrackingEE block; gaze/coupling are on.
    cap = SimpleNamespace(
        head_tracking_ee_enabled=False,
        head_midpoint_gaze_enabled=True,
        has_head_coupling=True,
    )
    assert wbc_head_mode_options(cap) == [
        "HEAD_DISABLE",
        "HEAD_GAZE",
        "HEAD_FORWARD",
    ]
    assert wbc_head_mode_options(None) == ["HEAD_DISABLE"]

    cap.head_tracking_ee_enabled = True
    assert wbc_head_mode_options(cap) == [
        "HEAD_DISABLE",
        "HEAD_TRACKING",
        "HEAD_GAZE",
        "HEAD_FORWARD",
    ]


def test_arm_teleop_uses_velocity_for_all_frames():
    class Input:
        def is_key_pressed(self, key):
            return key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    backend.twist_frame = "World"
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Left arm"], "Left arm")

    for frame in ("Base", "EE", "World"):
        panel._ui["teleop_frame"] = frame
        panel._poll_teleop()
        side, linear, angular, call_frame = backend.arm_calls[-1]
        assert side == "left" and linear[0] > 0 and angular == (0.0, 0.0, 0.0)
        assert call_frame == frame
    assert backend.arm_rel_calls == []


def test_backend_send_arm_velocity_routes_frame_id():
    from fasim_motrix.ui_ros2_backend import Ros2ControlBackend

    class _FakeHandler:
        def __init__(self):
            self.calls = []

        def send_velocity(self, linear, angular, frame_id: str = ""):
            self.calls.append((linear, angular, frame_id))

    left = _FakeHandler()
    right = _FakeHandler()
    iface = type(
        "FakeIface",
        (),
        {"left_arm_handler": left, "right_arm_handler": right},
    )()

    mobile = Ros2ControlBackend(
        iface,
        mobile_base=True,
        world_frame="world",
        base_frame="base_footprint",
        left_ee_frame="left_tcp",
    )
    mobile.send_arm_velocity("left", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    mobile.send_arm_velocity("left", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    mobile.send_arm_velocity("left", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="EE")
    mobile.send_arm_velocity("left", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert left.calls == [
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "base_footprint"),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "left_tcp"),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
    ]

    fixed = Ros2ControlBackend(
        iface,
        mobile_base=False,
        world_frame="world",
        base_frame="base_footprint",
        right_ee_frame="",
    )
    fixed.send_arm_velocity("right", (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    fixed.send_arm_velocity("right", (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="EE")
    fixed.send_arm_velocity("right", (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    assert right.calls == [
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), "right_eef"),
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), "world"),
    ]


def test_body_and_head_teleop_use_velocity_for_all_frames():
    class Input:
        def __init__(self, active=True):
            self.active = active

        def is_key_pressed(self, key):
            return self.active and key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    backend.twist_frame = "World"
    inp = Input(True)
    panel._render = type("Render", (), {"input": inp})()
    panel._ui["teleop_options"] = ["Body", "Head"]
    panel._h["teleop_target"] = FakeSelect(["Body", "Head"], "Body")

    panel._ui["teleop_target"] = "Body"
    for frame in ("Base", "Body", "World"):
        panel._ui["teleop_frame"] = frame
        panel._poll_teleop()
        linear, angular, call_frame = backend.body_vel_calls[-1]
        assert linear[0] > 0 and angular == (0.0, 0.0, 0.0)
        assert call_frame == frame
    inp.active = False
    panel._poll_teleop()
    assert backend.body_vel_calls[-1] == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None)
    assert backend.body_calls == []

    inp.active = True
    panel._ui["teleop_target"] = "Head"
    panel._h["teleop_target"].set_value("Head")
    for frame in ("Base", "Head", "World"):
        panel._ui["teleop_frame"] = frame
        panel._poll_teleop()
        linear, angular, call_frame = backend.head_vel_calls[-1]
        assert linear[0] > 0 and angular == (0.0, 0.0, 0.0)
        assert call_frame == frame
    inp.active = False
    panel._poll_teleop()
    assert backend.head_vel_calls[-1] == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None)


def test_backend_send_body_and_head_velocity_routes_frame_id():
    from fasim_motrix.ui_ros2_backend import Ros2ControlBackend

    class _FakeIface:
        BODY_MODE_TO_STATE = {"BODY_TRACKING": 2}

        def __init__(self):
            self.body_target_twist_pub = object()
            self.head_target_twist_pub = object()
            self.wbc_state = type("Wbc", (), {"body_state": 2})()
            self.config = type("Cfg", (), {"head_marker_link_name": "head_link2"})()
            self.body_calls = []
            self.head_calls = []

        def send_body_velocity(self, linear, angular, frame_id: str = ""):
            self.body_calls.append((linear, angular, frame_id))

        def send_head_velocity(self, linear, angular, frame_id: str = ""):
            self.head_calls.append((linear, angular, frame_id))

    iface = _FakeIface()
    mobile = Ros2ControlBackend(
        iface,
        mobile_base=True,
        world_frame="world",
        base_frame="base_footprint",
        body_frame="body_link3",
        head_frame="head_link2",
    )
    assert mobile.body_teleop_available() is True
    assert mobile.head_teleop_available() is True

    mobile.send_body_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    mobile.send_body_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    mobile.send_body_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Body")
    mobile.send_body_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert iface.body_calls == [
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "base_footprint"),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "body_link3"),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
    ]

    mobile.send_head_velocity((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    mobile.send_head_velocity((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    mobile.send_head_velocity((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Head")
    mobile.send_head_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert iface.head_calls == [
        ((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), "base_footprint"),
        ((0.05, 0.0, 0.0), (0.0, 0.0, 0.0), "head_link2"),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
    ]

    iface.body_calls.clear()
    iface.head_calls.clear()
    fixed = Ros2ControlBackend(
        iface,
        mobile_base=False,
        world_frame="world",
        base_frame="base_footprint",
        body_frame="",
        head_frame="",
    )
    fixed.send_body_velocity((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    fixed.send_body_velocity((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Body")
    fixed.send_body_velocity((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    assert iface.body_calls == [
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), "base_footprint"),
        ((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), "world"),
    ]
    fixed.send_head_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Base")
    fixed.send_head_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="Head")
    fixed.send_head_velocity((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), frame="World")
    assert iface.head_calls == [
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), ""),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "head_link2"),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), "world"),
    ]

    iface.body_target_twist_pub = None
    iface.head_target_twist_pub = None
    assert fixed.body_teleop_available() is False
    assert fixed.head_teleop_available() is False


def test_arrow_mode_pitch_roll_maps_arrows_to_rotation():
    class Input:
        def is_key_pressed(self, key):
            return key in ("up", "left")

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._ui["teleop_frame"] = "Base"
    panel._ui["teleop_arrow_mode"] = "Pitch / Roll"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Left arm"], "Left arm")

    panel._poll_teleop()

    side, linear, angular, call_frame = backend.arm_calls[-1]
    assert side == "left"
    assert linear == (0.0, 0.0, 0.0)
    assert angular[0] > 0 and angular[1] > 0 and angular[2] == 0
    assert call_frame == "Base"
    assert backend.arm_rel_calls == []


def test_movej_joint_values_are_clamped_to_limits():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_MOVEJ, actions)
    panel._ui["joints"] = {
        "left_arm": {
            "label": "Left arm",
            "names": ["left_joint1"],
            "positions": [0.0],
        }
    }
    panel._ui["joint_category"] = "left_arm"
    panel._ui["joint_limits"] = {"left_joint1": (-0.2, 0.2)}
    panel._h["joint_category"] = FakeSelect(["Left arm"], "Left arm")
    panel._h["joint_inputs"] = {"left_joint1": FakeTextInput("0.5")}
    send = FakeButton()
    panel._h["joint_send"] = send

    send.click()
    panel._poll_joint()

    assert backend.joint_calls == [("left_arm", [0.2])]


def test_movej_submit_clamps_displayed_value():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_MOVEJ, actions)
    panel._ui["joints"] = {
        "left_arm": {
            "label": "Left arm",
            "names": ["left_joint1"],
            "positions": [0.0],
        }
    }
    panel._ui["joint_category"] = "left_arm"
    panel._ui["joint_limits"] = {"left_joint1": (-0.2, 0.2)}
    panel._h["joint_category"] = FakeSelect(["Left arm"], "Left arm")
    panel._h["joint_inputs"] = {
        "left_joint1": FakeTextInput("0.5", submitted=True)
    }

    panel._poll_joint()

    assert panel._ui["joint_override"] == {"left_joint1": 0.2}
    assert "joint" in panel._rebuild_queue
    assert backend.joint_calls == []


def test_wbc_gizmo_overlay_marks_control_points():
    import numpy as np

    from fasim_motrix.ui_gizmos import WbcGizmoOverlay

    class Gizmos:
        def __init__(self):
            self.axes = []
            self.spheres = []
            self.lines = []

        def draw_axes(self, pos, rot, length=1.0):
            self.axes.append((tuple(pos), tuple(rot), length))

        def draw_sphere(self, radius, pos, color=None):
            self.spheres.append((radius, tuple(pos)))

        def draw_line(self, start, end, color=None):
            self.lines.append((tuple(start), tuple(end)))

    class Render:
        def __init__(self):
            self.gizmos = Gizmos()

    class Model:
        link_names = [
            "/World/Galbot_G1/Arms/left_link7",
            "/World/Galbot_G1/Arms/left_link7/Galbot_Gripper/gripper_flange",
            "/World/Galbot_G1/Arms/right_link7",
            "/World/Galbot_G1/Arms/right_link7/Galbot_Gripper/gripper_flange",
            "/World/Galbot_G1/torso_base_link",
            "/World/Galbot_G1/Head/head_link2",
        ]

        def get_link_poses(self, data, indices=None):
            return np.array(
                [[0.1, 0.2, 0.3, 0, 0, 0, 1] for _ in indices], dtype=np.float32
            )

    render = Render()
    ui = {
        "fsm": FSM_OCS2,
        "wbc": {
            "left_arm": True,
            "right_arm": True,
            "body_mode": "BODY_TRACKING",
            "head_mode": "HEAD_TRACKING",
            "targets": {
                "body": (0.5, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0),
            },
        },
    }
    overlay = WbcGizmoOverlay(render, Model(), ui)
    overlay.poll(data=None)

    assert len(overlay._links) == 4
    # Arm fallback prefers the gripper end (matches the EE target frame), not
    # the wrist link.
    assert Model.link_names[overlay._links["left_arm"]].endswith("gripper_flange")
    assert Model.link_names[overlay._links["right_arm"]].endswith("gripper_flange")
    assert len(render.gizmos.axes) == 4
    assert len(render.gizmos.spheres) == 4
    # Body marker uses the controller's current target, not the link pose.
    assert any(abs(p[0] - 0.5) < 1e-6 and abs(p[2] - 0.8) < 1e-6 for _, p in render.gizmos.spheres)

    # Body gizmo is only meaningful for BODY_TRACKING teleop; head only for
    # HEAD_TRACKING. BODY_RELATIVE + HEAD_GAZE should draw arms only.
    gaze_render = Render()
    gaze_ui = {
        "fsm": FSM_OCS2,
        "wbc": {
            "left_arm": True,
            "right_arm": True,
            "body_mode": "BODY_RELATIVE",
            "head_mode": "HEAD_GAZE",
        },
    }
    WbcGizmoOverlay(gaze_render, Model(), gaze_ui).poll(data=None)
    assert len(gaze_render.gizmos.axes) == 2
    assert len(gaze_render.gizmos.spheres) == 2

    ui["fsm"] = FSM_HOLD
    overlay.poll(data=None)
    assert len(render.gizmos.axes) == 4  # nothing drawn outside OCS2


def test_ros2_control_panel_attach_defers_until_bind_render(monkeypatch):
    from fasim_motrix.ui_ros2_panels import Ros2ControlPanelAttach

    class ConnectableBackend(FakeBackend):
        is_connected = True
        is_wbc = False
        joint_limits: dict[str, tuple[float, float]] = {}

        def __init__(self):
            super().__init__()
            self.closed = False

        def poll(self):
            pass

        def get_fsm_state(self):
            return FSM_HOLD

        def wbc_ui_snapshot(self):
            return None

        def ee_ui_snapshot(self):
            return {}

        def joint_ui_snapshot(self):
            return {}

        def teleop_target_options(self):
            return []

        def close(self):
            self.closed = True

    fake_backend = ConnectableBackend()
    monkeypatch.setattr(
        "fasim_motrix.ui_ros2_panels.Ros2ControlBackend.connect",
        lambda **kwargs: fake_backend,
    )

    class FakeRender:
        def rebuild(self, _frame):
            pass

        def is_key_pressed(self, _key):
            return False

    handles = {
        "fsm_actions": FakeActions(),
        "teleop_target": FakeActions(),
    }
    attach = Ros2ControlPanelAttach(
        handles=handles,
        render=None,
        frames={"wbc": object(), "ee": object(), "teleop": object(), "joint": object()},
        ui_state={},
    )
    attach._thread.join(timeout=2.0)
    # Without a bound render handle, poll() is a safe no-op.
    attach.poll()
    assert attach.panel is None

    attach.bind_render(FakeRender())
    attach.poll()
    assert attach.panel is not None
    attach.close()
    assert fake_backend.closed is True

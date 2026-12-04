"""Unit tests for Control-tab helpers (no ROS / RenderApp)."""

from __future__ import annotations

from fasim_motrix.ui_ros2_backend import (
    FSM_HOLD,
    FSM_HOME,
    FSM_MOVEJ,
    FSM_OCS2,
    fsm_label,
)
from fasim_motrix.ui_ros2_panels import (
    Ros2ControlPanel,
    _fsm_action_options,
    _wbc_should_rebuild,
    build_ros2_control_tab,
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
        self, dx, dy, dz, dyaw=0.0, droll=0.0, dpitch=0.0
    ):
        self.body_calls.append((dx, dy, dz, dyaw, droll, dpitch))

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


def test_fsm_actions_click_dispatches_without_rebuild():
    actions = FakeActions(("HOME", "OCS2", "MOVEJ"))
    panel, backend = _panel(FSM_HOLD, actions)

    actions.click("OCS2")
    panel._poll_fsm_actions()

    assert backend.fsm_calls == [FSM_OCS2]
    assert actions.value == []  # toggled back off in place
    assert panel._rebuild_queue == []


def test_fsm_actions_ignores_labels_invalid_for_state():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)

    actions.click("OCS2")  # stale label, not valid in OCS2
    panel._poll_fsm_actions()

    assert backend.fsm_calls == []
    assert actions.value == []


def test_fsm_actions_switch_pose_only_in_home():
    actions = FakeActions(("HOLD", "Switch pose"))
    panel, backend = _panel(FSM_HOME, actions)

    actions.click("Switch pose")
    panel._poll_fsm_actions()

    assert backend.pose_calls == 1
    assert backend.fsm_calls == []


def test_apply_fsm_actions_swaps_options_in_place():
    actions = FakeActions(("HOME", "OCS2", "MOVEJ"))
    panel, _ = _panel(FSM_HOLD, actions)
    panel._apply_fsm_actions()
    assert actions.options == ["HOME", "OCS2", "MOVEJ"]

    panel._ui["fsm"] = FSM_OCS2
    panel._apply_fsm_actions()
    assert actions.options == ["HOLD"]
    assert actions.value == []
    assert panel._rebuild_queue == []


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


def test_stale_fsm_action_handle_does_not_raise():
    panel, backend = _panel(FSM_HOLD, StaleActions())

    panel._poll_fsm_actions()  # must not raise
    panel._apply_fsm_actions()  # must not raise
    assert backend.fsm_calls == []


def test_fsm_label():
    assert fsm_label(None) == "—"
    assert fsm_label(FSM_HOLD) == "HOLD"
    assert fsm_label(FSM_OCS2) == "OCS2"
    assert fsm_label(FSM_HOME) == "HOME"


def test_fsm_action_options():
    assert _fsm_action_options(False, FSM_HOLD) == ()
    assert _fsm_action_options(True, None) == ()
    assert _fsm_action_options(True, FSM_HOLD) == ("HOME", "OCS2", "MOVEJ")
    assert _fsm_action_options(True, FSM_HOME) == ("HOLD", "Switch pose")
    assert _fsm_action_options(True, FSM_OCS2) == ("HOLD",)
    assert _fsm_action_options(True, FSM_MOVEJ) == ("HOLD",)
    # Unknown / unsupported states expose no actions.
    assert _fsm_action_options(True, 99) == ()


def test_build_ros2_control_tab_frames():
    panel, handles, frames, ui_state = build_ros2_control_tab()
    assert panel is not None
    assert "fsm" in frames and "wbc" in frames and "ee" in frames
    assert "teleop" in frames
    assert "status" not in frames and "actions" not in frames
    assert ui_state["ready"] is False
    assert ui_state["fsm"] is None
    assert ui_state["show_wbc"] is False
    assert ui_state["ee"] is None
    assert ui_state["teleop_options"] == []
    # FSM status/actions are static widgets updated in place — no per-state
    # ``to_*`` button handles that would need a Frame rebuild.
    assert "fsm_actions" in handles
    assert "fsm_status" not in handles
    for key in ("to_home", "to_hold", "to_ocs2", "to_movej", "switch_pose"):
        assert key not in handles
    assert "teleop_target" not in handles
    assert "ee_toggles" not in handles


def test_wbc_should_rebuild_only_on_first_show():
    # HOLD→OCS2 first time: construct the panel.
    assert _wbc_should_rebuild(show_wbc=True, widgets_mounted=False) is True
    # Subsequent HOLD→OCS2: keep existing CheckboxGroup/Select widgets.
    assert _wbc_should_rebuild(show_wbc=True, widgets_mounted=True) is False
    # OCS2→HOLD: do not tear the panel down (that would hitch on the way back).
    assert _wbc_should_rebuild(show_wbc=False, widgets_mounted=True) is False
    assert _wbc_should_rebuild(show_wbc=False, widgets_mounted=False) is False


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


def test_apply_wbc_mode_options_expands_head_modes():
    body = FakeSelect(["BODY_FREE"], "BODY_FREE")
    head = FakeSelect(["HEAD_DISABLE"], "HEAD_DISABLE")
    panel, _ = _panel(FSM_OCS2, FakeActions(("HOLD",)))
    panel._h["wbc_body"] = body
    panel._h["wbc_head"] = head

    panel._apply_wbc_mode_options(
        {
            "body_options": ["BODY_FREE", "BODY_RELATIVE"],
            "head_options": ["HEAD_DISABLE", "HEAD_GAZE", "HEAD_FORWARD"],
        }
    )

    assert body.options == ["BODY_FREE", "BODY_RELATIVE"]
    assert body.value == "BODY_FREE"
    assert head.options == ["HEAD_DISABLE", "HEAD_GAZE", "HEAD_FORWARD"]
    assert head.value == "HEAD_DISABLE"


def test_ee_percent_select_dispatches_percent():
    backend_calls = []

    class EEBackend(FakeBackend):
        def send_gripper_percent(self, side, percent):
            backend_calls.append((side, percent))

    actions = FakeActions(("HOLD",))
    panel, _ = _panel(FSM_HOLD, actions)
    panel._backend = EEBackend()
    sel = FakeSelect([f"{p}%" for p in range(0, 101, 5)], "25%")
    panel._h["ee_pct_left"] = sel
    panel._ui["ee"] = {
        "sides": {"left": {"kind": "gripper", "label": "Left Gripper", "is_open": False}}
    }

    sel.click("50%")
    panel._poll_ee_buttons()

    assert backend_calls == [("left", 0.5)]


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

    # Head gizmo is only meaningful for HEAD_TRACKING teleop.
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


def test_ee_mode_row_dispatches_open_close():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_HOLD, actions)
    mode = FakeSelect(["Close", "Open"], "Close")
    panel._h["ee_mode_left"] = mode
    panel._ui["ee"] = {
        "sides": {"left": {"kind": "gripper", "label": "Left Gripper", "is_open": False}}
    }

    mode.click("Open")
    panel._poll_ee_buttons()

    assert backend.ee_calls == [("left", True)]


def test_teleop_body_target_sends_relative_jog():
    class Input:
        def is_key_pressed(self, key):
            return key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Body"]
    panel._ui["teleop_target"] = "Body"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Body"], "Body")

    panel._poll_teleop()

    assert len(backend.body_calls) == 1
    dx, dy, dz, dyaw, droll, dpitch = backend.body_calls[0]
    assert dx > 0 and dy == 0 and dz == 0 and dyaw == 0
    assert droll == 0 and dpitch == 0


def test_teleop_target_select_switch_to_body():
    class Input:
        def is_key_pressed(self, key):
            return key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Body"]
    panel._ui["teleop_target"] = "Chassis"
    sel = FakeSelect(["Chassis", "Body"], "Chassis")
    panel._h["teleop_target"] = sel

    sel.click("Body")
    panel._poll_teleop()

    assert panel._ui["teleop_target"] == "Body"
    assert len(backend.body_calls) == 1


def test_arm_frame_select_is_passed_to_twist():
    class Input:
        def is_key_pressed(self, key):
            return key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._ui["teleop_frame"] = "Base"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Left arm"], "Left arm")
    frame = FakeSelect(["Base", "EE", "World"], "Base")
    panel._h["teleop_frame"] = frame

    frame.click("EE")
    panel._poll_teleop()

    assert panel._ui["teleop_frame"] == "EE"
    assert backend.arm_rel_calls
    side, dx, dy, dz, dyaw, droll, dpitch, used_frame = backend.arm_rel_calls[-1]
    assert side == "left"
    assert dx > 0 and dy == 0 and dz == 0 and dyaw == 0
    assert droll == 0 and dpitch == 0
    assert used_frame == "EE"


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

    side, linear, angular, _ = backend.arm_calls[-1]
    assert side == "left"
    assert linear == (0.0, 0.0, 0.0)
    assert angular[0] > 0 and angular[1] > 0 and angular[2] == 0
    assert backend.arm_rel_calls == []


def test_mobile_base_uses_velocity_only_for_world_frame():
    class Input:
        def is_key_pressed(self, key):
            return key == "w"

    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    backend.twist_frame = "World"
    panel._render = type("Render", (), {"input": Input()})()
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._ui["teleop_frame"] = "Base"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Left arm"], "Left arm")

    panel._poll_teleop()
    assert backend.arm_rel_calls, "mobile Base must use stamped relative"
    assert not backend.arm_calls

    panel._ui["teleop_frame"] = "World"
    panel._poll_teleop()
    assert backend.arm_calls, "mobile World must use non-stamped twist"
    side, linear, angular, _ = backend.arm_calls[-1]
    assert side == "left" and linear[0] > 0


def test_teleop_target_category_change_requests_rebuild():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Chassis"
    sel = FakeSelect(["Chassis", "Left arm"], "Chassis")
    panel._h["teleop_target"] = sel

    sel.click("Left arm")
    panel._poll_teleop()

    assert "teleop" in panel._rebuild_queue


def test_arrow_mode_change_requests_rebuild():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._ui["teleop_options"] = ["Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._ui["teleop_arrow_mode"] = "Z / Yaw"
    panel._h["teleop_target"] = FakeSelect(["Left arm"], "Left arm")
    arrow = FakeSelect(["Z / Yaw", "Pitch / Roll"], "Z / Yaw")
    panel._h["teleop_arrow_mode"] = arrow

    arrow.click("Pitch / Roll")
    panel._poll_teleop()

    assert panel._ui["teleop_arrow_mode"] == "Pitch / Roll"
    assert "teleop" in panel._rebuild_queue


class FakeMulti:
    def __init__(self, options, value=()):
        self.options = list(options)
        self.value = list(value)
        self._changed = False

    def is_changed(self):
        changed, self._changed = self._changed, False
        return changed

    def click(self, label):
        if label in self.value:
            self.value.remove(label)
        else:
            self.value.append(label)
        self._changed = True

    def set_value(self, value):
        self.value = list(value)
        self._changed = True


def test_wbc_arms_toggle_group_enables_left_arm():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_HOLD, actions)
    panel._ui["show_wbc"] = True
    panel._ui["wbc"] = {
        "left_arm": False,
        "right_arm": False,
        "bimanual": False,
    }
    arms = FakeMulti(["Left arm", "Right arm"])
    panel._h["wbc_arms"] = arms

    arms.click("Left arm")
    panel._poll_wbc()

    assert backend.mode_calls == ["LEFT_ARM_ENABLE"]
    assert arms.value == ["Left arm"]


def test_wbc_extras_toggle_group_bimanual_lock():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_HOLD, actions)
    panel._ui["show_wbc"] = True
    panel._ui["wbc"] = {
        "left_arm": True,
        "right_arm": True,
        "bimanual": False,
        "home_joint": False,
        "has_bimanual": True,
        "has_home": True,
    }
    extras = FakeMulti(["Bimanual lock", "Joint reference"])
    panel._h["wbc_extras"] = extras

    extras.click("Bimanual lock")
    panel._poll_wbc()

    assert backend.mode_calls == ["ARMS_COUPLED"]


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


def test_movej_send_joint_positions_group():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_MOVEJ, actions)
    panel._ui["joints"] = {
        "left_arm": {
            "label": "Left arm",
            "names": ["left_joint1", "left_joint2"],
            "positions": [0.1, 0.2],
        }
    }
    panel._ui["joint_category"] = "left_arm"
    panel._h["joint_category"] = FakeSelect(["Left arm"], "Left arm")
    panel._h["joint_inputs"] = {
        "left_joint1": FakeTextInput("0.30"),
        "left_joint2": FakeTextInput("0.40"),
    }
    send = FakeButton()
    panel._h["joint_send"] = send

    send.click()
    panel._poll_joint()

    assert backend.joint_calls == [("left_arm", [0.3, 0.4])]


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


class FakeKeyInput:
    def __init__(self, keys=()):
        self.keys = set(keys)

    def is_key_just_pressed(self, key):
        if key in self.keys:
            self.keys.remove(key)
            return True
        return False


def _render_with(keys=()):
    return type("Render", (), {"input": FakeKeyInput(keys)})()


def test_enter_cycles_teleop_target():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = _render_with({"enter"})
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Chassis"
    panel._h["teleop_target"] = FakeSelect(["Chassis", "Left arm"], "Chassis")

    panel._poll_shortcuts()

    assert panel._ui["teleop_target"] == "Left arm"
    assert "teleop" in panel._rebuild_queue


def test_space_toggles_active_arm_gripper():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = _render_with({"space"})
    panel._ui["teleop_options"] = ["Chassis", "Left arm"]
    panel._ui["teleop_target"] = "Left arm"
    panel._ui["ee"] = {
        "sides": {"left": {"kind": "gripper", "label": "Left Gripper", "is_open": False}}
    }

    panel._poll_shortcuts()

    assert backend.ee_calls == [("left", True)]


def test_space_ignored_for_chassis_target():
    actions = FakeActions(("HOLD",))
    panel, backend = _panel(FSM_OCS2, actions)
    panel._render = _render_with({"space"})
    panel._ui["teleop_options"] = ["Chassis"]
    panel._ui["teleop_target"] = "Chassis"
    panel._ui["ee"] = {
        "sides": {"left": {"kind": "gripper", "label": "Left Gripper", "is_open": False}}
    }

    panel._poll_shortcuts()

    assert backend.ee_calls == []

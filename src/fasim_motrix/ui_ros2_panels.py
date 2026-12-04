"""MotrixSim Control tab — FSM panel aligned with ros2-viser FSMPanel.

FSM actions are a static ``ui.ToggleGroup`` whose options change with the FSM;
the visible buttons already reflect the current state, so there is no separate
state label. Switching states rebuilds no ``ui.Frame`` (no layout pass, no stale
handles, no click suppression). Motrix UI has no ``widget.visible``; the WBC section still uses
a ``Frame`` and is built once on the first OCS2 entry. Section headers stay
fixed. HOME has no confirm dialog (sim-only; real-robot confirm stays in
ros2-viser).
"""

from __future__ import annotations

import threading
import time
from typing import Any

from fasim_motrix.ui_ros2_backend import (
    FSM_HOLD,
    FSM_HOME,
    FSM_MOVEJ,
    FSM_OCS2,
    TELEOP_BODY,
    TELEOP_CHASSIS,
    TELEOP_HEAD,
    TELEOP_LEFT_ARM,
    TELEOP_RIGHT_ARM,
    Ros2ControlBackend,
)

_UNSET = object()

_WBC_LEFT = "Left arm"
_WBC_RIGHT = "Right arm"
_WBC_BIMANUAL = "Bimanual lock"
_WBC_HOME_JOINT = "Joint reference"
_WBC_ARM_OPTS = (_WBC_LEFT, _WBC_RIGHT)


# Action row per FSM (same rules as viser FSMPanel.update). Options are
# swapped in place with ToggleGroup.set_options(); no Frame rebuild needed.
_FSM_ACTION_OPTIONS: dict[int, tuple[str, ...]] = {
    FSM_HOME: ("HOLD", "Switch pose"),
    FSM_HOLD: ("HOME", "OCS2", "MOVEJ"),
    FSM_OCS2: ("HOLD",),
    FSM_MOVEJ: ("HOLD",),
}

_FSM_COMMAND_BY_LABEL = {
    "HOME": FSM_HOME,
    "HOLD": FSM_HOLD,
    "OCS2": FSM_OCS2,
    "MOVEJ": FSM_MOVEJ,
}


def _teleop_category(target: str | None) -> str:
    if target == TELEOP_CHASSIS:
        return "chassis"
    if target in (TELEOP_LEFT_ARM, TELEOP_RIGHT_ARM):
        return "arm"
    return "other"


def _fsm_action_options(ready: bool, fsm: int | None) -> tuple[str, ...]:
    """Valid action labels for the live FSM (empty while loading / unknown)."""
    if not ready or fsm is None:
        return ()
    return _FSM_ACTION_OPTIONS.get(int(fsm), ())


def _wbc_should_rebuild(*, show_wbc: bool, widgets_mounted: bool) -> bool:
    """Rebuild the WBC Frame only to construct it the first time.

    The panel stays mounted in every FSM state so mode edits made before OCS2
    preset the next entry; tearing it down / rebuilding would hitch
    ``RenderApp.sync``. Motrix UI has no widget.visible.
    """
    return bool(show_wbc) and not widgets_mounted


_TELEOP_CHASSIS_LIN = 0.35  # m/s
_TELEOP_CHASSIS_ANG = 0.6  # rad/s
# Arm: Base frame uses the non-stamped Twist velocity interface; EE/World use
# stamped relative targets and let the controller resolve the frame via TF.
_TELEOP_ARM_STEP = 0.02  # m per jog (stamped relative)
_TELEOP_ARM_ANG_STEP = 0.03  # rad per jog (stamped relative)
_TELEOP_ARM_PERIOD = 0.05  # s
_TELEOP_ARM_LIN = _TELEOP_ARM_STEP / _TELEOP_ARM_PERIOD  # 0.4 m/s
_TELEOP_ARM_ANG = _TELEOP_ARM_ANG_STEP / _TELEOP_ARM_PERIOD  # 0.6 rad/s
# Body takes relative jog targets (not velocities): 0.02 m per 50 ms ≈ 0.4 m/s.
_TELEOP_BODY_STEP = 0.02  # m per jog
_TELEOP_BODY_ANG_STEP = 0.03  # rad per jog
_TELEOP_BODY_PERIOD = 0.05  # s
# Head target is absolute: small 0.16 m/s / 0.3 rad/s jog steps.
_TELEOP_HEAD_STEP = 0.008  # m per jog
_TELEOP_HEAD_ANG_STEP = 0.015  # rad per jog
_TELEOP_HEAD_PERIOD = 0.05  # s
# Keys that drive teleop — also suppress Control-tab clicks while held so egui
# focus / post-rebuild false ``is_clicked`` cannot fire FSM switches mid-drive.
_TELEOP_MOVE_KEYS = ("w", "a", "s", "d", "up", "down", "left", "right")


def build_ros2_control_tab():
    """Declare Control tab; return ``(view, handles, frames, ui_state)``."""
    from motrixsim import ui

    handles: dict[str, Any] = {}
    ui_state: dict[str, Any] = {
        "ready": False,
        "fsm": None,
        "show_wbc": False,
        "wbc": None,  # snapshot dict from backend, or None
        "ee": None,  # gripper / hand snapshot from backend
        "teleop_options": [],
        "teleop_target": None,
        "teleop_frame": "Base",
        "teleop_arrow_mode": "Z / Yaw",
        "joints": {},
        "joint_category": None,
        "gizmos_enabled": True,
        "chassis_enabled": False,
    }

    def _build_fsm() -> None:
        """Action row only: the available buttons already reflect the FSM."""
        with ui.Column():
            # Empty options while loading; the panel swaps in the live action set.
            # Empty label: the section title already says FSM.
            handles["fsm_actions"] = ui.ToggleGroup(
                "",
                options=[],
                value=[],
                columns=None,
            )

    def _build_wbc_hint() -> None:
        """Pre-OCS2 hint: WBC edits are queued for the next OCS2 entry."""
        with ui.Column():
            if not ui_state.get("ready") or not ui_state.get("show_wbc"):
                return
            if ui_state.get("fsm") != FSM_OCS2:
                ui.Text(
                    "WBC mode edits will take effect on the next OCS2 entry."
                )

    def _build_wbc() -> None:
        """WBC controls — only while OCS2 + is_wbc (same as RViz / viser)."""
        with ui.Column():
            if not ui_state.get("ready") or not ui_state.get("show_wbc"):
                for key in ("wbc_arms", "wbc_extras", "wbc_body", "wbc_head"):
                    handles.pop(key, None)
                return

            snap = ui_state.get("wbc") or {}
            # Build real widgets even while waiting so we don't follow
            # a "Loading" placeholder with a second, hitchy widget rebuild.

            arm_sel: list[str] = []
            if snap.get("left_arm"):
                arm_sel.append(_WBC_LEFT)
            if snap.get("right_arm"):
                arm_sel.append(_WBC_RIGHT)
            # "Arms" label and the toggle buttons share one row.
            with ui.Row():
                ui.Text("Arms")
                handles["wbc_arms"] = ui.ToggleGroup(
                    "",
                    options=list(_WBC_ARM_OPTS),
                    value=arm_sel,
                    columns=None,
                )

            extra_opts: list[str] = []
            extra_sel: list[str] = []
            if snap.get("has_bimanual", True):
                extra_opts.append(_WBC_BIMANUAL)
                if snap.get("bimanual"):
                    extra_sel.append(_WBC_BIMANUAL)
            if snap.get("has_home", True):
                extra_opts.append(_WBC_HOME_JOINT)
                if snap.get("home_joint"):
                    extra_sel.append(_WBC_HOME_JOINT)
            if extra_opts:
                handles["wbc_extras"] = ui.ToggleGroup(
                    "",
                    options=extra_opts,
                    value=extra_sel,
                    columns=None,
                )
            else:
                handles.pop("wbc_extras", None)

            body_opts = list(snap.get("body_options") or ["BODY_RELATIVE"])
            head_opts = list(snap.get("head_options") or ["HEAD_GAZE"])
            body_val = snap.get("body_mode") or body_opts[0]
            head_val = snap.get("head_mode") or head_opts[0]
            if body_val not in body_opts:
                body_opts = body_opts + [body_val]
            if head_val not in head_opts:
                head_opts = head_opts + [head_val]
            handles["wbc_body"] = ui.Select(
                "Body mode", options=body_opts, value=body_val
            )
            handles["wbc_head"] = ui.Select(
                "Head mode", options=head_opts, value=head_val
            )

    def _build_joint() -> None:
        """MOVEJ joint-position commands grouped by body/head/left/right."""
        with ui.Column():
            for key in ("joint_category", "joint_inputs", "joint_send", "joint_refresh"):
                handles.pop(key, None)
            if not ui_state.get("ready"):
                ui.Text("Loading…")
                return
            if ui_state.get("fsm") != FSM_MOVEJ:
                ui.Text("Joint commands available in MOVEJ")
                return
            joints = ui_state.get("joints") or {}
            if not joints:
                ui.Text("Waiting for joint state…")
                return
            cats = list(joints)
            cat = ui_state.get("joint_category")
            if cat not in cats:
                cat = cats[0]
                ui_state["joint_category"] = cat
            handles["joint_category"] = ui.Select(
                "Group",
                options=[str(joints[c].get("label") or c) for c in cats],
                value=str(joints[cat].get("label") or cat),
            )
            handles["joint_inputs"] = {}
            names = list(joints[cat].get("names") or [])
            positions = list(joints[cat].get("positions") or [])
            limits = ui_state.get("joint_limits") or {}
            # One-shot clamped values so an out-of-range entry can be shown
            # trimmed even though TextInputState has no set_value().
            overrides = ui_state.pop("joint_override", {}) or {}
            for i, name in enumerate(names):
                pos = overrides.get(
                    name, positions[i] if i < len(positions) else 0.0
                )
                label = name
                lim = limits.get(name)
                if lim is not None:
                    label = f"{name} [{lim[0]:.2f}, {lim[1]:.2f}]"
                handles["joint_inputs"][name] = ui.TextInput(
                    label, value=f"{float(pos):.4f}"
                )
            with ui.Row():
                handles["joint_send"] = ui.Button("Send joint positions")
                handles["joint_refresh"] = ui.Button("Refresh")

    def _build_ee() -> None:
        """Per-side EE row: segmented Close/Open + open-% select."""
        with ui.Column():
            for key in (
                "ee_toggles",
                "ee_mode_left",
                "ee_mode_right",
                "ee_pct_left",
                "ee_pct_right",
            ):
                handles.pop(key, None)

            if not ui_state.get("ready"):
                ui.Text("Loading…")
                return

            snap = ui_state.get("ee") or {}
            sides = snap.get("sides") or {}
            if not sides:
                ui.Text("No gripper / hand controller")
                return

            # Motrix 1.0 has no ui.Slider / native segmented control; a
            # horizontal RadioGroup is the in-place segmented equivalent, and
            # the percent Select publishes the 0..1 target_percent topic.
            pct_options = [f"{p}%" for p in range(0, 101, 5)]
            for side in ("left", "right"):
                info = sides.get(side)
                if not info:
                    continue
                is_open = bool(info.get("is_open"))
                with ui.Row():
                    # Side label, segmented Close/Open and percent all on one row.
                    ui.Text(side.title())
                    handles[f"ee_mode_{side}"] = ui.RadioGroup(
                        "",
                        options=["Close", "Open"],
                        value="Open" if is_open else "Close",
                        direction="horizontal",
                    )
                    if info.get("kind") == "gripper" and info.get(
                        "percent_available"
                    ):
                        percent = info.get("percent")
                        if percent is None:
                            percent = 100.0 if is_open else 0.0
                        snapped = int(round(float(percent) * 100.0 / 5.0) * 5)
                        snapped = min(100, max(0, snapped))
                        handles[f"ee_pct_{side}"] = ui.Select(
                            "",
                            options=pct_options,
                            value=f"{snapped}%",
                        )

    def _build_teleop() -> None:
        """Keyboard teleop target: Chassis (cmd_vel) or OCS2 arms (twist)."""
        with ui.Column():
            handles.pop("teleop_target", None)
            handles.pop("teleop_frame", None)
            handles.pop("teleop_arrow_mode", None)
            handles.pop("gizmos_toggle", None)
            if not ui_state.get("ready"):
                ui.Text("Loading…")
                return
            opts = list(ui_state.get("teleop_options") or [])
            if not opts:
                ui.Text("No teleop target for current FSM")
                return
            current = ui_state.get("teleop_target")
            if current not in opts:
                current = opts[0]
                ui_state["teleop_target"] = current
            handles["teleop_target"] = ui.Select(
                "Target", options=opts, value=str(current)
            )
            target = str(current)
            is_arm = target in (TELEOP_LEFT_ARM, TELEOP_RIGHT_ARM)
            is_chassis = target == TELEOP_CHASSIS

            if is_arm:
                frame = str(ui_state.get("teleop_frame") or "Base")
                if frame not in ("Base", "EE", "World"):
                    frame = "Base"
                handles["teleop_frame"] = ui.Select(
                    "Arm frame",
                    options=["Base", "EE", "World"],
                    value=frame,
                )

            arrow_mode = str(
                ui_state.get("teleop_arrow_mode") or "Z / Yaw"
            )
            if arrow_mode not in ("Z / Yaw", "Pitch / Roll"):
                arrow_mode = "Z / Yaw"
            if not is_chassis:
                handles["teleop_arrow_mode"] = ui.Select(
                    "Arrow axes",
                    options=["Z / Yaw", "Pitch / Roll"],
                    value=arrow_mode,
                )

            handles["gizmos_toggle"] = ui.Checkbox(
                "OCS2 gizmos",
                value=bool(ui_state.get("gizmos_enabled", True)),
            )
            if is_chassis:
                ui.Text("W/S forward · A/D strafe · ←/→ yaw")
            elif arrow_mode == "Pitch / Roll":
                ui.Text("WASD translate · ↑/↓ pitch · ←/→ roll")
            else:
                ui.Text("WASD translate · ↑/↓ height · ←/→ yaw")
            if is_arm:
                ui.Text(
                    "Enter: next target · Space: toggle this arm's gripper"
                )
            else:
                ui.Text("Enter: next target")

    with ui.View(title="Control") as panel:
        with ui.Column():
            # Keep Section outside Frame: recreating the collapsible header on
            # every WBC / EE / Teleop rebuild stalls the whole Control tab.
            with ui.Section("FSM"):
                fsm_frame = ui.Frame(build_fn=_build_fsm)
            with ui.Section("WBC"):
                wbc_frame = ui.Frame(build_fn=_build_wbc)
                wbc_hint_frame = ui.Frame(build_fn=_build_wbc_hint)
            with ui.Section("Joint"):
                joint_frame = ui.Frame(build_fn=_build_joint)
            with ui.Section("EE"):
                ee_frame = ui.Frame(build_fn=_build_ee)
            with ui.Section("Teleop"):
                teleop_frame = ui.Frame(build_fn=_build_teleop)

    frames = {
        "fsm": fsm_frame,
        "wbc": wbc_frame,
        "wbc_hint": wbc_hint_frame,
        "joint": joint_frame,
        "ee": ee_frame,
        "teleop": teleop_frame,
    }
    return panel, handles, frames, ui_state


class Ros2ControlPanelAttach:
    """Connect ``ROS2RobotInterface`` on a worker thread; attach panel on the UI thread.

    Discovery / ``connect()`` can take many seconds on a busy ROS graph. Keeping that
    off the render thread lets physics and PiP start immediately.
    """

    def __init__(
        self,
        *,
        namespace: str = "",
        setup_bash: Any = None,
        handles: dict[str, Any],
        render,
        frames: dict[str, Any],
        ui_state: dict[str, Any],
        chassis_enabled: bool = False,
        mobile_base: bool | None = None,
        world_frame: str = "world",
        base_frame: str = "base_footprint",
        left_ee_frame: str = "",
        right_ee_frame: str = "",
        joint_limits: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self._handles = handles
        self._render = render
        self._frames = frames
        self._ui = ui_state
        self._namespace = namespace
        self._setup_bash = setup_bash
        self._chassis_enabled = bool(chassis_enabled)
        self._mobile_base = mobile_base
        self._world_frame = str(world_frame or "world")
        self._base_frame = str(base_frame or "base_footprint")
        self._left_ee_frame = str(left_ee_frame or "")
        self._right_ee_frame = str(right_ee_frame or "")
        self._joint_limits = dict(joint_limits or {})
        self._ui["chassis_enabled"] = self._chassis_enabled
        self.panel: Ros2ControlPanel | None = None
        self._backend: Ros2ControlBackend | None = None
        self._error: BaseException | None = None
        self._done = False
        self._closed = False
        self._lock = threading.Lock()
        self._ui["ready"] = False
        # The initial Frame builders already declared the loading placeholders.
        # Do not rebuild them here: those direct rebuilds could land after the
        # panel's first poll and put a frame back into its loading state.
        print("ros2-ui: connecting ROS2RobotInterface in background…")
        self._thread = threading.Thread(
            target=self._connect_worker,
            name="fasim-motrix-ros2-ui-connect",
            daemon=True,
        )
        self._thread.start()

    def _connect_worker(self) -> None:
        try:
            backend = Ros2ControlBackend.connect(
                namespace=self._namespace,
                setup_bash=self._setup_bash,
                chassis_enabled=self._chassis_enabled,
                mobile_base=self._mobile_base,
                world_frame=self._world_frame,
                base_frame=self._base_frame,
                left_ee_frame=self._left_ee_frame,
                right_ee_frame=self._right_ee_frame,
                joint_limits=self._joint_limits,
            )
            with self._lock:
                if self._closed:
                    backend.close()
                    return
                self._backend = backend
        except BaseException as exc:
            with self._lock:
                self._error = exc
        finally:
            with self._lock:
                self._done = True

    def poll(self) -> None:
        if self.panel is not None:
            self.panel.poll()
            return

        with self._lock:
            done = self._done
            err = self._error
            backend = self._backend
            closed = self._closed

        if not done or closed:
            return

        if err is not None:
            print(
                f"ros2-ui: Control tab disabled ({err}). "
                "Check ROS setup (--ros2-setup) or pass --no-ros2-ui."
            )
            self._ui["ready"] = False
            self._ui["fsm"] = None
            for name in ("wbc", "ee", "teleop"):
                try:
                    self._render.rebuild(self._frames.get(name))
                except Exception:
                    pass
            # Consume error so we only log once.
            with self._lock:
                self._error = None
                self._backend = None
            return

        if backend is None:
            return

        self.panel = Ros2ControlPanel(
            backend,
            self._handles,
            self._render,
            self._frames,
            self._ui,
        )
        # Ownership moved to the panel.
        with self._lock:
            self._backend = None
        # First poll fills FSM/WBC once the interface is live.
        self.panel.poll()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            backend = self._backend
            self._backend = None
        if self._thread.is_alive():
            self._thread.join(timeout=15.0)
        if self.panel is not None:
            try:
                self.panel.close()
            finally:
                self.panel = None
        elif backend is not None:
            try:
                backend.close()
            except Exception as exc:
                print(f"ros2-ui: stop failed: {exc}")
        # Worker may have finished after join started; close any late backend.
        with self._lock:
            late = self._backend
            self._backend = None
        if late is not None:
            try:
                late.close()
            except Exception as exc:
                print(f"ros2-ui: stop failed: {exc}")


class Ros2ControlPanel:
    """Poll FSM / WBC widgets; rebuild only the WBC/EE/Teleop frames on changes."""

    def __init__(
        self,
        backend: Ros2ControlBackend,
        handles: dict[str, Any],
        render,
        frames: dict[str, Any],
        ui_state: dict[str, Any],
        *,
        status_interval_s: float = 0.25,
    ) -> None:
        self._backend = backend
        self._h = handles
        self._render = render
        self._frames = frames
        self._ui = ui_state
        self._status_interval_s = float(status_interval_s)
        self._last_status = 0.0
        self._layout_ready: Any = _UNSET
        self._layout_fsm: Any = _UNSET
        self._layout_show_wbc: Any = _UNSET
        self._layout_ee_key: Any = _UNSET
        self._layout_teleop_opts: Any = _UNSET
        self._layout_joint_key: Any = _UNSET
        self._layout_wbc_hint_key: Any = _UNSET
        self._fsm_syncing = False
        self._wbc_syncing = False
        # field → (desired, deadline): hold checkbox intent until robot snap catches up.
        self._wbc_pending: dict[str, tuple[Any, float]] = {}
        # Last mode string we published — Select set_value must not re-trigger sends.
        self._last_body_sent: str | None = None
        self._last_head_sent: str | None = None
        self._ee_syncing = False
        self._joint_syncing = False
        # Percent Select values set programmatically; drop their later echo.
        self._ee_pct_echo: dict[str, str] = {}
        self._teleop_syncing = False
        self._teleop_was_moving = False
        self._body_last_pub = 0.0
        self._head_last_pub = 0.0
        self._arm_last_pub = {"left": 0.0, "right": 0.0}
        # After Frame rebuild, egui can report a false button click under the cursor.
        self._suppress_clicks_frames = 0
        # Keep swallowing UI clicks briefly after WASD release (false click → layout hitch).
        self._teleop_click_guard_until = 0.0
        # At most one Frame rebuild per poll — a mode change can queue WBC+EE+teleop.
        self._rebuild_queue: list[str] = []
        # Full WBC CheckboxGroup/Select panel is already in the Frame (kept
        # across OCS2↔HOLD so re-entry does not hitch render.sync).
        self._wbc_widgets_mounted = False
        self._ui["ready"] = True
        self._ui["joint_limits"] = dict(getattr(backend, "joint_limits", {}) or {})

    def close(self) -> None:
        try:
            self._stop_teleop()
        except Exception:
            pass
        self._backend.close()

    def _stop_teleop(self, target: str | None = None) -> None:
        """Zero latched cmd_vel / twist. ``target=None`` clears every channel."""
        was_moving = self._teleop_was_moving
        self._teleop_was_moving = False
        self._body_last_pub = 0.0
        self._head_last_pub = 0.0
        for side in ("left", "right"):
            self._arm_last_pub[side] = 0.0
        # Idle FSM clicks used to publish three zero twists through rclpy for
        # nothing; that contended the ROS lock at exactly the switch moment.
        if not was_moving and target is None:
            return
        zero = (0.0, 0.0, 0.0)
        if target is None or target == TELEOP_CHASSIS:
            self._backend.send_cmd_vel(0.0, 0.0, 0.0)
        if target is None or target == TELEOP_LEFT_ARM:
            self._backend.send_arm_velocity("left", zero, zero)
        if target is None or target == TELEOP_RIGHT_ARM:
            self._backend.send_arm_velocity("right", zero, zero)

    def _input_key_down(self, key: str) -> bool:
        inp = getattr(self._render, "input", None)
        if inp is None:
            return False
        try:
            return bool(inp.is_key_pressed(key))
        except Exception:
            return False

    def _teleop_keys_down(self) -> bool:
        return any(self._input_key_down(k) for k in _TELEOP_MOVE_KEYS)

    def _ui_clicks_suppressed(self) -> bool:
        """True while driving, shortly after key release, or after Frame rebuild."""
        if self._suppress_clicks_frames > 0:
            return True
        if self._teleop_keys_down():
            # Hold the guard past key-up so a deferred egui click cannot flip FSM.
            self._teleop_click_guard_until = time.perf_counter() + 0.2
            return True
        return time.perf_counter() < self._teleop_click_guard_until

    def _drain_fsm_actions(self) -> None:
        """Swallow a queued toggle selection without sending a command."""
        actions = self._h.get("fsm_actions")
        if actions is None:
            return
        try:
            actions.is_changed()
            if actions.value:
                self._fsm_syncing = True
                try:
                    actions.set_value([])
                finally:
                    self._fsm_syncing = False
        except Exception:
            pass

    def _request_rebuild(self, name: str) -> None:
        if name not in self._rebuild_queue:
            self._rebuild_queue.append(name)

    def _rebuild(self, name: str) -> None:
        frame = self._frames.get(name)
        if frame is None:
            return
        try:
            self._render.rebuild(frame)
            # New widgets under the cursor can look "clicked" for a frame or two.
            self._suppress_clicks_frames = max(self._suppress_clicks_frames, 2)
        except Exception as exc:
            print(f"ros2-ui: {name} rebuild failed: {exc}")

    def _run_one_rebuild(self) -> None:
        """Apply a single queued Frame rebuild (spreads the layout cost)."""
        if not self._rebuild_queue:
            return
        name = self._rebuild_queue.pop(0)
        if name == "wbc":
            self._wbc_syncing = True
            try:
                self._rebuild("wbc")
                body = self._h.get("wbc_body")
                head = self._h.get("wbc_head")
                self._last_body_sent = str(body.value) if body and body.value else None
                self._last_head_sent = str(head.value) if head and head.value else None
                self._wbc_pending.clear()
                self._wbc_widgets_mounted = any(
                    self._h.get(k) is not None
                    for k in ("wbc_arms", "wbc_extras", "wbc_body", "wbc_head")
                )
            finally:
                self._wbc_syncing = False
            return
        if name == "wbc_hint":
            self._rebuild("wbc_hint")
            return
        if name == "joint":
            self._joint_syncing = True
            try:
                self._rebuild("joint")
            finally:
                self._joint_syncing = False
            return
        if name == "ee":
            self._ee_syncing = True
            try:
                self._rebuild("ee")
            finally:
                self._ee_syncing = False
            return
        if name == "teleop":
            self._teleop_syncing = True
            try:
                self._rebuild("teleop")
            finally:
                self._teleop_syncing = False
            return
        self._rebuild(name)

    def _apply_fsm_actions(self) -> None:
        """Swap the action row in place (no Frame rebuild on FSM changes)."""
        actions = self._h.get("fsm_actions")
        opts = _fsm_action_options(
            bool(self._ui.get("ready")), self._ui.get("fsm")
        )
        if actions is None:
            return
        try:
            current = tuple(actions.options or ())
        except Exception:
            # Stale handle while a Frame rebuild is being applied — retry next poll.
            return
        if current == opts:
            return
        self._fsm_syncing = True
        try:
            actions.set_options(list(opts), value=[])
        except Exception as exc:
            print(f"ros2-ui: FSM action update failed: {exc}")
        finally:
            self._fsm_syncing = False

    def _poll_fsm_actions(self) -> None:
        """Dispatch a toggle click; the row itself is never rebuilt."""
        if self._ui_clicks_suppressed():
            self._drain_fsm_actions()
            return

        actions = self._h.get("fsm_actions")
        if actions is None or self._fsm_syncing:
            return
        try:
            changed = actions.is_changed()
            selected = [str(v) for v in (actions.value or [])]
        except Exception:
            # Stale handle while a Frame rebuild is being applied.
            return
        if not changed or not selected:
            return
        label = selected[0]

        # Clear the toggle in place. Also drops the echo of our own set_options().
        self._fsm_syncing = True
        try:
            actions.set_value([])
        finally:
            self._fsm_syncing = False

        opts = _fsm_action_options(
            bool(self._ui.get("ready")), self._ui.get("fsm")
        )
        if label not in opts:
            return
        if label == "Switch pose":
            print("ros2-ui: click switch pose")
            self._backend.switch_pose()
            return
        command = _FSM_COMMAND_BY_LABEL.get(label)
        if command is None:
            return
        print(f"ros2-ui: click {label}")
        self._stop_teleop()
        self._backend.send_fsm(command)

    def _poll_shortcuts(self) -> None:
        """Enter cycles teleop target; Space toggles the active arm gripper."""
        inp = getattr(self._render, "input", None)
        if inp is None:
            return
        try:
            enter = bool(inp.is_key_just_pressed("enter"))
            space = bool(inp.is_key_just_pressed("space"))
        except Exception:
            return

        target = str(self._ui.get("teleop_target") or "")
        arm_side = (
            "left"
            if target == TELEOP_LEFT_ARM
            else "right"
            if target == TELEOP_RIGHT_ARM
            else None
        )

        if space and arm_side is not None:
            ee = self._ui.get("ee") or {}
            info = (ee.get("sides") or {}).get(arm_side) or {}
            actual = info.get("is_open")
            want_open = not bool(actual)
            print(
                f"ros2-ui: EE {arm_side} "
                f"{'Open' if want_open else 'Close'} (Space)"
            )
            self._backend.send_ee(arm_side, want_open)
            self._note_pending(f"ee_{arm_side}_open", want_open)
            sel = self._h.get(f"ee_pct_{arm_side}")
            if sel is not None:
                pct = "100%" if want_open else "0%"
                if str(sel.value) != pct:
                    self._ee_pct_echo[arm_side] = pct
                    self._ee_syncing = True
                    try:
                        sel.set_value(pct)
                    finally:
                        self._ee_syncing = False

        # MOVEJ joint text fields also use Enter to submit; don't steal it.
        if not enter or self._ui.get("fsm") == FSM_MOVEJ:
            return
        opts = list(self._ui.get("teleop_options") or [])
        if len(opts) < 2:
            return
        old = self._ui.get("teleop_target")
        try:
            index = opts.index(old)
        except ValueError:
            index = -1
        want = opts[(index + 1) % len(opts)]
        if want == old:
            return
        print(f"ros2-ui: teleop target -> {want} (Enter)")
        self._stop_teleop()
        self._ui["teleop_target"] = want
        sel = self._h.get("teleop_target")
        if sel is not None and not self._teleop_syncing:
            self._teleop_syncing = True
            try:
                sel.set_value(want)
            except Exception:
                pass
            finally:
                self._teleop_syncing = False
        if _teleop_category(want) != _teleop_category(old):
            self._request_rebuild("teleop")

    def _poll_teleop(self) -> None:
        """Drive Chassis cmd_vel or OCS2 arm twist from WASD / arrow keys."""
        h = self._h
        backend = self._backend
        opts = list(self._ui.get("teleop_options") or [])
        sel = h.get("teleop_target")
        if not self._teleop_syncing and sel is not None and sel.is_changed() and sel.value:
            want = str(sel.value)
            old_target = self._ui.get("teleop_target")
            if want in opts and want != old_target:
                print(f"ros2-ui: teleop target -> {want}")
                self._stop_teleop()
                self._ui["teleop_target"] = want
                if _teleop_category(want) != _teleop_category(old_target):
                    # Arm frame / Arrow axes / hint depend on the target kind.
                    self._request_rebuild("teleop")

        frame_sel = h.get("teleop_frame")
        if (
            not self._teleop_syncing
            and frame_sel is not None
            and frame_sel.is_changed()
            and frame_sel.value
        ):
            self._stop_teleop()  # drop a Base-frame velocity latch on switch
            self._ui["teleop_frame"] = str(frame_sel.value)
            print(f"ros2-ui: arm frame -> {frame_sel.value}")
        frame = str(self._ui.get("teleop_frame") or "Base")

        arrow_sel = h.get("teleop_arrow_mode")
        if (
            not self._teleop_syncing
            and arrow_sel is not None
            and arrow_sel.is_changed()
            and arrow_sel.value
        ):
            new_mode = str(arrow_sel.value)
            if new_mode != self._ui.get("teleop_arrow_mode"):
                self._ui["teleop_arrow_mode"] = new_mode
                # Hint text depends on the arrow mode.
                self._request_rebuild("teleop")
        arrow_mode = str(
            self._ui.get("teleop_arrow_mode") or "Z / Yaw"
        )
        pitch_roll = arrow_mode == "Pitch / Roll"

        gizmos = h.get("gizmos_toggle")
        if gizmos is not None and gizmos.is_changed():
            self._ui["gizmos_enabled"] = bool(gizmos.value)

        target = self._ui.get("teleop_target")
        if not opts:
            if self._teleop_was_moving:
                self._stop_teleop()
            return
        if target not in opts:
            target = opts[0]
            self._ui["teleop_target"] = target
            if sel is not None and not self._teleop_syncing:
                self._teleop_syncing = True
                try:
                    sel.set_value(target)
                finally:
                    self._teleop_syncing = False

        if getattr(self._render, "input", None) is None:
            return

        _down = self._input_key_down

        # WASD translation; arrows: chassis yaw / arm up-down + yaw.
        forward = 1.0 if (_down("w") or _down("up")) else 0.0
        back = 1.0 if (_down("s") or _down("down")) else 0.0
        left = 1.0 if _down("a") else 0.0
        right = 1.0 if _down("d") else 0.0
        turn_l = 1.0 if _down("left") else 0.0
        turn_r = 1.0 if _down("right") else 0.0
        # For arms, Up/Down also raise/lower; for chassis Up/Down already map to forward.
        up = 1.0 if (_down("up") and target != TELEOP_CHASSIS) else 0.0
        down = 1.0 if (_down("down") and target != TELEOP_CHASSIS) else 0.0
        if target != TELEOP_CHASSIS:
            # Arms: W/S only for X; Up/Down for Z (don't double-count Up/Down on forward).
            forward = 1.0 if _down("w") else 0.0
            back = 1.0 if _down("s") else 0.0

        moving = any((forward, back, left, right, turn_l, turn_r, up, down))

        def _rot_axes(lin_step: float, ang_step: float):
            """Return (dz, dpitch, droll, dyaw) for the selected arrow mode."""
            if pitch_roll:
                return (
                    0.0,
                    ang_step * (up - down),
                    ang_step * (turn_l - turn_r),
                    0.0,
                )
            return (
                lin_step * (up - down),
                0.0,
                0.0,
                ang_step * (turn_l - turn_r),
            )

        # Publish only while moving (and one zero edge on release) — idle zero spam
        # contended the ROS lock every render frame and hitch the sim.
        if moving:
            if target == TELEOP_CHASSIS:
                backend.send_cmd_vel(
                    _TELEOP_CHASSIS_LIN * (forward - back),
                    _TELEOP_CHASSIS_LIN * (left - right),
                    _TELEOP_CHASSIS_ANG * (turn_l - turn_r),
                )
            elif target in (TELEOP_LEFT_ARM, TELEOP_RIGHT_ARM):
                side = "left" if target == TELEOP_LEFT_ARM else "right"
                now = time.perf_counter()
                controller_frame = str(
                    getattr(self._backend, "twist_frame", "Base")
                )
                if frame.strip().lower() == controller_frame.lower():
                    # Base frame == controller frame: no TF needed, use the
                    # non-stamped Twist velocity latch (smoother than jog steps).
                    if pitch_roll:
                        linear = (
                            _TELEOP_ARM_LIN * (forward - back),
                            _TELEOP_ARM_LIN * (left - right),
                            0.0,
                        )
                        angular = (
                            _TELEOP_ARM_ANG * (turn_l - turn_r),
                            _TELEOP_ARM_ANG * (up - down),
                            0.0,
                        )
                    else:
                        linear = (
                            _TELEOP_ARM_LIN * (forward - back),
                            _TELEOP_ARM_LIN * (left - right),
                            _TELEOP_ARM_LIN * (up - down),
                        )
                        angular = (
                            0.0,
                            0.0,
                            _TELEOP_ARM_ANG * (turn_l - turn_r),
                        )
                    backend.send_arm_velocity(side, linear, angular)
                    self._arm_last_pub[side] = now
                elif now - self._arm_last_pub[side] >= _TELEOP_ARM_PERIOD:
                    self._arm_last_pub[side] = now
                    dz, dpitch, droll, dyaw = _rot_axes(
                        _TELEOP_ARM_STEP, _TELEOP_ARM_ANG_STEP
                    )
                    backend.send_arm_relative(
                        side,
                        _TELEOP_ARM_STEP * (forward - back),
                        _TELEOP_ARM_STEP * (left - right),
                        dz,
                        dyaw=dyaw,
                        droll=droll,
                        dpitch=dpitch,
                        frame=frame,
                    )
            elif target == TELEOP_BODY:
                now = time.perf_counter()
                if now - self._body_last_pub >= _TELEOP_BODY_PERIOD:
                    self._body_last_pub = now
                    dz, dpitch, droll, dyaw = _rot_axes(
                        _TELEOP_BODY_STEP, _TELEOP_BODY_ANG_STEP
                    )
                    backend.send_body_relative(
                        _TELEOP_BODY_STEP * (forward - back),
                        _TELEOP_BODY_STEP * (left - right),
                        dz,
                        dyaw=dyaw,
                        droll=droll,
                        dpitch=dpitch,
                    )
            elif target == TELEOP_HEAD:
                now = time.perf_counter()
                if now - self._head_last_pub >= _TELEOP_HEAD_PERIOD:
                    self._head_last_pub = now
                    dz, dpitch, droll, dyaw = _rot_axes(
                        _TELEOP_HEAD_STEP, _TELEOP_HEAD_ANG_STEP
                    )
                    backend.send_head_relative(
                        _TELEOP_HEAD_STEP * (forward - back),
                        _TELEOP_HEAD_STEP * (left - right),
                        dz,
                        dyaw=dyaw,
                        droll=droll,
                        dpitch=dpitch,
                    )
            self._teleop_was_moving = True
        elif self._teleop_was_moving:
            self._stop_teleop(target)

    def _ee_side_open(self, snap: dict[str, Any], side: str) -> bool | None:
        """Live open state for one side, with a short-lived pending intent."""
        info = (snap.get("sides") or {}).get(side) or {}
        pending = self._wbc_pending.get(f"ee_{side}_open")
        if pending is not None:
            desired, deadline = pending
            if time.perf_counter() <= deadline and info.get("is_open") != desired:
                return bool(desired)
        actual = info.get("is_open")
        return None if actual is None else bool(actual)

    def _apply_ee_values(self, snap: dict[str, Any]) -> None:
        sides = snap.get("sides") or {}
        if not sides:
            return
        self._ee_syncing = True
        try:
            for side in ("left", "right"):
                info = sides.get(side) or {}
                if not info:
                    continue
                mode = self._h.get(f"ee_mode_{side}")
                open_state = self._ee_side_open(snap, side)
                if mode is not None and open_state is not None:
                    desired = "Open" if open_state else "Close"
                    if str(mode.value) != desired:
                        mode.set_value(desired)

                sel = self._h.get(f"ee_pct_{side}")
                if sel is None or info.get("kind") != "gripper":
                    continue
                percent = info.get("percent")
                if percent is None:
                    continue
                target = f"{min(100, max(0, int(round(float(percent) * 20) * 5)))}%"
                if target != str(sel.value):
                    self._ee_pct_echo[side] = target
                    sel.set_value(target)
        finally:
            self._ee_syncing = False

    def _poll_ee_buttons(self) -> None:
        h = self._h
        backend = self._backend
        if self._ee_syncing or self._ui_clicks_suppressed():
            return
        snap = self._ui.get("ee") or {}
        sides = snap.get("sides") or {}
        if not sides:
            return

        # Continuous open-% selects first; a percent command owns that side.
        for side in ("left", "right"):
            sel = h.get(f"ee_pct_{side}")
            if sel is None or not sel.is_changed():
                continue
            value = str(sel.value or "")
            echo = self._ee_pct_echo.pop(side, None)
            if echo is not None and value == echo:
                continue
            try:
                percent = int(value.rstrip("%")) / 100.0
            except ValueError:
                continue
            print(f"ros2-ui: EE {side} open {percent:.0%}")
            backend.send_gripper_percent(side, percent)
            # Keep the segmented Close/Open row independent: it reflects full
            # open/close commands, not the partial ratio.

        # Per-side segmented Close/Open row (same row as the percent select).
        for side in ("left", "right"):
            mode = h.get(f"ee_mode_{side}")
            if mode is None or not mode.is_changed():
                continue
            want_open = str(mode.value) == "Open"
            pending = self._wbc_pending.get(f"ee_{side}_open")
            if (
                pending is not None
                and time.perf_counter() <= pending[1]
                and want_open == bool(pending[0])
            ):
                # Echo of _apply_ee_values(); the command is already queued.
                continue
            info = sides.get(side) or {}
            actual = info.get("is_open")
            if actual is not None and want_open == bool(actual):
                continue
            print(f"ros2-ui: EE {side} {'Open' if want_open else 'Close'}")
            backend.send_ee(side, want_open)
            self._note_pending(f"ee_{side}_open", want_open)
            sel = h.get(f"ee_pct_{side}")
            if sel is not None:
                target = "100%" if want_open else "0%"
                if str(sel.value) != target:
                    self._ee_pct_echo[side] = target
                    self._ee_syncing = True
                    try:
                        sel.set_value(target)
                    finally:
                        self._ee_syncing = False

    def _poll_joint(self) -> None:
        """Send MOVEJ joint positions for the selected category."""
        if self._ui.get("fsm") != FSM_MOVEJ or self._joint_syncing:
            return
        h = self._h
        joints = self._ui.get("joints") or {}
        if not joints:
            return

        cat_sel = h.get("joint_category")
        if cat_sel is not None and cat_sel.is_changed() and cat_sel.value:
            label = str(cat_sel.value)
            label_to_cat = {
                str(v.get("label") or c): c for c, v in joints.items()
            }
            cat = label_to_cat.get(label)
            if cat is not None and cat != self._ui.get("joint_category"):
                self._ui["joint_category"] = cat
                self._ui.pop("joint_override", None)
                self._request_rebuild("joint")
            return

        refresh = h.get("joint_refresh")
        if refresh is not None and refresh.is_clicked():
            self._ui.pop("joint_override", None)
            self._request_rebuild("joint")
            return

        inputs = h.get("joint_inputs")
        if inputs is None:
            return
        cat = self._ui.get("joint_category")
        names = list((joints.get(cat) or {}).get("names") or [])
        limits = self._ui.get("joint_limits") or {}

        def _collect() -> tuple[list[float], int] | None:
            values: list[float] = []
            clamped = 0
            for name in names:
                field = inputs.get(name)
                if field is None:
                    return None
                try:
                    value = float(str(field.value).strip())
                except ValueError:
                    print(
                        f"ros2-ui: invalid joint value for {name}: "
                        f"{field.value!r}"
                    )
                    return None
                lim = limits.get(name)
                if lim is not None:
                    bounded = min(float(lim[1]), max(float(lim[0]), value))
                    if bounded != value:
                        print(
                            f"ros2-ui: clamp {name} {value:.4f} -> "
                            f"{bounded:.4f} [{lim[0]:.2f}, {lim[1]:.2f}]"
                        )
                        clamped += 1
                    value = bounded
                values.append(value)
            return values, clamped

        # Enter in any field: trim out-of-range values and re-render the inputs
        # with the clamped numbers (does not send).
        if any(
            getattr(field, "is_submitted", lambda: False)()
            for field in inputs.values()
        ):
            collected = _collect()
            if collected is None:
                return
            values, clamped = collected
            if clamped:
                self._ui["joint_override"] = dict(zip(names, values))
                self._request_rebuild("joint")
            return

        send = h.get("joint_send")
        if send is None or not send.is_clicked():
            return
        collected = _collect()
        if collected is None:
            return
        values, clamped = collected
        if clamped:
            print(f"ros2-ui: clamped {clamped} joint value(s) to URDF limits")
            # Preserve the trimmed numbers when the frame is rebuilt.
            self._ui["joint_override"] = dict(zip(names, values))
            self._request_rebuild("joint")
        if values:
            print(
                f"ros2-ui: send {cat} joint positions "
                f"({len(values)} values)"
            )
            self._backend.send_joint_commands(str(cat), values)

    def _note_pending(self, field: str, desired: Any, *, hold_s: float = 1.5) -> None:
        self._wbc_pending[field] = (desired, time.perf_counter() + hold_s)

    def _effective_snap(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Robot snap with unresolved user intents overlaid (avoids UI snap-back)."""
        now = time.perf_counter()
        out = dict(snap)
        expired: list[str] = []
        for field, (desired, deadline) in self._wbc_pending.items():
            if now > deadline or out.get(field) == desired:
                expired.append(field)
                continue
            out[field] = desired
        for field in expired:
            self._wbc_pending.pop(field, None)
        return out

    def _poll_wbc(self) -> None:
        """Apply user edits. Ignore sync echoes: only send when UI ≠ robot snap."""
        if not self._ui.get("show_wbc") or self._wbc_syncing or self._ui_clicks_suppressed():
            return
        h = self._h
        backend = self._backend
        snap = self._ui.get("wbc") or {}
        if snap.get("waiting"):
            return

        arms = h.get("wbc_arms")
        if arms is not None and arms.is_changed():
            if snap.get("bimanual"):
                # Coupled: arm toggles are locked; snap UI back.
                self._apply_wbc_values(snap)
            else:
                cur = set(arms.value or [])
                want_left = _WBC_LEFT in cur
                want_right = _WBC_RIGHT in cur
                if want_left != bool(snap.get("left_arm")):
                    cmd = "LEFT_ARM_ENABLE" if want_left else "LEFT_ARM_DISABLE"
                    print(f"ros2-ui: WBC {_WBC_LEFT} {'ON' if want_left else 'OFF'}")
                    backend.send_mode(cmd)
                    self._note_pending("left_arm", want_left)
                if want_right != bool(snap.get("right_arm")):
                    cmd = "RIGHT_ARM_ENABLE" if want_right else "RIGHT_ARM_DISABLE"
                    print(f"ros2-ui: WBC {_WBC_RIGHT} {'ON' if want_right else 'OFF'}")
                    backend.send_mode(cmd)
                    self._note_pending("right_arm", want_right)

        extras = h.get("wbc_extras")
        if extras is not None and extras.is_changed():
            cur = set(extras.value or [])
            want_bi = _WBC_BIMANUAL in cur
            want_home = _WBC_HOME_JOINT in cur
            both_arms = bool(snap.get("left_arm")) and bool(snap.get("right_arm"))

            if want_bi != bool(snap.get("bimanual")):
                if not snap.get("has_bimanual", True) or (want_bi and not both_arms):
                    # Illegal toggle (capability / arms off) — revert.
                    self._apply_wbc_values(snap)
                else:
                    cmd = "ARMS_COUPLED" if want_bi else "ARMS_INDEPENDENT"
                    print(f"ros2-ui: WBC {_WBC_BIMANUAL} {'ON' if want_bi else 'OFF'}")
                    backend.send_mode(cmd)
                    self._note_pending("bimanual", want_bi)

            if want_home != bool(snap.get("home_joint")):
                if not snap.get("has_home", True):
                    self._apply_wbc_values(snap)
                else:
                    cmd = "HOME_JOINT_ON" if want_home else "HOME_JOINT_OFF"
                    print(f"ros2-ui: WBC {_WBC_HOME_JOINT} {'ON' if want_home else 'OFF'}")
                    backend.send_mode(cmd)
                    self._note_pending("home_joint", want_home)

        body = h.get("wbc_body")
        if body is not None and body.is_changed() and body.value:
            want = str(body.value)
            # Do not compare against robot snap / set_value — that loop caused
            # FREE↔RELATIVE oscillation (~1 command per render frame).
            if want != self._last_body_sent:
                print(f"ros2-ui: body mode {want}")
                backend.send_mode(want)
                self._last_body_sent = want

        head = h.get("wbc_head")
        if head is not None and head.is_changed() and head.value:
            want = str(head.value)
            if want != self._last_head_sent:
                print(f"ros2-ui: head mode {want}")
                backend.send_mode(want)
                self._last_head_sent = want

    def _arm_selection(self, snap: dict[str, Any]) -> list[str]:
        selected: list[str] = []
        if snap.get("left_arm"):
            selected.append(_WBC_LEFT)
        if snap.get("right_arm"):
            selected.append(_WBC_RIGHT)
        return selected

    def _extra_selection(self, snap: dict[str, Any]) -> list[str]:
        selected: list[str] = []
        if snap.get("has_bimanual", True) and snap.get("bimanual"):
            selected.append(_WBC_BIMANUAL)
        if snap.get("has_home", True) and snap.get("home_joint"):
            selected.append(_WBC_HOME_JOINT)
        return selected

    def _apply_wbc_values(self, snap: dict[str, Any]) -> None:
        """Sync checkboxes only. Body/Head Selects are user-owned after frame build."""
        if snap.get("waiting"):
            return
        view = self._effective_snap(snap)
        self._wbc_syncing = True
        try:
            arms = self._h.get("wbc_arms")
            if arms is not None:
                selected = self._arm_selection(view)
                if list(arms.value or []) != selected:
                    arms.set_value(selected)

            extras = self._h.get("wbc_extras")
            if extras is not None:
                selected = self._extra_selection(view)
                if list(extras.value or []) != selected:
                    extras.set_value(selected)
        finally:
            self._wbc_syncing = False

    def _apply_wbc_mode_options(self, snap: dict[str, Any]) -> None:
        """Expand/shrink body+head mode choices when WBC capability arrives."""
        widgets = (
            (self._h.get("wbc_body"), "body_options"),
            (self._h.get("wbc_head"), "head_options"),
        )
        self._wbc_syncing = True
        try:
            for widget, opts_key in widgets:
                if widget is None:
                    continue
                opts = list(snap.get(opts_key) or ())
                if not opts:
                    continue
                current = str(widget.value) if widget.value else opts[0]
                if current not in opts:
                    current = opts[0]
                if list(widget.options or ()) != opts:
                    widget.set_options(opts, value=current)
        except Exception as exc:
            print(f"ros2-ui: WBC mode option update failed: {exc}")
        finally:
            self._wbc_syncing = False

    def _sync_layout(self, fsm: int | None) -> None:
        """Apply in-place FSM updates; queue Frame rebuilds for WBC/EE/teleop."""
        ready = bool(self._ui.get("ready"))
        show_wbc = bool(self._ui.get("show_wbc"))
        snap = self._ui.get("wbc") if isinstance(self._ui.get("wbc"), dict) else None
        waiting = bool(snap.get("waiting")) if snap else True

        self._layout_ready = ready
        self._layout_fsm = fsm
        # FSM action row is a static widget: set_options only.
        self._apply_fsm_actions()

        hint_key = (ready, bool(show_wbc), fsm == FSM_OCS2)
        if hint_key != self._layout_wbc_hint_key:
            self._layout_wbc_hint_key = hint_key
            self._request_rebuild("wbc_hint")

        # Handles appear at the next RenderApp.sync after rebuild(), so also
        # treat already-created widget handles as mounted.
        wbc_mounted = self._wbc_widgets_mounted or any(
            self._h.get(k) is not None
            for k in ("wbc_arms", "wbc_extras", "wbc_body", "wbc_head")
        )
        self._wbc_widgets_mounted = wbc_mounted
        self._layout_show_wbc = show_wbc
        need_wbc_rebuild = _wbc_should_rebuild(
            show_wbc=show_wbc, widgets_mounted=wbc_mounted
        )
        if need_wbc_rebuild:
            self._request_rebuild("wbc")
        elif show_wbc and snap is not None and "wbc" not in self._rebuild_queue:
            # WBC stays mounted in every FSM state: mode clicks preset the next
            # OCS2 entry, so keep the widgets synced to the live state.
            self._apply_wbc_values(snap)
            self._apply_wbc_mode_options(snap)

        joints = self._ui.get("joints") or {}
        joint_cat = self._ui.get("joint_category")
        if joint_cat not in joints:
            joint_cat = next(iter(joints), None)
        joint_names = tuple((joints.get(joint_cat) or {}).get("names") or ())
        if fsm != FSM_MOVEJ:
            self._ui.pop("joint_override", None)
        joint_key = (fsm == FSM_MOVEJ, joint_cat, joint_names)
        if joint_key != self._layout_joint_key:
            self._layout_joint_key = joint_key
            self._request_rebuild("joint")

        ee = self._ui.get("ee") if isinstance(self._ui.get("ee"), dict) else None
        sides = (ee or {}).get("sides") or {}
        # Rebuild only when EE availability/labels change — open state syncs in place.
        ee_key = tuple(
            (
                side,
                (sides.get(side) or {}).get("kind"),
                (sides.get(side) or {}).get("label"),
                bool((sides.get(side) or {}).get("percent_available")),
            )
            for side in ("left", "right")
            if side in sides
        ) or (("none",),)
        if ee_key != self._layout_ee_key:
            self._layout_ee_key = ee_key
            self._request_rebuild("ee")
        elif ee is not None and sides and "ee" not in self._rebuild_queue:
            self._apply_ee_values(ee)

        teleop_opts = tuple(self._ui.get("teleop_options") or ())
        if teleop_opts != self._layout_teleop_opts:
            self._layout_teleop_opts = teleop_opts
            self._request_rebuild("teleop")

    def _update_status_and_layout(self) -> None:
        now = time.perf_counter()
        state = self._backend.get_fsm_state()
        # WBC modes can be preset before OCS2; keep the panel live in every FSM.
        show_wbc = bool(self._backend.is_wbc)
        snap = self._backend.wbc_ui_snapshot() if show_wbc else None
        ee = self._backend.ee_ui_snapshot()
        joints = self._backend.joint_ui_snapshot() if state == FSM_MOVEJ else {}
        teleop_opts = self._backend.teleop_target_options()
        teleop_target = self._ui.get("teleop_target")
        if teleop_opts and teleop_target not in teleop_opts:
            teleop_target = teleop_opts[0]
        elif not teleop_opts:
            teleop_target = None

        self._ui["ready"] = True
        self._ui["fsm"] = state
        self._ui["show_wbc"] = show_wbc
        self._ui["wbc"] = snap
        self._ui["ee"] = ee
        self._ui["joints"] = joints
        self._ui["teleop_options"] = teleop_opts
        self._ui["teleop_target"] = teleop_target

        sides = (ee or {}).get("sides") or {}
        ee_key = tuple(
            (
                side,
                (sides.get(side) or {}).get("kind"),
                (sides.get(side) or {}).get("label"),
                bool((sides.get(side) or {}).get("percent_available")),
            )
            for side in ("left", "right")
            if side in sides
        ) or (("none",),)
        teleop_key = tuple(teleop_opts)

        layout_changed = (
            self._layout_ready is not True
            or state != self._layout_fsm
            or show_wbc != self._layout_show_wbc
            or ee_key != self._layout_ee_key
            or teleop_key != self._layout_teleop_opts
            or bool(self._rebuild_queue)
        )
        if not layout_changed and now - self._last_status < self._status_interval_s:
            if show_wbc or sides:
                self._sync_layout(state)
            return

        self._last_status = now
        self._sync_layout(state)

    def poll(self) -> None:
        if not self._backend.is_connected:
            return
        self._backend.poll()
        self._poll_fsm_actions()
        self._poll_wbc()
        self._poll_ee_buttons()
        self._poll_joint()
        self._poll_shortcuts()
        self._update_status_and_layout()
        self._run_one_rebuild()
        self._poll_teleop()
        if self._suppress_clicks_frames > 0:
            self._suppress_clicks_frames -= 1

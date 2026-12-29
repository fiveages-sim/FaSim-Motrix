"""Shared load + simulate session used by CLI and thin examples."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import motrixsim as mx
import numpy as np

from fasim_motrix import log
from fasim_motrix.camera import apply_isaac_camera
from fasim_motrix.chassis import ChassisBridge, ChassisHostHandle, prestart_chassis_host
from fasim_motrix.nav2 import Nav2HostProcess
from fasim_motrix.paths import default_fasim_root, discover_envs
from fasim_motrix.pipeline import load_prepared
from fasim_motrix.pose import wrap_revolute_dof_pos
from fasim_motrix.profile import RobotProfile
from fasim_motrix.ros2 import (
    apply_commands_from_buffers,
    init_command_buffers_from_state,
    resolve_host_ros_env,
    resolve_ros2_setup,
    setup_ros2_control,
    sync_state_to_buffers,
)
from fasim_motrix.scene_bridge import SceneBridgeServer, default_scene_socket_path
from fasim_motrix.scene_query import MotrixSceneQuery
from fasim_motrix.usd_launch import (
    UsdNavigationConfig,
    is_world_env_usd,
    read_usd_navigation_config,
)

_UNSET_FSM = object()


def _accumulate_physics_time(remaining: float, elapsed_wall: float) -> float:
    """Keep all elapsed wall time so transient stalls are recovered by fixed steps."""
    return max(0.0, float(remaining)) + max(0.0, float(elapsed_wall))


# Rendered frames the viewer loop tries to keep up even while physics is behind.
_MIN_RENDER_FPS = 20.0
# Longest physics debt the render loop pays back. A larger backlog (window drag,
# a GPU stall) is dropped so the sim resumes near real time instead of racing.
_MAX_PHYSICS_DEBT_S = 0.25


def _render_catchup_budget_s(
    debt_s: float,
    render_dt: float,
    last_sync_s: float,
    last_overhead_s: float,
) -> float:
    """Wall time the render loop may spend on physics before drawing again.

    Keeps real time while ``render.sync`` plus one frame of physics fit in
    ``render_dt``. Otherwise physics yields early enough for about
    ``_MIN_RENDER_FPS``, accepting a lower RTF. At least one 200 Hz step of
    budget keeps the simulation moving.
    """
    frame_s = max(float(render_dt), 1.0 / _MIN_RENDER_FPS)
    budget = frame_s - max(0.0, float(last_sync_s)) - max(0.0, float(last_overhead_s))
    budget = max(budget, 0.005)
    return min(max(0.0, float(debt_s)), budget)


def _variant_cli_to_dict(profile: RobotProfile, args: Any) -> dict[str, str | None]:
    """Map argparse attrs (physics, ee, …) onto FaSim variantSet names."""
    out: dict[str, str | None] = {}
    for name in profile.variant_cli or list(profile.variant_defaults):
        attr = name.lower()
        out[name] = getattr(args, attr, None)
    ee = getattr(args, "ee", None)
    if ee:
        for name in profile.ee_variant_sets.values():
            if out.get(name) is None:
                out[name] = str(ee)
    return out


def _resolve_render_quality(args: Any) -> str:
    """Resolve RenderApp preset from CLI ``--render-quality`` or env var."""
    raw = str(
        getattr(args, "render_quality", "")
        or os.environ.get("FASIM_MOTRIX_RENDER_QUALITY", "")
        or "quality"
    ).strip().lower()
    if raw not in ("quality", "performance"):
        raise ValueError(
            f"unknown render quality {raw!r}; expected 'quality' or 'performance'"
        )
    return raw


def _render_settings(quality_name: str):
    """Quality preset with screen-space GI off.

    ``quality()`` turns on 2-ray screen-space GI, which smears objects onto
    the lab table. Order-independent transparency stays on so glass composites.
    The performance preset is left as Motrix ships it.
    """
    import motrixsim as mx

    if quality_name == "performance":
        return mx.render.RenderSettings.performance()
    quality = mx.render.RenderSettings.quality()
    return mx.render.RenderSettings(
        quality.simplify_render_mesh,
        quality.enable_shadow,
        quality.enable_ssao,
        quality.enable_oit,
        quality.share_lights_between_envs,
        False,
    )


def _resolve_render_fps(args: Any) -> float:
    """Resolve target RenderApp display FPS from CLI ``--render-fps`` or env var."""
    fps = float(getattr(args, "render_fps", 0.0) or 0.0)
    if fps <= 0.0:
        raw_env = os.environ.get("FASIM_MOTRIX_RENDER_FPS", "").strip()
        if raw_env:
            try:
                fps = float(raw_env)
            except ValueError:
                fps = 60.0
    if fps <= 0.0:
        fps = 60.0
    return max(1.0, min(240.0, fps))


def resolve_usd_path(profile: RobotProfile, args: Any) -> tuple[Path, bool]:
    """Return (usd_path, env_mode)."""
    spec = profile.to_spec(Path(getattr(args, "fasim_root", None) or default_fasim_root()))
    envs = discover_envs(spec.env_dir) if spec.env_dir else {}
    args._envs = envs

    robot_only = bool(getattr(args, "robot_only", False))
    if robot_only:
        usd_path = (getattr(args, "usd", None) or spec.robot_usd).expanduser().resolve()
        return usd_path, False

    env_name = getattr(args, "env", None)
    if env_name:
        if env_name not in envs:
            raise SystemExit(f"unknown env {env_name!r}; known: {', '.join(sorted(envs)) or '(none)'}")
        return envs[env_name].resolve(), True

    if profile.default_env and profile.default_env in envs and not getattr(args, "usd", None):
        return envs[profile.default_env].resolve(), True

    explicit_usd = getattr(args, "usd", None)
    usd_path = (explicit_usd or spec.robot_usd).expanduser().resolve()
    env_mode = is_world_env_usd(usd_path) if explicit_usd is not None else False
    return usd_path, env_mode


# Default PiP order: left hand → head → right hand.
_PIP_CAMERA_PREFERRED = (
    "left_hand_camera",
    "head_camera_left",
    "right_hand_camera",
    "head_camera_right",
    "head_camera",
    "left_camera",
    "right_camera",
    "dex1_left_camera",
    "dex1_right_camera",
    "chassis_left_camera",
    "chassis_right_camera",
)

# Slot labels follow the default camera roles (not screen position).
_PIP_SLOT_LABELS = ("Left", "Head", "Right")
_PIP_MAX = 3
_PIP_CAMERA_OFF = "off"
_PIP_LAYOUTS = ("vertical", "horizontal", "off")


def list_scene_camera_names(model) -> list[str]:
    """Return imported scene camera names (excludes the free system camera)."""
    mgr = getattr(model, "cameras", None)
    if mgr is None:
        return []
    names: list[str] = []
    for cam in list(getattr(mgr, "cameras", None) or mgr.tolist()):
        name = getattr(cam, "name", None)
        if name:
            names.append(str(name))
    return names


def _parse_camera_resolution(raw: str) -> tuple[int, int] | None:
    text = str(raw or "").strip().lower()
    if not text:
        return None
    parts = text.split("x")
    if len(parts) != 2:
        raise SystemExit(
            f"--camera-resolution must be WxH (e.g. 640x480), got {raw!r}"
        )
    try:
        width = int(parts[0].strip())
        height = int(parts[1].strip())
    except ValueError as exc:
        raise SystemExit(
            f"--camera-resolution must be WxH (e.g. 640x480), got {raw!r}"
        ) from exc
    if width <= 0 or height <= 0:
        raise SystemExit(
            f"--camera-resolution dimensions must be positive, got {raw!r}"
        )
    return width, height


def resolve_pip_camera_names(
    available: list[str],
    requested: list[str] | None = None,
    *,
    preferred: list[str] | tuple[str, ...] = (),
    max_pips: int = _PIP_MAX,
) -> list[str]:
    """Pick up to ``max_pips`` camera names for PiP overlays."""
    if not available or max_pips <= 0:
        return []
    names: list[str] = []
    for name in requested or []:
        if name in available and name not in names:
            names.append(name)
        elif name not in available:
            print(f"camera pip: unknown {name!r}; known: {', '.join(available)}")
    for name in list(preferred) + list(_PIP_CAMERA_PREFERRED):
        if len(names) >= max_pips:
            break
        if name in available and name not in names:
            names.append(name)
    for name in available:
        if len(names) >= max_pips:
            break
        if name not in names:
            names.append(name)
    return names[:max_pips]


class PipCameraPanel:
    """Docked PiP viewports + side-panel Selects for source and stack layout."""

    def __init__(
        self,
        render,
        model,
        *,
        initial_names: list[str],
        available: list[str],
        pip_views: dict[str, list[Any]] | None = None,
        select_states: list[Any] | None = None,
        layout: str = "vertical",
        layout_select: Any | None = None,
        log_summary: bool = True,
    ) -> None:
        self._render = render
        self._mgr = model.cameras
        self._available = list(available)
        self._selects = list(select_states or [])
        self._current = list(initial_names)
        self._layout = layout if layout in _PIP_LAYOUTS else "vertical"
        self._layout_select = layout_select
        self._pip_views = {k: list(v) for k, v in (pip_views or {}).items()}
        if self._layout == "off":
            for layout_key, views in self._pip_views.items():
                for vp in views:
                    try:
                        self._render.hide(vp)
                    except Exception as exc:
                        print(f"camera viewport hide ({layout_key}): {exc}")
        else:
            inactive = "horizontal" if self._layout == "vertical" else "vertical"
            for vp in self._pip_views.get(inactive, ()):
                try:
                    self._render.hide(vp)
                except Exception as exc:
                    print(f"camera viewport hide ({inactive}): {exc}")
            for i, vp in enumerate(self._pip_views.get(self._layout, ())):
                if i < len(self._current) and self._current[i] == _PIP_CAMERA_OFF:
                    try:
                        self._render.hide(vp)
                    except Exception as exc:
                        print(f"camera viewport[{i}] hide: {exc}")
        slots = ", ".join(
            f"{_PIP_SLOT_LABELS[i] if i < len(_PIP_SLOT_LABELS) else f'slot{i}'}={name}"
            for i, name in enumerate(initial_names)
        )
        if self._layout == "off":
            self.summary = "off"
        else:
            self.summary = f"{self._layout} [{slots}]" if slots else ""
        if log_summary and self.summary:
            log.detail("pip", self.summary)

    def _apply_layout(self, layout: str) -> None:
        layout = layout if layout in _PIP_LAYOUTS else "vertical"
        if layout == self._layout:
            return
        if self._layout != "off":
            for vp in self._pip_views.get(self._layout, ()):
                try:
                    self._render.hide(vp)
                except Exception as exc:
                    print(f"camera viewport hide ({self._layout}): {exc}")
        if layout != "off":
            for i, vp in enumerate(self._pip_views.get(layout, ())):
                if i < len(self._current) and self._current[i] == _PIP_CAMERA_OFF:
                    continue
                try:
                    self._render.show(vp)
                except Exception as exc:
                    print(f"camera viewport show ({layout}): {exc}")
        self._layout = layout
        print(f"camera pip layout: {layout}")

    def poll(self) -> None:
        """Apply Select changes (call once per render sync)."""
        if self._layout_select is not None:
            want = getattr(self._layout_select, "value", None)
            if want and want != self._layout:
                self._apply_layout(str(want))

        for i, sel in enumerate(self._selects):
            if i >= len(self._current):
                break
            name = getattr(sel, "value", None)
            if not name or name == self._current[i]:
                continue
            prev = self._current[i]
            if name == _PIP_CAMERA_OFF:
                if self._layout != "off":
                    views = self._pip_views.get(self._layout, ())
                    if i < len(views):
                        try:
                            self._render.hide(views[i])
                        except Exception as exc:
                            print(f"camera viewport[{i}] -> off: {exc}")
                self._current[i] = _PIP_CAMERA_OFF
                print(f"camera viewport[{i}]: off")
                continue
            if name not in self._available:
                continue
            try:
                cam = self._mgr[name]
            except Exception as exc:
                print(f"camera viewport[{i}] -> {name}: {exc}")
                continue
            active_ok = True
            for layout_key, views in self._pip_views.items():
                if i >= len(views):
                    continue
                try:
                    self._render.set_viewport_camera(views[i], cam)
                except Exception as exc:
                    print(f"camera viewport[{i}/{layout_key}] -> {name}: {exc}")
                    if layout_key == self._layout:
                        active_ok = False
            if not active_ok:
                continue
            if prev == _PIP_CAMERA_OFF and self._layout != "off":
                views = self._pip_views.get(self._layout, ())
                if i < len(views):
                    try:
                        self._render.show(views[i])
                    except Exception as exc:
                        print(f"camera viewport[{i}] show ({self._layout}): {exc}")
            self._current[i] = str(name)
            print(f"camera viewport[{i}]: {name}")


class SimStatsPanel:
    """Side-panel sim Hz / render FPS / sliding-window RTF readout."""

    def __init__(
        self,
        render,
        frame,
        state: dict[str, str],
        *,
        interval_s: float = 0.25,
        window_s: float = 1.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._render = render
        self._frame = frame
        self._state = state
        self._interval_s = float(interval_s)
        self._window_s = max(float(window_s), self._interval_s)
        self._clock = clock
        self._t0: float | None = None
        self._last_rebuild: float | None = None
        self._frames = 0
        self._samples: deque[tuple[float, int, float, int]] = deque()

    def reset(self, step: int = 0, sim_t: float = 0.0) -> None:
        """Anchor wall-clock baseline and sliding window at simulation start/reset."""
        now = self._clock()
        self._t0 = now
        self._last_rebuild = now
        self._frames = 0
        self._samples = deque([(now, int(step), float(sim_t), 0)])

    def tick(self, step: int, sim_t: float) -> None:
        now = self._clock()
        if (
            self._t0 is None
            or not self._samples
            or step < self._samples[-1][1]
            or sim_t < self._samples[-1][2]
        ):
            self.reset(step, sim_t)
            return

        self._frames += 1
        self._samples.append((now, int(step), float(sim_t), self._frames))
        while len(self._samples) > 2 and now - self._samples[1][0] >= self._window_s:
            self._samples.popleft()

        if self._last_rebuild is not None and now - self._last_rebuild < self._interval_s:
            return

        t_old, step_old, sim_old, frames_old = self._samples[0]
        dt_wall = now - t_old
        hz = (step - step_old) / dt_wall if dt_wall > 0 else 0.0
        fps = (self._frames - frames_old) / dt_wall if dt_wall > 0 else 0.0
        rtf = (sim_t - sim_old) / dt_wall if dt_wall > 0 else 0.0
        wall = now - self._t0
        self._state["text"] = (
            f"physics  {hz:6.1f} Hz\n"
            f"render   {fps:6.1f} FPS\n"
            f"RTF      {rtf:6.2f} x\n"
            f"sim_t    {sim_t:7.2f} s\n"
            f"wall     {wall:7.2f} s\n"
            f"step     {step}"
        )
        try:
            self._render.rebuild(self._frame)
        except Exception as exc:
            print(f"stats rebuild: {exc}")
        self._last_rebuild = now


def _build_render_blueprint(
    available: list[str],
    initial: list[str],
    *,
    camera_indices: dict[str, int] | None = None,
    include_ros2_control: bool = False,
    pip_layout: str = "vertical",
):
    """Simulation viewport + docked PiP viewports + side tabs; Cameras/Stats docked at lower-right."""
    from motrixsim import ui

    select_states: list[Any] = []
    layout_select = None
    pip_v_views: list[Any] = []
    pip_h_views: list[Any] = []
    tabs: list[Any] = []
    cam_panel: Any = None
    ros2_handles: dict[str, Any] | None = None
    ros2_frames: dict[str, Any] | None = None
    ros2_ui_state: dict[str, Any] | None = None

    if include_ros2_control:
        from fasim_motrix.ui_ros2_panels import build_ros2_control_tab

        control_tab, ros2_handles, ros2_frames, ros2_ui_state = build_ros2_control_tab()
        tabs.append(control_tab)

    if available and initial:
        layout_default = pip_layout if pip_layout in _PIP_LAYOUTS else "vertical"
        with ui.View(title="Cameras") as cam_panel:
            with ui.Column():
                ui.Text("PiP camera sources (up to 3)")
                layout_select = ui.Select(
                    "Layout",
                    options=list(_PIP_LAYOUTS),
                    value=layout_default,
                )
                slot_options = [*available, _PIP_CAMERA_OFF]
                for i, cam_name in enumerate(initial[:_PIP_MAX]):
                    label = (
                        _PIP_SLOT_LABELS[i]
                        if i < len(_PIP_SLOT_LABELS)
                        else f"Cam {i + 1}"
                    )
                    default = cam_name if cam_name in available else available[0]
                    select_states.append(
                        ui.Select(label, options=slot_options, value=default)
                    )
                    if camera_indices and default in camera_indices:
                        cam_idx = int(camera_indices[default])
                    elif default in available:
                        cam_idx = available.index(default)
                    else:
                        cam_idx = i
                    # Docked ui.Viewport panes keep each RenderTarget.Image camera
                    # at its authored resolution (unlike create_camera_viewport).
                    pip_v_views.append(
                        ui.Viewport(
                            camera=ui.CameraRef(cam_idx),
                            title=label,
                            toolbar=False,
                        )
                    )
                    pip_h_views.append(
                        ui.Viewport(
                            camera=ui.CameraRef(cam_idx),
                            title=label,
                            toolbar=False,
                        )
                    )
                ui.Text("Available: " + ", ".join(available))

    tabs.extend([ui.Options(), ui.Log()])

    stats_state = {"text": "physics  — Hz\nRTF      — x"}

    def _build_stats() -> None:
        with ui.Column():
            ui.Text("Simulation pace")
            for line in stats_state["text"].splitlines():
                ui.Text(line)

    with ui.View(title="Stats") as stats_panel:
        stats_frame = ui.Frame(build_fn=_build_stats)

    # Camera sources and Stats share the lower-right dock (Cameras tab first).
    bottom = (
        ui.Tabs([cam_panel, stats_panel])
        if cam_panel is not None
        else stats_panel
    )
    viewport = ui.Viewport(camera=ui.CameraRef.system(), title="Simulation")
    if pip_v_views and pip_h_views:
        sim_top = ui.Horizontal([viewport, ui.Vertical(pip_v_views)], shares=[3, 1])
        sim_area = ui.Vertical([sim_top, ui.Horizontal(pip_h_views)], shares=[3, 1])
    else:
        sim_area = viewport
    right = ui.Vertical([ui.Tabs(tabs), bottom], shares=[3, 1])
    blueprint = ui.Horizontal([sim_area, right], shares=[4, 1])
    pip_views = {"vertical": pip_v_views, "horizontal": pip_h_views}
    return (
        blueprint,
        select_states,
        layout_select,
        pip_views,
        stats_frame,
        stats_state,
        ros2_handles,
        ros2_frames,
        ros2_ui_state,
    )


def set_gripper_ctrl(model, data, grip: float, *, actuator_suffix: str = "gripper_joint_actuator") -> None:
    candidates = [n for n in model.actuator_names if n.endswith(actuator_suffix)]
    if not candidates:
        print(f"no *{actuator_suffix} actuator found; ignoring --grip")
        return
    name = candidates[0]
    model.get_actuator(name).set_ctrl(data, float(grip))
    print(f"gripper ctrl -> {grip}  ({name})")


def _apply_initial_joint_state(
    model,
    data,
    profile: RobotProfile,
    *,
    log_details: bool = True,
) -> None:
    initial_positions = getattr(profile, "initial_joint_positions", None) or {}
    if initial_positions:
        applied: list[str] = []
        for key, value in initial_positions.items():
            joint = next(
                (
                    model.get_joint(name)
                    for name in model.joint_names
                    if name.rsplit("/", 1)[-1] == key
                ),
                None,
            )
            if joint is None:
                continue
            try:
                joint.set_dof_pos(data, np.array([float(value)], dtype=np.float32))
            except Exception:
                continue
            for actuator_name in model.actuator_names:
                leaf = actuator_name.rsplit("/", 1)[-1]
                if leaf in (f"{key}_actuator", key) or leaf.startswith(f"{key}_actuator"):
                    try:
                        model.get_actuator(actuator_name).set_ctrl(data, float(value))
                    except Exception:
                        pass
            applied.append(f"{key}={float(value):g}")
        if applied and log_details:
            log.detail("joints", "initial: " + ", ".join(applied))
    n_wrap = wrap_revolute_dof_pos(model, data)
    if n_wrap and log_details:
        print(f"wrapped {n_wrap} revolute DoF(s) into (-π, π]")


def run_session(profile: RobotProfile, args: Any) -> None:
    """Load profile, optionally host ros2_control, and step / render."""
    fasim_root = Path(getattr(args, "fasim_root", None) or default_fasim_root())
    spec = profile.to_spec(fasim_root)
    usd_path, env_mode = resolve_usd_path(profile, args)

    if not usd_path.is_file():
        raise SystemExit(
            f"USD not found: {usd_path}\n"
            "Set FASIM_ISAAC_ROOT to your FaSim-Isaac checkout, or pass --usd/--env."
        )

    variants = _variant_cli_to_dict(profile, args)
    # Robot-only Golf-style: ensure Robot variant is set when CLI omitted it.
    if (
        not env_mode
        and "Robot" in (profile.variant_cli or profile.variant_defaults)
        and variants.get("Robot") is None
        and profile.variant_defaults.get("Robot")
    ):
        variants["Robot"] = profile.variant_defaults["Robot"]

    convert_mimic = False if getattr(args, "no_mimic_equality", False) else None
    if getattr(args, "direct", False) and not env_mode:
        convert_mimic = False

    want_ros2 = bool(getattr(args, "ros2_control", False))
    want_chassis = bool(getattr(args, "chassis_bridge", False)) or (
        profile.chassis.enabled and want_ros2
    )
    if getattr(args, "no_chassis_bridge", False):
        want_chassis = False
    ros2_setup_bash = (
        resolve_ros2_setup(getattr(args, "ros2_setup", "") or "")
        if (want_ros2 or want_chassis)
        else None
    )
    chassis_setup_bash = ros2_setup_bash if want_chassis else None
    chassis_ns = getattr(args, "ros2_namespace", "") or profile.ros2.namespace or ""

    nav2_cli = getattr(args, "nav2", None)
    usd_nav = (
        read_usd_navigation_config(usd_path, robot_prim_name=profile.robot_prim_name)
        if want_ros2
        else None
    )
    want_nav2 = want_ros2 and (
        nav2_cli is True or (nav2_cli is None and usd_nav is not None and usd_nav.enabled)
    )
    nav_cfg: UsdNavigationConfig | None = None
    if want_nav2:
        nav_cfg = usd_nav if usd_nav is not None else UsdNavigationConfig(enabled=True)
        nav_updates: dict[str, Any] = {"enabled": True}
        nav2_map = getattr(args, "nav2_map", "") or ""
        if nav2_map:
            nav_updates["map_path"] = str(Path(nav2_map).expanduser().resolve())
        nav2_profile = getattr(args, "nav2_profile", "") or ""
        if nav2_profile:
            nav_updates["nav2_profile"] = str(nav2_profile).strip()
        if getattr(args, "nav2_rviz", False):
            nav_updates["use_rviz"] = True
        elif getattr(args, "headless", False):
            nav_updates["use_rviz"] = False
        nav_cfg = dataclasses.replace(nav_cfg, **nav_updates)

    mcm = mapping = buffers = companions = None
    chassis = None
    sim_services = None
    nav2_proc: Nav2HostProcess | None = None
    scene_bridge: SceneBridgeServer | None = None
    prestarted_chassis: ChassisHostHandle | None = None
    ros2_panel = None
    gizmo_panel = None
    try:
        if ros2_setup_bash is not None and (want_chassis or want_nav2 or want_ros2):
            try:
                resolve_host_ros_env(ros2_setup_bash)
            except Exception:
                pass

        if want_chassis:
            # Boot host ROS process (rclpy startup ~0.6s) while USD/model/CM initialize.
            prestarted_chassis = prestart_chassis_host(
                profile.chassis,
                setup_bash=chassis_setup_bash,
                namespace=chassis_ns,
            )
        if want_nav2 and nav_cfg is not None:
            # Overlap Nav2 launch + lifecycle discovery (~2.6s) with load_prepared + ros2 setup.
            nav2_proc = Nav2HostProcess(
                nav_cfg,
                robot_stem=profile.key,
                setup_bash=ros2_setup_bash,
                async_start=True,
            )

        env_label = (
            getattr(args, "env", None)
            or (usd_path.stem if getattr(args, "usd", None) else (profile.default_env or "-"))
        )
        log.stage(
            "Scene",
            f"{profile.key} (env={env_label}, mode={'env' if env_mode else 'robot'})",
        )
        log.debug("usd", str(usd_path))
        timings: dict[str, float] = {}
        t_load = time.perf_counter()
        camera_resolution = _parse_camera_resolution(
            getattr(args, "camera_resolution", "") or ""
        )
        model, prepared_usd = load_prepared(
            usd_path,
            spec=spec,
            variants=variants,
            env_mode=env_mode,
            direct=bool(getattr(args, "direct", False)),
            convert_mimic=convert_mimic,
            camera_resolution=camera_resolution,
            timings=timings,
        )
        load_dt = time.perf_counter() - t_load
        log.stage(
            "Model",
            f"links={model.num_links} joints={model.num_joints} "
            f"actuators={model.num_actuators} equalities={len(model.low.equality_joints)} "
            f"physics={1.0 / float(model.options.timestep):.0f} Hz "
            f"(dt={float(model.options.timestep):g})",
        )

        data = mx.SceneData(model)
        _apply_initial_joint_state(model, data, profile, log_details=True)
        if getattr(args, "grip", None) is not None and not want_ros2:
            set_gripper_ctrl(model, data, float(args.grip))

        ros2_task_frames: dict[str, str] = {}
        ros2_joint_limits: dict[str, tuple[float, float]] = {}
        ros2_summary: dict[str, Any] = {}
        ros2_dt = 0.0
        t_ros2 = time.perf_counter()
        if want_ros2:
            mcm, mapping, buffers, companions = setup_ros2_control(
                args,
                model,
                data,
                ros2_profile=profile.ros2,
                usd_path=usd_path,
                robot_prim_name=profile.robot_prim_name,
                frames_out=ros2_task_frames,
                joint_limits_out=ros2_joint_limits,
                summary_out=ros2_summary,
            )

        if want_chassis:
            chassis = ChassisBridge(
                model,
                data,
                profile.chassis,
                setup_bash=chassis_setup_bash,
                namespace=chassis_ns,
                usd_path=prepared_usd,
                log_summary=False,
                prestarted_host=prestarted_chassis,
            )
            prestarted_chassis = None

        if want_ros2:
            ros2_dt = time.perf_counter() - t_ros2
            from fasim_motrix.sim_services import SimServices

            sim_services = SimServices(usd_path)
            try:
                sim_services.start()
                sim_services.update(model, data)
            except Exception as exc:
                log.detail("sim", f"entity services skipped: {exc}")
                sim_services.close()
                sim_services = None

        if mcm is not None:
            mapped_n = ros2_summary.get("mapped_joints", len(mapping or {}))
            info_meta = ros2_summary.get("info_file")
            info_txt = f", info={info_meta[0]}({info_meta[1]})" if info_meta else ""
            log.stage("ROS 2", f"ready in {ros2_dt:.1f}s ({mapped_n} joints{info_txt})")
            activate = ros2_summary.get("activate") or []
            if activate:
                log.detail("controllers", ", ".join(activate))
            if ros2_task_frames:
                log.detail(
                    "frames",
                    f"ee={ros2_task_frames.get('eeFrame', '?')}/"
                    f"{ros2_task_frames.get('eeFrame1', '?')} "
                    f"body={ros2_task_frames.get('bodyFrame', '?')} "
                    f"head={ros2_task_frames.get('headFrame', '?')}",
                )
            nodes = ros2_summary.get("nodes") or []
            if nodes:
                log.detail("nodes", ", ".join(nodes))
            if chassis is not None:
                log.detail("chassis", chassis.summary)
        elif chassis is not None:
            log.stage("Chassis", "ready")
            log.detail("chassis", chassis.summary)
        if nav2_proc is not None:
            nav2_proc.wait_started()

        max_steps = None
        dt = float(model.options.timestep)
        seconds = float(getattr(args, "seconds", 0.0) or 0.0)
        if seconds > 0:
            max_steps = max(1, int(seconds / dt))

        def _startup_summary(render_dt: float = 0.0) -> None:
            cache_tag = "(cache)" if timings.get("cache_hit") else ""
            log.stage(
                "Ready",
                f"prepare={timings.get('prepare', 0.0):.1f}s{cache_tag} "
                f"load={timings.get('load', 0.0):.1f}s "
                f"scene={timings.get('scene', 0.0):.1f}s "
                f"build={timings.get('build', 0.0):.1f}s "
                f"ros2={ros2_dt:.1f}s "
                f"render={render_dt:.1f}s",
            )

        def _control_step(sim_t: float) -> None:
            # Publish /clock before chassis TF so use_sim_time consumers see a current stamp.
            if mcm is not None:
                sync_state_to_buffers(mapping, buffers, data, model=model)
                mcm.tick(sim_t)
                apply_commands_from_buffers(mapping, buffers, data)
            if chassis is not None:
                chassis.apply_and_publish(sim_t)

        data_lock = threading.Lock()
        sim_t_box = [0.0]

        def _reset_simulation() -> None:
            data.reset(model)
            _apply_initial_joint_state(model, data, profile, log_details=False)
            model.forward_kinematic(data)
            if mcm is not None and mapping is not None and buffers is not None:
                sync_state_to_buffers(mapping, buffers, data, model=model)
                init_command_buffers_from_state(buffers)
            if chassis is not None:
                chassis.reset_state()

        def _step_once() -> None:
            with data_lock:
                sim_t_box[0] += dt
                _control_step(sim_t_box[0])
                model.step(data)
                if sim_services is not None:
                    sim_services.update(model, data)

        want_scene_socket = (not bool(getattr(args, "no_scene_socket", False))) and (
            want_ros2 or bool(getattr(args, "scene_socket", ""))
        )
        if want_scene_socket:
            raw_sock = str(getattr(args, "scene_socket", "") or "").strip()
            sock_path = Path(raw_sock).expanduser() if raw_sock else default_scene_socket_path()
            scene_query = MotrixSceneQuery(model, usd_path)
            scene_bridge = SceneBridgeServer(
                socket_path=sock_path,
                model=model,
                data=data,
                query=scene_query,
                data_lock=data_lock,
                reset_fn=_reset_simulation,
                sim_time_fn=lambda: sim_t_box[0],
                dt=dt,
                robot_key=profile.key,
                usd_path=str(usd_path),
            )

        if getattr(args, "headless", False):
            _startup_summary()
            realtime = bool(getattr(args, "realtime", False))
            if realtime:
                log.detail("headless", f"real-time pacing at {1.0 / dt:.0f} Hz")
            phys_remain = 0.0
            phys_t0 = time.monotonic()
            step = 0
            try:
                while max_steps is None or step < max_steps:
                    if realtime:
                        now = time.monotonic()
                        phys_remain = _accumulate_physics_time(phys_remain, now - phys_t0)
                        phys_t0 = now
                        if phys_remain < dt:
                            time.sleep(dt - phys_remain)
                            continue
                        phys_remain -= dt
                    _step_once()
                    if scene_bridge is not None:
                        scene_bridge.drain_actions(_step_once)
                    step += 1
            except KeyboardInterrupt:
                log.detail("headless", "interrupted; shutting down")
                return
            if getattr(args, "grip", None) is not None or want_ros2:
                q = np.asarray(data.dof_pos).reshape(-1)
                print("dof_pos (first 14):", q[:14])
            print(f"headless done: {step} steps")
            return

        pip_panel = None
        stats_panel = None
        available_cams = list_scene_camera_names(model)
        camera_indices = {
            str(cam.name): int(cam.index)
            for cam in list(getattr(model.cameras, "cameras", None) or model.cameras.tolist())
            if getattr(cam, "name", None) and getattr(cam, "index", None) is not None
        }
        use_pip = (not getattr(args, "no_pip", False)) and bool(available_cams)
        initial_pips = (
            resolve_pip_camera_names(
                available_cams,
                getattr(args, "pip_cam", None),
                preferred=list(profile.pip_cameras),
            )
            if use_pip
            else []
        )
        want_ros2_ui = want_ros2 and not bool(getattr(args, "no_ros2_ui", False))
        pip_layout = str(getattr(args, "pip_layout", None) or "vertical")
        if pip_layout not in _PIP_LAYOUTS:
            print(f"camera pip: unknown layout {pip_layout!r}; using vertical")
            pip_layout = "vertical"
        (
            blueprint,
            select_states,
            layout_select,
            pip_views,
            stats_frame,
            stats_state,
            ros2_handles,
            ros2_frames,
            ros2_ui_state,
        ) = _build_render_blueprint(
            available_cams if use_pip else [],
            initial_pips,
            camera_indices=camera_indices,
            include_ros2_control=want_ros2_ui,
            pip_layout=pip_layout,
        )

        if want_ros2_ui and ros2_handles is not None:
            from fasim_motrix.ui_ros2_panels import Ros2ControlPanelAttach

            ns = (
                getattr(args, "ros2_namespace", "")
                or profile.ros2.namespace
                or ""
            )
            setup_bash = resolve_ros2_setup(
                getattr(args, "ros2_setup", "") or ""
            )
            # Overlap ROS 2 discovery with RenderApp / Vulkan initialization.
            ros2_panel = Ros2ControlPanelAttach(
                namespace=ns,
                setup_bash=setup_bash,
                handles=ros2_handles,
                render=None,
                frames=ros2_frames or {},
                ui_state=ros2_ui_state or {},
                chassis_enabled=chassis is not None,
                mobile_base=bool(profile.chassis.enabled),
                world_frame=getattr(
                    profile.chassis, "world_frame", "world"
                ),
                base_frame=getattr(
                    profile.chassis, "base_frame", "base_footprint"
                ),
                left_ee_frame=ros2_task_frames.get("eeFrame", ""),
                right_ee_frame=ros2_task_frames.get("eeFrame1", ""),
                body_frame=ros2_task_frames.get("bodyFrame", ""),
                head_frame=ros2_task_frames.get("headFrame", ""),
                joint_limits=ros2_joint_limits,
            )

        try:
            t_render0 = time.perf_counter()
            render_log_level = "warn" if log.is_debug() else "error"
            render_quality = _resolve_render_quality(args)
            render_fps = _resolve_render_fps(args)
            with mx.render.RenderApp(render_log_level, blueprint=blueprint) as render:
                render_settings = _render_settings(render_quality)
                render.launch(model, render_settings=render_settings)
                cam_ok = apply_isaac_camera(render, usd_path)
                if use_pip and initial_pips:
                    pip_panel = PipCameraPanel(
                        render,
                        model,
                        initial_names=initial_pips,
                        available=available_cams,
                        pip_views=pip_views,
                        select_states=select_states,
                        layout=pip_layout,
                        layout_select=layout_select,
                        log_summary=False,
                    )
                stats_panel = SimStatsPanel(render, stats_frame, stats_state)
                if ros2_panel is not None:
                    ros2_panel.bind_render(render)
                if want_ros2_ui and ros2_ui_state is not None:
                    from fasim_motrix.ui_gizmos import WbcGizmoOverlay

                    gizmo_panel = WbcGizmoOverlay(
                        render, model, ros2_ui_state, frames=ros2_task_frames
                    )
                render_startup_dt = time.perf_counter() - t_render0
                log.stage("Render", f"ready in {render_startup_dt:.1f}s ({render_quality}, {render_fps:g} fps)")
                if cam_ok:
                    log.detail("camera", f"Isaac Perspective ({usd_path.name})")
                else:
                    log.debug("camera", f"no Isaac Perspective cameraSettings in {usd_path.name}")
                if pip_panel is not None and pip_panel.summary:
                    log.detail("pip", pip_panel.summary)
                if gizmo_panel is not None:
                    if gizmo_panel.available:
                        log.detail("gizmos", ", ".join(gizmo_panel.parts))
                    missing = {
                        "left_arm",
                        "right_arm",
                        "body",
                        "head",
                    } - set(gizmo_panel.parts)
                    if missing:
                        log.debug("gizmos", "no link for " + ", ".join(sorted(missing)))
                _startup_summary(render_startup_dt)
                # Decouple fixed-step physics from rendering. Physics pays back the
                # wall-time debt, but yields early enough to keep drawing at about
                # _MIN_RENDER_FPS when the machine cannot do both; RTF then drops
                # below 1 instead of the viewer freezing. Backlog beyond
                # _MAX_PHYSICS_DEBT_S is dropped.
                render_dt = 1.0 / render_fps
                last_sync_s = 0.0
                last_overhead_s = 0.0
                dropped_debt_s = 0.0
                last_drop_log = 0.0
                # FASIM_MOTRIX_PERF_LOG=1 prints frame-gap breakdowns + FSM
                # changes, to tell UI stalls from control / render stalls.
                perf_log = os.environ.get("FASIM_MOTRIX_PERF_LOG", "").strip().lower() not in (
                    "",
                    "0",
                    "false",
                    "off",
                )
                perf_slow_s = float(
                    os.environ.get("FASIM_MOTRIX_PERF_SLOW_MS", "50")
                ) / 1000.0
                last_frame_start = time.monotonic()
                last_perf_fsm: Any = _UNSET_FSM
                last_slow_log = 0.0
                phys_remain = 0.0
                phys_t0 = time.monotonic()
                step = 0
                if stats_panel is not None:
                    stats_panel.reset()
                while not render.is_closed and (max_steps is None or step < max_steps):
                    render_t0 = time.monotonic()
                    frame_gap = render_t0 - last_frame_start
                    last_frame_start = render_t0
                    phys_remain = _accumulate_physics_time(
                        phys_remain, render_t0 - phys_t0
                    )
                    phys_t0 = render_t0
                    if phys_remain > _MAX_PHYSICS_DEBT_S:
                        dropped_debt_s += phys_remain - _MAX_PHYSICS_DEBT_S
                        phys_remain = _MAX_PHYSICS_DEBT_S
                        if render_t0 - last_drop_log >= 5.0:
                            last_drop_log = render_t0
                            log.detail(
                                "render",
                                f"physics behind real time; dropped {dropped_debt_s:.2f}s "
                                "of backlog so the viewer keeps drawing",
                            )
                            dropped_debt_s = 0.0
                    catchup_budget = _render_catchup_budget_s(
                        phys_remain, render_dt, last_sync_s, last_overhead_s
                    )
                    ctrl_t0 = time.perf_counter()
                    frame_steps = 0
                    while phys_remain >= dt and (
                        max_steps is None or step < max_steps
                    ):
                        if frame_steps and time.perf_counter() - ctrl_t0 >= catchup_budget:
                            break
                        _step_once()
                        step += 1
                        frame_steps += 1
                        phys_remain -= dt
                    if scene_bridge is not None:
                        scene_bridge.drain_actions(_step_once)
                    ctrl_dt = time.perf_counter() - ctrl_t0
                    poll_dt = 0.0
                    if ros2_panel is not None:
                        poll_t0 = time.perf_counter()
                        ros2_panel.poll()
                        poll_dt = time.perf_counter() - poll_t0
                    with data_lock:
                        if gizmo_panel is not None:
                            gizmo_panel.poll(data)
                        sync_t0 = time.perf_counter()
                        render.sync(data)
                        sync_dt = time.perf_counter() - sync_t0
                    last_sync_s = sync_dt
                    if pip_panel is not None:
                        pip_panel.poll()
                    if stats_panel is not None:
                        stats_panel.tick(step, sim_t_box[0])
                    last_overhead_s = max(
                        0.0, time.monotonic() - render_t0 - ctrl_dt - sync_dt
                    )
                    if perf_log:
                        fsm = (ros2_ui_state or {}).get("fsm")
                        if fsm != last_perf_fsm:
                            prev = (
                                "—"
                                if last_perf_fsm is _UNSET_FSM
                                else last_perf_fsm
                            )
                            print(
                                f"perf: fsm {prev} -> {fsm} "
                                f"(ctrl={ctrl_dt * 1e3:.1f}ms "
                                f"poll={poll_dt * 1e3:.1f}ms "
                                f"sync={sync_dt * 1e3:.1f}ms)"
                            )
                            last_perf_fsm = fsm
                        # Rate-limit so a slow machine does not flood the log.
                        if (
                            frame_gap > perf_slow_s
                            and render_t0 - last_slow_log >= 0.5
                        ):
                            last_slow_log = render_t0
                            print(
                                f"perf: frame gap={frame_gap * 1e3:.0f}ms "
                                f"steps={frame_steps} "
                                f"ctrl={ctrl_dt * 1e3:.1f}ms "
                                f"poll={poll_dt * 1e3:.1f}ms "
                                f"sync={sync_dt * 1e3:.1f}ms "
                                f"fsm={fsm}"
                            )
                    sleep_t = render_dt - (time.monotonic() - render_t0)
                    if sleep_t > 0:
                        time.sleep(sleep_t)
        except (KeyboardInterrupt, mx.render.RenderClosedError):
            pass
    finally:
        if sim_services is not None:
            try:
                sim_services.close()
            except Exception as exc:
                print(f"sim services: stop failed: {exc}")
        if scene_bridge is not None:
            try:
                scene_bridge.close()
            except Exception as exc:
                print(f"scene-rpc: stop failed: {exc}")
        if nav2_proc is not None:
            try:
                nav2_proc.stop()
            except Exception as exc:
                print(f"nav2: stop failed: {exc}")
        if prestarted_chassis is not None:
            try:
                prestarted_chassis.close()
            except Exception as exc:
                print(f"chassis: prestart stop failed: {exc}")
        if ros2_panel is not None:
            try:
                ros2_panel.close()
            except Exception as exc:
                print(f"ros2-ui: stop failed: {exc}")
        if chassis is not None:
            try:
                chassis.close()
            except Exception as exc:
                print(f"chassis: stop failed: {exc}")
        if companions is not None:
            try:
                stop_buf = io.StringIO()
                with contextlib.redirect_stdout(stop_buf):
                    companions.stop_all()
                stopped = [ln.strip() for ln in stop_buf.getvalue().splitlines() if ln.strip()]
                if stopped:
                    log.detail("ros2", "stopped companion nodes")
                    for line in stopped:
                        log.debug("ros2", line)
            except Exception as exc:
                log.detail("ros2", f"companions stop failed: {exc}")
        if mcm is not None:
            mcm.teardown()

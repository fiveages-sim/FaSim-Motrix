from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import motrixsim as mx
import motrixsim.msd as msd
import pytest
from pxr import Usd

from fasim_motrix.cli import _build_run_parser
from fasim_motrix.pipeline import build_model
from fasim_motrix.registry import load_profile
from fasim_motrix.sensors import attach_usd_cameras, read_usd_camera_resolutions
from fasim_motrix.session import (
    PipCameraPanel,
    SimStatsPanel,
    _accumulate_physics_time,
    _render_catchup_budget_s,
    _build_render_blueprint,
    _parse_camera_resolution,
)
from fasim_motrix.spec import PrepareOptions, RobotSpec


def _build_camera_stage_and_source(tmp_path: Path) -> tuple[Path, Path]:
    scene_usd = tmp_path / "scene.usda"
    scene_usd.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "base_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "box"
        {
            double size = 0.2
        }
        def Camera "head_camera"
        {
            float focalLength = 18.147562
            float horizontalAperture = 38.92176
            float verticalAperture = 24.48137
        }
        def Xform "mount"
        {
            def Xform "optical_frame"
            {
                def Camera "left_hand_camera"
                {
                    float focalLength = 18.147562
                    float horizontalAperture = 34.44279
                    float verticalAperture = 20.11872
                }
            }
        }
        def Camera "body_camera1"
        {
            float focalLength = 18.147562
            float horizontalAperture = 33.84575
            float verticalAperture = 18.89405
        }
    }
}
""",
        encoding="utf-8",
    )

    source_usd = tmp_path / "source.usda"
    source_usd.write_text(
        """#usda 1.0
def "Render"
{
    def "OmniverseKit"
    {
        def "HydraTextures"
        {
            def RenderProduct "omni_kit_widget_viewport_ViewportTexture_0"
            {
                rel camera = </OmniverseKit_Persp>
                uniform int2 resolution = (1126, 626)
            }
            def RenderProduct "Replicator_Head"
            {
                rel camera = </World/base_link/head_camera>
                uniform int2 resolution = (1280, 800)
            }
            def RenderProduct "Replicator_LeftHand"
            {
                rel camera = </World/base_link/mount/left_hand_camera>
                uniform int2 resolution = (1280, 748)
            }
            def RenderProduct "Replicator_Head_Secondary"
            {
                rel camera = </World/base_link/head_camera>
                uniform int2 resolution = (640, 480)
            }
        }
    }
}
def "World"
{
    def "Graph"
    {
        def OmniGraphNode "CreateHeadRP"
        {
            token node:type = "isaacsim.core.nodes.IsaacCreateRenderProduct"
            custom rel inputs:cameraPrim = </World/base_link/head_camera>
            custom uint inputs:width = 1920
            custom uint inputs:height = 1080
        }
    }
}
""",
        encoding="utf-8",
    )
    return scene_usd, source_usd


def test_read_usd_camera_resolutions_precedence_and_skip_viewport(tmp_path: Path) -> None:
    scene_usd, source_usd = _build_camera_stage_and_source(tmp_path)
    stage = Usd.Stage.Open(str(scene_usd))
    by_path, by_name = read_usd_camera_resolutions(stage, source_usd=source_usd)

    assert "/OmniverseKit_Persp" not in by_path
    assert "OmniverseKit_Persp" not in by_name
    # IsaacCreateRenderProduct overrides RenderProduct on head_camera.
    assert by_path["/World/base_link/head_camera"] == (1920, 1080)
    # RenderProduct still resolves leaf name when intermediate optical_frame differs.
    assert by_name["left_hand_camera"] == (1280, 748)


def test_attach_usd_cameras_aligns_render_product_and_aperture(tmp_path: Path) -> None:
    scene_usd, source_usd = _build_camera_stage_and_source(tmp_path)
    # Remove IsaacCreateRenderProduct so Replicator RenderProducts take effect directly.
    source_usd.write_text(
        source_usd.read_text(encoding="utf-8").replace(
            'isaacsim.core.nodes.IsaacCreateRenderProduct',
            'disabled.node',
        ),
        encoding="utf-8",
    )
    world = msd.from_file(str(scene_usd))
    attached = attach_usd_cameras(world, scene_usd, source_usd=source_usd)
    assert attached == 3

    cams = {c.name: list(c.resolution) for b in world.hierarchy.bodies for c in (b.link.cameras or ())}
    assert cams["head_camera"] == [1280, 800]
    assert cams["left_hand_camera"] == [1280, 748]
    # body_camera1 falls back to horizontalAperture/verticalAperture (~1.7913 * 720 -> even 1290x720).
    assert cams["body_camera1"] == [1290, 720]


def test_attach_usd_cameras_explicit_resolution_override(tmp_path: Path) -> None:
    scene_usd, source_usd = _build_camera_stage_and_source(tmp_path)
    world = msd.from_file(str(scene_usd))
    attached = attach_usd_cameras(world, scene_usd, source_usd=source_usd, resolution=(640, 480))
    assert attached == 3

    cams = {c.name: list(c.resolution) for b in world.hierarchy.bodies for c in (b.link.cameras or ())}
    assert cams == {
        "head_camera": [640, 480],
        "left_hand_camera": [640, 480],
        "body_camera1": [640, 480],
    }


def test_parse_camera_resolution_and_cli_flag() -> None:
    assert _parse_camera_resolution("") is None
    assert _parse_camera_resolution("640x480") == (640, 480)
    assert _parse_camera_resolution("1280X720") == (1280, 720)
    for bad in ("640", "0x480", "640x-1", "abcxdef"):
        with pytest.raises(SystemExit):
            _parse_camera_resolution(bad)

    parser = _build_run_parser(load_profile("fiveages_w2"))
    args = parser.parse_args(["--camera-resolution", "640x480"])
    assert args.camera_resolution == "640x480"


def test_pip_camera_panel_uses_docked_viewports_and_syncs_layouts() -> None:
    class _ForbiddenWidgets:
        def create_camera_viewport(self, *args, **kwargs):
            raise AssertionError("create_camera_viewport must not be called")

    class _FakeRender:
        def __init__(self) -> None:
            self.widgets = _ForbiddenWidgets()
            self.hidden: list[str] = []
            self.shown: list[str] = []
            self.bindings: list[tuple[str, str]] = []

        def hide(self, view: str) -> None:
            self.hidden.append(view)

        def show(self, view: str) -> None:
            self.shown.append(view)

        def set_viewport_camera(self, view: str, camera: str) -> None:
            self.bindings.append((view, camera))

    fake_render = _FakeRender()
    fake_model = SimpleNamespace(
        cameras={
            "head_camera": "cam_head",
            "left_hand_camera": "cam_left",
            "body_camera1": "cam_body1",
            "body_camera2": "cam_body2",
        }
    )
    select_states = [
        SimpleNamespace(value="head_camera"),
        SimpleNamespace(value="body_camera1"),
        SimpleNamespace(value="body_camera2"),
    ]
    layout_select = SimpleNamespace(value="vertical")
    pip_views = {
        "vertical": ["v0", "v1", "v2"],
        "horizontal": ["h0", "h1", "h2"],
    }

    panel = PipCameraPanel(
        fake_render,
        fake_model,
        initial_names=["head_camera", "body_camera1", "body_camera2"],
        available=["head_camera", "left_hand_camera", "body_camera1", "body_camera2"],
        pip_views=pip_views,
        select_states=select_states,
        layout="vertical",
        layout_select=layout_select,
    )

    assert fake_render.hidden == ["h0", "h1", "h2"]
    assert fake_render.shown == []

    # Switching a slot's camera updates both vertical and horizontal views.
    select_states[0].value = "left_hand_camera"
    panel.poll()
    assert fake_render.bindings == [("v0", "cam_left"), ("h0", "cam_left")]

    # Switching layout hides vertical views and shows horizontal views.
    fake_render.hidden.clear()
    fake_render.shown.clear()
    layout_select.value = "horizontal"
    panel.poll()
    assert fake_render.hidden == ["v0", "v1", "v2"]
    assert fake_render.shown == ["h0", "h1", "h2"]


def test_pip_camera_panel_supports_layout_off_and_per_slot_off() -> None:
    class _FakeRender:
        def __init__(self) -> None:
            self.hidden: list[str] = []
            self.shown: list[str] = []
            self.bindings: list[tuple[str, str]] = []

        def hide(self, view: str) -> None:
            self.hidden.append(view)

        def show(self, view: str) -> None:
            self.shown.append(view)

        def set_viewport_camera(self, view: str, camera: str) -> None:
            self.bindings.append((view, camera))

    fake_render = _FakeRender()
    fake_model = SimpleNamespace(
        cameras={
            "head_camera": "cam_head",
            "left_hand_camera": "cam_left",
            "body_camera1": "cam_body1",
            "body_camera2": "cam_body2",
        }
    )
    select_states = [
        SimpleNamespace(value="head_camera"),
        SimpleNamespace(value="body_camera1"),
        SimpleNamespace(value="body_camera2"),
    ]
    layout_select = SimpleNamespace(value="vertical")
    pip_views = {
        "vertical": ["v0", "v1", "v2"],
        "horizontal": ["h0", "h1", "h2"],
    }

    panel = PipCameraPanel(
        fake_render,
        fake_model,
        initial_names=["head_camera", "body_camera1", "body_camera2"],
        available=["head_camera", "left_hand_camera", "body_camera1", "body_camera2"],
        pip_views=pip_views,
        select_states=select_states,
        layout="vertical",
        layout_select=layout_select,
    )

    # Turning slot 1 off hides only v1.
    fake_render.hidden.clear()
    fake_render.shown.clear()
    select_states[1].value = "off"
    panel.poll()
    assert fake_render.hidden == ["v1"]
    assert fake_render.shown == []

    # Switching layout to horizontal keeps slot 1 hidden (shows only h0 and h2).
    fake_render.hidden.clear()
    fake_render.shown.clear()
    layout_select.value = "horizontal"
    panel.poll()
    assert fake_render.hidden == ["v0", "v1", "v2"]
    assert fake_render.shown == ["h0", "h2"]

    # Re-enabling slot 1 binds both layouts and shows h1.
    fake_render.hidden.clear()
    fake_render.shown.clear()
    fake_render.bindings.clear()
    select_states[1].value = "left_hand_camera"
    panel.poll()
    assert fake_render.bindings == [("v1", "cam_left"), ("h1", "cam_left")]
    assert fake_render.shown == ["h1"]

    # Turning Layout to "off" hides all active views, and switching back to
    # "vertical" (after turning slot 2 off) only shows non-off slots.
    fake_render.hidden.clear()
    fake_render.shown.clear()
    layout_select.value = "off"
    panel.poll()
    assert fake_render.hidden == ["h0", "h1", "h2"]
    assert fake_render.shown == []

    select_states[2].value = "off"
    panel.poll()  # already layout=off, no hide/show while off

    fake_render.hidden.clear()
    fake_render.shown.clear()
    layout_select.value = "vertical"
    panel.poll()
    assert fake_render.hidden == []
    assert fake_render.shown == ["v0", "v1"]

    # Starting with layout="off" hides all views in all layouts.
    off_render = _FakeRender()
    off_panel = PipCameraPanel(
        off_render,
        fake_model,
        initial_names=["head_camera", "body_camera1"],
        available=["head_camera", "body_camera1"],
        pip_views={"vertical": ["v0", "v1"], "horizontal": ["h0", "h1"]},
        select_states=[SimpleNamespace(value="head_camera"), SimpleNamespace(value="body_camera1")],
        layout="off",
        layout_select=SimpleNamespace(value="off"),
    )
    assert off_render.hidden == ["v0", "v1", "h0", "h1"]
    assert off_panel.summary == "off"

    # Blueprint and CLI both expose "off".
    _bp, sels, lay_sel, *_ = _build_render_blueprint(
        ["head_camera", "body_camera1"],
        ["head_camera", "body_camera1"],
        camera_indices={"head_camera": 0, "body_camera1": 1},
        pip_layout="off",
    )
    assert lay_sel.value == "off"
    assert "off" in lay_sel.options
    assert all("off" in s.options for s in sels)

    args = _build_run_parser(load_profile("fiveages_w2")).parse_args(["--pip-layout", "off"])
    assert args.pip_layout == "off"


@pytest.mark.skipif(
    not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="windowed RenderApp requires DISPLAY or WAYLAND_DISPLAY",
)
def test_pip_viewports_preserve_camera_resolutions() -> None:
    world = msd.World()
    body = msd.Body()
    link = body.link
    link.name = "base"
    expected_res = {
        "head_camera": (1280, 800),
        "left_hand_camera": (1280, 748),
        "body_camera1": (1290, 720),
    }
    link.cameras = [
        msd.Camera(
            name=name,
            position=[0.0, 0.0, 1.0],
            orientation=[0.0, 0.0, 0.0, 1.0],
            position_track=msd.PositionTrack.FixedLocal,
            rotation_track=msd.RotationTrack.FixedLocal,
            fovy=60.0,
            render_target=msd.RenderTarget.Image,
            resolution=[w, h],
        )
        for name, (w, h) in expected_res.items()
    ]
    body.link = link
    world.hierarchy.bodies = [body]
    model = world.build()
    data = mx.SceneData(model)

    available = ["head_camera", "left_hand_camera", "body_camera1"]
    initial = ["head_camera", "body_camera1"]
    camera_indices = {
        str(cam.name): int(cam.index)
        for cam in model.cameras.tolist()
        if getattr(cam, "name", None) and getattr(cam, "index", None) is not None
    }
    blueprint, select_states, layout_select, pip_views, *_ = _build_render_blueprint(
        available,
        initial,
        camera_indices=camera_indices,
        pip_layout="vertical",
    )

    def _capture_shapes(render) -> dict[str, tuple[int, int, int]]:
        out: dict[str, tuple[int, int, int]] = {}
        for cam in model.cameras.tolist():
            task = render.get_camera(cam.index).capture()
            render.sync(data, wait=True)
            img = task.take_image()
            assert img is not None
            out[str(cam.name)] = tuple(img.pixels.shape)
        return out

    expected_shapes = {
        name: (h, w, 4) for name, (w, h) in expected_res.items()
    }

    with mx.render.RenderApp("warn", headless=False, blueprint=blueprint) as render:
        render.launch(model, render_settings=mx.render.RenderSettings.quality())
        panel = PipCameraPanel(
            render,
            model,
            initial_names=initial,
            available=available,
            pip_views=pip_views,
            select_states=select_states,
            layout="vertical",
            layout_select=layout_select,
        )
        for _ in range(3):
            render.sync(data)
            panel.poll()
        assert _capture_shapes(render) == expected_shapes

        # Switch slot 0 to left_hand_camera and verify all cameras keep authored resolution.
        select_states[0].set_value("left_hand_camera")
        panel.poll()
        for _ in range(3):
            render.sync(data)
            panel.poll()
        assert _capture_shapes(render) == expected_shapes

        # Switch layout from vertical to horizontal and verify again.
        layout_select.set_value("horizontal")
        panel.poll()
        for _ in range(3):
            render.sync(data)
            panel.poll()
        assert _capture_shapes(render) == expected_shapes


def test_attach_usd_cameras_logs_compact_summary_by_default(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    scene_usd, source_usd = _build_camera_stage_and_source(tmp_path)
    monkeypatch.delenv("FASIM_MOTRIX_DEBUG", raising=False)
    world = msd.from_file(str(scene_usd))
    attached = attach_usd_cameras(world, scene_usd, source_usd=source_usd)
    assert attached == 3

    out = capsys.readouterr().out
    assert "[fasim " in out
    assert "[fasim       ]" not in out
    assert "s]   cameras" in out
    assert "3 attached:" in out
    assert "fovy=" not in out

    monkeypatch.setenv("FASIM_MOTRIX_DEBUG", "1")
    world_dbg = msd.from_file(str(scene_usd))
    attach_usd_cameras(world_dbg, scene_usd, source_usd=source_usd)
    out_dbg = capsys.readouterr().out
    assert "fovy=" in out_dbg


def test_build_model_does_not_duplicate_physics_timestep_log(
    tmp_path: Path, capsys
) -> None:
    usd_path = tmp_path / "physics.usda"
    usd_path.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "base_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "box"
        {
            double size = 0.2
        }
    }
}
def PhysicsScene "PhysicsScene"
{
    uint physxScene:timeStepsPerSecond = 200
}
""",
        encoding="utf-8",
    )
    spec = RobotSpec(
        physics_hz=200.0,
        prepare=PrepareOptions(
            import_usd_cameras=False,
            disable_near_clip=False,
            hide_wheel_collision_visuals=False,
        ),
    )
    model = build_model(usd_path, spec=spec, convert_mimic=False)
    assert abs(1.0 / float(model.options.timestep) - 200.0) < 1e-3

    out = capsys.readouterr().out
    assert out.count("timestep <-") == 1
    assert "Isaac 200 Hz" in out


def test_sim_stats_panel_uses_sliding_window_rtf_and_excludes_startup_delay() -> None:
    now_box = [0.0]

    class _FakeRender:
        def __init__(self) -> None:
            self.rebuilds = 0

        def rebuild(self, frame) -> None:
            self.rebuilds += 1

    state = {"text": ""}
    panel = SimStatsPanel(
        _FakeRender(),
        "stats_frame",
        state,
        interval_s=0.199,
        window_s=1.0,
        clock=lambda: now_box[0],
    )

    # Simulate 10s of startup delay between panel creation and simulation loop start.
    now_box[0] = 10.0
    panel.reset()

    step = 0
    sim_t = 0.0

    # Phase 1: 2.0s at 1.00x (200 Hz physics, 50 FPS render -> 4 steps per frame).
    for _ in range(100):
        now_box[0] += 0.02
        step += 4
        sim_t += 0.02
        panel.tick(step, sim_t)

    lines = dict(line.split(None, 1) for line in state["text"].splitlines())
    assert lines["physics"] == "200.0 Hz"
    assert lines["render"] == "50.0 FPS"
    assert lines["RTF"] == "1.00 x"
    assert lines["sim_t"] == "2.00 s"
    assert lines["wall"] == "2.00 s"
    assert lines["step"] == "400"

    # Phase 2: slow down to 0.50x (100 Hz physics, 50 FPS render) for 1.5s (> 1.0s window).
    for _ in range(75):
        now_box[0] += 0.02
        step += 2
        sim_t += 0.01
        panel.tick(step, sim_t)

    lines = dict(line.split(None, 1) for line in state["text"].splitlines())
    assert lines["physics"] == "100.0 Hz"
    assert lines["render"] == "50.0 FPS"
    assert lines["RTF"] == "0.50 x"

    # Phase 3: recover to 1.00x for 1.5s (> 1.0s window) -> RTF recovers cleanly to 1.00x.
    for _ in range(75):
        now_box[0] += 0.02
        step += 4
        sim_t += 0.02
        panel.tick(step, sim_t)

    lines = dict(line.split(None, 1) for line in state["text"].splitlines())
    assert lines["physics"] == "200.0 Hz"
    assert lines["RTF"] == "1.00 x"


def test_physics_clock_keeps_full_wall_time_debt_after_stall() -> None:
    remaining = _accumulate_physics_time(0.003, 0.2)
    assert remaining == pytest.approx(0.203)
    assert _accumulate_physics_time(remaining, -1.0) == pytest.approx(remaining)


def test_render_catchup_keeps_realtime_when_a_frame_fits_and_yields_when_not() -> None:
    # 30 fps frames: sync 10 ms + overhead 3 ms leaves room for the full 33 ms of physics.
    assert _render_catchup_budget_s(0.033, 1 / 30, 0.010, 0.003) == pytest.approx(0.033)
    # A 45 ms sync cannot reach 20 fps; physics still gets a 5 ms slice so the sim moves.
    assert _render_catchup_budget_s(0.20, 1 / 30, 0.045, 0.003) == pytest.approx(0.005)
    # A 30 ms sync leaves 20 ms, enough for about 20 fps while physics falls behind.
    assert _render_catchup_budget_s(0.20, 1 / 30, 0.030, 0.0) == pytest.approx(0.020)

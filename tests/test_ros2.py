from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fasim_motrix import nav2 as nav2_mod
from fasim_motrix import ros2 as ros2_mod
from fasim_motrix.cli import _build_run_parser
from fasim_motrix.profile import profile_from_dict
from fasim_motrix.registry import load_profile
from fasim_motrix.ros2 import (
    _emit_dependency_fingerprint,
    configure_rclcpp_log_level,
    read_usd_ros2_info_file,
    resolve_host_ros_env,
    run_motrix_emit_control,
)
from fasim_motrix.usd_launch import UsdNavigationConfig


def test_read_usd_ros2_info_file_reads_authored_value(tmp_path: Path) -> None:
    usd = tmp_path / "scene.usda"
    usd.write_text(
        """#usda 1.0
def Xform "World" {
    def "FiveAges_W2" {
        over "Graph" {
            over "ROS_Control" {
                over "ROS2ControlLaunch" {
                    custom string inputs:infoFile = "fixed_base_tcp"
                }
            }
        }
    }
}
""",
        encoding="utf-8",
    )
    assert read_usd_ros2_info_file(usd, robot_prim_name="FiveAges_W2") == "fixed_base_tcp"
    assert read_usd_ros2_info_file(usd) == "fixed_base_tcp"


def test_read_usd_ros2_info_file_handles_missing_and_empty(tmp_path: Path) -> None:
    empty_usd = tmp_path / "empty.usda"
    empty_usd.write_text(
        """#usda 1.0
def Xform "World" {
    over "ROS2ControlLaunch" {
        custom string inputs:infoFile = ""
    }
}
""",
        encoding="utf-8",
    )
    assert read_usd_ros2_info_file(empty_usd) == ""
    assert read_usd_ros2_info_file(tmp_path / "missing.usda") == ""
    assert read_usd_ros2_info_file(None) == ""


def test_read_usd_ros2_info_file_prefers_matching_robot_and_sublayer(tmp_path: Path) -> None:
    multi = tmp_path / "multi.usda"
    multi.write_text(
        """#usda 1.0
def Xform "World" {
    def "Other_Robot" {
        over "ROS2ControlLaunch" {
            custom string inputs:infoFile = "mobile_base_tcp"
        }
    }
    def "FiveAges_W2" {
        over "ROS2ControlLaunch" {
            custom string inputs:infoFile = "fixed_base_tcp"
        }
    }
}
""",
        encoding="utf-8",
    )
    assert read_usd_ros2_info_file(multi, robot_prim_name="FiveAges_W2") == "fixed_base_tcp"
    assert read_usd_ros2_info_file(multi, robot_prim_name="Other_Robot") == "mobile_base_tcp"

    sub = tmp_path / "sub.usda"
    sub.write_text(
        """#usda 1.0
def Xform "World" {
    def "FiveAges_W2" {
        over "ROS2ControlLaunch" {
            custom string inputs:infoFile = "fixed_base_tcp"
        }
    }
}
""",
        encoding="utf-8",
    )
    parent = tmp_path / "parent.usda"
    parent.write_text(
        '#usda 1.0\n(\n    subLayers = [@./sub.usda@]\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    assert read_usd_ros2_info_file(parent, robot_prim_name="FiveAges_W2") == "fixed_base_tcp"


def test_run_motrix_emit_control_forwards_info_file(monkeypatch, tmp_path: Path) -> None:
    captured: list[list[str]] = []

    def fake_run(cmd, capture_output, text, check):
        captured.append(cmd)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"yaml_path": "/tmp/a.yaml", "robot_description_path": "/tmp/a.urdf"}) + "\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    setup = tmp_path / "setup.bash"
    setup.write_text("", encoding="utf-8")

    run_motrix_emit_control(
        robot="fiveages_w2",
        robot_type="xhand1",
        namespace="",
        setup_bash=setup,
        enable_gripper=True,
        mode="full_body",
        info_file="fixed_base_tcp",
    )
    assert "--info-file fixed_base_tcp" in captured[-1][-1]

    run_motrix_emit_control(
        robot="fiveages_w2",
        robot_type="xhand1",
        namespace="",
        setup_bash=setup,
        enable_gripper=True,
        mode="full_body",
        info_file="",
    )
    assert "--info-file" not in captured[-1][-1]


def test_profile_and_cli_support_ros2_info_file() -> None:
    prof = profile_from_dict(
        {
            "key": "test_bot",
            "ros2": {"robot": "fiveages_w2", "mode": "full_body", "info_file": "fixed_base_tcp"},
        }
    )
    assert prof.ros2.info_file == "fixed_base_tcp"

    parser = _build_run_parser(load_profile("fiveages_w2"))
    args = parser.parse_args(["--ros2-info-file", "fixed_base_tcp"])
    assert args.ros2_info_file == "fixed_base_tcp"


def test_run_motrix_emit_control_filters_info_stderr_unless_debug(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    setup_bash = tmp_path / "install" / "setup.bash"
    setup_bash.parent.mkdir(parents=True)
    setup_bash.write_text("", encoding="utf-8")

    def fake_run(cmd, capture_output=True, text=True, check=False):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"yaml_path": "/tmp/a.yaml", "robot_description_path": "/tmp/r.urdf"})
            + "\n",
            stderr="[INFO] noise line\n[WARN] keep warning\n[ERROR] keep error\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    monkeypatch.delenv("FASIM_MOTRIX_DEBUG", raising=False)
    run_motrix_emit_control(
        robot="fiveages_w2",
        robot_type="xhand1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    out_default = capsys.readouterr().out
    assert "[INFO] noise line" not in out_default
    assert "[WARN] keep warning" in out_default
    assert "[ERROR] keep error" in out_default

    monkeypatch.setenv("FASIM_MOTRIX_DEBUG", "1")
    run_motrix_emit_control(
        robot="fiveages_w2",
        robot_type="xhand1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    out_debug = capsys.readouterr().out
    assert "[INFO] noise line" in out_debug
    assert "[WARN] keep warning" in out_debug


def test_run_motrix_emit_control_disk_cache_hit_and_invalidation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    setup_bash = tmp_path / "ws" / "install" / "setup.bash"
    desc_dir = tmp_path / "ws" / "install" / "demo_bot_description" / "config"
    desc_dir.mkdir(parents=True)
    setup_bash.write_text("", encoding="utf-8")
    cfg_yaml = desc_dir / "controllers.yaml"
    cfg_yaml.write_text("controller_manager: {}\n", encoding="utf-8")

    plan_urdf = tmp_path / "planning_cached.urdf"
    plan_urdf.write_text("<robot name='plan'/>\n", encoding="utf-8")

    src_yaml = tmp_path / "emitted_ctrl.yaml"
    src_urdf = tmp_path / "emitted_robot.urdf"
    src_atm = tmp_path / "emitted_atm.yaml"
    calls = 0

    def fake_run(cmd, capture_output=True, text=True, check=False):
        nonlocal calls
        calls += 1
        src_yaml.write_text(
            f"ocs2_wbc_controller:\n  ros__parameters:\n    planning_urdf_path: {plan_urdf}\n",
            encoding="utf-8",
        )
        src_urdf.write_text("<robot name='demo'/>\n", encoding="utf-8")
        src_atm.write_text("/**:\n  ros__parameters:\n    use_sim_time: false\n", encoding="utf-8")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "yaml_path": str(src_yaml),
                    "robot_description_path": str(src_urdf),
                    "arms_target_manager_params": str(src_atm),
                    "activate": ["joint_state_broadcaster", "ocs2_wbc_controller"],
                }
            )
            + "\n",
            stderr="[INFO] noise\n[WARN] cached warn\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("FASIM_MOTRIX_DEBUG", raising=False)
    monkeypatch.setenv("FASIM_MOTRIX_EMIT_CACHE", str(tmp_path / "emit_cache"))

    p1 = run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    out1 = capsys.readouterr().out
    assert calls == 1
    assert "[WARN] cached warn" in out1

    # Second call hits disk cache, replays [WARN], and returns isolated writable yaml_path.
    p2 = run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    out2 = capsys.readouterr().out
    assert calls == 1
    assert "[WARN] cached warn" in out2
    assert p2["yaml_path"] != p1["yaml_path"]
    assert Path(p2["yaml_path"]).read_text(encoding="utf-8") == Path(p1["yaml_path"]).read_text(encoding="utf-8")

    # Mutating returned yaml_path must not corrupt the cached copy.
    Path(p2["yaml_path"]).write_text("corrupted: true\n", encoding="utf-8")
    p3 = run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    assert calls == 1
    assert "ocs2_wbc_controller" in Path(p3["yaml_path"]).read_text(encoding="utf-8")

    # Editing description config invalidates the cache.
    cfg_yaml.write_text("controller_manager:\n  ros__parameters: {update_rate: 500}\n", encoding="utf-8")
    run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    assert calls == 2

    # Missing referenced planning_urdf_path forces cache regeneration.
    plan_urdf.unlink()
    run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    assert calls == 3

    # Recreate planning URDF and verify FASIM_MOTRIX_DEBUG=1 bypasses cache.
    plan_urdf.write_text("<robot name='plan'/>\n", encoding="utf-8")
    monkeypatch.setenv("FASIM_MOTRIX_DEBUG", "1")
    run_motrix_emit_control(
        robot="demo_bot",
        robot_type="dex1",
        namespace="",
        setup_bash=setup_bash,
        enable_gripper=True,
    )
    assert calls == 4
    assert "[INFO] noise" in capsys.readouterr().out


def test_configure_rclcpp_log_level_warn_by_default_unless_debug(monkeypatch) -> None:
    recorded: list[tuple[str, object]] = []

    class FakeRcutils:
        def rcutils_logging_initialize(self) -> int:
            recorded.append(("init", None))
            return 0

        def rcutils_logging_set_default_logger_level(self, level: int) -> None:
            recorded.append(("level", level))

    def fake_loader(name: str):
        recorded.append(("load", name))
        return FakeRcutils()

    monkeypatch.delenv("FASIM_MOTRIX_DEBUG", raising=False)
    assert configure_rclcpp_log_level(cdll_loader=fake_loader) is True
    assert recorded == [("load", "librcutils.so"), ("init", None), ("level", 30)]

    recorded.clear()
    monkeypatch.setenv("FASIM_MOTRIX_DEBUG", "1")
    assert configure_rclcpp_log_level(cdll_loader=fake_loader) is False
    assert recorded == []


def test_resolve_host_ros_env_caches_by_domain_and_setup(monkeypatch, tmp_path: Path) -> None:
    ros2_mod._HOST_ROS_ENV_CACHE.clear()
    setup = tmp_path / "setup.bash"
    setup.write_text("", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd, *, capture_output, check, timeout):
        calls.append(cmd)
        payload = f"PATH=/usr/bin:/bin\0ROS_DOMAIN_ID={len(calls)}\0".encode("utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("ROS_DOMAIN_ID", "41")

    env1 = resolve_host_ros_env(setup)
    env2 = resolve_host_ros_env(setup)
    assert len(calls) == 1
    assert env1["PATH"] == "/usr/bin:/bin"
    env1["MUTATED"] = "yes"
    assert "MUTATED" not in resolve_host_ros_env(setup)
    assert len(calls) == 1

    # Different ROS_DOMAIN_ID invalidates the cache key.
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    env3 = resolve_host_ros_env(setup)
    assert len(calls) == 2
    assert env3["ROS_DOMAIN_ID"] == "2"


def test_emit_dependency_fingerprint_transitive_robot_scope(tmp_path: Path) -> None:
    install = tmp_path / "install"
    install.mkdir()
    setup = install / "setup.bash"
    setup.write_text("# setup\n", encoding="utf-8")

    w2_xacro = install / "fiveages_w2_description" / "share" / "fiveages_w2_description" / "xacro"
    w2_xacro.mkdir(parents=True)
    (w2_xacro / "robot.xacro").write_text(
        '<xacro:include filename="$(find m6_ccs_description)/xacro/arm.xacro"/>\n',
        encoding="utf-8",
    )

    m6_xacro = install / "m6_ccs_description" / "share" / "m6_ccs_description" / "xacro"
    m6_xacro.mkdir(parents=True)
    arm_file = m6_xacro / "arm.xacro"
    arm_file.write_text("<robot name='m6'/>\n", encoding="utf-8")

    other_xacro = install / "other_robot_description" / "share" / "other_robot_description" / "xacro"
    other_xacro.mkdir(parents=True)
    other_file = other_xacro / "robot.xacro"
    other_file.write_text("<robot name='other'/>\n", encoding="utf-8")

    fp0 = _emit_dependency_fingerprint(setup, robot="fiveages_w2")

    # Editing an unrelated robot package must not change fiveages_w2 fingerprint.
    other_file.write_text("<robot name='other_v2_much_longer'/>\n", encoding="utf-8")
    assert _emit_dependency_fingerprint(setup, robot="fiveages_w2") == fp0

    # Editing a transitively referenced package must change fiveages_w2 fingerprint.
    arm_file.write_text("<robot name='m6_v2_changed_size'/>\n", encoding="utf-8")
    assert _emit_dependency_fingerprint(setup, robot="fiveages_w2") != fp0


def test_nav2_host_process_async_start_and_early_stop(monkeypatch, tmp_path: Path) -> None:
    import threading

    cfg = UsdNavigationConfig(enabled=True, map_path=str(tmp_path))
    setup = tmp_path / "setup.bash"
    setup.write_text("", encoding="utf-8")
    monkeypatch.setattr(nav2_mod, "_default_nav2_log_path", lambda _m: tmp_path / "nav2.log")
    monkeypatch.setattr(ros2_mod, "resolve_host_ros_env", lambda _s: {"PATH": "/usr/bin"})
    monkeypatch.setattr(nav2_mod, "resolve_host_ros_env", lambda _s: {"PATH": "/usr/bin"})
    monkeypatch.setattr(nav2_mod, "resolve_host_executable", lambda _n, _e: "/usr/bin/ros2")

    class _FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def wait(self, timeout=None) -> int:
            self._rc = 0
            return 0

    spawned: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        spawned.append(list(cmd))
        return _FakeProc(98765)

    monkeypatch.setattr(nav2_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(nav2_mod, "_is_nav2_already_running", lambda *_a, **_kw: False)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(nav2_mod.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

    # 1. Normal async_start -> wait_started -> stop
    proc = nav2_mod.Nav2HostProcess(cfg, robot_stem="fiveages_w2", setup_bash=setup, async_start=True)
    proc.wait_started(timeout=5.0)
    assert proc.pid == 98765
    assert len(spawned) == 1
    assert spawned[0][0] == "/usr/bin/ros2"
    proc.stop()
    assert killed and killed[0][0] == 98765

    # 2. Early stop() while _is_nav2_already_running is blocked prevents Popen from spawning orphans
    spawned.clear()
    entered = threading.Event()
    release = threading.Event()

    def slow_running(*_a, **_kw) -> bool:
        entered.set()
        release.wait(timeout=2.0)
        return False

    monkeypatch.setattr(nav2_mod, "_is_nav2_already_running", slow_running)
    proc2 = nav2_mod.Nav2HostProcess(cfg, robot_stem="fiveages_w2", setup_bash=setup, async_start=True)
    assert entered.wait(timeout=2.0)

    def _release_soon() -> None:
        release.set()

    timer = threading.Timer(0.05, _release_soon)
    timer.start()
    try:
        proc2.stop()
    finally:
        timer.cancel()
    assert spawned == []
    assert proc2.pid is None

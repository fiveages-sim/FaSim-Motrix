from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fasim_motrix.cli import _build_run_parser
from fasim_motrix.profile import profile_from_dict
from fasim_motrix.registry import load_profile
from fasim_motrix.ros2 import (
    configure_rclcpp_log_level,
    read_usd_ros2_info_file,
    run_motrix_emit_control,
)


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

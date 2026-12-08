from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fasim_motrix.cli import _build_run_parser
from fasim_motrix.profile import profile_from_dict
from fasim_motrix.registry import load_profile
from fasim_motrix.ros2 import read_usd_ros2_info_file, run_motrix_emit_control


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

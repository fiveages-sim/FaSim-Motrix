"""Host-side Nav2 launcher driven by USD ``NavigationLaunch`` metadata."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

from fasim_motrix import log
from fasim_motrix.ros2 import host_bash, resolve_ros2_setup

if TYPE_CHECKING:
    from fasim_motrix.usd_launch import UsdNavigationConfig


def _bool_arg(value: bool) -> str:
    return "true" if value else "false"


def build_nav2_launch_argv(
    config: UsdNavigationConfig,
    *,
    robot_stem: str = "",
) -> list[str]:
    """Assemble ``ros2 launch`` argv matching ``OgnNavigationLaunch``."""
    robot = (config.robot or robot_stem or "").strip()
    argv = ["ros2", "launch", config.launch_package, config.launch_file]
    if robot:
        argv.append(f"robot:={robot}")
    if config.map_path:
        argv.append(f"map:={config.map_path}")
    if config.params_file:
        argv.append(f"params_file:={config.params_file}")
    argv.append(f"nav2_profile:={config.nav2_profile or 'map_only'}")
    argv.append(f"scan_topic:={config.scan_topic or '/scan'}")
    argv.append(f"odom_topic:={config.odom_topic or '/odom'}")
    argv.append(f"use_sim_time:={_bool_arg(config.use_sim_time)}")
    argv.append(f"use_rviz:={_bool_arg(config.use_rviz)}")
    argv.append(f"publish_map_odom_tf:={_bool_arg(config.publish_map_odom_tf)}")
    argv.append(f"publish_map_world_tf:={_bool_arg(config.publish_map_world_tf)}")
    if config.extra_args:
        argv.extend(shlex.split(config.extra_args))
    return argv


def _is_nav2_already_running(setup_bash: Path) -> bool:
    """Return True if a Nav2 ``controller_server`` node is already present on ROS."""
    cmd = host_bash(setup_bash, "ros2 node list 2>/dev/null || true")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
    except Exception:
        return False
    if proc.returncode != 0:
        return False
    for line in (proc.stdout or "").splitlines():
        name = line.strip()
        if name == "/controller_server" or name.endswith("/controller_server"):
            return True
    return False


def _default_nav2_log_path(map_path: str) -> Path:
    domain = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    if map_path:
        mp = Path(map_path)
        parent = mp if mp.is_dir() else mp.parent
        if parent.is_dir() and os.access(parent, os.W_OK):
            return parent / f"nav2_motrix_d{domain}.log"
    return Path(f"/tmp/fasim_motrix_nav2_d{domain}.log")


class Nav2HostProcess:
    """Spawn and tear down a host ``ros2 launch`` Nav2 process group."""

    def __init__(
        self,
        config: UsdNavigationConfig,
        *,
        robot_stem: str = "",
        setup_bash: Path | None = None,
        skip_existing_check: bool = False,
    ) -> None:
        self.config = config
        self.robot_stem = robot_stem
        self._setup_bash = setup_bash or resolve_ros2_setup("")
        self._proc: subprocess.Popen | None = None
        self._log_file = None
        self.log_path: Path | None = None
        self.argv: list[str] = []
        self.reused_existing = False

        if not skip_existing_check and _is_nav2_already_running(self._setup_bash):
            self.reused_existing = True
            log.detail("nav2", "controller_server already running on ROS; reusing existing Nav2")
            return

        self.argv = build_nav2_launch_argv(config, robot_stem=robot_stem)
        self.log_path = _default_nav2_log_path(config.map_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "a", encoding="utf-8", buffering=1)
        self._log_file.write(
            f"\n=== fasim-motrix Nav2 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            f"$ {subprocess.list2cmdline(self.argv)}\n"
        )
        self._log_file.flush()

        inner = "exec " + subprocess.list2cmdline(self.argv)
        cmd = host_bash(self._setup_bash, inner)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        map_label = Path(config.map_path).name if config.map_path else "(default)"
        log.detail(
            "nav2",
            f"pid={self._proc.pid} profile={config.nav2_profile} map={map_label} "
            f"rviz={config.use_rviz} log={self.log_path}",
        )

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        proc = self._proc
        log_file = self._log_file
        self._proc = None
        self._log_file = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            log.detail("nav2", f"stopped pid={proc.pid}")
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

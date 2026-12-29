"""Host-side Nav2 launcher driven by USD ``NavigationLaunch`` metadata."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from fasim_motrix import log
from fasim_motrix.ros2 import (
    die_with_parent_preexec,
    host_bash,
    resolve_host_executable,
    resolve_host_ros_env,
    resolve_ros2_setup,
)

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


def _is_nav2_already_running(
    setup_bash: Path,
    *,
    ros_env: dict[str, str] | None = None,
) -> bool:
    """Return True if a Nav2 ``controller_server`` node is already present on ROS."""
    env = ros_env
    if env is None:
        try:
            env = resolve_host_ros_env(setup_bash)
        except Exception:
            env = None
    ros2_bin = resolve_host_executable("ros2", env) if env is not None else None
    try:
        if ros2_bin is not None and env is not None:
            proc = subprocess.run(
                [ros2_bin, "node", "list"],
                env=env,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        else:
            cmd = host_bash(setup_bash, "ros2 node list 2>/dev/null || true")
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
        async_start: bool = False,
    ) -> None:
        self.config = config
        self.robot_stem = robot_stem
        self._setup_bash = setup_bash or resolve_ros2_setup("")
        self._skip_existing_check = bool(skip_existing_check)
        self._lock = threading.Lock()
        self._stop_requested = False
        self._start_thread: threading.Thread | None = None
        self._start_error: BaseException | None = None
        self._status_detail = ""
        self._status_logged = False
        self._proc: subprocess.Popen | None = None
        self._log_file = None
        self.log_path: Path | None = None
        self.argv: list[str] = []
        self.reused_existing = False

        if async_start:
            self._start_thread = threading.Thread(
                target=self._run_async_start,
                name="fasim-nav2-start",
                daemon=True,
            )
            self._start_thread.start()
        else:
            self._start_sync()
            self._emit_status_detail()

    def _run_async_start(self) -> None:
        try:
            self._start_sync()
        except BaseException as exc:
            with self._lock:
                self._start_error = exc

    def _start_sync(self) -> None:
        try:
            ros_env = resolve_host_ros_env(self._setup_bash)
        except Exception:
            ros_env = None

        with self._lock:
            if self._stop_requested:
                return

        if not self._skip_existing_check and _is_nav2_already_running(
            self._setup_bash, ros_env=ros_env
        ):
            with self._lock:
                self.reused_existing = True
                self._status_detail = "controller_server already running on ROS; reusing existing Nav2"
            return

        argv = build_nav2_launch_argv(self.config, robot_stem=self.robot_stem)
        log_path = _default_nav2_log_path(self.config.map_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        log_file.write(
            f"\n=== fasim-motrix Nav2 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            f"$ {subprocess.list2cmdline(argv)}\n"
        )
        log_file.flush()

        ros2_bin = resolve_host_executable("ros2", ros_env) if ros_env is not None else None
        if ros2_bin is not None and ros_env is not None:
            cmd = [ros2_bin, *argv[1:]]
            spawn_env = ros_env
        else:
            inner = "exec " + subprocess.list2cmdline(argv)
            cmd = host_bash(self._setup_bash, inner)
            spawn_env = None

        with self._lock:
            if self._stop_requested:
                try:
                    log_file.close()
                except Exception:
                    pass
                return
            self.argv = argv
            self.log_path = log_path
            self._log_file = log_file
            popen_kwargs: dict[str, object] = {
                "stdin": subprocess.DEVNULL,
                "stdout": log_file,
                "stderr": subprocess.STDOUT,
                "start_new_session": True,
                "preexec_fn": die_with_parent_preexec(),
            }
            if spawn_env is not None:
                popen_kwargs["env"] = spawn_env
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            map_label = Path(self.config.map_path).name if self.config.map_path else "(default)"
            self._status_detail = (
                f"pid={self._proc.pid} profile={self.config.nav2_profile} map={map_label} "
                f"rviz={self.config.use_rviz} log={self.log_path}"
            )

    def _emit_status_detail(self) -> None:
        with self._lock:
            if self._status_logged or not self._status_detail:
                return
            detail = self._status_detail
            self._status_logged = True
        log.detail("nav2", detail)

    def wait_started(self, timeout: float = 15.0) -> None:
        """Wait for async launch setup to complete and emit its summary detail."""
        with self._lock:
            t = self._start_thread
        if t is not None:
            t.join(timeout=timeout)
            if not t.is_alive():
                with self._lock:
                    self._start_thread = None
        with self._lock:
            err = self._start_error
        if err is not None:
            raise err
        self._emit_status_detail()

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def is_running(self) -> bool:
        with self._lock:
            proc = self._proc
        return proc is not None and proc.poll() is None

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            t = self._start_thread
        if t is not None:
            t.join(timeout=5.0)
            with self._lock:
                if not t.is_alive():
                    self._start_thread = None
        with self._lock:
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

"""Record one Motrix episode in the Isaac SDG raw-session layout.

Isaac's ``sdg.sh capture`` reads Replicator inside the Isaac process. This
module does the same job inside the Motrix window: cameras, joint positions,
end-effector poses, and the tracked rigid bodies go to

``~/fasim_data/<robot>/<task>/<batch>/raw/run_NNN/frames/frame_XXXXXX.npz``

plus ``session.json``. A second terminal talks to the live window over a Unix
socket. The window has to be started from this code before that socket exists.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from fasim_motrix import log
from fasim_motrix.sdg_scene import DONE_FRAMES, evaluate_final_frames
from fasim_motrix.sim_services import resolve_entity, snapshot_link_poses

SOCKET_PATH = Path(
    os.environ.get(
        "FASIM_SDG_SOCKET",
        str(Path.home() / ".cache" / "motrixsim" / "fasim_sdg" / "capture.sock"),
    )
)

# Motrix camera name -> (SDG name, USD prim). Prim paths match the G1D task YAML.
_CAMERA_SPECS = (
    (
        "head_camera",
        "head",
        "/World/G1D/G1_Body/torso_link/d435_link/head_camera",
    ),
    (
        "dex1_left_camera",
        "wrist_left",
        "/World/G1D/G1_Arms/left_wrist_yaw_link/left_tcp/Dex1/Geometry/"
        "dex1_base_link/dex1_camera_link/dex1_camera_optical_frame/dex1_left_camera",
    ),
    (
        "dex1_right_camera",
        "wrist_right",
        "/World/G1D/G1_Arms/right_wrist_yaw_link/right_tcp/Dex1/Geometry/"
        "dex1_base_link/dex1_camera_link/dex1_camera_optical_frame/dex1_right_camera",
    ),
)

_OBJECTS = (
    ("test_tube", "/World/room/scene/test_tube"),
    ("test_tube_rack", "/World/room/scene/test_tube_rack"),
    ("test_tube_rack_01", "/World/room/scene/test_tube_rack_01"),
)

# G1D tcp is 41.5 mm along the wrist +X. The tcp itself is not a physics link.
_EE_WRISTS = (
    ("left", "left_wrist_yaw_link", np.array([0.0415, 0.0, 0.0], dtype=np.float64)),
    ("right", "right_wrist_yaw_link", np.array([0.0415, 0.0, 0.0], dtype=np.float64)),
)
_IMAGE_SIZE = (640, 480)


def xyzw_to_wxyz(xyzw: np.ndarray) -> np.ndarray:
    """Motrix link poses are xyzw. Isaac SDG frames store wxyz."""
    q = np.asarray(xyzw, dtype=np.float64).reshape(-1)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _rotate_xyzw(xyzw: np.ndarray, vector: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in np.asarray(xyzw, dtype=np.float64).reshape(4))
    q = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    return v + 2.0 * np.cross(q, np.cross(q, v) + w * v)


def _tilt_deg(xyzw: np.ndarray) -> float:
    axis = _rotate_xyzw(xyzw, np.array([0.0, 0.0, 1.0]))
    cos = float(np.clip(axis[2] / max(np.linalg.norm(axis), 1e-12), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def data_root() -> Path:
    raw = os.environ.get("FASIM_SDG_DATA", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "fasim_data"


def next_run_dir(robot: str, task: str, batch: str) -> Path:
    raw = data_root() / robot / task / batch / "raw"
    index = 1
    while (raw / f"run_{index:03d}").exists():
        index += 1
    return raw / f"run_{index:03d}"


def _unique_leaf(poses: dict[str, tuple[float, ...]], leaf: str) -> tuple[float, ...] | None:
    hits = [
        pose
        for name, pose in poses.items()
        if str(name).rstrip("/").split("/")[-1] == leaf
    ]
    if len(hits) != 1:
        return None
    return hits[0]


def _leaf(name: str) -> str:
    return str(name).rstrip("/").split("/")[-1]


def robot_joint_state(model: Any, data: Any) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Articulation joints only, leaf names, plus position-actuator commands.

    The physics vector also contains the chassis free joint and the tube.
    Isaac records the articulation. Velocity and motor actuators keep the
    measured angle, because their ctrl is not a joint position.
    """
    names = [_leaf(name) for name in model.joint_names]
    indices = [int(i) for i in model.joint_dof_pos_indices]
    q = np.asarray(data.dof_pos, dtype=np.float32).reshape(-1)
    if len(names) != len(indices) or (indices and max(indices) >= q.size):
        raise RuntimeError("joint dof layout does not match dof_pos")
    pos = q[indices].astype(np.float32, copy=True)
    cmd = pos.copy()
    by_joint = {str(name): i for i, name in enumerate(model.joint_names)}
    for act_name in model.actuator_names:
        actuator = model.get_actuator(act_name)
        if str(getattr(actuator, "typ", "")) != "position":
            continue
        index = by_joint.get(str(actuator.target_name))
        if index is None:
            continue
        cmd[index] = float(actuator.get_ctrl(data))
    return names, pos.reshape(1, -1), cmd.reshape(1, -1)


def tcp_pose(
    wrist_pose: SequenceLike,
    offset: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrist xyz+xyzw to tcp position and wxyz quaternion."""
    row = np.asarray(wrist_pose, dtype=np.float64).reshape(-1)
    pos = row[:3] + _rotate_xyzw(row[3:7], offset)
    return pos, xyzw_to_wxyz(row[3:7])


def resize_rgb(pixels: np.ndarray, size: tuple[int, int] = _IMAGE_SIZE) -> np.ndarray:
    """Drop alpha and resize to the G1D training size, width x height."""
    image = np.asarray(pixels)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    width, height = size
    if image.shape[0] == height and image.shape[1] == width:
        return np.ascontiguousarray(image)
    from PIL import Image

    resized = Image.fromarray(image).resize((width, height), Image.BILINEAR)
    return np.asarray(resized)


# Local alias so the annotation stays readable without importing Sequence.
SequenceLike = Any


class SdgRecorder:
    """Socket-controlled recorder polled once per rendered frame."""

    def __init__(self, camera_indices: dict[str, int]) -> None:
        self._cameras = camera_indices
        self._lock = threading.Lock()
        self._commands: list[dict[str, Any]] = []
        self._status: dict[str, Any] = {"armed": False, "out": None, "frames": 0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.armed = False
        self.out: Path | None = None
        self.every = 10
        self.saved = 0
        self.step_count = 0
        self._last_sample_step = -10**9
        self._pending: list[tuple[str, Any]] | None = None
        self._pending_payload: dict[str, Any] | None = None
        self._t0 = 0.0
        self._wall_steps = 0
        self._final_frames: list[dict[str, Any]] = []
        self._done_info: dict[str, Any] | None = None
        self._warned_cameras = False
        self._robot = ""
        self._task = ""
        self._batch = ""
        self._services: Any = None
        self._model: Any = None
        self._data: Any = None
        self._start_done = threading.Event()
        self._stop_done = threading.Event()
        self._scene_done = threading.Event()
        self._scene_result: dict[str, Any] = {}
        self._last_stop_reason = ""
        self._stop_requested = False
        self._stop_reason_pending = "manual"
        self._sample_steps: list[int] = []
        self.evaluate_on_stop = True

    def bind_scene(self, services: Any, model: Any, data: Any) -> None:
        self._services = services
        self._model = model
        self._data = data

    def start(self) -> None:
        SOCKET_PATH.parent.mkdir(parents=True, exist_ok=True)
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(SOCKET_PATH))
        server.listen(1)
        server.settimeout(0.2)
        self._thread = threading.Thread(
            target=self._serve,
            args=(server,),
            name="fasim_sdg_capture",
            daemon=True,
        )
        self._thread.start()
        log.detail("sdg", f"capture socket {SOCKET_PATH}")

    def close(self) -> None:
        if self.armed:
            self._disarm("window_closed")
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        try:
            SOCKET_PATH.unlink()
        except OSError:
            pass

    def poll(self, render: Any, model: Any, data: Any, step: int, sim_t: float) -> None:
        self._model = model
        self._data = data
        self._apply_commands()
        self.step_count = int(step)
        if self._pending is not None:
            self._finish_capture()
            if self._pending is not None:
                return
        if self._stop_requested and self.armed:
            self._disarm(self._stop_reason_pending)
            self._stop_requested = False
            return
        if not self.armed or self.out is None:
            return
        if int(step) - self._last_sample_step < self.every:
            return
        self._last_sample_step = int(step)
        self._begin_capture(render, model, data, int(step), float(sim_t))

    def should_sample(self, step: int) -> bool:
        return bool(
            self.armed
            and self.out is not None
            and self._pending is None
            and int(step) - self._last_sample_step >= self.every
        )

    def _serve(self, server: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    try:
                        raw = conn.recv(65536)
                        command = json.loads(raw.decode("utf-8") or "{}")
                    except Exception as exc:
                        payload = {"ok": False, "error": str(exc)}
                    else:
                        if not isinstance(command, dict):
                            payload = {"ok": False, "error": "command must be a JSON object"}
                        else:
                            payload = self._enqueue(command)
                    conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        finally:
            server.close()

    def _enqueue(self, command: dict[str, Any]) -> dict[str, Any]:
        cmd = str(command.get("cmd") or "").strip().lower()
        if cmd == "status":
            with self._lock:
                return {"ok": True, **self._status}
        if cmd in ("reset", "play", "randomize"):
            return self._scene_command(command)
        if cmd not in ("start", "stop"):
            return {"ok": False, "error": f"unknown cmd {cmd!r}"}
        already = False
        with self._lock:
            if cmd == "start" and self.armed and self.out is not None:
                already = True
                payload = {
                    "ok": True,
                    "armed": True,
                    "out": str(self.out),
                    "frames": self.saved,
                    "robot": self._robot,
                    "task": self._task,
                    "batch": self._batch,
                    "note": "already recording",
                }
            elif cmd == "stop" and not self.armed:
                already = True
                payload = {
                    "ok": True,
                    **self._status,
                    "stop_reason": self._last_stop_reason,
                    "done": self._done_info,
                }
            else:
                self._commands.append(command)
                if cmd == "start":
                    robot = str(command.get("robot") or "unitree_g1d")
                    task = str(command.get("task") or "sinopec_test_tube")
                    batch = str(command.get("batch") or "motrix_accept")
                    out = next_run_dir(robot, task, batch)
                    self._status = {
                        "armed": True,
                        "out": str(out),
                        "frames": 0,
                        "robot": robot,
                        "task": task,
                        "batch": batch,
                    }
                    self._start_done.clear()
                else:
                    self._status["armed"] = False
                    if self.out is not None:
                        self._status["out"] = str(self.out)
                        self._status["frames"] = self.saved
                    self._stop_done.clear()
        if already:
            return payload
        if cmd == "start":
            if not self._start_done.wait(5.0):
                return {"ok": False, "error": "timed out starting capture"}
        elif not self._stop_done.wait(30.0):
            return {"ok": False, "error": "timed out stopping capture"}
        with self._lock:
            return {
                "ok": True,
                **self._status,
                "stop_reason": self._last_stop_reason,
                "done": self._done_info,
            }

    def _scene_command(self, command: dict[str, Any]) -> dict[str, Any]:
        if self._services is None:
            return {"ok": False, "error": "scene services are not ready"}
        cmd = str(command.get("cmd") or "").strip().lower()
        if cmd == "reset":
            error = self._services.request_reset()
            return {"ok": not error, "error": error, "paused": True}
        if cmd == "play":
            error = self._services.request_play()
            return {"ok": not error, "error": error, "paused": False}
        return self._services.request_randomize(command.get("seed"))

    def _apply_commands(self) -> None:
        with self._lock:
            commands = list(self._commands)
            self._commands.clear()
        for command in commands:
            cmd = str(command.get("cmd") or "").strip().lower()
            if cmd == "start" and not self.armed:
                self._arm(command)
            elif cmd == "stop" and self.armed:
                self._stop_requested = True
                self._stop_reason_pending = str(command.get("reason") or "manual")
            elif cmd == "start" and self.armed:
                self._start_done.set()
            elif cmd == "stop" and not self.armed:
                self._stop_done.set()

    def _arm(self, command: dict[str, Any]) -> None:
        with self._lock:
            out = Path(str(self._status.get("out") or ""))
            self._robot = str(self._status.get("robot") or "unitree_g1d")
            self._task = str(self._status.get("task") or "sinopec_test_tube")
            self._batch = str(self._status.get("batch") or "motrix_accept")
        if not str(out):
            return
        (out / "frames").mkdir(parents=True, exist_ok=True)
        self.out = out
        self.armed = True
        every = int(command.get("every") or self.every or 10)
        self.every = max(1, every)
        self.saved = 0
        self._last_sample_step = -10**9
        self._t0 = time.monotonic()
        self._wall_steps = 0
        self._final_frames = []
        self._done_info = None
        self._last_stop_reason = ""
        self._stop_requested = False
        self._sample_steps = []
        self._write_session(status="capturing", stop_reason=None)
        self._start_done.set()
        log.detail("sdg", f"recording {out}")

    def _disarm(self, reason: str) -> None:
        self.armed = False
        if self._pending is not None:
            self._finish_capture()
        # A frame without camera images cannot be exported. Drop an unfinished
        # capture instead of writing a pose-only last frame.
        self._pending = None
        self._pending_payload = None
        verdict = evaluate_final_frames(self._final_frames)
        self._done_info = verdict.get("done")
        if verdict.get("ok"):
            reason = "task_completed"
        elif reason in ("manual", "motion_done", ""):
            reason = "task_failed"
        self._last_stop_reason = reason
        self._write_session(status="written", stop_reason=reason)
        self._stop_done.set()
        with self._lock:
            self._status["armed"] = False
            self._status["frames"] = self.saved
        if self.out is not None:
            log.detail("sdg", f"stopped {self.saved} frame(s) -> {self.out}")

    def _begin_capture(
        self,
        render: Any,
        model: Any,
        data: Any,
        step: int,
        sim_t: float,
    ) -> None:
        poses = snapshot_link_poses(model, data)
        names, joint_pos, joint_cmd = robot_joint_state(model, data)
        payload: dict[str, Any] = {
            "frame": np.int64(self.saved),
            "sim_step": np.int64(step),
            "sim_time": np.float64(sim_t),
            "wall_time": np.float64(time.monotonic() - self._t0),
            "joint_pos": joint_pos,
            "joint_pos_cmd": joint_cmd,
            "joint_names": names,
        }
        ctrls = np.asarray(getattr(data, "actuator_ctrls", []), dtype=np.float32).reshape(-1)
        if ctrls.size:
            payload["actuator_ctrl"] = ctrls.reshape(1, -1)
            try:
                payload["actuator_names"] = [str(name) for name in model.actuator_names]
            except Exception:
                pass
        self._write_poses(payload, poses)
        self._note_frame(payload)
        tasks: list[tuple[str, Any]] = []
        for motrix_name, sdg_name, prim in _CAMERA_SPECS:
            index = self._cameras.get(motrix_name)
            if index is None:
                continue
            try:
                camera = render.get_camera(int(index))
                tasks.append((sdg_name, camera.capture()))
            except Exception as exc:
                if not self._warned_cameras:
                    log.detail("sdg", f"camera {sdg_name} capture failed: {exc}")
            payload[f"{sdg_name}_prim"] = prim
        if not tasks and not self._warned_cameras:
            log.detail("sdg", "no head/wrist cameras matched; frames will have poses only")
            self._warned_cameras = True
        self._wall_steps += 1
        if not tasks:
            self._write_frame(payload)
            return
        self._pending = tasks
        self._pending_payload = payload

    def _finish_capture(self) -> None:
        assert self._pending is not None
        if any(str(task.state) == "pending" for _, task in self._pending):
            return
        images: dict[str, np.ndarray] = {}
        for name, task in self._pending:
            state = str(task.state)
            if state != "done":
                continue
            image = task.take_image()
            if image is None:
                continue
            pixels = resize_rgb(np.asarray(image.pixels))
            images[name] = pixels
            payload = self._pending_payload or {}
            payload[f"{name}_rgb"] = pixels
            if pixels.ndim >= 2:
                payload[f"{name}_size"] = (int(pixels.shape[1]), int(pixels.shape[0]))
        payload = self._pending_payload or {}
        self._pending = None
        self._pending_payload = None
        if images or "joint_pos" in payload:
            self._write_frame(payload)

    def _write_poses(self, payload: dict[str, Any], poses: dict[str, tuple[float, ...]]) -> None:
        for side, leaf, offset in _EE_WRISTS:
            pose = _unique_leaf(poses, leaf)
            if pose is None:
                continue
            pos, quat = tcp_pose(pose, offset)
            payload[f"{side}_pos"] = pos
            payload[f"{side}_quat"] = quat
        for label, path in _OBJECTS:
            pose = resolve_entity(path, poses)
            if pose is None:
                continue
            row = np.asarray(pose, dtype=np.float64).reshape(-1)
            payload[f"obj/{label}_pos"] = row[:3]
            payload[f"obj/{label}_quat"] = xyzw_to_wxyz(row[3:7])

    def _note_frame(self, payload: dict[str, Any]) -> None:
        kept = {
            key: payload[key]
            for key in (
                "obj/test_tube_pos",
                "obj/test_tube_quat",
                "obj/test_tube_rack_pos",
                "obj/test_tube_rack_quat",
            )
            if key in payload
        }
        self._final_frames.append(kept)
        if len(self._final_frames) > DONE_FRAMES:
            self._final_frames = self._final_frames[-DONE_FRAMES:]

    def _write_frame(self, payload: dict[str, Any]) -> None:
        if self.out is None:
            return
        path = self.out / "frames" / f"frame_{self.saved:06d}.npz"
        np.savez(path, **payload)
        if "sim_step" in payload:
            self._sample_steps.append(int(payload["sim_step"]))
        self.saved += 1
        with self._lock:
            self._status["frames"] = self.saved
        if self.saved % 20 == 0:
            self._write_session(status="capturing", stop_reason=None)

    def _measured_every(self) -> int:
        if len(self._sample_steps) < 2:
            return int(self.every or 10)
        deltas = np.diff(np.asarray(self._sample_steps, dtype=np.int64))
        deltas = deltas[deltas > 0]
        if deltas.size == 0:
            return int(self.every or 10)
        return max(1, int(round(float(np.median(deltas)))))

    def _write_session(self, *, status: str, stop_reason: str | None) -> None:
        if self.out is None:
            return
        duration = time.monotonic() - self._t0 if self._t0 else 0.0
        info = {
            "out": str(self.out),
            "robot_key": self._robot,
            "task_key": self._task,
            "batch": self._batch,
            "status": status,
            "source": "fasim_motrix",
            "quat_order": "wxyz",
            "physics_dt": 0.005,
            "physics_hz_setting": 200.0,
            "every": self._measured_every(),
            "target_fps": 200.0 / float(self._measured_every()),
            "requested_every": self.every,
            "frames_saved": self.saved,
            "physics_steps": self.step_count,
            "duration_sec": duration,
            "what": ["camera", "joint", "ee", "object"],
            "cameras": [
                {
                    "name": sdg_name,
                    "prim": prim,
                    "motrix_name": motrix_name,
                    "size": list(_IMAGE_SIZE),
                }
                for motrix_name, sdg_name, prim in _CAMERA_SPECS
                if motrix_name in self._cameras
            ],
            "objects_captured": [label for label, _ in _OBJECTS],
            "joint_cmd_recorded": True,
            "image_size": list(_IMAGE_SIZE),
            "stop_reason": stop_reason,
            "done": self._done_info,
            "note": (
                "Recorded inside MotrixRender. joint_pos is the articulation. "
                "joint_pos_cmd is the position-actuator target. "
                "Images are 640x480."
            ),
        }
        (self.out / "session.json").write_text(
            json.dumps(info, indent=2),
            encoding="utf-8",
        )


def capture_command(argv: list[str]) -> None:
    """Talk to the live Motrix window. ``argv`` is start/stop/status plus flags."""
    import argparse

    parser = argparse.ArgumentParser(prog="fasim-motrix capture")
    parser.add_argument("action", choices=("start", "stop", "status", "reset", "play", "randomize"))
    parser.add_argument("--robot", default="unitree_g1d")
    parser.add_argument("--task", default="sinopec_test_tube")
    parser.add_argument("--batch", default="motrix_accept")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    payload = send_command(
        {
            "cmd": args.action,
            "robot": args.robot,
            "task": args.task,
            "batch": args.batch,
            "every": args.every,
            "seed": args.seed,
        },
        timeout=30.0 if args.action in ("stop", "randomize", "reset") else 5.0,
    )
    print(json.dumps(payload))
    if not payload.get("ok", False):
        raise SystemExit(str(payload.get("error") or "capture command failed"))


def send_command(message: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    """Send one JSON command to the live Motrix window."""
    if not SOCKET_PATH.exists():
        raise SystemExit(
            f"no capture socket at {SOCKET_PATH}. "
            "The Motrix window has to be restarted from this FaSim-Motrix checkout."
        )
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(timeout)
    client.connect(str(SOCKET_PATH))
    client.sendall(json.dumps(message).encode("utf-8"))
    chunks = []
    while True:
        part = client.recv(65536)
        if not part:
            break
        chunks.append(part)
        if b"\n" in part:
            break
    client.close()
    text = b"".join(chunks).decode("utf-8").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"bad capture reply: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("capture reply must be a JSON object")
    return payload

"""Local Unix-domain JSON-lines RPC server for live Motrix scene queries and reset."""

from __future__ import annotations

import json
import os
import queue
import random
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from fasim_motrix import log
from fasim_motrix.scene_query import MotrixSceneQuery, normalize_prim_path


def default_scene_socket_path(domain_id: int | None = None) -> Path:
    """Return the default SceneBridge Unix socket path for ``ROS_DOMAIN_ID``."""
    env = os.environ.get("FASIM_MOTRIX_SCENE_SOCKET", "").strip()
    if env:
        return Path(env).expanduser()
    if domain_id is not None:
        dom = str(int(domain_id))
    else:
        dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/fasim_motrix_scene_d{dom}.sock")


def _probe_live_socket(path: Path, timeout: float = 0.25) -> bool:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(path))
        sock.sendall(b'{"op":"ping"}\n')
        data = sock.recv(1024)
        return bool(data)
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


class SceneBridgeServer:
    """Thread-safe local Unix-socket RPC server attached to a running Motrix session."""

    def __init__(
        self,
        *,
        socket_path: Path | str,
        model: Any,
        data: Any,
        query: MotrixSceneQuery,
        data_lock: threading.Lock,
        reset_fn: Callable[[], None],
        sim_time_fn: Callable[[], float],
        dt: float,
        robot_key: str = "",
        usd_path: str = "",
    ) -> None:
        self.socket_path = Path(socket_path)
        self.model = model
        self.data = data
        self.query = query
        self.data_lock = data_lock
        self._reset_fn = reset_fn
        self._sim_time_fn = sim_time_fn
        self._dt = max(1e-4, float(dt))
        self._robot_key = str(robot_key or "")
        self._usd_path = str(usd_path or "")

        self._action_queue: queue.Queue[tuple[str, dict[str, Any], threading.Event, dict[str, Any]]] = queue.Queue()
        self._closed = False
        self._clients_lock = threading.Lock()
        self._clients: set[socket.socket] = set()

        if self.socket_path.exists():
            if _probe_live_socket(self.socket_path):
                raise RuntimeError(
                    f"SceneBridge socket already active at {self.socket_path}; "
                    "another fasim-motrix instance is running on this ROS_DOMAIN_ID "
                    "(pass --scene-socket or --no-scene-socket)."
                )
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self._listen = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listen.bind(str(self.socket_path))
        self._listen.listen(8)
        self._listen.settimeout(0.25)

        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="fasim-motrix-scene-bridge",
            daemon=True,
        )
        self._accept_thread.start()
        log.detail("scene-rpc", f"listening on {self.socket_path}")

    def drain_actions(self, step_fn: Callable[[], None]) -> None:
        """Execute queued mutations (reset / randomize) safely on the physics thread."""
        while True:
            try:
                op, payload, done, result_box = self._action_queue.get_nowait()
            except queue.Empty:
                return
            try:
                if op == "reset":
                    with self.data_lock:
                        self._reset_fn()
                    settle_s = max(0.0, float(payload.get("settle_seconds", 0.3)))
                    n_steps = int(settle_s / self._dt) if settle_s > 0.0 else 0
                    for _ in range(n_steps):
                        step_fn()
                    result_box["res"] = {
                        "ok": True,
                        "sim_time": float(self._sim_time_fn()),
                        "settle_steps": n_steps,
                    }
                elif op == "randomize_local_xyz":
                    result_box["res"] = self._apply_randomize_local_xyz(payload)
                else:
                    result_box["res"] = {"ok": False, "error": f"unknown action {op!r}"}
            except Exception as exc:
                result_box["res"] = {"ok": False, "error": str(exc)}
            finally:
                done.set()

    def _apply_randomize_local_xyz(self, payload: dict[str, Any]) -> dict[str, Any]:
        prim = normalize_prim_path(str(payload.get("prim") or ""))
        if not prim:
            raise ValueError("randomize_local_xyz requires 'prim'")
        raw_off = payload.get("xyz_offset") or [0.04, 0.04, 0.0]
        if len(raw_off) != 3:
            raise ValueError(f"xyz_offset must have length 3, got {raw_off!r}")
        ox, oy, oz = (float(raw_off[0]), float(raw_off[1]), float(raw_off[2]))

        with self.data_lock:
            link_name = self.query._find_link_ancestor(prim)
            if link_name is None or link_name != prim:
                raise RuntimeError(
                    f"randomize_local_xyz requires a dynamic link prim, got {prim!r}"
                )
            link = self.model.get_link(link_name)
            fb = getattr(link.body, "floatingbase", None)
            if fb is None:
                raise RuntimeError(
                    f"randomize_local_xyz: body for {prim!r} has no floatingbase"
                )
            cur = np.asarray(fb.get_translation(self.data), dtype=np.float64).reshape(-1)
            cx, cy, cz = float(cur[0]), float(cur[1]), float(cur[2])
            nx = cx + random.uniform(-ox, ox)
            ny = cy + random.uniform(-oy, oy)
            nz = cz + random.uniform(-oz, oz)
            fb.set_translation(self.data, np.array([nx, ny, nz], dtype=np.float32))
            fb.set_global_linear_velocity(
                self.data, np.array([0.0, 0.0, 0.0], dtype=np.float32)
            )
            fb.set_local_angular_velocity(
                self.data, np.array([0.0, 0.0, 0.0], dtype=np.float32)
            )
            self.model.forward_kinematic(self.data)
        return {
            "ok": True,
            "before": [cx, cy, cz],
            "after": [nx, ny, nz],
        }

    def _enqueue_and_wait(
        self, op: str, payload: dict[str, Any], *, timeout: float = 10.0
    ) -> dict[str, Any]:
        done = threading.Event()
        result_box: dict[str, Any] = {}
        self._action_queue.put((op, payload, done, result_box))
        if not done.wait(timeout=max(0.5, float(timeout))):
            return {"ok": False, "error": f"{op} timed out waiting for simulation step"}
        return result_box.get("res") or {"ok": False, "error": f"{op} produced no result"}

    def _handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "").strip()
        if op == "ping":
            return {
                "ok": True,
                "pid": os.getpid(),
                "robot": self._robot_key,
                "usd": self._usd_path,
                "sim_time": float(self._sim_time_fn()),
            }
        if op == "sim_time":
            return {"ok": True, "sim_time": float(self._sim_time_fn())}
        if op == "get_pose":
            prim = str(req.get("prim") or "")
            with self.data_lock:
                pos, quat = self.query.get_entity_pose_world(self.data, prim)
            return {
                "ok": True,
                "position": [float(pos[0]), float(pos[1]), float(pos[2])],
                "orientation": [
                    float(quat[0]),
                    float(quat[1]),
                    float(quat[2]),
                    float(quat[3]),
                ],
            }
        if op == "get_relative_pose":
            parent = str(req.get("parent") or "")
            tip = str(req.get("tip") or "")
            with self.data_lock:
                pos, quat = self.query.get_prim_relative_pose(self.data, parent, tip)
            return {
                "ok": True,
                "position": [float(pos[0]), float(pos[1]), float(pos[2])],
                "orientation": [
                    float(quat[0]),
                    float(quat[1]),
                    float(quat[2]),
                    float(quat[3]),
                ],
            }
        if op == "get_local_xform":
            prim = str(req.get("prim") or "")
            tr, rot = self.query.get_prim_local_xform(prim)
            return {
                "ok": True,
                "translate": [float(tr[0]), float(tr[1]), float(tr[2])] if tr is not None else None,
                "rotation": [
                    float(rot[0]),
                    float(rot[1]),
                    float(rot[2]),
                    float(rot[3]),
                ]
                if rot is not None
                else None,
            }
        if op == "list_prims":
            prefix = str(req.get("prefix") or "/World")
            limit = int(req.get("limit", 200))
            listing = self.query.list_prims(prefix, limit=limit)
            return {"ok": True, **listing}
        if op == "reset":
            timeout = float(req.get("timeout", 15.0))
            return self._enqueue_and_wait("reset", req, timeout=timeout)
        if op == "randomize_local_xyz":
            timeout = float(req.get("timeout", 8.0))
            return self._enqueue_and_wait("randomize_local_xyz", req, timeout=timeout)
        return {"ok": False, "error": f"unknown op {op!r}"}

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, _addr = self._listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._clients_lock:
                self._clients.add(conn)
            t = threading.Thread(
                target=self._serve_client,
                args=(conn,),
                name="fasim-motrix-scene-client",
                daemon=True,
            )
            t.start()

    def _serve_client(self, conn: socket.socket) -> None:
        buf = bytearray()
        conn.settimeout(0.5)
        try:
            while not self._closed:
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    if not line.strip():
                        continue
                    try:
                        req = json.loads(line.decode("utf-8"))
                        if not isinstance(req, dict):
                            raise ValueError("request must be a JSON object")
                        resp = self._handle_request(req)
                    except Exception as exc:
                        resp = {"ok": False, "error": str(exc)}
                    wire = (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")
                    conn.sendall(wire)
        except OSError:
            pass
        finally:
            with self._clients_lock:
                self._clients.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._closed = True
        try:
            self._listen.close()
        except OSError:
            pass
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for conn in clients:
            try:
                conn.close()
            except OSError:
                pass
        if self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.5)
        try:
            if self.socket_path.exists():
                self.socket_path.unlink()
        except OSError:
            pass

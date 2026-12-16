"""Isaac-compatible pose and USD attribute services for a running Motrix scene.

``motion-generation`` reads live rigid-body poses from ``/get_entity_state``
and authored local transforms from ``/get_prim_attribute``. Both are served
from this process: poses come from the physics links, attributes from the
USD stage that was loaded.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fasim_motrix import log


def resolve_entity(
    entity: str,
    poses: Mapping[str, Sequence[float]],
) -> Sequence[float] | None:
    """Match a USD prim path to one physics link pose.

    Exact path wins. Otherwise the longest link name that is a suffix of the
    request wins. A bare leaf name is used only when it is unique.
    """
    raw = entity.strip()
    if not raw or not poses:
        return None
    path = raw if raw.startswith("/") else f"/{raw}"
    leaf = path.rstrip("/").split("/")[-1]
    best_name: str | None = None
    best_score = -1
    leaf_hits = 0
    for name in poses:
        normalized = name if str(name).startswith("/") else f"/{str(name).lstrip('/')}"
        name_leaf = normalized.rstrip("/").split("/")[-1]
        bare = "/" not in str(name).strip("/")
        if normalized == path or name == raw:
            score = 10_000 + len(name)
        elif path.endswith(normalized) or path.endswith("/" + str(name).lstrip("/")):
            score = len(name)
        elif bare and name_leaf == leaf:
            score = 1
            leaf_hits += 1
        else:
            continue
        if score > best_score:
            best_score = score
            best_name = name
    if best_name is None:
        return None
    if best_score == 1 and leaf_hits != 1:
        return None
    return poses[best_name]


def format_prim_attribute(value: Any) -> tuple[str, str]:
    """Serialize a USD attribute the way the composer parses it.

    ``xformOp:orient`` stays wxyz. Vectors become a JSON array. The composer
    strips brackets and splits on commas.
    """
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        imag = value.GetImaginary()
        nums = [float(value.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])]
        return _json_numbers(nums), "quat"
    if isinstance(value, str):
        return value, "string"
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace"), "string"
    try:
        nums = [float(x) for x in value]
    except TypeError:
        return str(value), type(value).__name__
    if not nums:
        return str(value), type(value).__name__
    return _json_numbers(nums), type(value).__name__


def _json_numbers(nums: Sequence[float]) -> str:
    return "[" + ", ".join(f"{float(n):.8g}" for n in nums) + "]"


def snapshot_link_poses(model: Any, data: Any) -> dict[str, tuple[float, ...]]:
    """Copy every link pose as xyz + xyzw. Does not retain physics objects."""
    names = [str(name) for name in model.link_names]
    if not names:
        return {}
    poses = np.asarray(
        model.get_link_poses(data, indices=list(range(len(names)))),
        dtype=np.float64,
    )
    if poses.ndim == 3:
        poses = poses[0]
    out: dict[str, tuple[float, ...]] = {}
    for index, name in enumerate(names):
        row = np.asarray(poses[index], dtype=np.float64).reshape(-1)
        if row.size < 7:
            continue
        out[name] = tuple(float(v) for v in row[:7])
    return out


class SimServices:
    """Background ROS node for ``/get_entity_state`` and ``/get_prim_attribute``."""

    def __init__(self, usd_path: Path) -> None:
        self._usd_path = Path(usd_path)
        self._lock = threading.Lock()
        self._poses: dict[str, tuple[float, ...]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._node: Any = None
        self._stage: Any = None
        self._services: list[str] = []
        self._logged_poses = False

    @property
    def services(self) -> tuple[str, ...]:
        return tuple(self._services)

    def start(self) -> None:
        import rclpy
        from rclpy.node import Node
        from simulation_interfaces.msg import Result
        from simulation_interfaces.srv import GetEntityState

        if not rclpy.ok():
            rclpy.init()

        node = Node("fasim_motrix_sim_services")
        self._node = node
        self._result_ok = int(Result.RESULT_OK)
        self._result_not_found = int(Result.RESULT_NOT_FOUND)
        node.create_service(GetEntityState, "/get_entity_state", self._on_entity_state)
        self._services.append("/get_entity_state")

        try:
            from isaac_ros2_messages.srv import GetPrimAttribute

            node.create_service(
                GetPrimAttribute,
                "/get_prim_attribute",
                self._on_prim_attribute,
            )
            self._services.append("/get_prim_attribute")
        except ImportError:
            log.detail(
                "sim",
                "/get_prim_attribute skipped: isaac_ros2_messages is not on PYTHONPATH",
            )

        self._thread = threading.Thread(
            target=self._spin,
            name="fasim_motrix_sim_services",
            daemon=True,
        )
        self._thread.start()
        log.detail("sim", "services " + ", ".join(self._services))

    def update(self, model: Any, data: Any) -> None:
        try:
            poses = snapshot_link_poses(model, data)
        except Exception:
            return
        if not poses:
            return
        with self._lock:
            self._poses = poses
        if not self._logged_poses:
            self._logged_poses = True
            log.detail("sim", f"{len(poses)} link poses")

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        node = self._node
        self._node = None
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass

    def _spin(self) -> None:
        import rclpy

        node = self._node
        if node is None:
            return
        while rclpy.ok() and not self._stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)

    def _on_entity_state(self, request: Any, response: Any) -> Any:
        entity = str(getattr(request, "entity", "") or "")
        with self._lock:
            pose = resolve_entity(entity, self._poses)
        if pose is None:
            response.result.result = self._result_not_found
            response.result.error_message = f"entity not found: {entity}"
            return response
        x, y, z, qx, qy, qz, qw = pose[:7]
        response.state.header.frame_id = "world"
        response.state.pose.position.x = float(x)
        response.state.pose.position.y = float(y)
        response.state.pose.position.z = float(z)
        response.state.pose.orientation.x = float(qx)
        response.state.pose.orientation.y = float(qy)
        response.state.pose.orientation.z = float(qz)
        response.state.pose.orientation.w = float(qw)
        response.result.result = self._result_ok
        response.result.error_message = ""
        return response

    def _stage_for_attributes(self) -> Any:
        if self._stage is None:
            from pxr import Usd

            stage = Usd.Stage.Open(str(self._usd_path))
            if stage is None:
                raise RuntimeError(f"failed to open USD stage: {self._usd_path}")
            self._stage = stage
        return self._stage

    def _on_prim_attribute(self, request: Any, response: Any) -> Any:
        path = str(getattr(request, "path", "") or "").strip()
        attribute = str(getattr(request, "attribute", "") or "").strip()
        response.success = False
        response.value = ""
        response.type = ""
        response.message = ""
        if not path or not attribute:
            response.message = "path and attribute are required"
            return response
        try:
            stage = self._stage_for_attributes()
        except Exception as exc:
            response.message = str(exc)
            return response
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            response.message = f"prim not found: {path}"
            return response
        attr = prim.GetAttribute(attribute)
        if not attr or not attr.IsValid() or not attr.HasAuthoredValue():
            response.message = f"attribute not authored: {path}.{attribute}"
            return response
        text, type_name = format_prim_attribute(attr.Get())
        response.success = True
        response.value = text
        response.type = type_name
        response.message = ""
        return response

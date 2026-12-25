"""Publish Motrix G1D cameras on the ROS topics used by ACT inference.

Collection reads ``head_camera``, ``dex1_left_camera``, and
``dex1_right_camera`` inside the Motrix window. ``inference.py`` instead
subscribes to the Isaac topic names ``/head_camera/rgb``,
``/left_hand_camera/rgb``, and ``/right_hand_camera/rgb``. This bridge
captures the same three cameras and publishes 640x480 ``rgb8`` images.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from fasim_motrix import log
from fasim_motrix.sdg_record import resize_rgb

# Motrix camera name -> (ROS topic, frame_id)
CAMERA_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("head_camera", "/head_camera/rgb", "head_camera"),
    ("dex1_left_camera", "/left_hand_camera/rgb", "left_hand_camera"),
    ("dex1_right_camera", "/right_hand_camera/rgb", "right_hand_camera"),
)

_PUBLISH_HZ = 20.0


def rgb8_image_fields(pixels: np.ndarray) -> tuple[int, int, bytes]:
    """Return height, width, and packed rgb8 bytes for a HxWx3 image."""
    image = np.ascontiguousarray(pixels)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got {image.shape}")
    height, width = int(image.shape[0]), int(image.shape[1])
    return height, width, image.tobytes()


class CameraBridge:
    """Capture the three G1D policy cameras and publish them on ROS."""

    def __init__(self, camera_indices: dict[str, int], publish_hz: float = _PUBLISH_HZ) -> None:
        self._cameras = camera_indices
        self._period = 1.0 / max(float(publish_hz), 1.0)
        self._node: Any = None
        self._pubs: dict[str, Any] = {}
        self._image_cls: Any = None
        self._pending: list[tuple[str, str, Any]] | None = None
        self._last_publish = 0.0
        self._warned = False
        self.topics: list[str] = []

    def start(self) -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        if not rclpy.ok():
            rclpy.init()
        node = Node("fasim_motrix_camera_bridge")
        self._node = node
        self._image_cls = Image
        missing: list[str] = []
        for motrix_name, topic, _frame in CAMERA_TOPICS:
            if motrix_name not in self._cameras:
                missing.append(motrix_name)
                continue
            self._pubs[topic] = node.create_publisher(Image, topic, 10)
            self.topics.append(topic)
        if missing:
            log.detail("cameras", "missing " + ", ".join(missing))
        if self.topics:
            log.detail("cameras", "ros " + ", ".join(self.topics))
        else:
            log.detail("cameras", "no policy cameras to publish")

    def poll(self, render: Any, *, paused_for_sdg: bool = False) -> None:
        if self._node is None or not self._pubs:
            return
        if paused_for_sdg:
            self._pending = None
            return
        if self._pending is not None:
            self._finish_capture()
            if self._pending is not None:
                return
        now = time.monotonic()
        if now - self._last_publish < self._period:
            return
        self._begin_capture(render)

    def close(self) -> None:
        self._pending = None
        node = self._node
        self._node = None
        self._pubs = {}
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass

    def _begin_capture(self, render: Any) -> None:
        tasks: list[tuple[str, str, Any]] = []
        for motrix_name, topic, frame_id in CAMERA_TOPICS:
            if topic not in self._pubs:
                continue
            index = self._cameras.get(motrix_name)
            if index is None:
                continue
            try:
                camera = render.get_camera(int(index))
                tasks.append((topic, frame_id, camera.capture()))
            except Exception as exc:
                if not self._warned:
                    log.detail("cameras", f"{motrix_name} capture failed: {exc}")
                    self._warned = True
        if tasks:
            self._pending = tasks

    def _finish_capture(self) -> None:
        assert self._pending is not None
        if any(str(task.state) == "pending" for _, _, task in self._pending):
            return
        published = 0
        for topic, frame_id, task in self._pending:
            if str(task.state) != "done":
                continue
            image = task.take_image()
            if image is None:
                continue
            pixels = resize_rgb(np.asarray(image.pixels))
            self._publish(topic, frame_id, pixels)
            published += 1
        self._pending = None
        if published:
            self._last_publish = time.monotonic()

    def _publish(self, topic: str, frame_id: str, pixels: np.ndarray) -> None:
        pub = self._pubs.get(topic)
        node = self._node
        image_cls = self._image_cls
        if pub is None or node is None or image_cls is None:
            return
        height, width, data = rgb8_image_fields(pixels)
        msg = image_cls()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.height = height
        msg.width = width
        msg.encoding = "rgb8"
        msg.is_bigendian = 0
        msg.step = width * 3
        msg.data = data
        pub.publish(msg)

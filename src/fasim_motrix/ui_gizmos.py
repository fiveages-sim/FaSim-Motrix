"""World-space markers for OCS2 control points.

Motrix 1.0 has immediate-mode gizmos but no interactive handles, so these are
visual only. Markers prefer the controller's **current target** poses from the
WBC snapshot (`/left_current_target`, `/body_current_target`, ...) and fall back
to the live link pose when a target has not been published yet.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from fasim_motrix.ui_ros2_backend import FSM_OCS2

# First suffix wins; names are matched against the full USD link path.
_LINK_SUFFIXES: dict[str, tuple[str, ...]] = {
    "left_arm": (
        "left_eef",
        "left_tcp",
        "Left_Arm/link7/tcp/RG75/gripper_base",
        "Left_Arm/link7",
        "left_link7/Galbot_Gripper/gripper_flange",
        "left_gripper_tcp_link",
        "left_gripper_flange",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "left_link7",
        "left_gripper",
        "left_hand",
    ),
    "right_arm": (
        "right_eef",
        "right_tcp",
        "Right_Arm/link7/tcp/RG75/gripper_base",
        "Right_Arm/link7",
        "right_link7/Galbot_Gripper/gripper_flange",
        "right_gripper_tcp_link",
        "right_gripper_flange",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
        "right_link7",
        "right_gripper",
        "right_hand",
    ),
    "body": (
        "torso_base_link",
        "body_link",
        "torso",
        "torso_link",
        "stand_link3/Torso/stand_link3",
        "body_yaw_link",
        "body_link4",
        "body_link1",
    ),
    "head": (
        "head_link2",
        "head_link1",
        "head_link",
        "neck_pitch_link",
        "neck_yaw_link",
    ),
}

_COLOR_LEFT = (0.15, 0.95, 0.25)
_COLOR_RIGHT = (0.15, 0.95, 0.25)
_COLOR_BODY = (0.20, 0.75, 1.00)
_COLOR_HEAD = (1.00, 0.85, 0.15)
_COLOR_OFF = (0.45, 0.45, 0.45)

_MARKER_RADIUS = {
    "left_arm": 0.024,
    "right_arm": 0.024,
    "body": 0.040,
    "head": 0.032,
}
# Body/head targets sit inside the mesh; long axes poke out without moving the
# marker away from the actual target pose.
_AXIS_LENGTH = {
    "left_arm": 0.12,
    "right_arm": 0.12,
    "body": 0.35,
    "head": 0.18,
}


def _quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    vx, vy, vz = (float(v) for v in vec)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        [
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ]
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _match_frame_link(names: Sequence[str], frame: str) -> int | None:
    """Resolve a controller frame name to a Motrix link index."""
    frame = frame.lstrip("/")
    if not frame:
        return None
    for index, name in enumerate(names):
        if name == frame or name.endswith("/" + frame):
            return index
    return None


def _color(rgb: tuple[float, float, float]):
    from motrixsim.render import Color

    return Color.rgb(*rgb)


class WbcGizmoOverlay:
    """Draw OCS2 control-point markers every render frame."""

    def __init__(
        self,
        render,
        model,
        ui_state: dict[str, Any],
        frames: dict[str, str] | None = None,
    ) -> None:
        self._render = render
        self._ui = ui_state
        self._model = model
        names = [str(n) for n in model.link_names]
        self._links: dict[str, int] = {}
        # OCS2 controller parameters (task/humanoid .info) carry the authoritative
        # frame names; resolve them to Motrix links first, then fall back to the
        # heuristic suffix table for frames without a rigid-body link (e.g.
        # massless *_eef frames).
        frame_keys = {
            "left_arm": "eeFrame",
            "right_arm": "eeFrame1",
            "body": "bodyFrame",
            "head": "headFrame",
        }
        for part, key in frame_keys.items():
            frame = (frames or {}).get(key, "").strip()
            if not frame:
                continue
            idx = _match_frame_link(names, frame)
            if idx is not None:
                self._links[part] = idx
        for part, suffixes in _LINK_SUFFIXES.items():
            if part in self._links:
                continue
            for suffix in suffixes:
                hits = [
                    (index, name)
                    for index, name in enumerate(names)
                    if name == suffix or name.endswith("/" + suffix)
                ]
                if part == "body":
                    # Prefer the waist/torso link over Head/torso_base_link.
                    hits.sort(key=lambda hit: "/Head/" in hit[1])
                if hits:
                    self._links[part] = hits[0][0]
                    break
        self._base_link: int | None = None
        for suffix in ("base_footprint", "base_link"):
            for index, name in enumerate(names):
                if name == suffix or name.endswith("/" + suffix):
                    self._base_link = index
                    break
            if self._base_link is not None:
                break
        self._colors = {
            "left_arm": _color(_COLOR_LEFT),
            "right_arm": _color(_COLOR_RIGHT),
            "body": _color(_COLOR_BODY),
            "head": _color(_COLOR_HEAD),
        }
        self._off = _color(_COLOR_OFF)

    @property
    def available(self) -> bool:
        return bool(self._links)

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(self._links)

    def _active(self, part: str, wbc: dict[str, Any]) -> bool:
        if part == "left_arm":
            return bool(wbc.get("left_arm"))
        if part == "right_arm":
            return bool(wbc.get("right_arm"))
        if part == "body":
            return wbc.get("body_mode") not in (None, "BODY_FREE")
        if part == "head":
            return wbc.get("head_mode") not in (None, "HEAD_DISABLE")
        return False

    def poll(self, data) -> None:
        if not self._ui.get("gizmos_enabled", True):
            return
        if not self._links or self._ui.get("fsm") != FSM_OCS2:
            return
        wbc = self._ui.get("wbc")
        if not isinstance(wbc, dict) or wbc.get("waiting"):
            return
        indices = list(self._links.values())
        try:
            poses = self._model.get_link_poses(data, indices=indices)
        except Exception:
            poses = None
        if poses is not None and getattr(poses, "ndim", 2) == 3:
            poses = poses[0]
        targets = wbc.get("targets") or {}
        base_pose = None
        if wbc.get("targets_frame") == "base" and self._base_link is not None:
            try:
                bp = self._model.get_link_poses(data, indices=[self._base_link])
                bp = np.asarray(bp, dtype=np.float64)
                if bp.ndim == 3:
                    bp = bp[0]
                base_pose = bp[0]
            except Exception:
                base_pose = None
        gizmos = self._render.gizmos
        for row, part in enumerate(self._links):
            # Body/head have a teleop target only in TRACKING; other modes
            # keep the marker from floating over the mesh with no meaning.
            if part == "body" and wbc.get("body_mode") != "BODY_TRACKING":
                continue
            if part == "head" and wbc.get("head_mode") != "HEAD_TRACKING":
                continue
            target = targets.get(part)
            if target is not None:
                pos = np.asarray(target[:3], dtype=np.float64)
                quat = np.asarray(target[3:7], dtype=np.float64)
                if base_pose is not None:
                    pos = base_pose[:3] + _quat_rotate(base_pose[3:7], pos)
                    quat = _quat_mul(base_pose[3:7], quat)
            elif poses is not None:
                pos = poses[row][:3]
                quat = poses[row][3:7]
            else:
                continue
            active = self._active(part, wbc)
            color = self._colors[part] if active else self._off
            if active:
                gizmos.draw_axes(
                    pos, quat, length=_AXIS_LENGTH.get(part, 0.12)
                )
            gizmos.draw_sphere(_MARKER_RADIUS.get(part, 0.025), pos, color)

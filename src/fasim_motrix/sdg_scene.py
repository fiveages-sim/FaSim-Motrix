"""Scene restore and rack randomization for Motrix SDG collection.

The Sinopec racks are authored as dynamic bodies, then marked kinematic so
they stay on the table. Motrix turns a kinematic body into a static link, and
a static link cannot move. Collection promotes those rack bodies to mocap so
each round can put them back, shift them, and leave them standing.

The tube is a free body. After the start rack moves, the tube is placed with
the snapshot offset from that rack, matching the Isaac ``place_on`` rule.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from fasim_motrix import log
from fasim_motrix.sim_services import apply_entity_pose, resolve_entity, snapshot_link_poses

RACK_PREFIXES = ("test_tube_rack",)
TUBE = "/World/room/scene/test_tube"
RACK_START = "/World/room/scene/test_tube_rack_01"
RACK_PLACE = "/World/room/scene/test_tube_rack"

# Same ranges as the G1D Isaac task YAML.
RANDOMIZE_AXES = {
    RACK_START: {"x": 0.03, "y": 0.03},
    RACK_PLACE: {"x": 0.04, "y": 0.03},
}
SETTLE_STEPS = 60
VERIFY_TOL_M = 0.05

HOLE3_LOCAL = np.array([-0.021, -0.010, 0.110], dtype=np.float64)
DONE_XY_M = 0.025
DONE_DZ_M = -0.060
DONE_TILT_DEG = 30.0
DONE_FRAMES = 8


def promote_named_bodies_to_mocap(world: Any, prefixes: tuple[str, ...] = RACK_PREFIXES) -> int:
    """Turn static rack bodies into mocap bodies so their pose can change."""
    changed = 0
    names: list[str] = []
    for body in world.hierarchy.bodies:
        link = getattr(body, "link", None)
        name = str(getattr(link, "name", "") or "")
        leaf = name.rstrip("/").split("/")[-1]
        if not any(leaf.startswith(prefix) for prefix in prefixes):
            continue
        if getattr(body, "free", None) is not None:
            continue
        body.mocap = True
        changed += 1
        names.append(leaf or name)
    if names:
        log.detail("sdg", "mocap " + ", ".join(names))
    return changed


def _leaf(name: str) -> str:
    return str(name).rstrip("/").split("/")[-1]


def find_body(model: Any, entity: str) -> Any | None:
    """Return the physics body whose name matches a USD prim path."""
    want = entity.strip()
    path = want if want.startswith("/") else f"/{want}"
    leaf = _leaf(path)
    bodies = list(getattr(model, "bodies", []) or [])
    exact = []
    suffix = []
    leaf_hits = []
    for body in bodies:
        name = str(getattr(body, "name", "") or "")
        normalized = name if name.startswith("/") else f"/{name.lstrip('/')}"
        if normalized == path or name == want:
            exact.append(body)
        elif path.endswith(normalized) or path.endswith("/" + name.lstrip("/")):
            suffix.append(body)
        elif _leaf(name) == leaf:
            leaf_hits.append(body)
    if len(exact) == 1:
        return exact[0]
    if len(suffix) == 1:
        return suffix[0]
    if len(leaf_hits) == 1:
        return leaf_hits[0]
    return None


def body_pose_xyzw(model: Any, data: Any, entity: str) -> np.ndarray | None:
    poses = snapshot_link_poses(model, data)
    pose = resolve_entity(entity, poses)
    if pose is None:
        body = find_body(model, entity)
        if body is None:
            return None
        raw = np.asarray(body.get_pose(data), dtype=np.float64).reshape(-1)
        if raw.size < 7:
            return None
        return raw[:7].copy()
    return np.asarray(pose, dtype=np.float64).reshape(-1)[:7].copy()


def set_mocap_pose(
    model: Any,
    data: Any,
    entity: str,
    position: Sequence[float],
    quat_xyzw: Sequence[float],
) -> str | None:
    body = find_body(model, entity)
    if body is None or not bool(getattr(body, "is_mocap", False)):
        return f"entity is not a mocap body: {entity}"
    mocap = body.mocap
    if mocap is None:
        return f"entity is not a mocap body: {entity}"
    quat = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-8:
        return "quaternion is invalid"
    quat = quat / norm
    pose = np.array(
        [
            float(position[0]),
            float(position[1]),
            float(position[2]),
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
        ],
        dtype=np.float32,
    )
    mocap.set_pose(data, pose)
    model.forward_kinematic(data)
    return None


def apply_scene_pose(
    model: Any,
    data: Any,
    entity: str,
    position: Sequence[float],
    quat_xyzw: Sequence[float],
) -> str | None:
    """Move a free body or a mocap rack. Static bodies still fail."""
    error = apply_entity_pose(model, data, entity, position, quat_xyzw)
    if error is None:
        return None
    if "not a free body" not in error and "not found" not in error:
        return error
    mocap_error = set_mocap_pose(model, data, entity, position, quat_xyzw)
    if mocap_error is None:
        return None
    return error if "not found" in error else mocap_error


def snapshot_scene(model: Any, data: Any) -> dict[str, list[float]]:
    """Record the authored rack and tube poses before any randomization."""
    out: dict[str, list[float]] = {}
    for entity in (RACK_START, RACK_PLACE, TUBE):
        pose = body_pose_xyzw(model, data, entity)
        if pose is None:
            raise RuntimeError(f"cannot snapshot {entity}")
        out[entity] = [float(v) for v in pose]
    return out


def restore_scene(
    model: Any,
    data: Any,
    snapshot: Mapping[str, Sequence[float]],
    initial_pos: np.ndarray | None,
    initial_vel: np.ndarray | None,
) -> str | None:
    """Put the robot, tube, and both racks back to the collection start."""
    if initial_pos is None or initial_vel is None:
        return "initial state was not saved"
    data.set_dof_pos(np.asarray(initial_pos, dtype=np.float64).reshape(-1), model)
    data.set_dof_vel(np.asarray(initial_vel, dtype=np.float64).reshape(-1))
    for entity in (RACK_START, RACK_PLACE, TUBE):
        pose = snapshot.get(entity)
        if pose is None:
            return f"snapshot is missing {entity}"
        error = apply_scene_pose(model, data, entity, pose[:3], pose[3:7])
        if error:
            return error
    model.forward_kinematic(data)
    return None


def restore_and_randomize(
    model: Any,
    data: Any,
    snapshot: Mapping[str, Sequence[float]],
    initial_pos: np.ndarray | None,
    initial_vel: np.ndarray | None,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Restore the start layout, shift both racks, then seat the tube."""
    error = restore_scene(model, data, snapshot, initial_pos, initial_vel)
    if error:
        return {"ok": False, "error": error}
    if seed is None or int(seed) == 0:
        seed = int(time.time()) & 0x7FFFFFFF
    rng = np.random.default_rng(int(seed))
    written: dict[str, list[float]] = {}
    applied: list[dict[str, Any]] = []
    for entity, axes in RANDOMIZE_AXES.items():
        base = np.asarray(snapshot[entity], dtype=np.float64)
        offset = np.zeros(3, dtype=np.float64)
        offset[0] = float(rng.uniform(-axes["x"], axes["x"]))
        offset[1] = float(rng.uniform(-axes["y"], axes["y"]))
        target = base[:3] + offset
        move_error = apply_scene_pose(model, data, entity, target, base[3:7])
        if move_error:
            return {"ok": False, "error": move_error, "seed": int(seed)}
        written[entity] = [float(v) for v in target] + [float(v) for v in base[3:7]]
        applied.append(
            {
                "prim": entity,
                "offset": [round(float(v), 4) for v in offset],
                "target": [round(float(v), 4) for v in target],
            }
        )
    rack_now = np.asarray(written[RACK_START][:3], dtype=np.float64)
    rack_snap = np.asarray(snapshot[RACK_START], dtype=np.float64)
    tube_snap = np.asarray(snapshot[TUBE], dtype=np.float64)
    tube_target = rack_now + (tube_snap[:3] - rack_snap[:3])
    tube_error = apply_scene_pose(model, data, TUBE, tube_target, tube_snap[3:7])
    if tube_error:
        return {"ok": False, "error": tube_error, "seed": int(seed)}
    written[TUBE] = [float(v) for v in tube_target] + [float(v) for v in tube_snap[3:7]]
    applied.append(
        {
            "prim": TUBE,
            "place_on": RACK_START,
            "target": [round(float(v), 4) for v in tube_target],
        }
    )
    model.forward_kinematic(data)
    warnings: list[str] = []
    for entity, pose in written.items():
        got = body_pose_xyzw(model, data, entity)
        if got is None:
            warnings.append(f"{entity}: pose unreadable after randomize")
            continue
        delta = float(np.linalg.norm(got[:3] - np.asarray(pose[:3], dtype=np.float64)))
        if delta > VERIFY_TOL_M:
            return {
                "ok": False,
                "error": f"{entity} moved {delta:.3f} m from the randomized pose",
                "seed": int(seed),
            }
    return {
        "ok": True,
        "seed": int(seed),
        "applied": applied,
        "written": written,
        "warnings": warnings,
        "settle_steps": SETTLE_STEPS,
    }


def _rotate_wxyz(wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(wxyz, dtype=np.float64).reshape(4))
    q = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    return v + 2.0 * np.cross(q, np.cross(q, v) + w * v)


def _tilt_deg_wxyz(wxyz: np.ndarray) -> float:
    axis = _rotate_wxyz(wxyz, np.array([0.0, 0.0, 1.0]))
    cos = float(np.clip(axis[2] / max(np.linalg.norm(axis), 1e-12), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def frame_inside_hole(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Score one recorded frame against the left-rack hole_3 rule."""
    tube = payload.get("obj/test_tube_pos")
    tube_q = payload.get("obj/test_tube_quat")
    rack = payload.get("obj/test_tube_rack_pos")
    rack_q = payload.get("obj/test_tube_rack_quat")
    if tube is None or rack is None or rack_q is None or tube_q is None:
        return None
    hole = np.asarray(rack, dtype=np.float64).reshape(3) + _rotate_wxyz(
        np.asarray(rack_q, dtype=np.float64),
        HOLE3_LOCAL,
    )
    delta = np.asarray(tube, dtype=np.float64).reshape(3) - hole
    dxy = float(np.linalg.norm(delta[:2]))
    tilt = _tilt_deg_wxyz(np.asarray(tube_q, dtype=np.float64))
    inside = dxy < DONE_XY_M and float(delta[2]) <= DONE_DZ_M and tilt < DONE_TILT_DEG
    return {
        "inside": inside,
        "d_xy_mm": round(dxy * 1000.0, 2),
        "dz_mm": round(float(delta[2]) * 1000.0, 2),
        "tilt_deg": round(tilt, 2),
    }


def evaluate_final_frames(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Judge only the last consecutive frames, after the motion has ended."""
    window = list(frames)[-DONE_FRAMES:]
    scores = [frame_inside_hole(frame) for frame in window]
    last = next((score for score in reversed(scores) if score is not None), None)
    ok = (
        len(window) >= DONE_FRAMES
        and all(score is not None and score["inside"] for score in scores)
    )
    info = {
        "object": "test_tube",
        "rack": "test_tube_rack",
        "consecutive_frames": DONE_FRAMES if ok else 0,
        "evaluated_frames": len(window),
    }
    if last is not None:
        info.update(
            {
                "d_xy_mm": last["d_xy_mm"],
                "dz_mm": last["dz_mm"],
                "tilt_deg": last["tilt_deg"],
            }
        )
    return {"ok": ok, "done": info if ok else info}

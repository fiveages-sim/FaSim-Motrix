"""Import FaSim / Isaac sensor prims into the MSD world."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fasim_motrix import log
from fasim_motrix.joints import iter_links


def _link_index(world) -> dict[str, object]:
    out: dict[str, object] = {}
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            if link.name:
                out[link.name] = link
    return out


def _lookat_quat_xyzw(
    pos: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    """Motrix camera quat ``(x, y, z, w)`` for a −Z-forward / +Y-up camera."""
    pos = np.asarray(pos, dtype=float).reshape(3)
    target = np.asarray(target, dtype=float).reshape(3)
    up = np.asarray(up, dtype=float).reshape(3)
    forward = target - pos
    norm = float(np.linalg.norm(forward))
    if norm < 1e-12:
        return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    forward /= norm
    up_n = float(np.linalg.norm(up))
    up = up / up_n if up_n > 1e-12 else np.asarray([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, up))) > 0.99:
        up = np.asarray([0.0, 1.0, 0.0]) if abs(forward[1]) < 0.9 else np.asarray([1.0, 0.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.stack([right, up, -forward], axis=1)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        return np.asarray(
            [
                (rotation[2, 1] - rotation[1, 2]) / s,
                (rotation[0, 2] - rotation[2, 0]) / s,
                (rotation[1, 0] - rotation[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float32,
        )
    i = int(np.argmax(np.diag(rotation)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k]) * 2.0
    q = np.zeros(4, dtype=float)
    q[i] = 0.25 * s
    q[3] = (rotation[k, j] - rotation[j, k]) / s
    q[j] = (rotation[j, i] + rotation[i, j]) / s
    q[k] = (rotation[k, i] + rotation[i, k]) / s
    return q.astype(np.float32)


def _fovy_deg_from_usd_camera(cam) -> float:
    focal = float(cam.GetFocalLengthAttr().Get() or 18.147562)
    vaper = float(cam.GetVerticalApertureAttr().Get() or 20.118719)
    if focal <= 1e-9:
        return 45.0
    return float(np.degrees(2.0 * np.arctan((0.5 * vaper) / focal)))


def _camera_pose_in_link_frame(m_cam, m_link) -> tuple[np.ndarray, np.ndarray]:
    """Express USD Camera pose in the parent link frame for Motrix.

    Uses Gf ``Transform`` / ``TransformDir`` (row-vector USD matrices) and builds
    orientation with Motrix's −Z-forward lookat quat — raw ``ExtractRotationQuat``
    does not match Motrix camera composition.
    """
    from pxr import Gf

    m_link_inv = m_link.GetInverse()
    world_pos = m_cam.ExtractTranslation()
    world_fwd = m_cam.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
    world_up = m_cam.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0))

    pos_l = m_link_inv.Transform(world_pos)
    fwd_l = m_link_inv.TransformDir(world_fwd)
    up_l = m_link_inv.TransformDir(world_up)

    pos = np.asarray([pos_l[0], pos_l[1], pos_l[2]], dtype=np.float64)
    fwd = np.asarray([fwd_l[0], fwd_l[1], fwd_l[2]], dtype=np.float64)
    up = np.asarray([up_l[0], up_l[1], up_l[2]], dtype=np.float64)
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-12:
        quat = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    else:
        fwd /= fn
        quat = _lookat_quat_xyzw(pos, pos + fwd, up)
    return pos.astype(np.float32), quat


def _clipping_for_mount(
    clip,
    *,
    name: str,
    min_near: float = 0.005,
) -> tuple[float, float]:
    """USD wrist cams often author ``znear=0.05``, which clips the nearby gripper."""
    znear = float(clip[0]) if clip is not None else 0.05
    zfar = float(clip[1]) if clip is not None else 10.0
    # Hand / wrist mounts sit a few cm from the flange — keep a tighter near plane.
    handish = any(k in name.lower() for k in ("hand", "wrist", "gripper", "ee"))
    if handish and znear > min_near:
        log.debug("camera", f"{name} znear {znear:g} -> {min_near:g} (avoid clipping gripper)")
        znear = min_near
    if zfar <= znear:
        zfar = znear + 10.0
    return znear, zfar


def _record_camera_res(
    by_path: dict[str, tuple[int, int]],
    by_name: dict[str, tuple[int, int]],
    targets,
    width: int,
    height: int,
) -> None:
    if width <= 0 or height <= 0:
        return
    res = (int(width), int(height))
    for target in targets or ():
        path = str(target)
        if not path:
            continue
        by_path.setdefault(path, res)
        leaf = path.rsplit("/", 1)[-1]
        if leaf:
            by_name.setdefault(leaf, res)


def _is_editor_render_product(name: str, targets) -> bool:
    if "omni_kit_widget_viewport" in name.lower():
        return True
    return any(str(t).startswith("/OmniverseKit_") for t in (targets or ()))


def _scan_sdf_resolutions(
    layer,
    seen: set[str],
    crp_path: dict[str, tuple[int, int]],
    crp_name: dict[str, tuple[int, int]],
    rp_path: dict[str, tuple[int, int]],
    rp_name: dict[str, tuple[int, int]],
) -> None:
    from pxr import Sdf

    layer_id = str(layer.realPath or layer.identifier)
    if layer_id in seen:
        return
    seen.add(layer_id)

    def walk(spec) -> None:
        node_attr = spec.attributes.get("node:type")
        node_type = getattr(node_attr, "default", None) if node_attr is not None else None
        if node_type == "isaacsim.core.nodes.IsaacCreateRenderProduct":
            w_attr = spec.attributes.get("inputs:width")
            h_attr = spec.attributes.get("inputs:height")
            w = getattr(w_attr, "default", None) if w_attr is not None else None
            h = getattr(h_attr, "default", None) if h_attr is not None else None
            rel = spec.relationships.get("inputs:cameraPrim")
            targets = list(rel.targetPathList.GetAddedOrExplicitItems()) if rel is not None else []
            if w is not None and h is not None:
                _record_camera_res(crp_path, crp_name, targets, int(w), int(h))
        elif spec.typeName == "RenderProduct":
            rel = spec.relationships.get("camera")
            targets = list(rel.targetPathList.GetAddedOrExplicitItems()) if rel is not None else []
            if not _is_editor_render_product(spec.name, targets):
                res_attr = spec.attributes.get("resolution")
                val = getattr(res_attr, "default", None) if res_attr is not None else None
                if val is not None and len(val) >= 2:
                    _record_camera_res(rp_path, rp_name, targets, int(val[0]), int(val[1]))
        for child in spec.nameChildren:
            walk(child)

    walk(layer.pseudoRoot)
    base_dir = Path(layer.realPath).parent if layer.realPath else None
    for sub in layer.subLayerPaths:
        sub_s = str(sub).strip()
        if not sub_s or "://" in sub_s:
            continue
        sub_path = Path(sub_s) if Path(sub_s).is_absolute() else (base_dir / sub_s if base_dir else None)
        if sub_path is None or not sub_path.is_file():
            continue
        sub_layer = Sdf.Layer.FindOrOpen(str(sub_path))
        if sub_layer is not None:
            _scan_sdf_resolutions(sub_layer, seen, crp_path, crp_name, rp_path, rp_name)


def read_usd_camera_resolutions(
    stage=None,
    *,
    source_usd: Path | None = None,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """Read authored camera resolutions from USD ``IsaacCreateRenderProduct`` and ``RenderProduct``.

    Returns ``(by_path, by_name)`` where ``IsaacCreateRenderProduct`` overrides
    ``RenderProduct``. Editor viewport products (``omni_kit_widget_viewport_*`` /
    ``/OmniverseKit_*``) are ignored.
    """
    crp_path: dict[str, tuple[int, int]] = {}
    crp_name: dict[str, tuple[int, int]] = {}
    rp_path: dict[str, tuple[int, int]] = {}
    rp_name: dict[str, tuple[int, int]] = {}

    if stage is not None:
        for prim in stage.TraverseAll():
            nt_attr = prim.GetAttribute("node:type")
            nt = nt_attr.Get() if nt_attr and nt_attr.HasAuthoredValueOpinion() else None
            if nt == "isaacsim.core.nodes.IsaacCreateRenderProduct":
                w_attr = prim.GetAttribute("inputs:width")
                h_attr = prim.GetAttribute("inputs:height")
                w = w_attr.Get() if w_attr and w_attr.HasAuthoredValueOpinion() else None
                h = h_attr.Get() if h_attr and h_attr.HasAuthoredValueOpinion() else None
                rel = prim.GetRelationship("inputs:cameraPrim")
                targets = rel.GetTargets() if rel else []
                if w is not None and h is not None:
                    _record_camera_res(crp_path, crp_name, targets, int(w), int(h))
            elif prim.GetTypeName() == "RenderProduct":
                rel = prim.GetRelationship("camera")
                targets = rel.GetTargets() if rel else []
                if _is_editor_render_product(prim.GetName(), targets):
                    continue
                res_attr = prim.GetAttribute("resolution")
                val = res_attr.Get() if res_attr and res_attr.HasAuthoredValueOpinion() else None
                if val is not None and len(val) >= 2:
                    _record_camera_res(rp_path, rp_name, targets, int(val[0]), int(val[1]))

    if source_usd is not None and Path(source_usd).is_file():
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(str(source_usd))
        if layer is not None:
            _scan_sdf_resolutions(layer, set(), crp_path, crp_name, rp_path, rp_name)

    by_path = dict(rp_path)
    by_path.update(crp_path)
    by_name = dict(rp_name)
    by_name.update(crp_name)
    return by_path, by_name


def _resolution_from_usd_aperture(
    usd_cam,
    *,
    default_height: int = 720,
) -> tuple[int, int]:
    haper_attr = usd_cam.GetHorizontalApertureAttr()
    vaper_attr = usd_cam.GetVerticalApertureAttr()
    haper = float(haper_attr.Get() or 0.0) if haper_attr else 0.0
    vaper = float(vaper_attr.Get() or 0.0) if vaper_attr else 0.0
    if haper > 1e-6 and vaper > 1e-6:
        aspect = max(0.5, min(3.0, haper / vaper))
        width = max(2, int(round(default_height * aspect / 2.0)) * 2)
        return width, default_height
    return 1280, default_height


def attach_usd_cameras(
    world,
    usd_path: Path,
    *,
    resolution: tuple[int, int] | None = None,
    source_usd: Path | None = None,
    render_target: str = "image",
    stage=None,
) -> int:
    """Attach each USD ``Camera`` prim to the nearest ancestor MSD link.

    usd2msd does not import Isaac sensor cameras; wrist / head ``Camera`` prims
    are re-created as ``msd.Camera`` on the rigid parent so RenderApp can show
    them (and ros / perception stacks can read poses).

    Render cameras do **not** auto-exclude the robot (unlike raycast/lidar
    ``exclude=parentbody``). Close-up clipping is the near plane: Motrix may
    derive it from scene bounds (system-camera zoom), and Isaac USD often
    authors ``clippingRange.near=0.05`` on wrist cams. Pair with
    ``PrepareOptions.disable_near_clip`` and the hand-cam ``znear`` floor below.
    """
    import motrixsim.msd as msd
    from pxr import Usd, UsdGeom

    if stage is None:
        stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {usd_path}")

    links = _link_index(world)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    by_path: dict[str, tuple[int, int]] = {}
    by_name: dict[str, tuple[int, int]] = {}
    if resolution is None:
        by_path, by_name = read_usd_camera_resolutions(stage, source_usd=source_usd)
    target = (
        msd.RenderTarget.Image
        if str(render_target).lower() == "image"
        else msd.RenderTarget.Window
    )
    added = 0
    summary: list[tuple[str, int, int]] = []
    used_names: set[str] = set()
    camera_prims = [
        p for p in Usd.PrimRange(stage.GetPseudoRoot()) if p.GetTypeName() == "Camera"
    ]
    name_counts: dict[str, int] = {}
    for cam_prim in camera_prims:
        cam_name = cam_prim.GetName()
        name_counts[cam_name] = name_counts.get(cam_name, 0) + 1
    duplicate_names = {n for n, count in name_counts.items() if count > 1}

    def _unique_name(cam_prim) -> str:
        """Deterministic unique camera name (Zerith has 3x ``Camera`` prims)."""
        name = cam_prim.GetName()
        if name not in duplicate_names and name not in used_names:
            return name
        path = str(cam_prim.GetPath())
        for seg in path.split("/"):
            lowered = seg.lower()
            if lowered.startswith(("left_", "right_")) or lowered in ("left", "right"):
                candidate = f"{seg}_{name}"
                if candidate not in used_names:
                    return candidate
        ancestor = cam_prim.GetParent()
        while ancestor and ancestor.IsValid() and not ancestor.IsPseudoRoot():
            seg = ancestor.GetName()
            if "optical_frame" not in seg.lower():
                candidate = f"{seg}_{name}"
                if candidate not in used_names:
                    return candidate
            ancestor = ancestor.GetParent()
        index = 1
        candidate = f"{name}_{index}"
        while candidate in used_names:
            index += 1
            candidate = f"{name}_{index}"
        return candidate

    for prim in camera_prims:
        parent = prim.GetParent()
        parent_link: str | None = None
        while parent and parent.IsValid():
            path = str(parent.GetPath())
            if path in links:
                parent_link = path
                break
            parent = parent.GetParent()
        if parent_link is None:
            log.debug("camera", f"skip {prim.GetPath()} (no ancestor link)")
            continue

        m_cam = cache.GetLocalToWorldTransform(prim)
        m_link = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent_link))
        pos, quat = _camera_pose_in_link_frame(m_cam, m_link)
        usd_cam = UsdGeom.Camera(prim)
        clip = usd_cam.GetClippingRangeAttr().Get() or (0.05, 10.0)
        cam_name = _unique_name(prim)
        used_names.add(cam_name)
        znear, zfar = _clipping_for_mount(clip, name=cam_name)
        if resolution is not None:
            res_w, res_h = int(resolution[0]), int(resolution[1])
        else:
            resolved = (
                by_path.get(str(prim.GetPath()))
                or by_name.get(prim.GetName())
                or by_name.get(cam_name)
            )
            if resolved is not None:
                res_w, res_h = resolved
            else:
                res_w, res_h = _resolution_from_usd_aperture(usd_cam)
        # Free tracking keeps the authored world pose and will NOT follow the
        # parent link; FixedLocal uses position/orientation in the link frame.
        cam = msd.Camera(
            name=cam_name,
            position=pos,
            orientation=quat,
            position_track=msd.PositionTrack.FixedLocal,
            rotation_track=msd.RotationTrack.FixedLocal,
            fovy=_fovy_deg_from_usd_camera(usd_cam),
            znear=znear,
            zfar=zfar,
            render_target=target,
            resolution=[res_w, res_h],
        )
        link = links[parent_link]
        cams = list(link.cameras or [])
        cams.append(cam)
        link.cameras = cams
        added += 1
        summary.append((cam_name, res_w, res_h))
        log.debug(
            "camera",
            f"{cam_name} -> {parent_link.rsplit('/', 1)[-1]} "
            f"{res_w}x{res_h} fovy={cam.fovy:.1f} znear={znear:g}",
        )

    if added:
        formatted = ", ".join(f"{name}({w}x{h})" for name, w, h in summary)
        log.detail("cameras", f"{added} attached: {formatted}")
    return added


ACTUATOR_FORCE_SENSOR_PREFIX = "__fasim_actfrc__"


def attach_actuator_force_sensors(
    world,
    *,
    prefix: str = ACTUATOR_FORCE_SENSOR_PREFIX,
) -> int:
    """Attach an ``msd.ActuatorSensor`` for every actuator without one yet."""
    import motrixsim.msd as msd

    existing = list(world.sensors.actuator)
    covered_actuators = {str(s.actuator) for s in existing}
    used_names = {str(s.name) for s in existing}
    added = 0
    for actuator in world.actuators:
        aname = str(actuator.name)
        if not aname or aname in covered_actuators:
            continue
        sname = f"{prefix}{aname}"
        if sname in used_names:
            continue
        sensor = msd.ActuatorSensor()
        sensor.name = sname
        sensor.actuator = aname
        existing.append(sensor)
        covered_actuators.add(aname)
        used_names.add(sname)
        added += 1
    if added:
        world.sensors.actuator = existing
        log.debug("sensors", f"attached {added} actuator force sensor(s)")
    return added

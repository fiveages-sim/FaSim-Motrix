"""Import FaSim / Isaac sensor prims into the MSD world."""

from __future__ import annotations

from pathlib import Path

import numpy as np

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
        print(f"camera: {name} znear {znear:g} -> {min_near:g} (avoid clipping gripper)")
        znear = min_near
    if zfar <= znear:
        zfar = znear + 10.0
    return znear, zfar


def attach_usd_cameras(
    world,
    usd_path: Path,
    *,
    resolution: tuple[int, int] = (320, 240),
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
    target = (
        msd.RenderTarget.Image
        if str(render_target).lower() == "image"
        else msd.RenderTarget.Window
    )
    added = 0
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
            print(f"camera: skip {prim.GetPath()} (no ancestor link)")
            continue

        m_cam = cache.GetLocalToWorldTransform(prim)
        m_link = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent_link))
        pos, quat = _camera_pose_in_link_frame(m_cam, m_link)
        usd_cam = UsdGeom.Camera(prim)
        clip = usd_cam.GetClippingRangeAttr().Get() or (0.05, 10.0)
        cam_name = _unique_name(prim)
        used_names.add(cam_name)
        znear, zfar = _clipping_for_mount(clip, name=cam_name)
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
            resolution=[int(resolution[0]), int(resolution[1])],
        )
        link = links[parent_link]
        cams = list(link.cameras or [])
        cams.append(cam)
        link.cameras = cams
        added += 1
        print(
            f"camera: {cam_name} -> {parent_link.rsplit('/', 1)[-1]} "
            f"fovy={cam.fovy:.1f} znear={znear:g}"
        )

    if added:
        print(f"camera: attached {added} USD Camera(s)")
    return added

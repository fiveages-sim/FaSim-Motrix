"""Resolve live Motrix world poses and USD local transforms for any scene prim."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]

_IDENTITY_XYZ: Vec3 = (0.0, 0.0, 0.0)
_IDENTITY_XYZW: QuatXyzw = (0.0, 0.0, 0.0, 1.0)


def normalize_prim_path(path: str) -> str:
    s = str(path or "").strip().rstrip("/")
    if not s:
        return ""
    if not s.startswith("/"):
        s = "/" + s
    while "//" in s:
        s = s.replace("//", "/")
    return s


def quat_normalize_xyzw(q: QuatXyzw) -> QuatXyzw:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return _IDENTITY_XYZW
    inv = 1.0 / n
    return (x * inv, y * inv, z * inv, w * inv)


def quat_conjugate_xyzw(q: QuatXyzw) -> QuatXyzw:
    return (-float(q[0]), -float(q[1]), -float(q[2]), float(q[3]))


def quat_multiply_xyzw(a: QuatXyzw, b: QuatXyzw) -> QuatXyzw:
    ax, ay, az, aw = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    bx, by, bz, bw = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rotate_vector_xyzw(v: Vec3, q: QuatXyzw) -> Vec3:
    qx, qy, qz, qw = quat_normalize_xyzw(q)
    vx, vy, vz = (float(v[0]), float(v[1]), float(v[2]))
    ux = qy * vz - qz * vy
    uy = qz * vx - qx * vz
    uz = qx * vy - qy * vx
    uux = qy * uz - qz * uy
    uuy = qz * ux - qx * uz
    uuz = qx * uy - qy * ux
    return (
        vx + 2.0 * (qw * ux + uux),
        vy + 2.0 * (qw * uy + uuy),
        vz + 2.0 * (qw * uz + uuz),
    )


def compose_pose_xyzw(
    a_xyz: Vec3,
    a_xyzw: QuatXyzw,
    b_xyz: Vec3,
    b_xyzw: QuatXyzw,
) -> tuple[Vec3, QuatXyzw]:
    """Return ``T_a * T_b``."""
    rx, ry, rz = rotate_vector_xyzw(b_xyz, a_xyzw)
    pos = (a_xyz[0] + rx, a_xyz[1] + ry, a_xyz[2] + rz)
    rot = quat_normalize_xyzw(quat_multiply_xyzw(a_xyzw, b_xyzw))
    return pos, rot


def relative_pose_xyzw(
    parent_xyz: Vec3,
    parent_xyzw: QuatXyzw,
    child_xyz: Vec3,
    child_xyzw: QuatXyzw,
) -> tuple[Vec3, QuatXyzw]:
    """Return ``inv(T_parent) * T_child``."""
    pq = quat_normalize_xyzw(parent_xyzw)
    cq = quat_normalize_xyzw(child_xyzw)
    pq_inv = quat_conjugate_xyzw(pq)
    diff = (
        float(child_xyz[0]) - float(parent_xyz[0]),
        float(child_xyz[1]) - float(parent_xyz[1]),
        float(child_xyz[2]) - float(parent_xyz[2]),
    )
    rel_t = rotate_vector_xyzw(diff, pq_inv)
    rel_q = quat_normalize_xyzw(quat_multiply_xyzw(pq_inv, cq))
    return rel_t, rel_q


def _quat_xyzw_from_rotate_xyz_deg(rx: float, ry: float, rz: float) -> QuatXyzw:
    hx = math.radians(float(rx)) * 0.5
    hy = math.radians(float(ry)) * 0.5
    hz = math.radians(float(rz)) * 0.5
    qx: QuatXyzw = (math.sin(hx), 0.0, 0.0, math.cos(hx))
    qy: QuatXyzw = (0.0, math.sin(hy), 0.0, math.cos(hy))
    qz: QuatXyzw = (0.0, 0.0, math.sin(hz), math.cos(hz))
    return quat_normalize_xyzw(quat_multiply_xyzw(qz, quat_multiply_xyzw(qy, qx)))


def _matrix4d_to_pose_xyzw(mat: Any) -> tuple[Vec3, QuatXyzw]:
    """Extract ``(xyz, quat_xyzw)`` from a ``Gf.Matrix4d``, ignoring scale/shear."""
    clean = mat.RemoveScaleShear()
    tr = clean.ExtractTranslation()
    q = clean.ExtractRotationQuat()
    imag = q.GetImaginary()
    pos: Vec3 = (float(tr[0]), float(tr[1]), float(tr[2]))
    quat: QuatXyzw = quat_normalize_xyzw(
        (float(imag[0]), float(imag[1]), float(imag[2]), float(q.GetReal()))
    )
    return pos, quat


class MotrixSceneQuery:
    """Fast world/local pose resolver combining Motrix ``SceneData`` and OpenUSD."""

    def __init__(self, model: Any, usd_path: Path | str) -> None:
        from pxr import Usd, UsdGeom

        self.model = model
        self.usd_path = Path(usd_path)
        stage = Usd.Stage.Open(str(self.usd_path))
        if stage is None:
            raise RuntimeError(f"MotrixSceneQuery: failed to open USD {self.usd_path}")
        self._stage = stage
        self._xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        self._links = {str(name): model.get_link(name) for name in model.link_names}
        self._rel_xform_cache: dict[tuple[str, str], tuple[Vec3, QuatXyzw]] = {}
        self._static_world_cache: dict[str, tuple[Vec3, QuatXyzw]] = {}

    def _find_link_ancestor(self, prim_path: str) -> str | None:
        cur = normalize_prim_path(prim_path)
        while cur:
            if cur in self._links:
                return cur
            parent, _, _leaf = cur.rpartition("/")
            if not parent:
                return None
            cur = parent
        return None

    def _require_prim(self, prim_path: str):
        prim = self._stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise KeyError(f"USD prim not found: {prim_path!r}")
        return prim

    def _get_link_pose_world(self, data: Any, link_name: str) -> tuple[Vec3, QuatXyzw]:
        link = self._links[link_name]
        pose7 = np.asarray(link.get_pose(data), dtype=np.float64).reshape(-1)
        pos: Vec3 = (float(pose7[0]), float(pose7[1]), float(pose7[2]))
        quat = quat_normalize_xyzw(
            (float(pose7[3]), float(pose7[4]), float(pose7[5]), float(pose7[6]))
        )
        return pos, quat

    def _get_relative_in_link(self, link_name: str, prim_path: str) -> tuple[Vec3, QuatXyzw]:
        key = (link_name, prim_path)
        cached = self._rel_xform_cache.get(key)
        if cached is not None:
            return cached
        link_prim = self._require_prim(link_name)
        target_prim = self._require_prim(prim_path)
        mat_link = self._xform_cache.GetLocalToWorldTransform(link_prim).RemoveScaleShear()
        mat_target = self._xform_cache.GetLocalToWorldTransform(target_prim).RemoveScaleShear()
        # OpenUSD uses row-vector convention: v_world = (v_local * M_rel) * M_link
        mat_rel = mat_target * mat_link.GetInverse()
        rel = _matrix4d_to_pose_xyzw(mat_rel)
        self._rel_xform_cache[key] = rel
        return rel

    def get_entity_pose_world(self, data: Any, prim_path: str) -> tuple[Vec3, QuatXyzw]:
        """Return live ``(xyz, quat_xyzw)`` in world frame for any dynamic or static prim."""
        norm = normalize_prim_path(prim_path)
        if not norm:
            raise ValueError("prim_path must be non-empty")

        link_name = self._find_link_ancestor(norm)
        if link_name is not None:
            link_xyz, link_xyzw = self._get_link_pose_world(data, link_name)
            if norm == link_name:
                return link_xyz, link_xyzw
            rel_xyz, rel_xyzw = self._get_relative_in_link(link_name, norm)
            return compose_pose_xyzw(link_xyz, link_xyzw, rel_xyz, rel_xyzw)

        cached = self._static_world_cache.get(norm)
        if cached is not None:
            return cached
        prim = self._require_prim(norm)
        mat = self._xform_cache.GetLocalToWorldTransform(prim)
        pose = _matrix4d_to_pose_xyzw(mat)
        self._static_world_cache[norm] = pose
        return pose

    def get_prim_relative_pose(
        self,
        data: Any,
        parent_prim: str,
        tip_prim: str,
        *,
        live: bool = False,
    ) -> tuple[Vec3, QuatXyzw]:
        """Return ``tip_prim`` pose expressed in ``parent_prim`` frame.

        Defaults to authored USD default transforms (invariant to live gripper
        opening/closing); pass ``live=True`` to resolve from live ``SceneData``.
        """
        parent = normalize_prim_path(parent_prim)
        tip = normalize_prim_path(tip_prim)
        if not parent or not tip:
            raise ValueError("parent_prim and tip_prim must be non-empty")
        if live:
            parent_xyz, parent_xyzw = self.get_entity_pose_world(data, parent)
            tip_xyz, tip_xyzw = self.get_entity_pose_world(data, tip)
            return relative_pose_xyzw(parent_xyz, parent_xyzw, tip_xyz, tip_xyzw)

        key = (parent, tip)
        cached = self._rel_xform_cache.get(key)
        if cached is not None:
            return cached
        parent_p = self._require_prim(parent)
        tip_p = self._require_prim(tip)
        mat_parent = self._xform_cache.GetLocalToWorldTransform(parent_p).RemoveScaleShear()
        mat_tip = self._xform_cache.GetLocalToWorldTransform(tip_p).RemoveScaleShear()
        mat_rel = mat_tip * mat_parent.GetInverse()
        rel = _matrix4d_to_pose_xyzw(mat_rel)
        self._rel_xform_cache[key] = rel
        return rel

    def get_prim_local_xform(
        self, prim_path: str
    ) -> tuple[Vec3 | None, QuatXyzw | None]:
        """Return authored local ``(translate, rotation_xyzw)`` or ``None`` per component."""
        norm = normalize_prim_path(prim_path)
        if not norm:
            raise ValueError("prim_path must be non-empty")
        prim = self._require_prim(norm)

        translate: Vec3 | None = None
        t_attr = prim.GetAttribute("xformOp:translate")
        if t_attr and t_attr.HasAuthoredValueOpinion():
            t_val = t_attr.Get()
            if t_val is not None:
                translate = (float(t_val[0]), float(t_val[1]), float(t_val[2]))

        rotation: QuatXyzw | None = None
        o_attr = prim.GetAttribute("xformOp:orient")
        if o_attr and o_attr.HasAuthoredValueOpinion():
            o_val = o_attr.Get()
            if o_val is not None:
                imag = o_val.GetImaginary()
                rotation = quat_normalize_xyzw(
                    (float(imag[0]), float(imag[1]), float(imag[2]), float(o_val.GetReal()))
                )
        if rotation is None:
            r_attr = prim.GetAttribute("xformOp:rotateXYZ")
            if r_attr and r_attr.HasAuthoredValueOpinion():
                r_val = r_attr.Get()
                if r_val is not None:
                    rotation = _quat_xyzw_from_rotate_xyz_deg(
                        float(r_val[0]), float(r_val[1]), float(r_val[2])
                    )

        return translate, rotation

    def list_prims(self, prefix: str = "/World", *, limit: int = 200) -> dict[str, list[str]]:
        """List dynamic Motrix links and USD Xform prims matching ``prefix``."""
        from pxr import Usd

        norm = normalize_prim_path(prefix) or "/World"
        links = [name for name in sorted(self._links) if name.startswith(norm)]
        prims: list[str] = []
        root = self._stage.GetPrimAtPath(norm)
        if root and root.IsValid():
            for prim in Usd.PrimRange(root):
                if prim.GetTypeName() in ("Xform", "Scope"):
                    prims.append(str(prim.GetPath()))
                    if len(prims) >= limit:
                        break
        return {"links": links[:limit], "prims": prims}

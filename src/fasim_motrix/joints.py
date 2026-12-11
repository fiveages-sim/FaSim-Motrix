"""Joint remount and FaSim mimic → Motrix EqualityJoint."""

from __future__ import annotations

from pathlib import Path

from fasim_motrix import log
from fasim_motrix.spec import RobotSpec


def relative_xform(prim, ancestor, cache):
    """Transform of ``prim`` expressed in ``ancestor``'s local frame."""
    from pxr import Gf

    result = Gf.Matrix4d(1.0)
    cur = prim
    while cur and cur.IsValid() and cur != ancestor:
        local, _ = cache.GetLocalTransformation(cur)
        result = local * result
        cur = cur.GetParent()
    if cur != ancestor:
        raise RuntimeError(f"{prim.GetPath()} is not under {ancestor.GetPath()}")
    return result


def remount_non_rigid_joint_bodies(stage) -> int:
    """Retarget joint body0/body1 from non-rigid frames onto rigid ancestors."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    fixed = 0
    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        for rel_name, pos_name, rot_name in (
            ("physics:body0", "physics:localPos0", "physics:localRot0"),
            ("physics:body1", "physics:localPos1", "physics:localRot1"),
        ):
            rel = prim.GetRelationship(rel_name)
            targets = rel.GetTargets()
            if not targets:
                continue
            body = stage.GetPrimAtPath(targets[0])
            if not body or not body.IsValid() or UsdPhysics.RigidBodyAPI(body):
                continue

            rigid = body.GetParent()
            while rigid and rigid.IsValid() and not UsdPhysics.RigidBodyAPI(rigid):
                rigid = rigid.GetParent()
            if not rigid or not rigid.IsValid() or not UsdPhysics.RigidBodyAPI(rigid):
                continue

            t_rigid_body = relative_xform(body, rigid, cache)
            pos = prim.GetAttribute(pos_name).Get() or Gf.Vec3f(0, 0, 0)
            rot = prim.GetAttribute(rot_name).Get() or Gf.Quatf(1, 0, 0, 0)
            t_body_joint = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(rot)), Gf.Vec3d(pos))
            t_rigid_joint = t_rigid_body * t_body_joint
            new_pos = Gf.Vec3f(t_rigid_joint.ExtractTranslation())
            new_rot = Gf.Quatf(t_rigid_joint.ExtractRotationQuat()).GetNormalized()

            rel.SetTargets([rigid.GetPath()])
            prim.GetAttribute(pos_name).Set(new_pos)
            prim.GetAttribute(rot_name).Set(new_rot)
            fixed += 1
            print(f"remount {prim.GetPath()} {rel_name}: {targets[0]} -> {rigid.GetPath()}")
    return fixed


def iter_links(link):
    yield link
    for child in link.children or []:
        yield from iter_links(child)


def world_joint_names(world) -> set[str]:
    names: set[str] = set()
    for body in world.hierarchy.bodies:
        for link in iter_links(body.link):
            for joint in link.joints or []:
                if joint.name:
                    names.add(joint.name)
    return names


def equality_spring(*, stiffness: float = 5.0e4, damping: float = 1.0e3):
    import motrixsim.msd as msd

    spring = msd.ImpedanceSpring()
    spring.spring.k = stiffness
    spring.spring.d = damping
    return spring


def collect_mimic_rows(
    usd_path: Path,
    *,
    stage=None,
) -> list[tuple[str, str, float, float, str]]:
    """Return (mimic_joint, ref_joint, offset, gearing, source) from FaSim USD.

    Supports every PhysX axis (rotX/rotY/rotZ/transX/transY/transZ) and the
    Newton mimic schema (``newton:mimicJoint`` + optional Coef0/Coef1), which
    FaSim hand assets author without ``newton:mimicEnabled``. Gearing is
    returned as authored (``q_child = offset + g * q_ref``); the Motrix
    polynomial conversion happens in ``apply_mimic_equalities``.
    """
    import re

    from pxr import Usd

    if stage is None:
        stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {usd_path}")

    axis_re = re.compile(r"physxMimicJoint:(rot|trans)([XYZ]):gearing")
    rows: list[tuple[str, str, float, float, str]] = []
    seen: set[str] = set()
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.IsPseudoRoot() or not prim.IsValid():
            continue
        path = str(prim.GetPath())
        if path in seen:
            continue

        # Prefer Newton mimic coefficients: FaSim assets author both Newton and
        # PhysX schemas with deliberately opposite signs (e.g. Galbot fingers,
        # Zerith jaw), and the Newton values match Motrix's joint-coordinate
        # convention without a sign flip.
        ref_rel = prim.GetRelationship("newton:mimicJoint")
        refs = ref_rel.GetTargets() if ref_rel else []
        if refs:
            enabled_attr = prim.GetAttribute("newton:mimicEnabled")
            if enabled_attr is None or enabled_attr.Get() is not False:
                coef1_attr = prim.GetAttribute("newton:mimicCoef1")
                coef0_attr = prim.GetAttribute("newton:mimicCoef0")
                offset = float(coef0_attr.Get() or 0.0) if coef0_attr is not None else 0.0
                gearing = (
                    float(coef1_attr.Get())
                    if coef1_attr is not None and coef1_attr.Get() is not None
                    else 1.0
                )
                rows.append((path, str(refs[0]), offset, gearing, "newton"))
                seen.add(path)
                continue

        physx_row = None
        for attr in prim.GetAttributes():
            match = axis_re.fullmatch(attr.GetName())
            if not match or attr.Get() is None:
                continue
            axis = f"{match.group(1)}{match.group(2)}"
            ref_rel = prim.GetRelationship(f"physxMimicJoint:{axis}:referenceJoint")
            refs = ref_rel.GetTargets() if ref_rel else []
            if not refs:
                continue
            offset_attr = prim.GetAttribute(f"physxMimicJoint:{axis}:offset")
            offset = float(offset_attr.Get() or 0.0) if offset_attr else 0.0
            physx_row = (path, str(refs[0]), offset, float(attr.Get()), f"physx:{axis}")
            break
        if physx_row is not None:
            rows.append(physx_row)
            seen.add(path)

    return rows


def apply_mimic_equalities(
    world,
    usd_path: Path,
    *,
    spec: RobotSpec | None = None,
    stage=None,
) -> int:
    """Convert FaSim mimic schemas into ``msd.EqualityJoint`` constraints."""
    import motrixsim.msd as msd

    spec = spec or RobotSpec()
    joint_names = world_joint_names(world)
    rows = collect_mimic_rows(usd_path, stage=stage)
    if not rows:
        return 0

    eq_list = list(world.equality_constraint_set.joints)
    mimic_names: set[str] = set()
    spring = equality_spring(
        stiffness=spec.mimic_spring_stiffness,
        damping=spec.mimic_spring_damping,
    )
    for mimic_joint, ref_joint, offset, gearing, source in rows:
        if mimic_joint not in joint_names or ref_joint not in joint_names:
            log.detail("mimic", f"skip ({source}): missing joint {mimic_joint} / {ref_joint}")
            continue
        ej = msd.EqualityJoint()
        ej.name = f"mimic_{mimic_joint.rsplit('/', 1)[-1]}"
        ej.active = True
        ej.joint_a = mimic_joint
        ej.joint_b = ref_joint
        if abs(gearing) < 1e-12:
            log.detail("mimic", f"skip ({source}): zero gearing on {mimic_joint}")
            continue
        # PhysX/Newton: q_child = offset + g * q_ref.
        # Motrix EqualityJoint (empirically) evaluates the polynomial on
        # joint_b and applies it to joint_a: q_child = c0 + c1 * q_ref.
        # FaSim gripper assets author negative gearing to mean "same visual
        # direction" while Motrix keeps the joint-coordinate sign, so negative
        # gearing needs the coordinate flip to move mimic links with the main
        # joint (AG2F90, Galbot, ...). Positive gearing keeps the authored sign.
        flip = -1.0 if (source.startswith("physx") and gearing < 0.0) else 1.0
        c1 = flip * gearing
        c0 = flip * offset
        ej.polycoeff = [c0, c1, 0.0, 0.0, 0.0]
        ej.spring = spring
        eq_list.append(ej)
        mimic_names.add(mimic_joint)
        log.debug(
            "mimic",
            f"equality ({source}): {ej.name}  "
            f"{mimic_joint.rsplit('/', 1)[-1]} = {c0:g} + {c1:g} * "
            f"{ref_joint.rsplit('/', 1)[-1]}",
        )

    world.equality_constraint_set.joints = eq_list
    if mimic_names:
        world.actuators = [
            act
            for act in world.actuators
            if not (act.target.variant == "joint" and act.target.value in mimic_names)
        ]
    return len(mimic_names)



def apply_wheel_collision_pad(stage, pad: float) -> int:
    """Grow drive-wheel collision cylinders by ``pad`` (Motrix-only contact fix)."""
    from pxr import UsdGeom, UsdPhysics

    if not pad:
        return 0
    changed = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Cylinder) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        if "wheel_link" not in path or "caster" in path:
            continue
        attr = prim.GetAttribute("radius")
        radius = attr.Get() if attr else None
        if radius is None:
            continue
        attr.Set(float(radius) + float(pad))
        changed += 1
    return changed


def normalize_gripper_actuators(
    world,
    *,
    max_kp: float | None = 8000.0,
    max_kv: float | None = 150.0,
    max_linear_span: float = 0.20,
) -> int:
    """Cap over-damped linear gripper Position actuator gains imported from PhysX."""
    import motrixsim.msd as msd

    if (max_kp is None or float(max_kp) <= 0.0) and (max_kv is None or float(max_kv) <= 0.0):
        return 0

    changed = 0
    for act in world.actuators:
        if getattr(act.actuator_type, "variant", None) != "position":
            continue
        if getattr(act.target, "variant", None) != "joint":
            continue
        leaf = str(getattr(act.target, "value", "")).rsplit("/", 1)[-1].lower()
        if "gripper" not in leaf and "finger" not in leaf:
            continue
        ctrl = getattr(act, "ctrlrange", None)
        if ctrl is None:
            continue
        span = float(ctrl.upper) - float(ctrl.lower)
        if not (0.0 < span <= float(max_linear_span)):
            continue
        param = act.actuator_type.value
        old_kp = float(param.kp)
        old_kv = float(param.damping_value)
        new_kp = min(old_kp, float(max_kp)) if (max_kp is not None and float(max_kp) > 0.0) else old_kp
        if (
            param.damping_type == msd.DampingType.Kv
            and max_kv is not None
            and float(max_kv) > 0.0
        ):
            new_kv = min(old_kv, float(max_kv))
        else:
            new_kv = old_kv
        if new_kp >= old_kp - 1e-9 and new_kv >= old_kv - 1e-9:
            continue
        new_param = msd.PositionParam()
        new_param.kp = new_kp
        new_param.damping_value = new_kv
        new_param.damping_type = param.damping_type
        new_param.timeconst = param.timeconst
        new_param.implicit_stiffness = param.implicit_stiffness
        act.actuator_type = msd.ActuatorType.position(new_param)
        changed += 1
    if changed:
        log.detail(
            "actuator",
            f"normalized {changed} linear gripper actuator(s) (max_kp={max_kp}, max_kv={max_kv})",
        )
    return changed

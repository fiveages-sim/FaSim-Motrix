"""High-level prepare / build entry points."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from fasim_motrix import log
from fasim_motrix.assets import mount_fasim_cloud_assets
from fasim_motrix.collisions import (
    bake_prop_collision_meshes,
    bake_prop_mesh_scales,
    add_world_bounding_box_colliders,
    add_scaled_visual_duplicate,
    apply_physx_convex_limits,
    bake_prop_unit_scale,
    bake_kinematic_link_scales,
    bake_rigid_link_scales,
    bake_mesh_local_scales,
    bake_nonrigid_collision_meshes,
    cache_coacd_convex_decompositions,
    simplify_small_convex_decomposition,
    apply_usd_collision_groups,
    fix_physx_contact_offsets,
    fix_unsupported_mesh_collisions,
    open_rack_plate_holes,
    seal_tabletop_seam,
    settle_named_rigid_bodies,
    fix_zero_erp_contacts,
    hide_wheel_collision_geoms,
    mark_wheel_collisions_as_guide,
    suppress_degenerate_collision_meshes,
    suppress_fixed_joint_collisions,
    suppress_redundant_visual_collisions,
    suppress_link_collisions,
    tune_gripper_finger_contacts,
)
from fasim_motrix.ground import (
    add_collision_only_ground,
    fix_isaac_grid_ground,
    replace_bounding_box_floor,
    scene_needs_infinite_ground,
    steady_idle_chassis,
)
from fasim_motrix.joints import (
    apply_mimic_equalities,
    apply_wheel_collision_pad,
    normalize_gripper_actuators,
    remount_non_rigid_joint_bodies,
)
from fasim_motrix.materials import (
    ensure_material_binding_api,
    fix_physics_only_material_bindings,
    bake_material_input_connections,
    apply_preview_surface_transparency,
    clamp_shader_colors,
    convert_gltf_materials,
    reduce_shadow_acne,
    explode_instances,
    normalize_omnipbr_shader_ids,
    normalize_omnisurface_shaders,
    normalize_omniue4_shaders,
    normalize_scaled_lights,
    restore_collision_enabled,
)
from fasim_motrix.overlay import write_reference_overlay, write_variant_overlay
from fasim_motrix.physics import apply_usd_physics_timestep
from fasim_motrix.sensors import attach_actuator_force_sensors, attach_usd_cameras
from fasim_motrix.spec import PrepareOptions, RobotSpec

# Bump when prepare_usd's output changes so stale caches are ignored.
_PREPARE_CACHE_VERSION = 69


def _prepared_cache_root() -> Path | None:
    raw = os.environ.get("FASIM_MOTRIX_PREPARED_CACHE", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "motrixsim" / "fasim_prepared"


def _local_usd_dependency_fingerprints(usd_path: Path) -> list[list]:
    """Return sorted [path, mtime_ns, size] fingerprints for local sublayers/refs/payloads."""
    try:
        from pxr import Sdf
    except Exception:
        return []

    root = usd_path.resolve()
    queue: list[Path] = [root]
    seen: set[Path] = set()
    deps: list[list] = []

    while queue:
        cur = queue.pop()
        if cur in seen:
            continue
        seen.add(cur)
        try:
            layer = Sdf.Layer.FindOrOpen(str(cur))
        except Exception:
            continue
        if layer is None:
            continue

        def _enqueue(raw_asset: object) -> None:
            raw = str(raw_asset or "").strip()
            if not raw or "://" in raw or raw.startswith(("http:", "https:", "omniverse:")):
                return
            try:
                candidate = (cur.parent / raw).resolve()
                if candidate != root and candidate not in seen and candidate.is_file():
                    st = candidate.stat()
                    deps.append([str(candidate), st.st_mtime_ns, st.st_size])
                    queue.append(candidate)
            except OSError:
                return

        for sub in layer.subLayerPaths:
            _enqueue(sub)

        try:
            stack = [layer.pseudoRoot]
            while stack:
                spec = stack.pop()
                for ref in spec.referenceList.GetAddedOrExplicitItems():
                    _enqueue(ref.assetPath)
                for payload in spec.payloadList.GetAddedOrExplicitItems():
                    _enqueue(payload.assetPath)
                stack.extend(spec.nameChildren.values())
        except Exception:
            continue

    deps.sort(key=lambda item: item[0])
    return deps


def _prepared_cache_key(
    usd_path: Path,
    *,
    variants: dict[str, str],
    env_mode: bool,
    direct: bool,
    spec: RobotSpec,
) -> str:
    stat = usd_path.stat()
    payload = {
        "v": _PREPARE_CACHE_VERSION,
        "usd": str(usd_path.resolve()),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "deps": _local_usd_dependency_fingerprints(usd_path),
        "variants": dict(sorted(variants.items())),
        "env_mode": bool(env_mode),
        "direct": bool(direct),
        "robot_prim_name": spec.robot_prim_name,
        "prepare": asdict(spec.prepare),
        "convert_mimic": spec.convert_mimic,
        "variant_env_overrides": dict(sorted(spec.variant_env_overrides.items())),
        "physics_hz": spec.physics_hz,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def _prepared_cache_lookup(usd_path: Path, key: str) -> Path | None:
    root = _prepared_cache_root()
    if root is None:
        return None
    candidate = root / f"{usd_path.stem}_{key}_prepared.usdc"
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    except OSError:
        return None
    return None


def _prepared_cache_store(usd_path: Path, key: str, prepared: Path) -> Path | None:
    """Persist a prepared overlay for the next run (hardlink, else copy)."""
    root = _prepared_cache_root()
    if root is None:
        return None
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.detail("prepare", f"cache disabled ({exc})")
        return None
    target = root / f"{usd_path.stem}_{key}_prepared.usdc"
    if target.is_file():
        return target
    tmp = target.with_suffix(".usdc.tmp")
    try:
        try:
            os.link(prepared, tmp)
        except OSError:
            shutil.copyfile(prepared, tmp)
        os.replace(tmp, target)
    except OSError as exc:
        log.detail("prepare", f"cache write failed ({exc})")
        try:
            tmp.unlink()
        except OSError:
            pass
        return None
    # Keep the current + one previous build per source scene; prune legacy .usda caches.
    try:
        siblings = sorted(
            root.glob(f"{usd_path.stem}_*_prepared.usdc"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in siblings[2:]:
            old.unlink()
        for legacy in root.glob(f"{usd_path.stem}_*_prepared.usda"):
            legacy.unlink()
    except OSError:
        pass
    return target


def prepare_usd(
    overlay_path: Path,
    *,
    options: PrepareOptions | None = None,
) -> Path:
    """Remount EE welds, mount cloud assets, convert materials for MotrixSim."""
    from pxr import Usd

    t0 = time.perf_counter()
    options = options or PrepareOptions()
    stage = Usd.Stage.Open(str(overlay_path))
    if stage is None:
        raise RuntimeError(f"failed to open USD stage: {overlay_path}")

    cloud = {"mounted": 0, "https_rewritten": 0, "failed": 0}
    if options.mount_cloud_assets:
        cloud = mount_fasim_cloud_assets(stage)

    remounted = 0
    if options.remount_non_rigid_joints:
        remounted = remount_non_rigid_joint_bodies(stage)

    uninstanced = explode_instances(stage)
    flat = Usd.Stage.Open(stage.Flatten())
    uninstanced += explode_instances(flat)
    flat = Usd.Stage.Open(flat.Flatten())
    restore_collision_enabled(flat, stage)

    converted = convert_gltf_materials(flat) if options.convert_gltf_materials else 0
    baked_inputs = (
        bake_material_input_connections(flat) if options.bake_material_inputs else 0
    )
    omnipbr = normalize_omnipbr_shader_ids(flat) if options.normalize_omnipbr_ids else 0
    omnisurface = normalize_omnisurface_shaders(flat)
    clamped_colors = clamp_shader_colors(flat)
    omniue4 = normalize_omniue4_shaders(flat)
    scaled_lights = normalize_scaled_lights(flat)
    wheel_pad = apply_wheel_collision_pad(flat, options.wheel_collision_pad)
    # Keep authored collision shapes, but make the kinematic table's 0.01 scale
    # explicit in its descendant geometry so box/convexDecomposition lands in
    # the authored location.
    baked_mesh_scales = 0  # usd2msd already preserves non-rigid geometry remainder
    baked_link_scales = 0  # do not mutate prop link scale
    baked_kinematic_scale = add_world_bounding_box_colliders(flat)
    # Bottle visual scaling is handled separately; baking its dynamic collision
    # currently destabilizes the first step.
    baked_collisions = 0  # table collisions are already authored as box/convexDecomposition
    ensure_material_binding_api(flat)
    fixed_materials = fix_physics_only_material_bindings(flat)
    # Original bottle transform already has net unit scale; do not replace its
    # visual with a second scaled copy.
    colliders = (
        fix_unsupported_mesh_collisions(
            flat, sdf_approximation=options.sdf_approximation
        )
        if options.fix_mesh_collisions
        else 0
    )
    tiny_acd = simplify_small_convex_decomposition(
        flat, options.simplify_small_convex_decomposition
    )
    fixed_collisions = (
        suppress_fixed_joint_collisions(flat) if options.suppress_fixed_collisions else 0
    )
    link_collisions = suppress_link_collisions(flat, options.suppress_link_collisions)
    wheel_guide = (
        mark_wheel_collisions_as_guide(flat) if options.hide_wheel_collision_visuals else 0
    )
    settled = settle_named_rigid_bodies(flat)
    opened_holes = open_rack_plate_holes(flat)
    sealed_top = seal_tabletop_seam(flat)
    visual_collisions = suppress_redundant_visual_collisions(flat)
    ground = (
        fix_isaac_grid_ground(flat)
        if options.fix_isaac_grid
        else {"planes_disabled": 0, "uv_retiled": 0, "emission_disabled": 0, "lights_fixed": 0}
    )

    out = overlay_path.with_name(f"{overlay_path.stem}_prepared.usdc")
    flat.GetRootLayer().Export(str(out))
    dt = time.perf_counter() - t0
    log.detail(
        "prepare",
        f"{out.name} in {dt:.1f}s "
        f"(remount={remounted}, uninstance={uninstanced}, colliders={colliders})",
    )
    log.debug(
        "prepare",
        f"remount={remounted} uninstance={uninstanced} "
        f"gltf->preview={converted} baked_material_inputs={baked_inputs} omnipbr_id={omnipbr} "
        f"omnisurface={omnisurface} omniue4={omniue4} scaled_lights={scaled_lights} fixed_materials={fixed_materials} "
        f"baked_mesh_scales={baked_mesh_scales} baked_link_scales={baked_link_scales} "
        f"baked_kinematic_scale={baked_kinematic_scale} baked_collisions={baked_collisions} "
        f"fixed_collision={fixed_collisions} link_collision={link_collisions} "
        f"cloud(mount={cloud['mounted']}, https={cloud['https_rewritten']}, "
        f"fail={cloud['failed']}) wheel_pad={wheel_pad} tiny_acd={tiny_acd} colliders={colliders} wheel_guide={wheel_guide} "
        f"clamped_colors={clamped_colors} settled={settled} holes={opened_holes} "
        f"sealed_top={sealed_top} visual_collisions={visual_collisions} "
        f"ground(plane={ground['planes_disabled']}, uv={ground['uv_retiled']}, "
        f"emission={ground['emission_disabled']}, lights={ground['lights_fixed']}) -> {out}",
    )
    return out


_UNSUPPORTED_USD_TOTAL_RE = re.compile(r"unsupported USD features ignored:\s*total=(\d+)")


@contextlib.contextmanager
def _capture_msd_warnings():
    """Intercept raw ``WARNING:root:...`` chatter from ``msd.from_file``."""
    records: list[tuple[int, str]] = []

    class _RootFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            if record.levelno >= logging.WARNING:
                records.append((record.levelno, record.getMessage()))
                return False
            return True

    root_logger = logging.getLogger()
    flt = _RootFilter()
    root_logger.addFilter(flt)
    try:
        yield
    finally:
        root_logger.removeFilter(flt)
        if not records:
            pass
        elif log.is_debug():
            for _lvl, msg in records:
                for line in msg.splitlines():
                    if line.strip():
                        log.detail("usd-warn", line)
        else:
            non_rigid = 0
            combine_mode = 0
            unsupported_total = 0
            for lvl, msg in records:
                if lvl >= logging.ERROR:
                    log.detail("usd-warn", msg)
                elif "ignoring non-rigid USD Link transform" in msg:
                    non_rigid += 1
                elif "CombineMode is authored but ignored" in msg:
                    combine_mode += 1
                elif "unsupported USD features ignored: total=" in msg:
                    match = _UNSUPPORTED_USD_TOTAL_RE.search(msg)
                    unsupported_total += int(match.group(1)) if match else 1
                else:
                    log.detail("usd-warn", msg)

            parts: list[str] = []
            if unsupported_total:
                parts.append(f"{unsupported_total} unsupported features")
            if non_rigid:
                parts.append(f"{non_rigid} non-rigid transforms")
            if combine_mode:
                parts.append(f"{combine_mode} combine modes")
            if parts:
                log.detail(
                    "usd-import",
                    f"ignored {', '.join(parts)} (FASIM_MOTRIX_DEBUG=1 for details)",
                )


def build_model(
    usd_path: Path,
    *,
    spec: RobotSpec | None = None,
    convert_mimic: bool | None = None,
    physics_usd: Path | None = None,
    camera_resolution: tuple[int, int] | None = None,
    timings: dict[str, float] | None = None,
):
    """Load USD through MSD, fix ground, optionally attach mimic equalities.

    ``physics_usd`` is the authored FaSim/Isaac stage used to recover
    ``physxScene:timeStepsPerSecond`` when the prepared overlay omitted
    root ``/PhysicsScene``.
    """
    import motrixsim.msd as msd

    spec = spec or RobotSpec()
    do_mimic = spec.convert_mimic if convert_mimic is None else convert_mimic

    t0 = time.perf_counter()
    with _capture_msd_warnings():
        world = msd.from_file(str(usd_path))
    if spec.disable_self_collision_links:
        from fasim_motrix.joints import iter_links

        changed = 0
        for body in world.hierarchy.bodies:
            for link in iter_links(body.link):
                name = link.name or ""
                if any(name.endswith(sfx) or name.endswith("/" + sfx) for sfx in spec.disable_self_collision_links):
                    link.disable_self_collision = True
                    changed += 1
        if changed:
            log.detail("collision", f"disable_self_collision on {changed} link(s)")
    if spec.wheel_velocity_joints:
        converted = 0
        for actuator in world.actuators:
            if getattr(actuator.target, "variant", "") != "joint":
                continue
            leaf = str(getattr(actuator.target, "value", "")).rsplit("/", 1)[-1]
            if not any(leaf == suffix or leaf.endswith(suffix) for suffix in spec.wheel_velocity_joints):
                continue
            actuator.actuator_type = msd.ActuatorType.velocity(float(spec.wheel_velocity_gain))
            converted += 1
        if converted:
            log.detail(
                "actuator",
                f"{converted} drive wheel(s) -> velocity servo "
                f"(gain={spec.wheel_velocity_gain:g}): {list(spec.wheel_velocity_joints)}",
            )
    if timings is not None:
        timings["load"] = timings.get("load", 0.0) + time.perf_counter() - t0
    scene_t0 = time.perf_counter()
    # Open the (large) prepared stage once and share it with the ground /
    # camera / mimic / physics scans instead of re-opening it four times.
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    apply_usd_collision_groups(world, stage)
    fix_zero_erp_contacts(
        world,
        stiffness=spec.contact_stiffness,
        damping=spec.contact_damping,
    )
    fix_physx_contact_offsets(world, stage)
    tune_gripper_finger_contacts(
        world,
        stiffness=spec.gripper_contact_stiffness,
        damping=spec.gripper_contact_damping,
        max_sliding_friction=spec.gripper_max_friction,
        priority=spec.gripper_contact_priority,
    )
    apply_physx_convex_limits(world, stage)
    if spec.prepare.disable_near_clip and not world.visual.disable_near_clip:
        # Same knob as MJCF <visual><global _disable_near_clip="true"/>.
        # Keeps near_view≈0.01 and ignores scene bounds so close-up system /
        # scene cameras do not swallow robot meshes.
        world.visual.disable_near_clip = True
        log.detail("visual", "disable_near_clip=True (avoid close-up mesh clipping)")
    plane = scene_needs_infinite_ground(usd_path, stage=stage)
    if plane:
        add_collision_only_ground(world, z=0.0)
    replace_bounding_box_floor(world, plane_already_added=plane)
    reduce_shadow_acne(world)
    apply_preview_surface_transparency(world, stage)
    if spec.wheel_velocity_joints:
        steady_idle_chassis(world)
    if spec.prepare.hide_wheel_collision_visuals:
        hide_wheel_collision_geoms(world)
    cache_coacd_convex_decompositions(world, stage=stage)
    suppress_degenerate_collision_meshes(world)
    if spec.prepare.import_usd_cameras:
        attach_usd_cameras(
            world,
            usd_path,
            source_usd=physics_usd,
            resolution=camera_resolution,
            stage=stage,
        )

    n_mimic = 0
    if do_mimic:
        n_mimic = apply_mimic_equalities(world, usd_path, spec=spec, stage=stage)
    normalize_gripper_actuators(
        world,
        max_kp=spec.gripper_max_kp,
        max_kv=spec.gripper_max_kv,
    )
    attach_actuator_force_sensors(world)
    if timings is not None:
        timings["scene"] = (
            timings.get("scene", 0.0) + time.perf_counter() - scene_t0
        )

    build_t0 = time.perf_counter()
    model = world.build()
    if timings is not None:
        timings["build"] = timings.get("build", 0.0) + time.perf_counter() - build_t0
    if n_mimic:
        log.detail("mimic", f"{n_mimic} equalities (actuators now {model.num_actuators})")
    # Prefer the prepared stage; fall back to the original Isaac USD when the
    # overlay failed to compose root /PhysicsScene.
    usd_hz = apply_usd_physics_timestep(model, usd_path, stage=stage)
    if usd_hz is None and physics_usd is not None:
        usd_hz = apply_usd_physics_timestep(model, physics_usd)
    if spec.physics_hz:
        hz = float(spec.physics_hz)
        dt = 1.0 / hz
        # ``model.options.timestep`` is stored as float32, so ``1 / 0.005f32``
        # differs from 200.0 by ~4.5e-6; compare with 1e-3 Hz tolerance.
        current_hz = usd_hz if usd_hz is not None else 1.0 / float(model.options.timestep)
        if abs(current_hz - hz) > 1e-3:
            log.detail("physics", f"timestep <- profile {hz:g} Hz (dt={dt:g})")
            model.options.timestep = dt
    return model


def load_prepared(
    usd_path: Path,
    *,
    spec: RobotSpec,
    variants: dict[str, str] | None = None,
    env_mode: bool = False,
    direct: bool = False,
    convert_mimic: bool | None = None,
    camera_resolution: tuple[int, int] | None = None,
    timings: dict[str, float] | None = None,
):
    """Overlay → prepare → build convenience used by demos.

    Returns ``(model, prepared_usd_path)`` so callers (e.g. chassis) can re-read
    authored USD attrs such as ``isaacmecanumwheel:*``.

    The flattened USD prepare step is cached under
    ``FASIM_MOTRIX_PREPARED_CACHE`` (default ``~/.cache/motrixsim/fasim_prepared``)
    keyed by source mtime/size + variants + prepare options. Set the env var to
    ``0`` to disable.
    """
    if timings is None:
        timings = {}

    if direct and not env_mode:
        model = build_model(
            usd_path,
            spec=spec,
            convert_mimic=False,
            physics_usd=usd_path,
            camera_resolution=camera_resolution,
            timings=timings,
        )
        timings["prepare"] = 0.0
        timings["cache_hit"] = 0.0
        return model, usd_path

    if direct:
        overlay_variants: dict[str, str] = {}
        cache_variants: dict[str, str] = {}
        key = _prepared_cache_key(
            usd_path,
            variants=cache_variants,
            env_mode=True,
            direct=True,
            spec=spec,
        )
    else:
        merged = dict(spec.variant_defaults)
        if variants:
            merged.update({k: v for k, v in variants.items() if v is not None})
        if env_mode:
            # Profile env defaults first, then CLI variants (CLI wins). Scene
            # authored selections stay unless covered by one of the above.
            overlay_variants = {
                k: v for k, v in spec.variant_env_overrides.items() if v is not None
            }
            overlay_variants.update(
                {k: v for k, v in (variants or {}).items() if v is not None}
            )
        else:
            overlay_variants = merged
        key = _prepared_cache_key(
            usd_path,
            variants=overlay_variants,
            env_mode=env_mode,
            direct=False,
            spec=spec,
        )

    cached = _prepared_cache_lookup(usd_path, key)
    if cached is not None:
        log.detail("usd", f"{usd_path.name} (prepared cache hit)")
        log.debug("cache", str(cached))
        timings["prepare"] = 0.0
        timings["cache_hit"] = 1.0
        load_path = cached
    else:
        t0 = time.perf_counter()
        if direct:
            load_path = write_reference_overlay(usd_path)
        else:
            load_path = write_variant_overlay(
                usd_path,
                variants=overlay_variants,
                robot_prim_name=spec.robot_prim_name,
                env_mode=env_mode,
            )
        log.debug("overlay", str(load_path))
        load_path = prepare_usd(load_path, options=spec.prepare)
        timings["prepare"] = time.perf_counter() - t0
        timings["cache_hit"] = 0.0
        _prepared_cache_store(usd_path, key, load_path)

    if direct:
        mimic = False if convert_mimic is False else spec.convert_mimic
    else:
        mimic = spec.convert_mimic if convert_mimic is None else convert_mimic
    return (
        build_model(
            Path(load_path),
            spec=spec,
            convert_mimic=mimic,
            physics_usd=usd_path,
            camera_resolution=camera_resolution,
            timings=timings,
        ),
        Path(load_path),
    )

"""High-level prepare / build entry points."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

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
    simplify_small_convex_decomposition,
    apply_usd_collision_groups,
    fix_unsupported_mesh_collisions,
    fix_zero_erp_contacts,
    hide_wheel_collision_geoms,
    mark_wheel_collisions_as_guide,
    suppress_fixed_joint_collisions,
    suppress_link_collisions,
)
from fasim_motrix.ground import (
    add_collision_only_ground,
    fix_isaac_grid_ground,
    scene_needs_infinite_ground,
)
from fasim_motrix.joints import (
    apply_mimic_equalities,
    apply_wheel_collision_pad,
    remount_non_rigid_joint_bodies,
)
from fasim_motrix.materials import (
    fix_physics_only_material_bindings,
    bake_material_input_connections,
    convert_gltf_materials,
    explode_instances,
    normalize_omnipbr_shader_ids,
    normalize_omnisurface_shaders,
    restore_collision_enabled,
)
from fasim_motrix.overlay import write_reference_overlay, write_variant_overlay
from fasim_motrix.physics import apply_usd_physics_timestep
from fasim_motrix.sensors import attach_usd_cameras
from fasim_motrix.spec import PrepareOptions, RobotSpec

# Bump when prepare_usd's output changes so stale caches are ignored.
_PREPARE_CACHE_VERSION = 63


def _prepared_cache_root() -> Path | None:
    raw = os.environ.get("FASIM_MOTRIX_PREPARED_CACHE", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "motrixsim" / "fasim_prepared"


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
    candidate = root / f"{usd_path.stem}_{key}_prepared.usda"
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
        print(f"prepared: cache disabled ({exc})")
        return None
    target = root / f"{usd_path.stem}_{key}_prepared.usda"
    if target.is_file():
        return target
    tmp = target.with_suffix(".usda.tmp")
    try:
        try:
            os.link(prepared, tmp)
        except OSError:
            shutil.copyfile(prepared, tmp)
        os.replace(tmp, target)
    except OSError as exc:
        print(f"prepared: cache write failed ({exc})")
        try:
            tmp.unlink()
        except OSError:
            pass
        return None
    # Keep the current + one previous build per source scene.
    try:
        siblings = sorted(
            root.glob(f"{usd_path.stem}_*_prepared.usda"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in siblings[2:]:
            old.unlink()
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
    ground = (
        fix_isaac_grid_ground(flat)
        if options.fix_isaac_grid
        else {"planes_disabled": 0, "uv_retiled": 0, "emission_disabled": 0, "lights_fixed": 0}
    )

    out = overlay_path.with_name(f"{overlay_path.stem}_prepared.usda")
    flat.GetRootLayer().Export(str(out))
    print(
        f"prepared: remount={remounted} uninstance={uninstanced} "
        f"gltf->preview={converted} baked_material_inputs={baked_inputs} omnipbr_id={omnipbr} "
        f"fixed_collision={fixed_collisions} link_collision={link_collisions} "
        f"cloud(mount={cloud['mounted']}, https={cloud['https_rewritten']}, "
        f"fail={cloud['failed']}) wheel_pad={wheel_pad} tiny_acd={tiny_acd} colliders={colliders} wheel_guide={wheel_guide} "
        f"ground(plane={ground['planes_disabled']}, uv={ground['uv_retiled']}, "
        f"emission={ground['emission_disabled']}, lights={ground['lights_fixed']}) "
        f"in {time.perf_counter() - t0:.1f}s -> {out}"
    )
    return out


def build_model(
    usd_path: Path,
    *,
    spec: RobotSpec | None = None,
    convert_mimic: bool | None = None,
    physics_usd: Path | None = None,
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
            print(f"collision: disable_self_collision on {changed} link(s)")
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
            print(
                f"actuator: {converted} drive wheel(s) -> velocity servo "
                f"(gain={spec.wheel_velocity_gain:g}): {list(spec.wheel_velocity_joints)}"
            )
    if timings is not None:
        timings["load"] = timings.get("load", 0.0) + time.perf_counter() - t0
    scene_t0 = time.perf_counter()
    # Open the (large) prepared stage once and share it with the ground /
    # camera / mimic / physics scans instead of re-opening it four times.
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    apply_usd_collision_groups(world, stage)
    fix_zero_erp_contacts(world)
    apply_physx_convex_limits(world, stage)
    if spec.prepare.disable_near_clip and not world.visual.disable_near_clip:
        # Same knob as MJCF <visual><global _disable_near_clip="true"/>.
        # Keeps near_view≈0.01 and ignores scene bounds so close-up system /
        # scene cameras do not swallow robot meshes.
        world.visual.disable_near_clip = True
        print("visual: disable_near_clip=True (avoid close-up mesh clipping)")
    if scene_needs_infinite_ground(usd_path, stage=stage):
        add_collision_only_ground(world, z=0.0)
    if spec.prepare.hide_wheel_collision_visuals:
        hide_wheel_collision_geoms(world)
    if spec.prepare.import_usd_cameras:
        attach_usd_cameras(world, usd_path, stage=stage)

    n_mimic = 0
    if do_mimic:
        n_mimic = apply_mimic_equalities(world, usd_path, spec=spec, stage=stage)
    if timings is not None:
        timings["scene"] = (
            timings.get("scene", 0.0) + time.perf_counter() - scene_t0
        )

    build_t0 = time.perf_counter()
    model = world.build()
    if timings is not None:
        timings["build"] = timings.get("build", 0.0) + time.perf_counter() - build_t0
    if n_mimic:
        print(f"mimic equalities: {n_mimic} (actuators now {model.num_actuators})")
    # Prefer the prepared stage; fall back to the original Isaac USD when the
    # overlay failed to compose root /PhysicsScene.
    if (
        apply_usd_physics_timestep(model, usd_path, stage=stage) is None
        and physics_usd is not None
    ):
        apply_usd_physics_timestep(model, physics_usd)
    if spec.physics_hz:
        hz = float(spec.physics_hz)
        dt = 1.0 / hz
        if abs(1.0 / float(model.options.timestep) - hz) > 1e-6:
            print(f"physics: timestep <- profile {hz:g} Hz (dt={dt:g})")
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
        print(f"prepared: cache hit -> {cached}")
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
        print(f"overlay: {load_path}")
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
            timings=timings,
        ),
        Path(load_path),
    )

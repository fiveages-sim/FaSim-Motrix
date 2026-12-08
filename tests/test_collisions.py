"""Tests for USD -> MotrixSim collision remapping, CoACD config, and group masks."""

from __future__ import annotations

from pathlib import Path

import pytest

from fasim_motrix.collisions import (
    apply_physx_convex_limits,
    apply_usd_collision_groups,
    fix_unsupported_mesh_collisions,
    fix_zero_erp_contacts,
)


def _write_usda(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "World"\n{\n'
        f"{body}"
        "}\n",
        encoding="utf-8",
    )
    return path


def test_fix_unsupported_mesh_collisions_maps_sdf_to_convex_decomposition(tmp_path: Path):
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "props.usda",
        """
    def Mesh "bowl" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "sdf"
    }
    def Mesh "toy" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "sphereFill"
    }
    def Mesh "apple" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexHull"
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert fix_unsupported_mesh_collisions(stage) == 2
    assert stage.GetPrimAtPath("/World/bowl").GetAttribute("physics:approximation").Get() == "convexDecomposition"
    assert stage.GetPrimAtPath("/World/toy").GetAttribute("physics:approximation").Get() == "convexHull"
    assert stage.GetPrimAtPath("/World/apple").GetAttribute("physics:approximation").Get() == "convexHull"


def test_fix_unsupported_mesh_collisions_respects_sdf_modes(tmp_path: Path):
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "sdf.usda",
        """
    def Mesh "mug" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "sdf"
    }
""",
    )
    stage_keep = Usd.Stage.Open(str(path))
    assert fix_unsupported_mesh_collisions(stage_keep, sdf_approximation="keep") == 0
    assert stage_keep.GetPrimAtPath("/World/mug").GetAttribute("physics:approximation").Get() == "sdf"

    stage_hull = Usd.Stage.Open(str(path))
    assert fix_unsupported_mesh_collisions(stage_hull, sdf_approximation="convexHull") == 1
    assert stage_hull.GetPrimAtPath("/World/mug").GetAttribute("physics:approximation").Get() == "convexHull"

    with pytest.raises(ValueError):
        fix_unsupported_mesh_collisions(stage_keep, sdf_approximation="invalid")


def test_apply_usd_collision_groups_preserves_visual_only_geoms(tmp_path: Path):
    import motrixsim.msd as msd
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "groups.usda",
        """
    def Xform "link_a" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "visual_mesh"
        {
        }
        def Cube "col_mesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            bool physics:collisionEnabled = 1
        }
    }
    def Xform "link_b" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Cube "col_mesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            bool physics:collisionEnabled = 1
        }
    }
    def PhysicsCollisionGroup "GroupA" (
        prepend apiSchemas = ["CollectionAPI:colliders"]
    )
    {
        rel collection:colliders:includes = </World/link_a>
        rel physics:filteredGroups = </World/GroupA>
    }
""",
    )
    world = msd.from_file(str(path))
    stage = Usd.Stage.Open(str(path))
    updated = apply_usd_collision_groups(world, stage)
    assert updated == 2

    geoms_by_name = {}
    for body in world.hierarchy.bodies:
        geoms_by_name[body.link.name] = {g.name: g for g in body.link.geoms}

    vis = geoms_by_name["/World/link_a"]["/World/link_a/visual_mesh"]
    assert int(vis.collision_mask.collide_group) == 0
    assert int(vis.collision_mask.collide_with) == 0

    col_a = geoms_by_name["/World/link_a"]["/World/link_a/col_mesh"]
    assert int(col_a.collision_mask.collide_group) == 2
    assert int(col_a.collision_mask.collide_with) == 1

    col_b = geoms_by_name["/World/link_b"]["/World/link_b/col_mesh"]
    assert int(col_b.collision_mask.collide_group) == 1
    assert int(col_b.collision_mask.collide_with) == 3


def test_apply_physx_convex_limits_enables_merge_without_hint(tmp_path: Path):
    import motrixsim.msd as msd
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "acd.usda",
        """
    def Mesh "bowl" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexDecomposition"
    }
""",
    )
    world = msd.World()
    stage = Usd.Stage.Open(str(path))
    assert apply_physx_convex_limits(world, stage) == 0
    assert world.simulate_option.coacd_strategy.merge is True
    assert world.simulate_option.coacd_strategy.max_convex_hull == 24
    assert world.simulate_option.coacd_strategy.threshold == pytest.approx(0.08)
    assert world.simulate_option.runtime_max_convex_hulls_per_mesh == 64


def test_apply_physx_convex_limits_honors_hint_with_headroom(tmp_path: Path):
    import motrixsim.msd as msd
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "acd_hint.usda",
        """
    def Mesh "part" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexDecompositionCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexDecomposition"
        int physxConvexDecompositionCollision:maxConvexHulls = 12
    }
""",
    )
    world = msd.World()
    stage = Usd.Stage.Open(str(path))
    assert apply_physx_convex_limits(world, stage) == 1
    assert world.simulate_option.coacd_strategy.merge is True
    assert world.simulate_option.coacd_strategy.max_convex_hull == 12
    assert world.simulate_option.runtime_max_convex_hulls_per_mesh == 64


def test_fix_zero_erp_contacts_prevents_table_sinking(tmp_path: Path):
    import motrixsim as mx
    import motrixsim.msd as msd

    path = _write_usda(
        tmp_path,
        "restitution_box.usda",
        """
    def Material "PhysMat" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:restitution = 0.2
        float physics:staticFriction = 0.5
        float physics:dynamicFriction = 0.5
    }
    def Xform "box" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 0.25
        double3 xformOp:translate = (0, 0, 0.05)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "geom" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {
            double size = 0.1
            bool physics:collisionEnabled = 1
            rel material:binding:physics = </World/PhysMat>
        }
    }
""",
    )
    world = msd.from_file(str(path))
    world.add_ground_plane(0.0)
    assert fix_zero_erp_contacts(world) == 1
    model = world.build()
    model.options.timestep = 0.005
    data = mx.SceneData(model)
    box = model.get_body("/World/box")
    for _ in range(400):
        mx.step(model, data)
    z_mid = float(box.get_position(data)[2])
    for _ in range(400):
        mx.step(model, data)
    z_end = float(box.get_position(data)[2])
    assert z_end == pytest.approx(0.05, abs=1e-3)
    assert abs(z_end - z_mid) < 1e-4

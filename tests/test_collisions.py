"""Tests for USD -> MotrixSim collision remapping, CoACD config, and group masks."""

from __future__ import annotations

from pathlib import Path

import pytest

from fasim_motrix.collisions import (
    _quickhull_decimate_part,
    add_world_bounding_box_colliders,
    apply_physx_convex_limits,
    apply_usd_collision_groups,
    cache_coacd_convex_decompositions,
    fix_physx_contact_offsets,
    fix_unsupported_mesh_collisions,
    open_rack_plate_holes,
    seal_tabletop_seam,
    settle_named_rigid_bodies,
    suppress_redundant_visual_collisions,
    fix_zero_erp_contacts,
    suppress_degenerate_collision_meshes,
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
    assert world.hierarchy.bodies[0].link.geoms[0].physics_material.contact_model.variant == "hard"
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


def test_fix_zero_erp_inelastic_contacts_uses_impedance_for_stacks(tmp_path: Path):
    import motrixsim as mx
    import motrixsim.msd as msd

    path = _write_usda(
        tmp_path,
        "inelastic_stack.usda",
        """
    def Material "PhysMat" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:restitution = 0.0
        float physics:staticFriction = 0.5
        float physics:dynamicFriction = 0.5
    }
    def Xform "crate_0" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 2.0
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
    def Xform "crate_1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 2.0
        double3 xformOp:translate = (0, 0, 0.15)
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
    assert fix_zero_erp_contacts(world) == 2
    for body in world.hierarchy.bodies:
        assert body.link.geoms[0].physics_material.contact_model.variant == "impedance"

    model = world.build()
    model.options.timestep = 0.005
    data = mx.SceneData(model)
    top = model.get_body("/World/crate_1")
    for _ in range(400):
        mx.step(model, data)
    assert float(top.get_position(data)[2]) == pytest.approx(0.15, abs=5e-3)


def test_fix_zero_erp_contact_stiffness_limits_heavy_stack_sinking(tmp_path: Path):
    import motrixsim as mx
    import motrixsim.msd as msd

    crates = "".join(
        f"""
    def Xform "crate_{i}" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        float physics:mass = 10.0
        double3 xformOp:translate = (0, 0, {0.05 + 0.1 * i})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "geom" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            double size = 0.1
            bool physics:collisionEnabled = 1
            rel material:binding:physics = </World/PhysMat>
        }}
    }}
"""
        for i in range(2)
    )
    path = _write_usda(
        tmp_path,
        "heavy_stack.usda",
        """
    def Material "PhysMat" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:restitution = 0.0
        float physics:staticFriction = 0.5
        float physics:dynamicFriction = 0.5
    }
"""
        + crates,
    )

    def gap_after_settle(**kwargs) -> float:
        world = msd.from_file(str(path))
        world.add_ground_plane(0.0)
        assert fix_zero_erp_contacts(world, **kwargs) == 2
        spring = world.hierarchy.bodies[0].link.geoms[0].physics_material.contact_model.value.spring
        if kwargs:
            assert spring.k == pytest.approx(kwargs["stiffness"])
            assert spring.d == pytest.approx(kwargs["damping"])
        model = world.build()
        model.options.timestep = 0.005
        data = mx.SceneData(model)
        for _ in range(400):
            mx.step(model, data)
        z0 = float(model.get_body("/World/crate_0").get_position(data)[2])
        z1 = float(model.get_body("/World/crate_1").get_position(data)[2])
        return z1 - z0

    soft = gap_after_settle()
    stiff = gap_after_settle(stiffness=25000.0, damping=300.0)
    assert stiff == pytest.approx(0.1, abs=1e-3)
    assert 0.1 - stiff < 0.1 - soft


def test_cache_coacd_convex_decompositions_preserves_concavity_mass_and_hits_cache(
    tmp_path: Path,
) -> None:
    import motrixsim as mx
    import motrixsim.msd as msd

    # Build a hollow open-top cup mesh (bottom z=0..0.02, walls z=0.02..0.12).
    boxes = [
        (-0.10, 0.10, -0.10, 0.10, 0.00, 0.02),
        (-0.10, -0.08, -0.10, 0.10, 0.02, 0.12),
        (0.08, 0.10, -0.10, 0.10, 0.02, 0.12),
        (-0.08, 0.08, -0.10, -0.08, 0.02, 0.12),
        (-0.08, 0.08, 0.08, 0.10, 0.02, 0.12),
    ]
    verts: list[tuple[float, float, float]] = []
    indices: list[int] = []
    counts: list[int] = []
    for offset, (x0, x1, y0, y1, z0, z1) in enumerate(boxes):
        base = offset * 8
        verts.extend(
            [
                (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
            ]
        )
        for a, b, c in (
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        ):
            indices.extend([base + a, base + b, base + c])
            counts.append(3)

    pts_str = ", ".join(f"({x}, {y}, {z})" for x, y, z in verts)
    path = _write_usda(
        tmp_path,
        "cup.usda",
        f"""
    def Xform "cup" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        float physics:mass = 0.25
        def Mesh "cup_mesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = {counts}
            int[] faceVertexIndices = {indices}
            point3f[] points = [{pts_str}]
            token physics:approximation = "convexDecomposition"
            bool physics:collisionEnabled = 1
        }}
    }}
    def Xform "ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        float physics:mass = 0.05
        double3 xformOp:translate = (0, 0, 0.18)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Sphere "sphere" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            double radius = 0.02
            bool physics:collisionEnabled = 1
        }}
    }}
""",
    )
    cache_dir = tmp_path / "coacd_cache"

    # Cold run: decomposes once and writes to cache_dir.
    world1 = msd.from_file(str(path))
    world1.add_ground_plane(0.0)
    stats1 = cache_coacd_convex_decompositions(
        world1, threshold=0.05, max_convex_hull=16, cache_dir=cache_dir
    )
    assert stats1 == {"meshes": 1, "geoms": 1, "cache_hits": 0, "cooked": 1}

    model = world1.build()
    assert float(model.get_link("/World/cup").mass) == pytest.approx(0.25, abs=1e-5)

    model.options.timestep = 0.005
    data = mx.SceneData(model)
    for _ in range(400):
        mx.step(model, data)
    ball_z = float(model.get_link("/World/ball").get_pose(data)[2])
    # Inside cavity bottom (~0.02 + 0.02 = 0.04), NOT resting on convex lid (~0.14).
    assert ball_z < 0.06

    # Warm run: hits cached OBJ without re-cooking.
    world2 = msd.from_file(str(path))
    stats2 = cache_coacd_convex_decompositions(
        world2, threshold=0.05, max_convex_hull=16, cache_dir=cache_dir
    )
    assert stats2 == {"meshes": 1, "geoms": 1, "cache_hits": 1, "cooked": 0}


def test_add_world_bounding_box_colliders_preserves_authored_thickness(
    tmp_path: Path,
) -> None:
    from pxr import Usd, UsdGeom

    # 1.0 x 0.6 x 0.03 m tabletop centered at z = 0.75 (0.735 .. 0.765).
    verts = [
        (-0.5, -0.3, 0.735), (0.5, -0.3, 0.735), (0.5, 0.3, 0.735), (-0.5, 0.3, 0.735),
        (-0.5, -0.3, 0.765), (0.5, -0.3, 0.765), (0.5, 0.3, 0.765), (-0.5, 0.3, 0.765),
    ]
    indices = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
        0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    ]
    counts = [3] * 12
    pts_str = ", ".join(f"({x}, {y}, {z})" for x, y, z in verts)
    path = _write_usda(
        tmp_path,
        "table.usda",
        f"""
    def Xform "Table" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        bool physics:kinematicEnabled = 1
        def Mesh "TableTop" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = {counts}
            int[] faceVertexIndices = {indices}
            point3f[] points = [{pts_str}]
            token physics:approximation = "boundingCube"
            bool physics:collisionEnabled = 1
        }}
    }}
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert add_world_bounding_box_colliders(stage) == 1

    cube = stage.GetPrimAtPath("/World/_world_colliders/World_Table_TableTop")
    assert cube.IsValid()
    ops = {op.GetOpType(): op.Get() for op in UsdGeom.Xformable(cube).GetOrderedXformOps()}
    translate = ops[UsdGeom.XformOp.TypeTranslate]
    scale = ops[UsdGeom.XformOp.TypeScale]
    assert tuple(translate) == pytest.approx((0.0, 0.0, 0.75), abs=1e-5)
    assert tuple(scale) == pytest.approx((1.0, 0.6, 0.03), abs=1e-5)


def test_quickhull_decimate_and_suppress_degenerate_collision_meshes(tmp_path: Path) -> None:
    import numpy as np
    import motrixsim.msd as msd

    # Dense sphere point cloud (400 pts) decimates cleanly to bounded convex hull.
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts = dirs * 0.1
    res = _quickhull_decimate_part(pts, np.ones(3))
    assert res is not None
    v_out, f_out = res
    assert len(v_out) <= 56
    assert len(f_out) > 4

    # Sub-threshold millimeter-scale mesh is rejected.
    assert _quickhull_decimate_part(pts * 0.01, np.ones(3)) is None
    # Scale-aware: raw 1 cm cube with 0.01 scale (0.1 mm in meters) is rejected; with 1.0 kept.
    cube_1cm = np.array(
        [[x, y, z] for x in (-0.005, 0.005) for y in (-0.005, 0.005) for z in (-0.005, 0.005)]
    )
    assert _quickhull_decimate_part(cube_1cm, np.array([1.0, 1.0, 1.0])) is not None
    assert _quickhull_decimate_part(cube_1cm, np.array([0.01, 0.01, 0.01])) is None

    # Suppress flat zero-volume mesh collider in an MSD world while keeping valid 3D cube.
    path = _write_usda(
        tmp_path,
        "degen.usda",
        """
    def Xform "Obj" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Mesh "Flat" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            int[] faceVertexCounts = [3, 3]
            int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
            point3f[] points = [(0, 0, 0), (0.05, 0, 0), (0.05, 0.05, 0), (0, 0.05, 0)]
            bool physics:collisionEnabled = 1
        }
        def Mesh "Solid" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 2,6,7,3, 0,3,7,4, 1,5,6,2]
            point3f[] points = [
                (-0.05,-0.05,-0.05), (0.05,-0.05,-0.05), (0.05,0.05,-0.05), (-0.05,0.05,-0.05),
                (-0.05,-0.05,0.05), (0.05,-0.05,0.05), (0.05,0.05,0.05), (-0.05,0.05,0.05)
            ]
            bool physics:collisionEnabled = 1
        }
    }
""",
    )
    world = msd.from_file(str(path))
    assert suppress_degenerate_collision_meshes(world) == 1
    geoms = {g.name: g for b in world.hierarchy.bodies for g in (b.link.geoms or [])}
    assert int(geoms["/World/Obj/Flat"].collision_mask.collide_group) == 0
    assert geoms["/World/Obj/Flat"].collision_cooking is None
    assert int(geoms["/World/Obj/Solid"].collision_mask.collide_group) != 0


def test_suppress_degenerate_preserves_static_walls_and_thin_valid_hulls(tmp_path: Path) -> None:
    import motrixsim.msd as msd

    # Thin valid 3D hull: 12mm x 5mm x 4.5mm box -> volume = 2.7e-7 > 1.25e-7
    # Sub-threshold boss: 4mm x 4mm x 4mm box -> volume = 6.4e-8 < 1.25e-7
    path = _write_usda(
        tmp_path,
        "wall_and_rim.usda",
        """
    def Mesh "WallPanel" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        point3f[] points = [(0, 0, 0), (6.0, 0, 0), (6.0, 0, 3.0), (0, 0, 3.0)]
        bool physics:collisionEnabled = 1
    }
    def Xform "Crate" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        def Mesh "BaseFootRim" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {
            uniform token physics:approximation = "convexHull"
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 2,6,7,3, 0,3,7,4, 1,5,6,2]
            point3f[] points = [
                (-0.006,-0.0025,0.0), (0.006,-0.0025,0.0), (0.006,0.0025,0.0), (-0.006,0.0025,0.0),
                (-0.006,-0.0025,0.0045), (0.006,-0.0025,0.0045), (0.006,0.0025,0.0045), (-0.006,0.0025,0.0045)
            ]
            bool physics:collisionEnabled = 1
        }
        def Mesh "BossShard" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {
            uniform token physics:approximation = "convexHull"
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 2,6,7,3, 0,3,7,4, 1,5,6,2]
            point3f[] points = [
                (-0.002,-0.002,-0.002), (0.002,-0.002,-0.002), (0.002,0.002,-0.002), (-0.002,0.002,-0.002),
                (-0.002,-0.002,0.002), (0.002,-0.002,0.002), (0.002,0.002,0.002), (-0.002,0.002,0.002)
            ]
            bool physics:collisionEnabled = 1
        }
    }
""",
    )
    world = msd.from_file(str(path))
    assert suppress_degenerate_collision_meshes(world) == 1
    wall = next(g for g in world.hierarchy.geoms if g.name == "/World/WallPanel")
    assert int(wall.collision_mask.collide_group) != 0
    crate_geoms = {g.name: g for g in world.hierarchy.bodies[0].link.geoms}
    assert int(crate_geoms["/World/Crate/BaseFootRim"].collision_mask.collide_group) != 0
    assert int(crate_geoms["/World/Crate/BossShard"].collision_mask.collide_group) == 0


def test_fix_physx_contact_offsets_clears_inflation_and_preserves_rest_offset(tmp_path: Path):
    import motrixsim as mx
    import motrixsim.msd as msd
    import numpy as np
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "contact_offsets.usda",
        """
    def Cube "WallNeg" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
        double3 xformOp:translate = (-0.0041, 0, 0)
        float3 xformOp:scale = (0.0035, 0.2, 0.2)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        bool physics:collisionEnabled = 1
        custom float physxCollision:contactOffset = 0.001
    }
    def Cube "WallPos" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
        double3 xformOp:translate = (0.00315, 0, 0)
        float3 xformOp:scale = (0.0016, 0.2, 0.2)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        bool physics:collisionEnabled = 1
        custom float physxCollision:contactOffset = 0.001
    }
    def Cube "ExplicitRest" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
        double3 xformOp:translate = (2.0, 0, 0)
        float3 xformOp:scale = (0.1, 0.1, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        bool physics:collisionEnabled = 1
        custom float physxCollision:contactOffset = 0.005
        custom float physxCollision:restOffset = 0.002
    }
    def Cube "DefaultGeom" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1.0
        double3 xformOp:translate = (4.0, 0, 0)
        float3 xformOp:scale = (0.1, 0.1, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        bool physics:collisionEnabled = 1
    }
    def Xform "Hook" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        def Cube "Body" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 1.0
            float3 xformOp:scale = (0.00375, 0.065, 0.014)
            uniform token[] xformOpOrder = ["xformOp:scale"]
            bool physics:collisionEnabled = 1
        }
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    world = msd.from_file(str(path))
    geoms = {g.name: g for g in world.hierarchy.geoms}
    assert float(geoms["/World/WallNeg"].margin) == pytest.approx(0.001, abs=1e-6)
    assert float(geoms["/World/WallNeg"].gap) == pytest.approx(0.0, abs=1e-9)
    assert float(geoms["/World/ExplicitRest"].margin) == pytest.approx(0.005, abs=1e-6)
    default_margin = float(geoms["/World/DefaultGeom"].margin)

    fixed = fix_physx_contact_offsets(world, stage)
    assert fixed == 3
    assert float(geoms["/World/WallNeg"].margin) == pytest.approx(0.0, abs=1e-9)
    assert float(geoms["/World/WallNeg"].gap) == pytest.approx(0.0, abs=1e-9)
    assert float(geoms["/World/WallPos"].margin) == pytest.approx(0.0, abs=1e-9)
    assert float(geoms["/World/ExplicitRest"].margin) == pytest.approx(0.002, abs=1e-6)
    assert float(geoms["/World/ExplicitRest"].gap) == pytest.approx(0.0, abs=1e-9)
    assert float(geoms["/World/DefaultGeom"].margin) == pytest.approx(default_margin, abs=1e-9)

    model = world.build()
    model.reports.contact_forces = True
    model.options.timestep = 0.005
    data = mx.SceneData(model)
    for _ in range(50):
        mx.step(model, data)
    hook_z = float(model.get_link("/World/Hook").get_pose(data)[2])
    hook_f = np.asarray(model.get_link_net_contact_forces(data)[model.get_link("/World/Hook").index])
    assert hook_z < -0.02
    assert float(np.linalg.norm(hook_f[:3])) == pytest.approx(0.0, abs=1e-4)


def test_apply_physx_convex_limits_does_not_let_finger_hint_fill_holes(tmp_path: Path):
    import motrixsim.msd as msd
    from pxr import Usd

    path = _write_usda(
        tmp_path,
        "acd_mixed.usda",
        """
    def Mesh "finger" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexDecompositionCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexDecomposition"
        int physxConvexDecompositionCollision:maxConvexHulls = 3
    }
    def Mesh "UpperPlate" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexDecomposition"
    }
""",
    )
    world = msd.World()
    stage = Usd.Stage.Open(str(path))
    assert apply_physx_convex_limits(world, stage) == 1
    assert world.simulate_option.coacd_strategy.merge is True
    assert world.simulate_option.coacd_strategy.max_convex_hull == 64
    assert world.simulate_option.coacd_strategy.threshold == pytest.approx(0.08)


def test_settle_named_rigid_bodies_fixes_racks_only(tmp_path: Path):
    from pxr import Usd, UsdPhysics

    path = _write_usda(
        tmp_path,
        "racks.usda",
        """
    def Xform "test_tube_rack" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
    }
    def Xform "test_tube_rack_01" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
    }
    def Xform "test_tube" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert settle_named_rigid_bodies(stage) == 2
    assert UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/test_tube_rack")).GetKinematicEnabledAttr().Get() is True
    assert UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/test_tube_rack_01")).GetKinematicEnabledAttr().Get() is True
    tube = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/test_tube")).GetKinematicEnabledAttr()
    assert not tube.HasAuthoredValue()


def test_open_rack_plate_holes_replaces_filled_plate(tmp_path: Path):
    from pxr import Usd, UsdGeom, UsdPhysics

    def quad(x0, y0, x1, y1, z):
        b = len(points)
        points.extend([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        counts.append(4)
        indices.extend([b, b + 1, b + 2, b + 3])

    points: list[tuple[float, float, float]] = []
    counts: list[int] = []
    indices: list[int] = []
    # 20 cm plate with two separated holes along the center.
    for x0, x1, y0, y1 in (
        (-0.10, 0.10, -0.02, -0.008),
        (-0.10, 0.10, 0.008, 0.02),
        (-0.10, -0.048, -0.008, 0.008),
        (-0.008, 0.008, -0.008, 0.008),
        (0.048, 0.10, -0.008, 0.008),
    ):
        quad(x0, y0, x1, y1, 0.008)
        quad(x0, y0, x1, y1, -0.008)
    body = f"""
    def Xform "test_tube_rack" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        def Mesh "UpperPlate" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexDecomposition"
            int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
            int[] faceVertexIndices = [{", ".join(str(i) for i in indices)}]
            point3f[] points = [{", ".join(f"({p[0]}, {p[1]}, {p[2]})" for p in points)}]
        }}
    }}
"""
    path = _write_usda(tmp_path, "plate.usda", body)
    stage = Usd.Stage.Open(str(path))
    assert open_rack_plate_holes(stage) == 1
    plate = stage.GetPrimAtPath("/World/test_tube_rack/UpperPlate")
    assert UsdPhysics.CollisionAPI(plate).GetCollisionEnabledAttr().Get() is False
    cubes = [c for c in stage.Traverse() if c.IsA(UsdGeom.Cube)]
    assert len(cubes) >= 3
    assert all(UsdGeom.Imageable(c).GetPurposeAttr().Get() == UsdGeom.Tokens.guide for c in cubes)


def test_scene_with_floor_does_not_add_a_second_ground(tmp_path: Path):
    from pxr import Usd

    from fasim_motrix.ground import scene_needs_infinite_ground

    floor = _write_usda(
        tmp_path,
        "floor.usda",
        """
    def Mesh "Floor" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        bool physics:collisionEnabled = true
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-3, -3, -0.04), (3, -3, -0.04), (3, 3, 0), (-3, 3, 0)]
        float3[] extent = [(-3, -3, -0.04), (3, 3, 0)]
    }
    def Plane "CollisionPlane" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
    }
""",
    )
    stage = Usd.Stage.Open(str(floor))
    # The plane lives at /World/CollisionPlane, so rename the check by also
    # covering a stage whose only ground is that plane.
    assert scene_needs_infinite_ground(floor, stage=stage) is False

    plane_only = _write_usda(
        tmp_path,
        "plane.usda",
        """
    def Xform "GroundPlane" {
        def Plane "CollisionPlane" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
        }
    }
""",
    )
    assert scene_needs_infinite_ground(plane_only) is True


def test_suppress_redundant_visual_collisions_keeps_the_cylinder(tmp_path: Path):
    from pxr import Usd, UsdPhysics

    path = tmp_path / "wheel.usda"
    path.write_text(
        """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "Left_Wheel_Link"
    {
        def Xform "visuals"
        {
            def Mesh "tire"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            }
        }
        def Xform "collisions"
        {
            def Cylinder "cylinder" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
                double radius = 0.08
                double height = 0.03
            }
        }
    }
}
""",
        encoding="utf-8",
    )
    stage = Usd.Stage.Open(str(path))
    assert suppress_redundant_visual_collisions(stage) == 1
    tire = stage.GetPrimAtPath("/World/Left_Wheel_Link/visuals/tire")
    assert UsdPhysics.CollisionAPI(tire).GetCollisionEnabledAttr().Get() is False
    cylinder = stage.GetPrimAtPath("/World/Left_Wheel_Link/collisions/cylinder")
    enabled = UsdPhysics.CollisionAPI(cylinder).GetCollisionEnabledAttr()
    assert not enabled.HasAuthoredValue() or enabled.Get() is not False


def test_seal_tabletop_seam_joins_coplanar_faces(tmp_path: Path):
    from pxr import Usd, UsdGeom

    path = _write_usda(
        tmp_path,
        "table.usda",
        """
    def Mesh "Tabletop"
    {
        int[] faceVertexCounts = [4, 4, 4]
        int[] faceVertexIndices = [0, 1, 4, 5, 5, 4, 2, 3, 0, 1, 7, 6]
        point3f[] points = [
            (-0.6, -0.3, 0.015), (0.6, -0.3, 0.015), (0.6, 0.3, 0.015), (-0.6, 0.3, 0.015),
            (0.6, -0.05, 0.015), (-0.6, -0.05, 0.015),
            (-0.6, -0.3, 0), (0.6, -0.3, 0)
        ]
        normal3f[] normals = [
            (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
            (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
            (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0)
        ]
        uniform token normals:interpolation = "faceVarying"
    }
    def Mesh "Shelf"
    {
        int[] faceVertexCounts = [4, 4]
        int[] faceVertexIndices = [0, 1, 2, 3, 4, 5, 6, 7]
        point3f[] points = [
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 0), (1, 0, 0), (1, 0.4, 0), (0, 0.4, 0)
        ]
    }
""",
    )
    stage = Usd.Stage.Open(str(path))
    assert seal_tabletop_seam(stage) == 1
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Tabletop"))
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    assert counts == [4, 4]
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    # The vertical face stays. The two top faces become the outer corners.
    assert indices[:4] == [0, 1, 7, 6]
    assert indices[4:] == [0, 1, 2, 3]
    assert len(mesh.GetNormalsAttr().Get()) == 8
    shelf = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Shelf"))
    assert list(shelf.GetFaceVertexCountsAttr().Get()) == [4, 4]


def test_steady_idle_chassis_holds_only_the_wheeled_base() -> None:
    import motrixsim.msd as msd

    from fasim_motrix.ground import steady_idle_chassis

    world = msd.World()
    wheel = msd.Geometry()
    wheel.name = "/World/G1D/Left_Wheel_Link/collisions/cylinder"
    wheel.physics_material.friction = [1.0, 0.005, 0.0001]
    caster = msd.Geometry()
    caster.name = "/World/G1D/fl_caster_wheel/collisions/sphere"
    caster.physics_material.friction = [1.0, 0.005, 0.0001]
    link = msd.Link()
    link.name = "/World/G1D/base_link"
    link.geoms = [wheel, caster]
    body = msd.Body()
    body.link = link
    body.free = msd.FreeJoint()
    chair = msd.Geometry()
    chair.name = "/World/room/SpareChair_Wheel_0"
    chair.physics_material.friction = [1.0, 0.005, 0.0001]
    chair_link = msd.Link()
    chair_link.name = "/World/room/SpareChair"
    chair_link.geoms = [chair]
    chair_body = msd.Body()
    chair_body.link = chair_link
    world.hierarchy.bodies = [body, chair_body]

    assert steady_idle_chassis(world) == 1
    stored = world.hierarchy.bodies
    assert stored[0].free.friction_loss == pytest.approx(2.0)
    frictions = [
        list(geom.physics_material.friction)[0]
        for geom in stored[0].link.geoms
    ]
    assert frictions == pytest.approx([3.0, 3.0])
    assert list(stored[1].link.geoms[0].physics_material.friction)[0] == pytest.approx(1.0)


def test_replace_bounding_box_floor_keeps_a_real_mesh_floor(tmp_path: Path):
    import motrixsim.msd as msd

    from fasim_motrix.ground import replace_bounding_box_floor

    path = _write_usda(
        tmp_path,
        "floors.usda",
        """
    def Mesh "Floor" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "boundingCube"
        bool physics:collisionEnabled = 1
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 2,6,7,3, 0,3,7,4, 1,5,6,2]
        point3f[] points = [
            (-2,-2,-0.04), (2,-2,-0.04), (2,2,-0.04), (-2,2,-0.04),
            (-2,-2,0.04), (2,-2,0.04), (2,2,0.04), (-2,2,0.04)
        ]
    }
    def Mesh "Deck" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "convexHull"
        bool physics:collisionEnabled = 1
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 2,6,7,3, 0,3,7,4, 1,5,6,2]
        point3f[] points = [
            (-0.2,-0.2,0.0), (0.2,-0.2,0.0), (0.2,0.2,0.0), (-0.2,0.2,0.0),
            (-0.2,-0.2,0.05), (0.2,-0.2,0.05), (0.2,0.2,0.05), (-0.2,0.2,0.05)
        ]
    }
""",
    )
    world = msd.from_file(str(path))
    before = len(world.hierarchy.geoms)
    assert replace_bounding_box_floor(world) == 1
    by_name = {g.name: g for g in world.hierarchy.geoms}
    floor = by_name["/World/Floor"]
    assert int(floor.collision_mask.collide_group) == 0
    assert int(floor.collision_mask.collide_with) == 0
    assert int(by_name["/World/Deck"].collision_mask.collide_group) != 0
    assert len(world.hierarchy.geoms) == before + 1

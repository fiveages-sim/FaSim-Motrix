from __future__ import annotations

import json
import math
import socket
import threading
import time
from pathlib import Path

import motrixsim as mx
import numpy as np
import pytest

from fasim_motrix.scene_bridge import SceneBridgeServer
from fasim_motrix.scene_query import MotrixSceneQuery

_PROJECT_DIR = (
    Path(__file__).resolve().parents[2]
    / "FaSim-Isaac"
    / "environment"
    / "fa-project-usd"
    / "Fiveages"
    / "2026-11 Standard Moving Boxes"
)
if not _PROJECT_DIR.is_dir():
    _PROJECT_DIR = Path(
        "/home/fiveages/libraries/FaSim-Isaac/environment/fa-project-usd"
        "/Fiveages/2026-11 Standard Moving Boxes"
    )
_CRATE_USD = _PROJECT_DIR / "object" / "box_600_400_230" / "crate_gray.usda"
_PALLET_USD = _PROJECT_DIR / "object" / "pallet.usdc"


def _unix_rpc(sock_path: Path, req: dict) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            nl = chunk.find(b"\n")
            if nl >= 0:
                buf.extend(chunk[:nl])
                break
            buf.extend(chunk)
        return json.loads(bytes(buf).decode("utf-8"))
    finally:
        sock.close()


@pytest.mark.skipif(not _CRATE_USD.is_file(), reason="crate_gray.usda not present")
def test_motrix_scene_query_dynamic_child_xforms() -> None:
    model = mx.msd.from_file(str(_CRATE_USD)).build()
    data = mx.SceneData(model)
    model.forward_kinematic(data)
    query = MotrixSceneQuery(model, _CRATE_USD)

    pos0, q0 = query.get_entity_pose_world(data, "/PlasticCrate")
    assert pos0 == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)
    assert q0 == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-5)

    # handle_01 / handle_02 have non-unit USD scale; returned quaternions must still be unit length.
    h1_p0, h1_q0 = query.get_entity_pose_world(data, "/PlasticCrate/handle_01")
    h2_p0, h2_q0 = query.get_entity_pose_world(data, "/PlasticCrate/handle_02")
    bot_p0, bot_q0 = query.get_entity_pose_world(data, "/PlasticCrate/bottom")
    assert math.sqrt(sum(c * c for c in h1_q0)) == pytest.approx(1.0, abs=1e-5)
    assert math.sqrt(sum(c * c for c in h2_q0)) == pytest.approx(1.0, abs=1e-5)
    assert math.sqrt(sum(c * c for c in bot_q0)) == pytest.approx(1.0, abs=1e-5)
    assert abs(h1_p0[0]) > 0.1 or abs(h1_p0[1]) > 0.1

    # Move + rotate floatingbase by +90 deg yaw around Z at (1.5, -2.0, 0.8)
    fb = model.get_link("/PlasticCrate").body.floatingbase
    fb.set_translation(data, np.array([1.5, -2.0, 0.8], dtype=np.float32))
    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    fb.set_rotation(data, np.array([0.0, 0.0, s, c], dtype=np.float32))
    model.forward_kinematic(data)

    h1_p1, _ = query.get_entity_pose_world(data, "/PlasticCrate/handle_01")
    # +90 deg yaw maps local (x, y, z) -> (-y, x, z) + (1.5, -2.0, 0.8)
    assert h1_p1[0] == pytest.approx(1.5 - h1_p0[1], abs=1e-4)
    assert h1_p1[1] == pytest.approx(-2.0 + h1_p0[0], abs=1e-4)
    assert h1_p1[2] == pytest.approx(0.8 + h1_p0[2], abs=1e-4)

    rel_p, rel_q = query.get_prim_relative_pose(data, "/PlasticCrate", "/PlasticCrate/handle_02")
    assert rel_p == pytest.approx(h2_p0, abs=1e-4)
    assert math.sqrt(sum(v * v for v in rel_q)) == pytest.approx(1.0, abs=1e-5)

    rel_p_live, rel_q_live = query.get_prim_relative_pose(
        data, "/PlasticCrate", "/PlasticCrate/handle_02", live=True
    )
    assert rel_p_live == pytest.approx(h2_p0, abs=1e-4)
    assert math.sqrt(sum(v * v for v in rel_q_live)) == pytest.approx(1.0, abs=1e-5)

    tr_local, _ = query.get_prim_local_xform("/PlasticCrate/handle_02")
    assert tr_local is not None


@pytest.mark.skipif(not _PALLET_USD.is_file(), reason="pallet.usdc not present")
def test_motrix_scene_query_static_usd_prims() -> None:
    model = mx.msd.from_file(str(_PALLET_USD)).build()
    data = mx.SceneData(model)
    query = MotrixSceneQuery(model, _PALLET_USD)

    edge_p, edge_q = query.get_entity_pose_world(data, "/root/edge_mid_pos_y")
    top_p, top_q = query.get_entity_pose_world(data, "/root/top")
    assert edge_p[1] > 0.0
    assert top_p[2] > 0.0
    assert math.sqrt(sum(v * v for v in edge_q)) == pytest.approx(1.0, abs=1e-5)
    assert math.sqrt(sum(v * v for v in top_q)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.skipif(not _CRATE_USD.is_file(), reason="crate_gray.usda not present")
def test_scene_bridge_unix_socket_rpc_and_actions(tmp_path: Path) -> None:
    model = mx.msd.from_file(str(_CRATE_USD)).build()
    data = mx.SceneData(model)
    model.forward_kinematic(data)
    query = MotrixSceneQuery(model, _CRATE_USD)

    lock = threading.Lock()
    sim_t = [1.25]
    reset_calls = [0]

    def _reset() -> None:
        reset_calls[0] += 1
        data.reset(model)
        model.forward_kinematic(data)

    sock_path = tmp_path / "scene.sock"
    server = SceneBridgeServer(
        socket_path=sock_path,
        model=model,
        data=data,
        query=query,
        data_lock=lock,
        reset_fn=_reset,
        sim_time_fn=lambda: sim_t[0],
        dt=0.005,
        robot_key="fiveages_w2",
        usd_path=str(_CRATE_USD),
    )

    stop_ev = threading.Event()

    def _step() -> None:
        with lock:
            sim_t[0] += 0.005
            model.step(data)

    def _pump() -> None:
        while not stop_ev.is_set():
            server.drain_actions(_step)
            time.sleep(0.005)

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()
    try:
        ping = _unix_rpc(sock_path, {"op": "ping"})
        assert ping["ok"] is True
        assert ping["robot"] == "fiveages_w2"
        assert ping["sim_time"] == pytest.approx(1.25)

        pose = _unix_rpc(sock_path, {"op": "get_pose", "prim": "/PlasticCrate"})
        assert pose["ok"] is True
        assert pose["position"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)

        rel = _unix_rpc(
            sock_path,
            {"op": "get_relative_pose", "parent": "/PlasticCrate", "tip": "/PlasticCrate/handle_02"},
        )
        assert rel["ok"] is True
        assert len(rel["position"]) == 3
        assert len(rel["orientation"]) == 4
        rel_live = _unix_rpc(
            sock_path,
            {"op": "get_relative_pose", "parent": "/PlasticCrate",
             "tip": "/PlasticCrate/handle_02", "live": True},
        )
        assert rel_live["ok"] is True
        assert rel_live["position"] == pytest.approx(rel["position"], abs=1e-5)

        local = _unix_rpc(sock_path, {"op": "get_local_xform", "prim": "/PlasticCrate/handle_02"})
        assert local["ok"] is True
        assert local["translate"] is not None

        listing = _unix_rpc(sock_path, {"op": "list_prims", "prefix": "/PlasticCrate", "limit": 10})
        assert listing["ok"] is True
        assert "/PlasticCrate" in listing["links"]

        rand_res = _unix_rpc(
            sock_path,
            {"op": "randomize_local_xyz", "prim": "/PlasticCrate", "xyz_offset": [0.05, 0.05, 0.0]},
        )
        assert rand_res["ok"] is True

        poses_by_prim = _unix_rpc(sock_path, {"op": "get_poses", "prims": ["/PlasticCrate"]})
        assert poses_by_prim["ok"] is True
        assert "/PlasticCrate" in poses_by_prim["poses"]
        assert len(poses_by_prim["poses"]["/PlasticCrate"]["position"]) == 3
        assert poses_by_prim["poses"]["/PlasticCrate"]["linear_speed"] >= 0.0

        poses_by_prefix = _unix_rpc(sock_path, {"op": "get_poses", "prefix": "/PlasticCrate"})
        assert poses_by_prefix["ok"] is True
        assert "/PlasticCrate" in poses_by_prefix["poses"]

        s = math.sin(math.pi / 4.0)
        c = math.cos(math.pi / 4.0)
        set_res = _unix_rpc(
            sock_path,
            {
                "op": "set_body_poses",
                "bodies": [
                    {
                        "prim": "/PlasticCrate",
                        "position": [2.25, -1.5, 0.75],
                        "orientation": [0.0, 0.0, s, c],
                    }
                ],
                "zero_velocity": True,
                "settle_seconds": 0.02,
            },
        )
        assert set_res["ok"] is True
        assert set_res["updated"] == 1
        assert set_res["settle_steps"] == 4

        moved = _unix_rpc(sock_path, {"op": "get_poses", "prims": ["/PlasticCrate"]})
        assert moved["ok"] is True
        entry = moved["poses"]["/PlasticCrate"]
        assert entry["position"][0] == pytest.approx(2.25, abs=1e-3)
        assert entry["position"][1] == pytest.approx(-1.5, abs=1e-3)
        assert entry["orientation"] == pytest.approx([0.0, 0.0, s, c], abs=1e-3)

        reset_res = _unix_rpc(sock_path, {"op": "reset", "settle_seconds": 0.02})
        assert reset_res["ok"] is True
        assert reset_calls[0] == 1
        assert reset_res["sim_time"] >= 1.25

        # Probe RPCs: contact & velocity queries on active SceneBridgeServer
        _step()
        c_res = _unix_rpc(
            sock_path,
            {"op": "query_contacts", "prim": "/PlasticCrate", "other_substrings": ["gripper"]},
        )
        assert c_res["ok"] is True
        assert c_res["available"] is True
        assert c_res["target_link"] == "/PlasticCrate"
        assert c_res["in_contact"] is False
        assert isinstance(c_res["contacting_links"], list)
        assert isinstance(c_res["target_net_contact_force_n"], list)
        assert len(c_res["target_net_contact_force_n"]) == 3

        v_res = _unix_rpc(
            sock_path,
            {"op": "get_velocities", "prims": ["/PlasticCrate"]},
        )
        assert v_res["ok"] is True
        assert "/PlasticCrate" in v_res["velocities"]
        assert len(v_res["velocities"]["/PlasticCrate"]["linear_velocity"]) == 3
    finally:
        stop_ev.set()
        pump_thread.join(timeout=1.0)
        server.close()


@pytest.mark.skipif(not _CRATE_USD.is_file(), reason="crate_gray.usda not present")
def test_motrix_scene_query_velocities_and_contacts() -> None:
    model = mx.msd.from_file(str(_CRATE_USD)).build()
    model.reports.contact_forces = True
    model.reports.contacting_geoms = True
    data = mx.SceneData(model)
    model.step(data)
    query = MotrixSceneQuery(model, _CRATE_USD)

    fb = model.get_link("/PlasticCrate").body.floatingbase
    fb.set_global_linear_velocity(data, np.array([0.2, -0.1, 0.0], dtype=np.float32))
    model.forward_kinematic(data)

    vels = query.get_body_velocities(data, prims=["/PlasticCrate/handle_01"])
    assert "/PlasticCrate" in vels
    entry = vels["/PlasticCrate"]
    assert entry["linear_velocity"][0] == pytest.approx(0.2, abs=1e-4)
    assert entry["linear_velocity"][1] == pytest.approx(-0.1, abs=1e-4)
    assert entry["linear_speed"] == pytest.approx(math.hypot(0.2, -0.1), abs=1e-4)
    assert len(entry["net_contact_force_n"]) == 3

    contacts = query.query_contacts(data, target_prim="/PlasticCrate")
    assert contacts["available"] is True
    assert contacts["target_link"] == "/PlasticCrate"
    assert contacts["contacting_links"] == []
    assert len(contacts["target_net_contact_force_n"]) == 3

#!/usr/bin/env python3
"""ROS host for fasim-motrix FSM / mode UI (system Python + rclpy).

Unix-socket JSON lines protocol (one object per line)::

    sim → host:  {"fsm_command": 2}
                 {"mode_command": "BODY_LOCK"}
    host → sim:  {"fsm_state": 2}
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--namespace", default="")
    parser.add_argument("--fsm-command-topic", default="fsm_command")
    parser.add_argument("--fsm-state-topic", default="fsm_state")
    parser.add_argument("--mode-command-topic", default="mode_command")
    args, ros_argv = parser.parse_known_args(argv)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from std_msgs.msg import Int32, String

    ns = (args.namespace or "").strip().strip("/")
    node_name = f"fasim_fsm_bridge_{ns}" if ns else "fasim_fsm_bridge"

    rclpy.init(args=["fsm_bridge_host.py", *ros_argv])
    node = Node(node_name, namespace=ns or "")

    fsm_cmd_pub = node.create_publisher(Int32, args.fsm_command_topic, 10)
    mode_cmd_pub = node.create_publisher(String, args.mode_command_topic, 10)

    state_lock = threading.Lock()
    fsm_state = [2]  # HOLD default
    state_dirty = [True]

    def on_fsm_state(msg: Int32) -> None:
        with state_lock:
            fsm_state[0] = int(msg.data)
            state_dirty[0] = True

    fsm_state_qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
    )
    node.create_subscription(
        Int32, args.fsm_state_topic, on_fsm_state, fsm_state_qos
    )

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.time() + 15.0
    last_err = None
    while time.time() < deadline:
        try:
            sock.connect(args.socket)
            break
        except OSError as exc:
            last_err = exc
            time.sleep(0.05)
    else:
        node.get_logger().error(f"failed to connect to sim socket: {last_err}")
        node.destroy_node()
        rclpy.shutdown()
        return 1

    sock.settimeout(0.05)
    buf = bytearray()
    node.get_logger().info(
        f"fsm bridge connected; cmd={args.fsm_command_topic} "
        f"state={args.fsm_state_topic} mode={args.mode_command_topic}"
    )

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                chunk = b""
            except OSError:
                break
            if chunk:
                buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
                del buf[: nl + 1]
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "fsm_command" in msg:
                    out = Int32()
                    out.data = int(msg["fsm_command"])
                    fsm_cmd_pub.publish(out)
                    node.get_logger().info(f"fsm_command -> {out.data}")
                if "mode_command" in msg:
                    out_s = String()
                    out_s.data = str(msg["mode_command"])
                    mode_cmd_pub.publish(out_s)
                    node.get_logger().info(f"mode_command -> {out_s.data}")

            with state_lock:
                if state_dirty[0]:
                    payload = json.dumps({"fsm_state": int(fsm_state[0])}) + "\n"
                    state_dirty[0] = False
                else:
                    payload = ""
            if payload:
                try:
                    sock.sendall(payload.encode("utf-8"))
                except OSError:
                    break
            time.sleep(0.01)
    finally:
        try:
            sock.close()
        except OSError:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

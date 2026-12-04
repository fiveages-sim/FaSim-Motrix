#!/usr/bin/env python3
"""ROS host for fasim-motrix chassis bridge (system Python + rclpy).

Receives base_footprint pose/twist JSON lines over a Unix socket and publishes:
  - TF ``world → odom`` (identity)
  - TF ``odom → base_footprint``
  - ``nav_msgs/Odometry`` on ``/odom``

Forwards ``geometry_msgs/Twist`` from ``/cmd_vel`` back to the sim as::

    {"cmd": [vx, vy, wz]}\\n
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
    parser.add_argument("--world-frame", default="world")
    parser.add_argument("--odom-frame", default="odom")
    parser.add_argument("--base-frame", default="base_footprint")
    parser.add_argument("--cmd-vel-topic", default="cmd_vel")
    parser.add_argument("--odom-topic", default="odom")
    args, ros_argv = parser.parse_known_args(argv)

    import rclpy
    from geometry_msgs.msg import TransformStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from tf2_ros import TransformBroadcaster

    ns = (args.namespace or "").strip().strip("/")
    node_name = f"fasim_chassis_bridge_{ns}" if ns else "fasim_chassis_bridge"

    # Keep ``--ros-args -p use_sim_time:=true`` for the rclpy context.
    rclpy.init(args=["chassis_bridge_host.py", *ros_argv])
    node = Node(node_name, namespace=ns or "")

    tf_broadcaster = TransformBroadcaster(node)
    odom_pub = node.create_publisher(Odometry, args.odom_topic, 10)

    cmd_lock = threading.Lock()
    cmd = [0.0, 0.0, 0.0]

    def on_cmd(msg: Twist) -> None:
        with cmd_lock:
            cmd[0] = float(msg.linear.x)
            cmd[1] = float(msg.linear.y)
            cmd[2] = float(msg.angular.z)

    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(Twist, args.cmd_vel_topic, on_cmd, qos)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    # Sim listens first; retry connect briefly.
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
        f"chassis bridge connected; TF {args.world_frame}->{args.odom_frame}->"
        f"{args.base_frame}, odom={args.odom_topic}, cmd_vel={args.cmd_vel_topic}"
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
                line = bytes(buf[:nl])
                del buf[: nl + 1]
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                sim_t = float(msg.get("t", 0.0))
                pose = msg.get("p") or [0, 0, 0, 0, 0, 0, 1]
                twist = msg.get("v") or [0, 0, 0, 0, 0, 0]
                # Stamp from sim time so TF is valid under use_sim_time=/clock.
                stamp = node.get_clock().now().to_msg()
                stamp.sec = int(sim_t)
                stamp.nanosec = int((sim_t - int(sim_t)) * 1e9)

                world_odom = TransformStamped()
                world_odom.header.stamp = stamp
                world_odom.header.frame_id = args.world_frame
                world_odom.child_frame_id = args.odom_frame
                world_odom.transform.rotation.w = 1.0
                tf_broadcaster.sendTransform(world_odom)

                odom_base = TransformStamped()
                odom_base.header.stamp = stamp
                odom_base.header.frame_id = args.odom_frame
                odom_base.child_frame_id = args.base_frame
                odom_base.transform.translation.x = float(pose[0])
                odom_base.transform.translation.y = float(pose[1])
                odom_base.transform.translation.z = float(pose[2])
                odom_base.transform.rotation.x = float(pose[3])
                odom_base.transform.rotation.y = float(pose[4])
                odom_base.transform.rotation.z = float(pose[5])
                odom_base.transform.rotation.w = float(pose[6])
                tf_broadcaster.sendTransform(odom_base)

                odom = Odometry()
                odom.header.stamp = stamp
                odom.header.frame_id = args.odom_frame
                odom.child_frame_id = args.base_frame
                odom.pose.pose.position.x = float(pose[0])
                odom.pose.pose.position.y = float(pose[1])
                odom.pose.pose.position.z = float(pose[2])
                odom.pose.pose.orientation.x = float(pose[3])
                odom.pose.pose.orientation.y = float(pose[4])
                odom.pose.pose.orientation.z = float(pose[5])
                odom.pose.pose.orientation.w = float(pose[6])
                odom.twist.twist.linear.x = float(twist[0])
                odom.twist.twist.linear.y = float(twist[1])
                odom.twist.twist.linear.z = float(twist[2])
                odom.twist.twist.angular.x = float(twist[3])
                odom.twist.twist.angular.y = float(twist[4])
                odom.twist.twist.angular.z = float(twist[5])
                odom_pub.publish(odom)

                with cmd_lock:
                    out = {"cmd": [cmd[0], cmd[1], cmd[2]]}
                try:
                    sock.sendall((json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8"))
                except OSError:
                    raise SystemExit(0)
            if not chunk:
                time.sleep(0.001)
    except (KeyboardInterrupt, SystemExit):
        pass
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
    sys.exit(main(None))

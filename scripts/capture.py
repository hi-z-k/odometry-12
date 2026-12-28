#!/usr/bin/env python3

import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class TrajectoryCapture(Node):
    def __init__(self, output):
        super().__init__("trajectory_capture")
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(Path, "/experiment/path", qos)
        self.path = Path()
        self.output = output
        self.subscription = self.create_subscription(
            Odometry, "/rko_lio/odom", self.capture,
            QoSProfile(depth=32, reliability=ReliabilityPolicy.BEST_EFFORT),
        )

    def capture(self, odom):
        pose = PoseStamped(header=odom.header, pose=odom.pose.pose)
        stamp = pose.header.stamp
        point = pose.pose.position
        rotation = pose.pose.orientation
        timestamp = f"{stamp.sec}.{stamp.nanosec:09d}"
        values = (point.x, point.y, point.z, rotation.x, rotation.y, rotation.z, rotation.w)
        self.output.write(timestamp + " " + " ".join(map(str, values)) + "\n")
        self.path.header = pose.header
        self.path.poses.append(pose)
        self.publisher.publish(self.path)


def main():
    rclpy.init(args=[])
    with open(sys.argv[1], "x", buffering=1) as output:
        recorder = TrajectoryCapture(output)
        try:
            rclpy.spin(recorder)
        except (ExternalShutdownException, KeyboardInterrupt):
            pass
        finally:
            recorder.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""Publish one fixed search viewpoint for a mission practice run."""

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


def main(args=None):
    rclpy.init(args=args)
    node = Node("mock_viewpoint")
    try:
        # Centre of the 6.38 m by 9.72 m court in mapping's red-corner frame.
        pose = Pose()
        pose.position.x = node.declare_parameter("x", 3.19).value
        pose.position.y = node.declare_parameter("y", 4.86).value
        pose.orientation.w = 1.0
        message = PoseArray(poses=[pose])
        message.header.frame_id = "map"
        message.header.stamp = node.get_clock().now().to_msg()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        publisher = node.create_publisher(PoseArray, "exploration/viewpoints", qos)
        publisher.publish(message)
        node.get_logger().info(f"Mock viewpoint in map: ({pose.position.x}, {pose.position.y}) m")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

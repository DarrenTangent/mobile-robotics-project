#!/usr/bin/env python3
import math, random
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from std_msgs.msg import Float32MultiArray

from car_localization.core import arena

L, V, DELTA, DT = 0.172, 0.4, 0.25, 0.05
LMS = arena.LANDMARKS                   # {ExitClue colour code: (x, y)}

class SimCar(Node):
    def __init__(self):
        super().__init__('sim_car')
        # in sim_car.py __init__
        self.declare_parameter('start', [3.5, 5.0, 0.0])
        self.x, self.y, self.th = self.get_parameter('start').value
        # self.x, self.y, self.th = 3.5, 0.5, 0.0       # truth, map frame
        self.est = None
        qos_l = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.odom = self.create_publisher(Odometry, 'robot_odom', 5)
        self.lm = self.create_publisher(Float32MultiArray, 'sim/landmarks', 5)
        self.map = self.create_publisher(OccupancyGrid, '/map', qos_l)
        self.create_subscription(PoseWithCovarianceStamped, 'localization/pose',
                                 lambda m: setattr(self, 'est', m), 10)
        self._publish_map()
        self.create_timer(DT, self.step)
        self.create_timer(1.0, self.report)

    def _publish_map(self):
        g = OccupancyGrid()
        g.header.frame_id = 'map'
        g.info.resolution, g.info.width, g.info.height = 0.1, 64, 98   # 6.38 x 9.72 m court
        g.data = [0] * (64 * 98)
        g.data[0] = -1                                  # an unknown cell
        self.map.publish(g)

    def step(self):
        self.x += V * math.cos(self.th) * DT
        self.y += V * math.sin(self.th) * DT
        self.th += V * math.tan(DELTA) / L * DT
        # keep inside arena: just wrap the position
        # self.x = min(max(self.x, 0.5), 6.5); self.y = min(max(self.y, 0.5), 9.5)

        t = Twist(); t.linear.x = V; t.angular.z = V * math.tan(DELTA) / L
        self.cmd.publish(t)

        o = Odometry()                                   # odom == map here (offset 0)
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z = math.sin(self.th / 2)
        o.pose.pose.orientation.w = math.cos(self.th / 2)
        o.twist.twist.linear.x = V * (1 + random.gauss(0, 0.02))
        self.odom.publish(o)

        m = Float32MultiArray()
        for lid, (lx, ly) in LMS.items():
            dx, dy = lx - self.x, ly - self.y
            r = math.hypot(dx, dy)
            if 0.3 < r < 9.0:
                m.data.extend([float(lid), r + random.gauss(0, 0.05), math.atan2(dy, dx) - self.th + random.gauss(0, 0.03)])
        if m.data and random.random() < 0.3:             # ~6 Hz
            self.lm.publish(m)

    def report(self):
        if self.est:
            p = self.est.pose.pose.position
            self.get_logger().info(
                f'pos err {math.hypot(p.x - self.x, p.y - self.y):.3f} m, '
                f'cov_xx {self.est.pose.covariance[0]:.4f}')

def main(args=None):
    rclpy.init(args=args)
    node = SimCar()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
import math
import time
import unittest

import pytest

# Needs a sourced ROS 2 workspace; skip under plain pytest without ROS.
pytest.importorskip('rclpy')
pytest.importorskip('launch_testing')

import launch_testing.actions  # noqa: E402
import rclpy  # noqa: E402
from launch import LaunchDescription  # noqa: E402
from launch_ros.actions import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402

from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402

# Contract: reliable, volatile, keep last 10
CONTRACT_QOS = QoSProfile(
    depth=10,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)


def stamp_s(msg):
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9

START = [3.5, 5.0, 0.0]

@pytest.mark.launch_test
def generate_test_description():
    ekf = Node(package='car_localization', executable='localization_node',
               parameters=[{'landmark_topic': 'sim/landmarks',
             'odom_topic': 'robot_odom',
             'vo_topic': 'vo/odom',
             'init_pose': START
            #  ,'vo_relative': True
             }])
    sim = Node(package='car_localization', executable='sim_car')
    return LaunchDescription([ekf, sim, launch_testing.actions.ReadyToTest()]), {}


class TestPoseContract(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('pose_contract_test')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def collect(self, n=30, timeout=15.0):
        """Subscribe with the contract QoS and gather up to n messages."""
        msgs = []
        sub = self.node.create_subscription(
            PoseWithCovarianceStamped, 'localization/pose',
            msgs.append, CONTRACT_QOS)
        end = time.time() + timeout
        while len(msgs) < n and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.node.destroy_subscription(sub)
        return msgs

    def test_messages_arrive_with_contract_qos(self):
        msgs = self.collect()
        self.assertGreaterEqual(len(msgs), 30, 'too few pose messages received')

    def test_frame_and_quaternion(self):
        msgs = self.collect()
        self.assertTrue(msgs)
        for m in msgs:
            self.assertEqual(m.header.frame_id, 'map')
            q = m.pose.pose.orientation
            norm = math.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2)
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_covariance_is_valid(self):
        msgs = self.collect()
        self.assertTrue(msgs)
        for m in msgs:
            c = m.pose.covariance
            self.assertEqual(len(c), 36)
            self.assertTrue(all(math.isfinite(v) for v in c))
            for i in range(6):
                self.assertGreaterEqual(c[i * 6 + i], 0.0, f'negative variance at {i}')
                for j in range(i + 1, 6):
                    self.assertAlmostEqual(c[i * 6 + j], c[j * 6 + i], places=9)

    def test_timestamp_is_recent(self):
        msgs = self.collect(n=10)
        self.assertTrue(msgs)
        now = self.node.get_clock().now().nanoseconds * 1e-9
        self.assertLess(abs(now - stamp_s(msgs[-1])), 1.0)

    def test_timestamps_advance(self):
        msgs = self.collect(n=20)
        self.assertGreaterEqual(len(msgs), 20)
        stamps = [stamp_s(m) for m in msgs]
        self.assertTrue(all(b >= a for a, b in zip(stamps, stamps[1:])),
                        'timestamps went backwards')
        self.assertGreater(stamps[-1], stamps[0])

    def test_publish_rate(self):
        msgs = self.collect(n=60, timeout=10.0)
        self.assertGreaterEqual(len(msgs), 2)
        span = stamp_s(msgs[-1]) - stamp_s(msgs[0])
        rate = (len(msgs) - 1) / max(span, 1e-6)
        self.assertGreater(rate, 10.0, f'only {rate:.1f} Hz')
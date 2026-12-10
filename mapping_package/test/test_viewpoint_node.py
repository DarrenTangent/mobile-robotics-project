# Copyright 2026 Kiran
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
The real viewpoint node against the exploration/viewpoints contract.

Needs a sourced ROS 2 (Foxy or Humble) and is skipped without rclpy.  Runs
on its own ROS domain, local host only, so a live robot on the default
domain does not hear the test map.
"""

import array
import importlib.util
import math
from pathlib import Path
import time

from mapping_package.config import load_arena_config
from mapping_package.viewpoints import court_size, load_static_viewpoints
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import PoseArray  # noqa: E402, I100, I202
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy  # noqa: E402

PACKAGE = Path(__file__).resolve().parent.parent
MAPPING_YAML = PACKAGE / 'config' / 'mapping.yaml'
ARENA_YAML = PACKAGE / 'config' / 'arena.yaml'
VIEWPOINTS_YAML = PACKAGE / 'config' / 'viewpoints.yaml'
NODE_SCRIPT = PACKAGE / 'scripts' / 'viewpoint_node.py'
TEST_DOMAIN = '88'
RES = 0.05
MARGIN = 0.5


def _load_node_module():
    spec = importlib.util.spec_from_file_location('viewpoint_node', NODE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _map_msg(court, with_box):
    cx, cy = court
    nx = math.ceil((cx + 2 * MARGIN) / RES)
    ny = math.ceil((cy + 2 * MARGIN) / RES)
    px, py = np.meshgrid(-MARGIN + (np.arange(nx) + 0.5) * RES,
                         -MARGIN + (np.arange(ny) + 0.5) * RES)
    values = np.full(px.shape, 100, dtype=np.int8)
    values[(px >= 0) & (px <= cx) & (py >= 0) & (py <= cy)] = 0
    if with_box:
        values[(np.abs(px - 3.0) <= 0.3) & (np.abs(py - 5.0) <= 0.3)] = 100
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.resolution = RES
    msg.info.width, msg.info.height = nx, ny
    msg.info.origin.position.x = msg.info.origin.position.y = -MARGIN
    msg.info.origin.orientation.w = 1.0
    msg.data = array.array('b', values.tobytes())
    return msg


def test_viewpoints_follow_the_contract(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', TEST_DOMAIN)
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    module = _load_node_module()
    rclpy.init(args=['--ros-args', '-p', f'mapping_config:={MAPPING_YAML}',
                     '-p', f'arena_config:={ARENA_YAML}', '-p', 'viewpoints_file:='])
    node = module.ViewpointNode()
    peer = rclpy.create_node('viewpoint_contract_peer')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)
    latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    received = []
    map_pub = peer.create_publisher(OccupancyGrid, '/map', latched)
    peer.create_subscription(PoseArray, 'exploration/viewpoints', received.append, latched)

    def spin_until(done, timeout=10.0):
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)
        return done()

    try:
        court = court_size(load_arena_config(ARENA_YAML))
        map_pub.publish(_map_msg(court, with_box=True))
        assert spin_until(lambda: len(received) >= 1)
        first = received[-1]
        assert first.header.frame_id == 'map'
        assert len(first.poses) >= 1
        for pose in first.poses:
            q = pose.orientation
            assert math.isclose(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2, 1.0)
        # The same map again: nothing new is published.
        map_pub.publish(_map_msg(court, with_box=True))
        spin_until(lambda: len(received) >= 2, timeout=1.0)
        assert len(received) == 1
        # No obstacles: an empty array clears the set.
        map_pub.publish(_map_msg(court, with_box=False))
        assert spin_until(lambda: len(received) >= 2)
        assert len(received[-1].poses) == 0
    finally:
        executor.shutdown()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def test_fixed_list_is_published_once_and_ignores_map(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', TEST_DOMAIN)
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    module = _load_node_module()
    rclpy.init(args=['--ros-args', '-p', f'mapping_config:={MAPPING_YAML}',
                     '-p', f'arena_config:={ARENA_YAML}',
                     '-p', f'viewpoints_file:={VIEWPOINTS_YAML}'])
    node = module.ViewpointNode()
    peer = rclpy.create_node('viewpoint_contract_peer')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)
    latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    received = []
    map_pub = peer.create_publisher(OccupancyGrid, '/map', latched)
    peer.create_subscription(PoseArray, 'exploration/viewpoints', received.append, latched)

    def spin_until(done, timeout=10.0):
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)
        return done()

    try:
        expected = load_static_viewpoints(VIEWPOINTS_YAML)
        assert spin_until(lambda: len(received) >= 1)
        got = received[-1]
        assert got.header.frame_id == 'map'
        assert len(got.poses) == len(expected)
        for pose, (x, y, yaw) in zip(got.poses, expected):
            assert math.isclose(pose.position.x, x) and math.isclose(pose.position.y, y)
            assert math.isclose(2.0 * math.atan2(pose.orientation.z, pose.orientation.w), yaw,
                                abs_tol=1e-9) or math.isclose(abs(yaw), math.pi)
        # A changed /map does not change the list.
        court = court_size(load_arena_config(ARENA_YAML))
        map_pub.publish(_map_msg(court, with_box=False))
        spin_until(lambda: len(received) >= 2, timeout=1.0)
        assert len(received) == 1
    finally:
        executor.shutdown()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()

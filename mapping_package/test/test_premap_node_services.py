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
The real premap_builder node against the mapping/premap_* contract.

Needs a sourced ROS 2 (Foxy or Humble) and is skipped without rclpy.  Runs
on its own ROS domain, local host only, so a live robot on the default
domain neither hears the test cloud nor answers the test's service calls.
"""

import importlib.util
from pathlib import Path
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

PACKAGE = Path(__file__).resolve().parent.parent
MAPPING_YAML = PACKAGE / 'config' / 'mapping.yaml'
NODE_SCRIPT = PACKAGE / 'scripts' / 'premap_builder_node.py'
TEST_DOMAIN = '87'


def _load_node_module():
    spec = importlib.util.spec_from_file_location('premap_builder_node', NODE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ros(tmp_path, monkeypatch):
    """Yield (call, publish_cloud, output_file) around a running premap_builder."""
    monkeypatch.setenv('ROS_DOMAIN_ID', TEST_DOMAIN)
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    module = _load_node_module()
    rclpy.init(args=[
        '--ros-args',
        '-p', f'mapping_config:={MAPPING_YAML}',
        '-p', f'output_dir:={tmp_path}',
        '-p', 'preview_rate_hz:=0.0',
    ])
    node = module.PremapBuilder()
    client_node = rclpy.create_node('premap_contract_client')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(client_node)
    clients = {name: client_node.create_client(Trigger, f'mapping/premap_{name}')
               for name in ('start', 'stop')}
    cloud_pub = client_node.create_publisher(
        PointCloud2, node._ros.cloud_topic, rclpy.qos.qos_profile_sensor_data)

    def spin_until(done, timeout=5.0):
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)
        return done()

    def call(name):
        client = clients[name]
        assert spin_until(client.service_is_ready), f'mapping/premap_{name} not offered'
        future = client.call_async(Trigger.Request())
        assert spin_until(future.done), f'mapping/premap_{name} did not answer'
        return future.result()

    def publish_cloud():
        # An empty cloud is enough to show the camera is alive; it has no
        # TF, so it is never integrated.
        msg = PointCloud2()
        msg.header.frame_id = 'zed_left_camera_frame'
        msg.header.stamp = node.get_clock().now().to_msg()
        assert spin_until(lambda: cloud_pub.get_subscription_count() > 0)
        before = node._session._last_cloud
        cloud_pub.publish(msg)
        assert spin_until(lambda: node._session._last_cloud != before)

    try:
        yield call, publish_cloud, tmp_path / module.RAW_GRID_NAME
    finally:
        node.stop_tf()
        executor.shutdown()
        client_node.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


def test_premap_services_follow_the_contract(ros):
    call, publish_cloud, output = ros

    reply = call('stop')
    assert not reply.success and 'not recording' in reply.message

    reply = call('start')
    assert not reply.success and 'no point cloud' in reply.message

    publish_cloud()
    reply = call('start')
    assert reply.success, reply.message

    reply = call('start')
    assert not reply.success and 'already recording' in reply.message

    # The test cloud has no TF, so no frame was recorded: the stop succeeds
    # without writing a file.
    reply = call('stop')
    assert reply.success and 'nothing saved' in reply.message
    assert not output.exists()

    reply = call('stop')
    assert not reply.success

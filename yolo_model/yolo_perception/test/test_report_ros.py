"""report_node on a ROS graph: standee detections + mission status in, the judges' file out.
Skipped when ROS 2 is not sourced or MissionStatus is not built."""
import threading
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from first_responder_interfaces.msg import ReportedTargets, StandeeDetection  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from yolo_perception.report_node import CONTRACT_QOS, STATUS_QOS, MissionStatus, ReportNode  # noqa: E402

if MissionStatus is None:
    pytest.skip('MissionStatus is not in first_responder_interfaces', allow_module_level=True)


class Mission(Node):
    def __init__(self):
        super().__init__('fake_mission')
        self.pub_det = self.create_publisher(StandeeDetection, 'perception/standee_detections', CONTRACT_QOS)
        self.pub_status = self.create_publisher(MissionStatus, 'mission/status', STATUS_QOS)
        self.client = self.create_client(Trigger, 'perception/write_report')

    def status(self, run_id, state):
        self.pub_status.publish(MissionStatus(run_id=run_id, state=state))

    def detect(self, x, y, cls, n=4):
        for _ in range(n):
            m = StandeeDetection(x=x, y=y, target_class=cls)
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            self.pub_det.publish(m)
            time.sleep(0.02)


@pytest.fixture
def graph(tmp_path):
    rclpy.init()
    path = tmp_path / 'targets.csv'
    node = ReportNode(parameter_overrides=[Parameter('report_path', value=str(path)),
                                           Parameter('write_period_s', value=0.2)])
    mission = Mission()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    ex.add_node(mission)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    time.sleep(0.5)
    yield mission, path
    ex.shutdown()
    node.destroy_node()
    mission.destroy_node()
    rclpy.shutdown()


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.05)
    return cond()


def test_writes_file_only_from_running_sightings(graph):
    mission, path = graph
    mission.status(1, MissionStatus.PREMAPPING)
    time.sleep(0.3)
    mission.detect(5.0, 5.0, StandeeDetection.THREAT)            # premapping: must not count
    mission.status(1, MissionStatus.RUNNING)
    time.sleep(0.3)
    mission.detect(0.24, 0.37, StandeeDetection.INJURED)
    mission.status(1, MissionStatus.FINISHED)
    assert wait_for(lambda: path.exists() and path.read_text() == 'INJURED, 24, 37\n'), \
        path.read_text() if path.exists() else 'no file'

    assert mission.client.wait_for_service(timeout_sec=3.0)
    fut = mission.client.call_async(Trigger.Request())
    assert wait_for(fut.done)
    assert fut.result().success and fut.result().message == 'INJURED, 24, 37'


def test_new_run_archives_old_file_and_starts_fresh(graph):
    mission, path = graph
    mission.status(1, MissionStatus.RUNNING)
    time.sleep(0.3)
    mission.detect(1.0, 1.0, StandeeDetection.SAFE)
    assert wait_for(lambda: path.exists())
    mission.status(2, MissionStatus.RUNNING)
    time.sleep(0.3)
    mission.detect(2.0, 3.0, StandeeDetection.HOSTAGE)
    assert wait_for(lambda: path.exists() and path.read_text() == 'HOSTAGE, 200, 300\n')
    assert (path.parent / 'targets.run1.csv').read_text() == 'SAFE, 100, 100\n'


def test_late_report_subscriber_receives_current_targets_and_reset(graph):
    mission, path = graph
    mission.status(1, MissionStatus.RUNNING)
    time.sleep(0.3)
    mission.detect(0.24, 0.37, StandeeDetection.INJURED)
    assert wait_for(lambda: path.exists() and path.read_text() == 'INJURED, 24, 37\n')

    snapshots = []
    mission.create_subscription(ReportedTargets, 'perception/reported_targets', snapshots.append, STATUS_QOS)
    assert wait_for(lambda: snapshots and snapshots[-1].run_id == 1 and snapshots[-1].targets)
    snapshot = snapshots[-1]
    assert snapshot.header.frame_id == 'map'
    assert [(t.x, t.y, t.target_class) for t in snapshot.targets] == [(0.24, 0.37, StandeeDetection.INJURED)]

    mission.status(2, MissionStatus.READY)
    assert wait_for(lambda: snapshots[-1].run_id == 2 and not snapshots[-1].targets)

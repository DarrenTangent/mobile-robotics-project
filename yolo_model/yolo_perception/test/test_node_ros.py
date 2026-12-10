"""The real node on a ROS graph, with a stand-in detector (no model, no GPU, no camera).

Publishes fake ZED colour, depth and camera info plus a static TF chain map -> odom -> base_link
-> camera, then checks what arrives on the contract topics and the landmark topic. Skipped when
ROS 2 is not sourced; the sheet check is skipped when SheetDetection is not built.
"""
import threading
import time

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from conftest import K, det, star_image  # noqa: E402
from first_responder_interfaces.msg import ExitClue, StandeeDetection  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Float32MultiArray  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

from yolo_perception.image_conv import bgr_to_image_fields  # noqa: E402
from yolo_perception.perception_node import PARAMS, PerceptionNode, SheetDetection  # noqa: E402

CAM_FRAME = 'zed_left_camera_frame_optical'
CONTRACT_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
CARD = (370, 142, 470, 242)
STAR = (500, 40, 560, 100)
SHEET = (300, 250, 420, 300)          # blue floor sheet, centre pixel (360, 275)


def fake_detector(bgr):
    return [det('SAFE', 0.9, CARD), det('THREAT', 0.4, (100, 150, 160, 230)), det('star', 0.8, STAR),
            det('floor_square', 0.8, SHEET)]


def static_tf(parent, child, xyz, q=(0.0, 0.0, 0.0, 1.0)):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
    r = t.transform.rotation
    r.x, r.y, r.z, r.w = q
    return t


class FakeZed(Node):
    def __init__(self):
        super().__init__('fake_zed')
        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_img = self.create_publisher(Image, PARAMS['image_topic'], sensor)
        self.pub_depth = self.create_publisher(Image, PARAMS['depth_topic'], sensor)
        self.pub_info = self.create_publisher(CameraInfo, PARAMS['camera_info_topic'], sensor)
        # Same camera pose as T_MAP_CAM, split like on the car: robot at map (1, 2) facing +x,
        # camera 0.3 m above base_link with the optical rotation. odom = map here.
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform([static_tf('map', 'odom', (0.0, 0.0, 0.0)),
                               static_tf('odom', 'base_link', (1.0, 2.0, 0.0)),
                               static_tf('base_link', CAM_FRAME, (0.0, 0.0, 0.3), (-0.5, 0.5, -0.5, 0.5))])
        self.bgr = star_image((30, 30, 220), STAR)    # red star
        x1, y1, x2, y2 = SHEET
        self.bgr[y1:y2, x1:x2] = (200, 110, 40)        # blue sheet
        self.depth = np.full((384, 640), 2.0, np.float32)
        self.received = {'standee': [], 'clue': [], 'sheet': [], 'landmark': []}
        self.create_subscription(Float32MultiArray, PARAMS['landmark_topic'],
                                 lambda m: self.received['landmark'].append(m), 5)
        if SheetDetection is not None:
            self.create_subscription(SheetDetection, 'perception/sheet_detections',
                                     lambda m: self.received['sheet'].append(m), CONTRACT_QOS)
        self.create_subscription(StandeeDetection, 'perception/standee_detections',
                                 lambda m: self.received['standee'].append(m), CONTRACT_QOS)
        self.create_subscription(ExitClue, 'perception/exit_clue', lambda m: self.received['clue'].append(m),
                                 CONTRACT_QOS)

    def send_frame(self):
        stamp = self.get_clock().now().to_msg()
        img = Image(**bgr_to_image_fields(self.bgr))
        d = self.depth
        depth = Image(height=d.shape[0], width=d.shape[1], encoding='32FC1', is_bigendian=0,
                      step=d.shape[1] * 4, data=d.tobytes())
        info = CameraInfo(height=384, width=640, k=K.flatten().tolist())
        for m in (img, depth, info):
            m.header.stamp, m.header.frame_id = stamp, CAM_FRAME
        self.pub_info.publish(info)
        self.pub_img.publish(img)
        self.pub_depth.publish(depth)


@pytest.fixture
def graph():
    rclpy.init()
    zed, node = FakeZed(), PerceptionNode(detector=fake_detector)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(zed)
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    yield zed, node
    ex.shutdown()
    zed.destroy_node()
    node.destroy_node()
    rclpy.shutdown()


def test_node_publishes_contract_messages(graph):
    zed, node = graph
    deadline = time.time() + 15
    while time.time() < deadline and not (zed.received['clue'] and len(zed.received['standee']) >= 4):
        zed.send_frame()
        time.sleep(0.15)
    for _ in range(10):                                # keep going: the clue must not be published again
        zed.send_frame()
        time.sleep(0.1)
    time.sleep(0.5)

    standees = zed.received['standee']
    assert standees, 'no StandeeDetection received'
    classes = {m.target_class for m in standees}
    assert classes == {StandeeDetection.SAFE, StandeeDetection.UNKNOWN}    # THREAT at 0.4 < 0.6 -> UNKNOWN
    safe = next(m for m in standees if m.target_class == StandeeDetection.SAFE)
    assert safe.header.frame_id == 'map'
    assert (safe.x, safe.y) == pytest.approx((3.0, 1.6), abs=1e-6)

    clues = zed.received['clue']
    assert len(clues) == 1, f'exit clue must be published exactly once, got {len(clues)}'
    assert clues[0].color == ExitClue.RED
    assert clues[0].stamp.sec > 0                      # capture time, so Mission Control can check the run

    # Localisation: [id, range, bearing] from base_link; blue = 2, 0.16 m right of centre at 2 m
    lm = zed.received['landmark']
    assert lm, 'no landmark observation received'
    assert list(lm[-1].data) == pytest.approx([2.0, np.hypot(2.0, 0.16), np.arctan2(-0.16, 2.0)], abs=1e-5)


def test_node_publishes_sheet_detections(graph):
    if SheetDetection is None:
        pytest.skip('SheetDetection is not in the installed first_responder_interfaces (rebuild it)')
    zed, node = graph
    deadline = time.time() + 10
    while time.time() < deadline and not zed.received['sheet']:
        zed.send_frame()
        time.sleep(0.15)
    sheets = zed.received['sheet']
    assert sheets, 'no SheetDetection received'
    m = sheets[-1]
    assert m.header.frame_id == 'odom' and m.color == SheetDetection.BLUE
    assert (m.x, m.y) == pytest.approx((3.0, 1.84), abs=1e-6)
    assert m.confidence == pytest.approx(0.8)

"""ROS 2 node: ZED colour + depth -> standee positions, the exit clue, and the floor sheets.

Subscribes
  <image_topic>        sensor_msgs/Image (ZED left, rectified; bgra8)
  <depth_topic>        sensor_msgs/Image (32FC1 metres, registered to the left image); '' = stars only
  <camera_info_topic>  sensor_msgs/CameraInfo of the colour image
  TF                   map, odom and base_link <- camera optical frame (the image's header.frame_id),
                       at the capture time; each looked up only when that frame's output is needed
  mission/status       first_responder_interfaces/MissionStatus, optional (if the message exists):
                       a new run_id resets the star vote; no star is read while PREMAPPING
Publishes (shared contracts, reliable, volatile, keep last 10)
  perception/standee_detections  StandeeDetection: header (capture stamp, frame 'map'), x, y, target_class
  perception/exit_clue           ExitClue: stamp (capture time of the deciding frame), color; once per run
  perception/sheet_detections    SheetDetection (for Mapping): header (capture stamp, frame sheet_frame,
                                 default 'odom'), x, y, color (ExitClue numbering), confidence; one per sheet
                                 colour seen in a frame. Skipped with a warning if the installed
                                 first_responder_interfaces predates SheetDetection.
  sensor/landmark_observations   std_msgs/Float32MultiArray for Localisation's EKF (reliable, volatile, keep
                                 last 5): flat [id, range_m, bearing_rad, ...] from base_link, id = colour code 1..4
  perception/debug_image         sensor_msgs/Image with boxes, only if publish_debug_image is true

All the decisions live in core.py (plain Python, unit tested); this file only moves messages.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Optional

import numpy as np
import rclpy
from first_responder_interfaces.msg import ExitClue, StandeeDetection
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

from .core import FLOOR, TARGET_CLASS, CoreParams, PerceptionCore, parse_class_conf
from .geometry import make_transform
from .image_conv import bgr_to_image_fields, depth_to_metres, draw_overlay, image_to_bgr
from .star_colour import CONTRACT_CODE

try:                                            # Mission Control's contract (on main since PR #2)
    from first_responder_interfaces.msg import MissionStatus
except ImportError:
    MissionStatus = None
try:                                            # shared contract for Mapping; absent in older interface builds
    from first_responder_interfaces.msg import SheetDetection
except ImportError:
    SheetDetection = None

CONTRACT_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
STATUS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# Camera streams: newest frame only. Best effort also matches a reliable publisher.
SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)

PARAMS = {
    'weights': 'models/v2_synth_best.pt',      # .engine (TensorRT, no torch), .onnx, or .pt (needs ultralytics)
    'class_names': 'SAFE,INJURED,HOSTAGE,THREAT,star,floor_square',   # model class order, for .engine/.onnx
    'imgsz': 640,
    'device': '',                               # '' = automatic (GPU if available), or 'cpu', '0'
    'half': False,
    'min_conf': 0.25,                           # boxes below this are dropped entirely
    'iou': 0.5,
    'report_conf': 0.5,                         # card class trusted at/above this, else UNKNOWN
    'class_conf': 'THREAT=0.6',                 # per-class overrides of report_conf
    'star_conf': 0.25,
    'sheet_conf': 0.5,                          # floor sheets below this are not reported (Mapping uses 0.5)
    'max_range_m': 3.0,                         # same as Mapping's yolo_range_m
    'sheet_max_range_m': 3.0,
    'voter_window_s': 3.0,
    'voter_min_votes': 5,
    'voter_min_agree': 0.8,
    'image_topic': '/zed/zed_node/rgb/image_rect_color',
    'depth_topic': '/zed/zed_node/depth/depth_registered',
    'camera_info_topic': '/zed/zed_node/rgb/camera_info',
    'map_frame': 'map',
    'sheet_frame': 'odom',                      # frame of SheetDetection x, y (the map does not exist while premapping)
    'base_frame': 'base_link',                  # frame of landmark range/bearing (Localisation's robot frame)
    'landmark_topic': 'sensor/landmark_observations',   # '' = do not publish landmarks
    'camera_frame': '',                         # '' = the image's header.frame_id
    'tf_timeout_s': 0.1,
    'sync_slop_s': 0.05,
    'max_rate_hz': 0.0,                         # 0 = as fast as frames and inference allow
    'mission_status_topic': 'mission/status',   # '' = ignore mission status
    'publish_debug_image': False,
}


class PerceptionNode(Node):
    def __init__(self, detector=None):
        """detector: any callable bgr -> list[Detection]. None loads YOLO from the parameters
        (tests pass a stand-in so they need no model or GPU)."""
        super().__init__('yolo_perception')
        for name, default in PARAMS.items():
            self.declare_parameter(name, default)
        g = {name: self.get_parameter(name).value for name in PARAMS}
        self.cfg = g

        self.core = PerceptionCore(CoreParams(
            report_conf=g['report_conf'], class_conf=parse_class_conf(g['class_conf']), star_conf=g['star_conf'],
            sheet_conf=g['sheet_conf'], max_range_m=g['max_range_m'], sheet_max_range_m=g['sheet_max_range_m'],
            voter_window_s=g['voter_window_s'],
            voter_min_votes=g['voter_min_votes'], voter_min_agree=g['voter_min_agree']))
        if detector is None:
            from .detector import load_detector
            detector = load_detector(g['weights'], g['imgsz'], g['min_conf'], g['iou'], g['device'], g['half'],
                                     [n.strip() for n in g['class_names'].split(',') if n.strip()])
            detector(np.zeros((384, 640, 3), np.uint8))          # warm-up: first call is slow
            self.get_logger().info(f"Loaded {g['weights']} with {detector.backend}: classes {list(detector.names.values())}")
        self.detector = detector

        self.lock = threading.Lock()            # core state is shared with the mission-status callback
        self.K: Optional[np.ndarray] = None
        self.info_hw = None
        self.run_id = None
        self.premapping = False
        self.last_frame = 0.0
        self.stats = Counter()
        self.ms_total = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pub_standee = self.create_publisher(StandeeDetection, 'perception/standee_detections', CONTRACT_QOS)
        self.pub_clue = self.create_publisher(ExitClue, 'perception/exit_clue', CONTRACT_QOS)
        self.pub_sheet = (self.create_publisher(SheetDetection, 'perception/sheet_detections', CONTRACT_QOS)
                          if SheetDetection is not None else None)
        if self.pub_sheet is None:
            self.get_logger().warn('SheetDetection is not in the installed first_responder_interfaces: floor '
                                   'sheets go to Localisation only, not to Mapping (rebuild the interfaces)')
        # Localisation subscribes best effort, depth 5; a reliable publisher is compatible with it.
        self.pub_landmark = (self.create_publisher(Float32MultiArray, g['landmark_topic'], 5)
                             if g['landmark_topic'] else None)
        self.pub_debug = (self.create_publisher(Image, 'perception/debug_image', SENSOR_QOS)
                          if g['publish_debug_image'] else None)

        # Inference runs in its own group, so TF and camera info keep arriving while a frame is processed.
        frames = MutuallyExclusiveCallbackGroup()
        self.create_subscription(CameraInfo, g['camera_info_topic'], self.on_info, SENSOR_QOS)
        if g['depth_topic']:
            subs = [Subscriber(self, Image, g['image_topic'], qos_profile=SENSOR_QOS, callback_group=frames),
                    Subscriber(self, Image, g['depth_topic'], qos_profile=SENSOR_QOS, callback_group=frames)]
            self.sync = ApproximateTimeSynchronizer(subs, queue_size=5, slop=g['sync_slop_s'])
            self.sync.registerCallback(self.on_frame)
        else:
            self.get_logger().warn('depth_topic is empty: reading stars only, no standee positions')
            self.create_subscription(Image, g['image_topic'], self.on_frame, SENSOR_QOS, callback_group=frames)

        if g['mission_status_topic'] and MissionStatus is not None:
            self.create_subscription(MissionStatus, g['mission_status_topic'], self.on_status, STATUS_QOS)
        elif g['mission_status_topic']:
            self.get_logger().warn('MissionStatus is not in first_responder_interfaces yet: the star vote '
                                   'is never reset between runs; restart this node before each run')
        self.create_timer(10.0, self.report)

    # ------------------------------------------------------------------ callbacks
    def on_info(self, msg: CameraInfo) -> None:
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        self.info_hw = (msg.height, msg.width)

    def on_status(self, msg) -> None:
        with self.lock:
            if msg.run_id != self.run_id:
                if self.run_id is not None:
                    self.get_logger().info(f'New run {msg.run_id}: star vote reset')
                self.core.reset_run()
                self.run_id = msg.run_id
            self.premapping = msg.state == MissionStatus.PREMAPPING

    def intrinsics_for(self, hw) -> Optional[np.ndarray]:
        """Camera info K, rescaled if the image size differs from the camera info size."""
        if self.K is None or not self.info_hw or not self.info_hw[0]:
            return self.K
        if tuple(hw) == tuple(self.info_hw):
            return self.K
        K = self.K.copy()
        K[0, :] *= hw[1] / self.info_hw[1]
        K[1, :] *= hw[0] / self.info_hw[0]
        return K

    def transform_at(self, target: str, frame: str, stamp) -> Optional[np.ndarray]:
        """4x4 camera -> target transform at the capture time, or None (never a stale guess)."""
        try:
            tf = self.tf_buffer.lookup_transform(target, frame, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=self.cfg['tf_timeout_s']))
        except TransformException as e:
            self.get_logger().debug(f'TF {target} <- {frame}: {e}')
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return make_transform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    def on_frame(self, img_msg: Image, depth_msg: Optional[Image] = None) -> None:
        now = time.monotonic()
        if self.cfg['max_rate_hz'] > 0 and now - self.last_frame < 1.0 / self.cfg['max_rate_hz']:
            return
        self.last_frame = now
        stamp = img_msg.header.stamp
        try:
            bgr = image_to_bgr(img_msg)
            depth = depth_to_metres(depth_msg) if depth_msg is not None else None
        except ValueError as e:
            self.stats['bad image'] += 1
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        frame = self.cfg['camera_frame'] or img_msg.header.frame_id
        detections = self.detector(bgr)
        # Look up only the transforms this frame needs: a missing frame (e.g. no map while premapping)
        # then costs nothing when nothing needs it.
        T_map = T_sheet = T_base = None
        if depth is not None:
            if any(d.name in TARGET_CLASS for d in detections):
                T_map = self.transform_at(self.cfg['map_frame'], frame, stamp)
            if any(d.name == FLOOR for d in detections):
                if self.pub_sheet is not None:
                    T_sheet = self.transform_at(self.cfg['sheet_frame'], frame, stamp)
                if self.pub_landmark is not None:
                    T_base = self.transform_at(self.cfg['base_frame'], frame, stamp)
        with self.lock:
            read_stars = not self.premapping
            result = self.core.process(stamp.sec + stamp.nanosec * 1e-9, bgr,
                                       detections if read_stars else [d for d in detections if d.name != 'star'],
                                       depth, self.intrinsics_for(bgr.shape[:2]), T_map, T_sheet, T_base)

        for s in result.standees:
            m = StandeeDetection()
            m.header.stamp = stamp
            m.header.frame_id = self.cfg['map_frame']
            m.x, m.y, m.target_class = s.x, s.y, s.target_class
            self.pub_standee.publish(m)
        for sh in result.sheets:
            if self.pub_sheet is not None and sh.x is not None:
                m = SheetDetection()
                m.header.stamp = stamp
                m.header.frame_id = self.cfg['sheet_frame']
                m.x, m.y, m.color, m.confidence = sh.x, sh.y, sh.color_code, float(sh.conf)
                self.pub_sheet.publish(m)
        landmarks = [v for sh in result.sheets if sh.landmark_range is not None
                     for v in (float(sh.color_code), sh.landmark_range, sh.landmark_bearing)]
        if self.pub_landmark is not None and landmarks:
            self.pub_landmark.publish(Float32MultiArray(data=landmarks))
        if result.exit_colour:
            m = ExitClue()
            m.stamp = stamp
            m.color = CONTRACT_CODE[result.exit_colour]
            self.pub_clue.publish(m)
            self.get_logger().info(f'Exit clue decided: {result.exit_colour} (color={m.color})')
        if self.pub_debug is not None:
            m = Image(**bgr_to_image_fields(draw_overlay(bgr, detections, result)))
            m.header = img_msg.header
            self.pub_debug.publish(m)

        with self.lock:
            self.stats['frames'] += 1
            self.stats['standees published'] += len(result.standees)
            self.stats['star readings'] += len(result.star_colours)
            self.stats['sheets seen'] += len(result.sheets)
            self.stats.update(result.dropped)
            self.ms_total += (time.monotonic() - now) * 1000

    def report(self) -> None:
        """Every 10 s: one health line, so a silent topic is easy to diagnose from the log."""
        with self.lock:
            n, other = self.stats['frames'], {k: v for k, v in self.stats.items() if k != 'frames'}
            ms, exit_colour = self.ms_total / max(n, 1), self.core.exit_colour
            self.stats.clear()
            self.ms_total = 0.0
        if not n:
            self.get_logger().warn('No frames yet: check the image/depth topics and that their stamps match')
            return
        self.get_logger().info(f'{n} frames, {ms:.0f} ms each | exit: {exit_colour or "undecided"} | {other}')


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

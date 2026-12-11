"""Web dashboard for the Mission Controller.

Serves one page plus a Server-Sent Events stream of `mission/status`, the controller's
log lines, the load, memory and temperatures of the computer the dashboard runs on, and
the occupancy grids and robot poses for the map view, the four zones (read from the
controller's parameters), the declared start and the planned viewpoints. Optional POST endpoints call the
`mission/start`, `mission/stop`, `mission/reset`, `mission/premap_start` and
`mission/premap_stop` services, and `mission/declare_start` sets the controller's
`start_zone` and `start_heading_deg` parameters. HTTP runs on its own threads;
every ROS call happens on the executor thread.
"""
from __future__ import annotations

import json
import os
import math
import queue
import subprocess
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import rclpy
from first_responder_interfaces.msg import ExitClue, MissionStatus, ReportedTargets, StandeeDetection
from geometry_msgs.msg import PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import Log, Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, Joy
from std_msgs.msg import Int32
from std_srvs.srv import Trigger

from .camera import FrameStore, encode_jpeg, image_to_bgr
from .controller import STATUS_QOS, shutdown
from .machine_stats import GPU_LOAD_PATH, MachineStats
from .map_view import grid_json, pose_json, viewpoints_json
from .state import STATE_NAMES
from .zones import ZONE_NAMES, ZoneBounds

PAGE = Path(__file__).with_name("web") / "index.html"
COMMANDS = ("start", "stop", "reset", "premap_start", "premap_stop")
DECLARE_START = "declare_start"
WRITE_REPORT = "write_report"  # perception/write_report: the report node writes the judges' file now
ZONES_PERIOD_SECONDS = 5.0  # how often the zone bounds are read from the controller
ZONE_PARAMETERS = [f"{name}_zone_bounds" for name in ZONE_NAMES.values()]
COMMAND_HEADER = "X-Mission-Dashboard"  # forces a CORS preflight, which we never answer
COMMAND_TIMEOUT_SECONDS = 3.0
STREAM_PING_SECONDS = 1.0
FEED_LENGTHS = {"log": 50, "gamepad_event": 20, "detection": 30}
MJPEG_BOUNDARY = "frame"
CAMERA_INFO_SECONDS = 1.0  # how often the page is told the stream's rate and size
# Grid publishers (map_server, premap_builder) are transient local, so a late page still
# gets the last grid. A transient-local subscription cannot match a volatile publisher.
GRID_QOS = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)
INFO_LEVEL = 20  # Log.INFO is a bytes constant on Foxy
LEVEL_NAMES = {10: "DEBUG", 20: "INFO", 30: "WARN", 40: "ERROR", 50: "FATAL"}
TARGET_CLASSES = {
    StandeeDetection.SAFE: "SAFE",
    StandeeDetection.INJURED: "INJURED",
    StandeeDetection.HOSTAGE: "HOSTAGE",
    StandeeDetection.THREAT: "THREAT",
}


def seconds(duration) -> float:
    return duration.sec + duration.nanosec / 1e9


def color_name(color: int) -> Optional[str]:
    return ZONE_NAMES.get(color)


def status_json(message: MissionStatus) -> Dict[str, Any]:
    state = STATE_NAMES[message.state] if message.state < len(STATE_NAMES) else "UNKNOWN"
    return {
        "run_id": message.run_id,
        "state": state,
        "phase": message.phase,
        "outcome": message.outcome or None,
        "elapsed": seconds(message.elapsed),
        "deadline": seconds(message.deadline),
        "start_zone": color_name(message.start_zone),
        "exit_color": color_name(message.exit_color),
        "observed_clues": [color_name(color) for color in message.observed_clues],
        "viewpoints_total": message.viewpoints_total,
        "viewpoints_attempted": message.viewpoints_attempted,
        "ready": {
            "zones": message.zones_configured,
            "pose": message.pose_ready,
            "navigation": message.navigation_ready,
            "travel_time": message.travel_time_ready,
        },
        "goal_outstanding": message.goal_outstanding,
        "mapping_ready": message.mapping_ready,
    }


def log_json(message: Log) -> Dict[str, Any]:
    return {
        "stamp": message.stamp.sec + message.stamp.nanosec / 1e9,
        "level": LEVEL_NAMES.get(message.level, str(message.level)),
        "text": message.msg,
    }


def targets_json(message: ReportedTargets) -> Dict[str, Any]:
    return {
        "run_id": message.run_id,
        "frame": message.header.frame_id,
        "targets": [
            {"x": target.x, "y": target.y, "class": TARGET_CLASSES.get(target.target_class, "UNKNOWN")}
            for target in message.targets
        ],
    }


def report_file_json(path: str) -> Dict[str, Any]:
    """The judges' answer file as the report node last wrote it: its text, lines and age."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        modified = os.path.getmtime(path)
    except FileNotFoundError:
        return {"path": path, "exists": False}
    text = data.decode("utf-8", errors="replace")
    return {
        "path": path, "exists": True, "modified": modified, "text": text,
        "lines": len([line for line in text.splitlines() if line.strip()]),
    }


def standee_json(message: StandeeDetection) -> Dict[str, Any]:
    stamp = message.header.stamp
    return {
        "kind": "standee",
        "class": TARGET_CLASSES.get(message.target_class, "UNKNOWN"),
        "frame": message.header.frame_id,
        "x": round(message.x, 3),
        "y": round(message.y, 3),
        "stamp": stamp.sec + stamp.nanosec * 1e-9,
    }


def clue_json(message: ExitClue) -> Dict[str, Any]:
    return {
        "kind": "clue",
        "color": ZONE_NAMES.get(message.color, "unknown"),
        "stamp": message.stamp.sec + message.stamp.nanosec * 1e-9,
    }


def start_pose_json(message: PoseStamped) -> Optional[Dict[str, Any]]:
    """The declared start, or None when the controller has none (empty frame_id)."""
    if not message.header.frame_id:
        return None
    return pose_json(message.header, message.pose, "mission/start_pose")


def zones_json(values: List[ParameterValue]) -> Optional[Dict[str, Dict[str, float]]]:
    """The four zones from the controller's `<colour>_zone_bounds` parameters, in ZONE_NAMES
    order, or None if any is missing or invalid."""
    zones = {}
    for name, value in zip(ZONE_NAMES.values(), values):
        bounds = list(value.double_array_value) if value.type == ParameterType.PARAMETER_DOUBLE_ARRAY else []
        if len(bounds) != 4 or not all(math.isfinite(b) for b in bounds):
            return None
        zone = ZoneBounds(*bounds)
        if not (zone.min_x < zone.max_x and zone.min_y < zone.max_y):
            return None
        zones[name] = zone._asdict()
    return zones if len(zones) == len(ZONE_NAMES) else None


def parse_declare_start(body: bytes) -> Tuple[str, float]:
    """The zone name and heading of a declare_start request body,
    {"zone": "red", "heading_deg": 90}. Raises ValueError with a message for the operator."""
    try:
        request = json.loads(body.decode() or "{}")
    except (UnicodeDecodeError, ValueError):
        raise ValueError("The request body is not JSON") from None
    if not isinstance(request, dict):
        raise ValueError("The request body must be a JSON object")
    zone, heading = request.get("zone", ""), request.get("heading_deg", 0)
    if not isinstance(zone, str):
        raise ValueError("zone must be a string")
    if isinstance(heading, bool) or not isinstance(heading, (int, float)) or not math.isfinite(heading):
        raise ValueError("heading_deg must be a finite number")
    return zone, float(heading)


def gamepad_json(message: Joy) -> Dict[str, Any]:
    return {
        "axes": [round(axis, 2) for axis in message.axes],
        "buttons": list(message.buttons),
    }


def button_changes(
    previous: Optional[List[int]], buttons: List[int], stamp: float
) -> List[Dict[str, Any]]:
    """Press and release events between two button snapshots. None for the first
    snapshot, so buttons held when the gamepad connects are not reported as presses."""
    if previous is None or len(previous) != len(buttons):
        return []
    return [
        {"stamp": stamp, "button": index, "pressed": bool(now)}
        for index, (before, now) in enumerate(zip(previous, buttons))
        if bool(before) != bool(now)
    ]


def drive_json(command: int) -> Dict[str, Any]:
    """car_control packs steering * 1000 + throttle; 97100 is the stop command."""
    return {"command": command, "steering": command // 1000, "throttle": command % 1000}


def logger_name(namespace: str, node_name: str) -> str:
    """The rosout logger name of node_name in namespace, e.g. mock_mission.mission_controller."""
    parts = [part for part in namespace.split("/") if part] + [node_name]
    return ".".join(parts)


def resolve_host(host: str) -> str:
    """`tailscale` means this machine's Tailscale IPv4 address. Refuse to fall back to all
    interfaces: the commands must not be reachable from the venue network."""
    if host != "tailscale":
        return host
    try:
        output = subprocess.run(
            ["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot get the Tailscale address: {error}") from error
    addresses = output.split()
    if not addresses:
        raise RuntimeError("Tailscale reported no IPv4 address. Is it connected?")
    return addresses[0]


class Hub:
    """Shared by the ROS and HTTP threads. Holds the latest value of each named channel
    (status, gamepad, drive) and the recent entries of each feed (log, gamepad_event).
    One sequence number orders every update, so a client asks for what is newer than
    the last number it saw. A slow client gets the newest value of each channel, not
    every intermediate one; feed entries are kept up to each feed's length."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.seq = 0
        self.latest: Dict[str, Tuple[int, str, Any]] = {}
        self.feeds: Dict[str, Deque[Tuple[int, Any]]] = {
            name: deque(maxlen=length) for name, length in FEED_LENGTHS.items()
        }
        self.closed = False

    def set(self, channel: str, value: Any, event: Optional[str] = None) -> None:
        """Replace the channel's value. `event` names the SSE event, the channel by default,
        so several channels (one per map topic) can share one event name."""
        with self.condition:
            self.seq += 1
            self.latest[channel] = (self.seq, event or channel, value)
            self.condition.notify_all()

    def get(self, channel: str) -> Any:
        with self.condition:
            entry = self.latest.get(channel)
            return None if entry is None else entry[2]

    def add(self, feed: str, entry: Any) -> None:
        with self.condition:
            self.seq += 1
            self.feeds[feed].append((self.seq, entry))
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def wait(self, seen: int, timeout: float) -> Tuple[List[Tuple[str, Any]], int]:
        """Block until something newer than `seen` arrives, or timeout. Returns the newer
        (event name, value) pairs, oldest first, and the sequence number now reached."""
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.seq != seen, timeout)
            updates = [
                (seq, event, value)
                for seq, event, value in self.latest.values()
                if seq > seen
            ]
            for feed, entries in self.feeds.items():
                updates.extend((seq, feed, entry) for seq, entry in entries if seq > seen)
            updates.sort(key=lambda update: update[0])
            return [(name, value) for _, name, value in updates], self.seq


class CommandRequest:
    def __init__(self, command: str, arguments: Optional[Tuple[str, float]] = None) -> None:
        self.command = command
        self.arguments = arguments  # (zone, heading_deg) for declare_start
        self.done = threading.Event()
        self.result: Tuple[int, Dict[str, Any]] = (
            HTTPStatus.GATEWAY_TIMEOUT,
            {"success": False, "message": "The mission controller did not answer in time"},
        )

    def finish(self, status: int, body: Dict[str, Any]) -> None:
        self.result = (status, body)
        self.done.set()


class MissionDashboard(Node):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("mission_dashboard", **kwargs)
        self.host = self.declare_parameter("host", "127.0.0.1").value
        self.port = self.declare_parameter("port", 8080).value
        self.allow_commands = self.declare_parameter("allow_commands", True).value
        controller_name = self.declare_parameter("controller_name", "mission_controller").value
        self.controller_logger = logger_name(self.get_namespace(), controller_name)
        # For debugging the gamepad path: car_control's input and its output to the Arduino.
        joy_topic = self.declare_parameter("joy_topic", "joy").value
        drive_topic = self.declare_parameter("drive_topic", "micro_ros_arduino_subscriber").value
        # CPU, GPU, RAM and temperatures of this machine. 0 turns the sampling off.
        machine_period = self.declare_parameter("machine_stats_period", 1.0).value
        gpu_load_path = self.declare_parameter("gpu_load_path", GPU_LOAD_PATH).value
        # Map view: occupancy grids, and poses drawn on the grid in the same frame.
        map_topics = self.declare_parameter("map_topics", ["/map", "mapping/premap_grid"]).value
        self.map_max_cells = self.declare_parameter("map_max_cells", 400).value
        map_period = self.declare_parameter("map_period", 1.0).value
        pose_topic = self.declare_parameter("pose_topic", "localization/pose").value
        odom_topic = self.declare_parameter("odom_topic", "/zed/zed_node/odom").value
        self.pose_period = self.declare_parameter("pose_period", 0.2).value
        # Camera: perception's annotated image by default ('' turns the stream off).
        camera_topic = self.declare_parameter("camera_topic", "perception/debug_image").value
        camera_fps = self.declare_parameter("camera_fps", 5.0).value
        self.camera_period = 1.0 / camera_fps if camera_fps > 0 else 0.0
        self.camera_max_width = self.declare_parameter("camera_max_width", 640).value
        self.camera_quality = self.declare_parameter("camera_quality", 70).value
        # The judges' answer file, as the report node writes it (its report_path).
        self.report_path = os.path.expanduser(
            self.declare_parameter("report_path", "~/sar_report/targets.csv").value
        )

        self.hub = Hub()
        self.buttons: Optional[List[int]] = None
        self.create_subscription(MissionStatus, "mission/status", self.on_status, STATUS_QOS)
        self.create_subscription(
            ReportedTargets, "perception/reported_targets", self.on_reported_targets, STATUS_QOS
        )
        self.create_subscription(
            Log, "/rosout", self.on_log, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        )
        self.create_subscription(Joy, joy_topic, self.on_joy, 10)
        self.create_subscription(Int32, drive_topic, self.on_drive, 10)
        if machine_period > 0:
            self.machine = MachineStats(gpu_load_path=gpu_load_path)
            self.create_timer(machine_period, self.on_machine_timer)
        self.pending_grids: Dict[str, OccupancyGrid] = {}
        self.pose_sent: Dict[str, float] = {}
        for topic in [topic for topic in map_topics if topic]:
            self.create_subscription(
                OccupancyGrid, topic, lambda message, topic=topic: self.on_grid(message, topic),
                GRID_QOS,
            )
        if map_topics and any(map_topics):
            self.create_timer(map_period, self.send_grids)
        if pose_topic:
            self.create_subscription(
                PoseWithCovarianceStamped, pose_topic,
                lambda message: self.on_pose(message.header, message.pose.pose, pose_topic),
                qos_profile_sensor_data,
            )
        if odom_topic:
            self.create_subscription(
                Odometry, odom_topic,
                lambda message: self.on_pose(message.header, message.pose.pose, odom_topic),
                qos_profile_sensor_data,
            )
        self.command_clients = {
            command: self.create_client(Trigger, f"mission/{command}") for command in COMMANDS
        }
        self.command_clients[WRITE_REPORT] = self.create_client(Trigger, "perception/write_report")
        # The controller's parameter services: zone bounds to draw, and the declared start.
        controller_node = f"{self.get_namespace().rstrip('/')}/{controller_name}"
        self.get_controller_parameters = self.create_client(GetParameters, f"{controller_node}/get_parameters")
        self.set_controller_parameters = self.create_client(
            SetParametersAtomically, f"{controller_node}/set_parameters_atomically"
        )
        self.zones_request = None
        self.create_subscription(PoseStamped, "mission/start_pose", self.on_start_pose, STATUS_QOS)
        self.camera = FrameStore()
        self.camera_topic = camera_topic
        self.camera_sent = 0.0
        self.camera_frames: Deque[float] = deque(maxlen=20)
        self.camera_info_sent = 0.0
        if camera_topic:
            self.create_subscription(Image, camera_topic, self.on_camera, qos_profile_sensor_data)
        self.create_subscription(
            StandeeDetection, "perception/standee_detections",
            lambda message: self.hub.add("detection", standee_json(message)), 10,
        )
        self.create_subscription(
            ExitClue, "perception/exit_clue", lambda message: self.hub.add("detection", clue_json(message)), 10
        )
        # Latched by the viewpoint planner (reliable, transient local), like the controller reads it.
        self.create_subscription(
            PoseArray, "exploration/viewpoints",
            lambda message: self.hub.set("viewpoints", viewpoints_json(message)), STATUS_QOS,
        )
        self.create_timer(ZONES_PERIOD_SECONDS, self.request_zones)
        self.request_zones()
        self.pending: "queue.Queue[CommandRequest]" = queue.Queue()
        self.wake = self.create_guard_condition(self.send_pending_commands)
        self.server: Optional[ThreadingHTTPServer] = None

    # ROS thread

    def on_status(self, message: MissionStatus) -> None:
        self.hub.set("status", status_json(message))

    def on_camera(self, message: Image) -> None:
        now = time.monotonic()
        if now - self.camera_sent < self.camera_period:
            return
        self.camera_sent = now
        try:
            jpeg, width, height = encode_jpeg(image_to_bgr(message), self.camera_max_width, self.camera_quality)
        except (ValueError, ImportError) as error:
            self.get_logger().warning(f"Camera frame dropped: {error}", throttle_duration_sec=10.0)
            return
        self.camera.put(jpeg)
        self.camera_frames.append(now)
        if now - self.camera_info_sent >= CAMERA_INFO_SECONDS:
            self.camera_info_sent = now
            span = self.camera_frames[-1] - self.camera_frames[0]
            fps = (len(self.camera_frames) - 1) / span if span > 0 else 0.0
            self.hub.set("camera", {
                "topic": self.camera_topic, "width": width, "height": height,
                "fps": round(fps, 1), "kib": round(len(jpeg) / 1024, 1),
            })

    def on_start_pose(self, message: PoseStamped) -> None:
        self.hub.set("start_pose", start_pose_json(message))

    def request_zones(self) -> None:
        """Read the zone bounds from the controller, so the map shows the zones it uses."""
        if self.zones_request is not None or not self.get_controller_parameters.service_is_ready():
            return
        request = GetParameters.Request(names=ZONE_PARAMETERS)
        self.zones_request = self.get_controller_parameters.call_async(request)
        self.zones_request.add_done_callback(self.on_zones)

    def on_zones(self, future) -> None:
        self.zones_request = None
        if future.exception() is not None or future.result() is None:
            return
        zones = zones_json(future.result().values)
        if zones is not None and zones != self.hub.get("zones"):
            self.hub.set("zones", zones)

    def on_reported_targets(self, message: ReportedTargets) -> None:
        self.hub.set("reported_targets", targets_json(message))

    def on_log(self, message: Log) -> None:
        if message.name == self.controller_logger and message.level >= INFO_LEVEL:
            self.hub.add("log", log_json(message))

    def on_joy(self, message: Joy) -> None:
        gamepad = gamepad_json(message)
        stamp = self.get_clock().now().nanoseconds / 1e9
        for change in button_changes(self.buttons, gamepad["buttons"], stamp):
            self.hub.add("gamepad_event", change)
        self.buttons = gamepad["buttons"]
        self.hub.set("gamepad", gamepad)

    def on_drive(self, message: Int32) -> None:
        self.hub.set("drive", drive_json(message.data))

    def on_machine_timer(self) -> None:
        try:
            self.hub.set("machine", self.machine.sample())
        except (OSError, ValueError, KeyError) as error:
            self.get_logger().warn(f"Cannot read machine stats: {error}", throttle_duration_sec=30.0)

    def on_grid(self, message: OccupancyGrid, topic: str) -> None:
        """Keep only the newest grid; send_grids packs it at most once per map_period."""
        first = topic not in self.pending_grids and self.hub.get(f"map {topic}") is None
        self.pending_grids[topic] = message
        if first:
            self.send_grids()

    def send_grids(self) -> None:
        while self.pending_grids:
            topic, message = self.pending_grids.popitem()
            try:
                self.hub.set(f"map {topic}", grid_json(message, topic, self.map_max_cells), "map")
            except ValueError as error:  # data does not match width x height
                self.get_logger().warn(
                    f"Bad occupancy grid on {topic}: {error}", throttle_duration_sec=30.0
                )

    def on_pose(self, header, pose, topic: str) -> None:
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self.pose_sent.get(topic, -math.inf) < self.pose_period:
            return
        self.pose_sent[topic] = now
        self.hub.set(f"pose {topic}", pose_json(header, pose, topic), "pose")

    def send_pending_commands(self) -> None:
        while True:
            try:
                request = self.pending.get_nowait()
            except queue.Empty:
                return
            if request.command == DECLARE_START:
                self.send_declare_start(request)
                continue
            client = self.command_clients[request.command]
            if not client.service_is_ready():
                who = "report node" if request.command == WRITE_REPORT else "mission controller"
                request.finish(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"success": False, "message": f"The {who} is not running"},
                )
                continue
            future = client.call_async(Trigger.Request())
            future.add_done_callback(lambda done, request=request: self.on_reply(done, request))

    def send_declare_start(self, request: CommandRequest) -> None:
        if not self.set_controller_parameters.service_is_ready():
            request.finish(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"success": False, "message": "The mission controller is not running"},
            )
            return
        zone, heading = request.arguments
        parameters = [
            Parameter(name="start_zone", value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value=zone)),
            Parameter(name="start_heading_deg", value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=heading)),
        ]
        future = self.set_controller_parameters.call_async(
            SetParametersAtomically.Request(parameters=parameters)
        )
        future.add_done_callback(lambda done: self.on_declare_reply(done, request))

    @staticmethod
    def on_declare_reply(future, request: CommandRequest) -> None:
        if future.exception() is not None or future.result() is None:
            request.finish(
                HTTPStatus.BAD_GATEWAY, {"success": False, "message": "The parameter call failed"}
            )
            return
        result = future.result().result
        if result.successful:
            # Foxy drops the reason of a successful set, so say what was asked for.
            zone, heading = request.arguments
            message = (
                f"Start declared: {zone} zone centre, heading {heading:.0f}°; localization reset"
                if zone else "Declared start cleared; the start zone follows the car's pose"
            )
        else:
            message = result.reason or "Refused"
        request.finish(HTTPStatus.OK, {"success": result.successful, "message": message})

    @staticmethod
    def on_reply(future, request: CommandRequest) -> None:
        if future.exception() is not None or future.result() is None:
            request.finish(
                HTTPStatus.BAD_GATEWAY, {"success": False, "message": "The service call failed"}
            )
        else:
            reply = future.result()
            request.finish(HTTPStatus.OK, {"success": reply.success, "message": reply.message})

    # HTTP threads

    def command(
        self, command: str, arguments: Optional[Tuple[str, float]] = None
    ) -> Tuple[int, Dict[str, Any]]:
        request = CommandRequest(command, arguments)
        self.pending.put(request)
        self.wake.trigger()
        request.done.wait(COMMAND_TIMEOUT_SECONDS)
        return request.result

    def serve(self) -> Tuple[str, int]:
        """Start the HTTP server on a background thread and return its address."""
        handler = type("Handler", (DashboardHandler,), {"dashboard": self})
        self.server = ThreadingHTTPServer((resolve_host(self.host), self.port), handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        host, port = self.server.server_address[:2]
        self.get_logger().info(f"Mission dashboard on http://{host}:{port}")
        return host, port

    def close(self) -> None:
        self.hub.close()
        self.camera.close()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class DashboardHandler(BaseHTTPRequestHandler):
    dashboard: MissionDashboard
    server_version = "MissionDashboard/1"

    def do_GET(self) -> None:
        if self.path == "/":
            self.send_bytes(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/status":
            hub = self.dashboard.hub
            status = hub.get("status")
            report = hub.get("reported_targets")
            self.send_json(
                HTTPStatus.OK,
                {
                    "status": status,
                    "reported_targets": report if status and report and report["run_id"] == status["run_id"] else None,
                    "gamepad": hub.get("gamepad"),
                    "drive": hub.get("drive"),
                    "machine": hub.get("machine"),
                    "zones": hub.get("zones"),
                    "start_pose": hub.get("start_pose"),
                    "viewpoints": hub.get("viewpoints"),
                    "camera": hub.get("camera"),
                    "commands": self.dashboard.allow_commands,
                },
            )
        elif self.path == "/events":
            self.stream()
        elif self.path.split("?")[0] == "/report.json":
            self.send_json(HTTPStatus.OK, report_file_json(self.dashboard.report_path))
        elif self.path.split("?")[0] == "/report.csv":
            report = report_file_json(self.dashboard.report_path)
            if not report["exists"]:
                self.send_json(HTTPStatus.NOT_FOUND, {"message": f"No report file at {report['path']} yet"})
            else:
                # The file's own bytes: what the judges read.
                with open(self.dashboard.report_path, "rb") as handle:
                    body = handle.read()
                name = os.path.basename(self.dashboard.report_path) or "targets.csv"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
        elif self.path == "/camera.jpg":
            frame = self.dashboard.camera.latest()
            if frame is None:
                self.send_json(HTTPStatus.NOT_FOUND, {"message": "No camera frame yet"})
            else:
                self.send_bytes(HTTPStatus.OK, frame, "image/jpeg")
        elif self.path.split("?")[0] == "/camera.mjpg":
            self.stream_camera()
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"message": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path == "/perception/write_report":
            command = WRITE_REPORT
        else:
            command = self.path[len("/mission/"):] if self.path.startswith("/mission/") else None
        if command not in COMMANDS and command not in (DECLARE_START, WRITE_REPORT):
            self.send_json(HTTPStatus.NOT_FOUND, {"success": False, "message": "Not found"})
        elif not self.dashboard.allow_commands:
            self.send_json(
                HTTPStatus.FORBIDDEN,
                {"success": False, "message": "Commands are disabled on this dashboard"},
            )
        elif self.headers.get(COMMAND_HEADER) != "1":
            self.send_json(
                HTTPStatus.FORBIDDEN, {"success": False, "message": f"Missing {COMMAND_HEADER}"}
            )
        elif command == DECLARE_START:
            try:
                arguments = parse_declare_start(body)
            except ValueError as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"success": False, "message": str(error)})
            else:
                self.send_json(*self.dashboard.command(command, arguments))
        else:
            self.send_json(*self.dashboard.command(command))

    def stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        hub = self.dashboard.hub
        self.send_event("config", {"commands": self.dashboard.allow_commands})
        seen = 0
        try:
            while not hub.closed:
                updates, seen = hub.wait(seen, STREAM_PING_SECONDS)
                for event, body in updates:
                    self.send_event(event, body)
                if not updates:
                    self.send_event("ping", {})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_camera(self) -> None:
        """MJPEG: each new frame as one part of a multipart/x-mixed-replace response."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        camera, seen = self.dashboard.camera, 0
        try:
            while not camera.closed and not self.dashboard.hub.closed:
                frame, seen = camera.wait(seen, STREAM_PING_SECONDS)
                if frame is None:
                    continue
                self.wfile.write(
                    f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n".encode()
                    + frame + b"\r\n"
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_event(self, event: str, body: Dict[str, Any]) -> None:
        self.wfile.write(f"event: {event}\ndata: {json.dumps(body)}\n\n".encode())
        self.wfile.flush()

    def send_json(self, status: int, body: Dict[str, Any]) -> None:
        self.send_bytes(status, json.dumps(body).encode(), "application/json")

    def send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        self.dashboard.get_logger().debug(f"{self.address_string()} {format % args}")


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MissionDashboard()
    try:
        node.serve()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as error:
        node.get_logger().fatal(f"Dashboard failed to start: {error}")
        raise SystemExit(1) from error
    finally:
        node.close()
        node.destroy_node()
        shutdown()

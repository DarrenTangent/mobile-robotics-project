"""Web dashboard for the Mission Controller.

Serves one page plus a Server-Sent Events stream of `mission/status` and the controller's
log lines. Optional POST endpoints call the `mission/start`, `mission/stop`, `mission/reset`,
`mission/premap_start` and `mission/premap_stop` services. HTTP runs on its own threads;
every ROS call happens on the executor thread.
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import rclpy
from first_responder_interfaces.msg import MissionStatus
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from .controller import STATUS_QOS, shutdown
from .state import STATE_NAMES
from .zones import ZONE_NAMES

PAGE = Path(__file__).with_name("web") / "index.html"
COMMANDS = ("start", "stop", "reset", "premap_start", "premap_stop")
COMMAND_HEADER = "X-Mission-Dashboard"  # forces a CORS preflight, which we never answer
COMMAND_TIMEOUT_SECONDS = 3.0
STREAM_PING_SECONDS = 1.0
LOG_LINES = 50
INFO_LEVEL = 20  # Log.INFO is a bytes constant on Foxy
LEVEL_NAMES = {10: "DEBUG", 20: "INFO", 30: "WARN", 40: "ERROR", 50: "FATAL"}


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
    """The latest status and recent log lines, shared by the ROS and HTTP threads."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.status: Optional[Dict[str, Any]] = None
        self.status_seq = 0
        self.logs: Deque[Tuple[int, Dict[str, Any]]] = deque(maxlen=LOG_LINES)
        self.log_seq = 0
        self.closed = False

    def set_status(self, status: Dict[str, Any]) -> None:
        with self.condition:
            self.status = status
            self.status_seq += 1
            self.condition.notify_all()

    def add_log(self, entry: Dict[str, Any]) -> None:
        with self.condition:
            self.log_seq += 1
            self.logs.append((self.log_seq, entry))
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def wait(self, status_seq: int, log_seq: int, timeout: float):
        """Block until something newer than the given sequence numbers arrives or timeout.
        Returns (status or None, new log entries, status_seq, log_seq)."""
        with self.condition:
            self.condition.wait_for(
                lambda: self.closed or self.status_seq != status_seq or self.log_seq != log_seq,
                timeout,
            )
            status = self.status if self.status_seq != status_seq else None
            logs = [entry for seq, entry in self.logs if seq > log_seq]
            return status, logs, self.status_seq, self.log_seq


class CommandRequest:
    def __init__(self, command: str) -> None:
        self.command = command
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

        self.hub = Hub()
        self.create_subscription(MissionStatus, "mission/status", self.on_status, STATUS_QOS)
        self.create_subscription(
            Log, "/rosout", self.on_log, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        )
        self.command_clients = {
            command: self.create_client(Trigger, f"mission/{command}") for command in COMMANDS
        }
        self.pending: "queue.Queue[CommandRequest]" = queue.Queue()
        self.wake = self.create_guard_condition(self.send_pending_commands)
        self.server: Optional[ThreadingHTTPServer] = None

    # ROS thread

    def on_status(self, message: MissionStatus) -> None:
        self.hub.set_status(status_json(message))

    def on_log(self, message: Log) -> None:
        if message.name == self.controller_logger and message.level >= INFO_LEVEL:
            self.hub.add_log(log_json(message))

    def send_pending_commands(self) -> None:
        while True:
            try:
                request = self.pending.get_nowait()
            except queue.Empty:
                return
            client = self.command_clients[request.command]
            if not client.service_is_ready():
                request.finish(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"success": False, "message": "The mission controller is not running"},
                )
                continue
            future = client.call_async(Trigger.Request())
            future.add_done_callback(lambda done, request=request: self.on_reply(done, request))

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

    def command(self, command: str) -> Tuple[int, Dict[str, Any]]:
        request = CommandRequest(command)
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
            with hub.condition:
                status = hub.status
            self.send_json(HTTPStatus.OK, {"status": status, "commands": self.dashboard.allow_commands})
        elif self.path == "/events":
            self.stream()
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"message": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        command = self.path[len("/mission/"):] if self.path.startswith("/mission/") else None
        if command not in COMMANDS:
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
        else:
            self.send_json(*self.dashboard.command(command))

    def stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        hub = self.dashboard.hub
        self.send_event("config", {"commands": self.dashboard.allow_commands})
        status_seq = log_seq = 0
        try:
            while not hub.closed:
                status, logs, status_seq, log_seq = hub.wait(
                    status_seq, log_seq, STREAM_PING_SECONDS
                )
                if status is not None:
                    self.send_event("status", status)
                for entry in logs:
                    self.send_event("log", entry)
                if status is None and not logs:
                    self.send_event("ping", {})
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

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from types import SimpleNamespace

import pytest
import rclpy
from first_responder_interfaces.msg import ExitClue, MissionStatus
from rcl_interfaces.msg import Log
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger

from mission_control import dashboard as dashboard_module
from mission_control.controller import STATUS_QOS
from mission_control.dashboard import (
    Hub, MissionDashboard, logger_name, resolve_host, status_json,
)


def mission_status(**fields):
    message = MissionStatus(
        run_id=3,
        state=MissionStatus.RUNNING,
        phase="Navigating(exit)",
        start_zone=ExitClue.RED,
        exit_color=ExitClue.BLUE,
        observed_clues=[ExitClue.RED, ExitClue.BLUE],
        viewpoints_total=5,
        viewpoints_attempted=2,
        zones_configured=True,
        pose_ready=True,
        navigation_ready=True,
        travel_time_ready=False,
        goal_outstanding=True,
    )
    message.elapsed.sec, message.elapsed.nanosec = 252, 500_000_000
    message.deadline.sec = 600
    for name, value in fields.items():
        setattr(message, name, value)
    return message


def test_status_json_names_states_and_zones():
    assert status_json(mission_status()) == {
        "run_id": 3,
        "state": "RUNNING",
        "phase": "Navigating(exit)",
        "outcome": None,
        "elapsed": 252.5,
        "deadline": 600.0,
        "start_zone": "red",
        "exit_color": "blue",
        "observed_clues": ["red", "blue"],
        "viewpoints_total": 5,
        "viewpoints_attempted": 2,
        "ready": {"zones": True, "pose": True, "navigation": True, "travel_time": False},
        "goal_outstanding": True,
        "mapping_ready": False,
    }


def test_status_json_unknown_values():
    status = status_json(
        mission_status(
            state=MissionStatus.FINISHED,
            outcome="deadline_reached",
            start_zone=ExitClue.UNKNOWN,
            exit_color=ExitClue.UNKNOWN,
            observed_clues=[],
        )
    )
    assert status["state"] == "FINISHED"
    assert status["outcome"] == "deadline_reached"
    assert (status["start_zone"], status["exit_color"], status["observed_clues"]) == (
        None, None, []
    )
    assert status_json(mission_status(state=200))["state"] == "UNKNOWN"
    assert status_json(mission_status(state=MissionStatus.PREMAPPING))["state"] == "PREMAPPING"


@pytest.mark.parametrize(
    ("namespace", "expected"),
    [
        ("/", "mission_controller"),
        ("/mock_mission", "mock_mission.mission_controller"),
        ("/robot/sub", "robot.sub.mission_controller"),
    ],
)
def test_logger_name(namespace, expected):
    assert logger_name(namespace, "mission_controller") == expected


def test_explicit_host_is_used_as_is():
    assert resolve_host("127.0.0.1") == "127.0.0.1"


def test_tailscale_host_uses_the_first_ipv4(monkeypatch):
    def run(command, **kwargs):
        assert command == ["tailscale", "ip", "-4"]
        return SimpleNamespace(stdout="100.121.53.49\n")

    monkeypatch.setattr(dashboard_module.subprocess, "run", run)
    assert resolve_host("tailscale") == "100.121.53.49"


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("tailscale"),
        subprocess.CalledProcessError(1, "tailscale"),
        None,  # connected but no address
    ],
)
def test_tailscale_failure_refuses_to_serve(monkeypatch, failure):
    def run(command, **kwargs):
        if failure is not None:
            raise failure
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(dashboard_module.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        resolve_host("tailscale")


def test_hub_returns_only_what_is_new():
    hub = Hub()
    status, logs, status_seq, log_seq = hub.wait(0, 0, timeout=0.01)
    assert (status, logs, status_seq, log_seq) == (None, [], 0, 0)
    hub.set_status({"state": "READY"})
    hub.add_log({"text": "one"})
    status, logs, status_seq, log_seq = hub.wait(0, 0, timeout=0.01)
    assert status == {"state": "READY"} and logs == [{"text": "one"}]
    hub.add_log({"text": "two"})
    status, logs, _, _ = hub.wait(status_seq, log_seq, timeout=0.01)
    assert status is None and logs == [{"text": "two"}]


def test_hub_wakes_waiters():
    hub = Hub()
    threading.Timer(0.05, hub.set_status, args=({"state": "RUNNING"},)).start()
    started = time.monotonic()
    status, _, _, _ = hub.wait(0, 0, timeout=5)
    assert status == {"state": "RUNNING"}
    assert time.monotonic() - started < 2


# HTTP against stand-in ROS nodes


class StandIn(Node):
    """Publishes mission/status and rosout lines, and answers the Trigger services."""

    def __init__(self, **kwargs):
        super().__init__("stand_in", **kwargs)
        self.status = self.create_publisher(MissionStatus, "mission/status", STATUS_QOS)
        self.rosout = self.create_publisher(Log, "/rosout", 10)
        self.requests = []
        self.create_service(Trigger, "mission/start", self.on_start)

    def on_start(self, request, response):
        self.requests.append("start")
        response.success, response.message = True, "Run 3 started in the red zone"
        return response


@pytest.fixture
def served(monkeypatch, request):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "179")
    allow_commands = getattr(request, "param", True)
    context = Context()
    rclpy.init(context=context)
    namespace = f"/dashboard_test_{uuid.uuid4().hex}"
    stand_in = StandIn(context=context, namespace=namespace)
    dashboard = MissionDashboard(
        context=context,
        namespace=namespace,
        parameter_overrides=[
            Parameter("host", value="127.0.0.1"),
            Parameter("port", value=0),
            Parameter("allow_commands", value=allow_commands),
            Parameter("controller_name", value="stand_in"),
        ],
    )
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(stand_in)
    executor.add_node(dashboard)
    spinning = threading.Thread(target=executor.spin, daemon=True)
    spinning.start()
    host, port = dashboard.serve()
    try:
        yield SimpleNamespace(
            url=f"http://{host}:{port}", stand_in=stand_in, dashboard=dashboard,
            namespace=namespace,
        )
    finally:
        dashboard.close()
        executor.shutdown()
        spinning.join(timeout=5)
        dashboard.destroy_node()
        stand_in.destroy_node()
        rclpy.shutdown(context=context)


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.headers, response.read()


def post(url, headers=None):
    request = urllib.request.Request(url, method="POST", data=b"", headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def wait_for(condition, description, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"Timed out waiting for {description}")
        time.sleep(0.02)


def read_events(url, count):
    """The first `count` (event, data) pairs from the SSE stream, skipping pings."""
    events = []
    with urllib.request.urlopen(f"{url}/events", timeout=5) as stream:
        event = None
        for raw in stream:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: ") and event != "ping":
                events.append((event, json.loads(line[len("data: "):])))
                if len(events) == count:
                    return events
    return events


def controller_log(served, text, level=20, name=None):
    message = Log(level=level, msg=text, name=name or logger_name(served.namespace, "stand_in"))
    message.stamp.sec = 1_700_000_000
    served.stand_in.rosout.publish(message)


def test_page_is_served_without_external_resources(served):
    status, headers, body = get(served.url + "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    page = body.decode()
    assert "<title>Mission dashboard</title>" in page
    assert "http://" not in page and "https://" not in page


def test_status_snapshot_and_stream(served):
    served.stand_in.status.publish(mission_status())
    wait_for(lambda: served.dashboard.hub.status is not None, "the status")
    _, _, body = get(served.url + "/status")
    snapshot = json.loads(body)
    assert snapshot["commands"] is True
    assert snapshot["status"]["state"] == "RUNNING"

    controller_log(served, "Sending exit goal")
    controller_log(served, "debug detail", level=10)
    controller_log(served, "someone else", name="other_node")
    wait_for(lambda: served.dashboard.hub.log_seq == 1, "the log line")

    events = read_events(served.url, 3)
    assert events[0] == ("config", {"commands": True})
    assert events[1][0] == "status" and events[1][1]["exit_color"] == "blue"
    assert events[2] == ("log", {"stamp": 1_700_000_000.0, "level": "INFO", "text": "Sending exit goal"})


def test_command_calls_the_service(served):
    status, body = post(served.url + "/mission/start", {"X-Mission-Dashboard": "1"})
    assert status == 200
    assert body == {"success": True, "message": "Run 3 started in the red zone"}
    assert served.stand_in.requests == ["start"]


def test_command_without_the_header_is_refused(served):
    status, body = post(served.url + "/mission/start")
    assert status == 403
    assert served.stand_in.requests == []


def test_command_without_a_controller_is_unavailable(served):
    status, body = post(served.url + "/mission/stop", {"X-Mission-Dashboard": "1"})
    assert status == 503
    assert body["success"] is False


def test_unknown_paths(served):
    assert post(served.url + "/mission/launch", {"X-Mission-Dashboard": "1"})[0] == 404
    with pytest.raises(urllib.error.HTTPError) as error:
        get(served.url + "/missing")
    assert error.value.code == 404


@pytest.mark.parametrize("served", [False], indirect=True)
def test_commands_can_be_disabled(served):
    status, body = post(served.url + "/mission/start", {"X-Mission-Dashboard": "1"})
    assert status == 403
    assert served.stand_in.requests == []
    assert read_events(served.url, 1) == [("config", {"commands": False})]

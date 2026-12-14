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
from first_responder_interfaces.msg import ExitClue, MissionStatus, ReportedTarget, ReportedTargets, StandeeDetection
from rcl_interfaces.msg import Log
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Joy
from std_msgs.msg import Int32
from std_srvs.srv import Trigger

from mission_control import dashboard as dashboard_module
from mission_control.controller import STATUS_QOS
from mission_control.dashboard import GRID_QOS
from mission_control.dashboard import (
    Hub, MissionDashboard, button_changes, drive_json, gamepad_json, logger_name, resolve_host,
    status_json,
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


def test_hub_returns_only_what_is_new_in_order():
    hub = Hub()
    assert hub.wait(0, timeout=0.01) == ([], 0)
    hub.set("status", {"state": "READY"})
    hub.add("log", {"text": "one"})
    updates, seen = hub.wait(0, timeout=0.01)
    assert updates == [("status", {"state": "READY"}), ("log", {"text": "one"})]
    hub.add("log", {"text": "two"})
    assert hub.wait(seen, timeout=0.01) == ([("log", {"text": "two"})], 3)


def test_hub_sends_only_the_newest_value_of_a_channel():
    hub = Hub()
    for x in range(5):
        hub.set("gamepad", {"x": x})
    hub.add("gamepad_event", {"button": 1})
    updates, _ = hub.wait(0, timeout=0.01)
    assert updates == [("gamepad", {"x": 4}), ("gamepad_event", {"button": 1})]
    assert hub.get("gamepad") == {"x": 4}
    assert hub.get("drive") is None


def test_hub_channels_can_share_an_event_name():
    hub = Hub()
    hub.set("map /map", {"topic": "/map"}, "map")
    hub.set("map premap", {"topic": "premap"}, "map")
    hub.set("map /map", {"topic": "/map", "v": 2}, "map")
    updates, _ = hub.wait(0, timeout=0.01)
    assert updates == [("map", {"topic": "premap"}), ("map", {"topic": "/map", "v": 2})]
    assert hub.get("map premap") == {"topic": "premap"}


def test_hub_feeds_keep_their_length():
    hub = Hub()
    for index in range(30):
        hub.add("gamepad_event", index)
    updates, _ = hub.wait(0, timeout=0.01)
    assert [value for _, value in updates] == list(range(10, 30))


def test_hub_wakes_waiters():
    hub = Hub()
    threading.Timer(0.05, hub.set, args=("status", {"state": "RUNNING"})).start()
    started = time.monotonic()
    updates, _ = hub.wait(0, timeout=5)
    assert updates == [("status", {"state": "RUNNING"})]
    assert time.monotonic() - started < 2


def test_gamepad_json_rounds_axes():
    message = Joy(axes=[0.123456, -1.0], buttons=[0, 1])
    assert gamepad_json(message) == {"axes": [0.12, -1.0], "buttons": [0, 1]}


def test_button_changes_reports_presses_and_releases():
    assert button_changes([0, 0, 1], [0, 1, 0], 5.0) == [
        {"stamp": 5.0, "button": 1, "pressed": True},
        {"stamp": 5.0, "button": 2, "pressed": False},
    ]
    assert button_changes([0, 1], [0, 1], 5.0) == []


def test_buttons_held_when_the_gamepad_connects_are_not_presses():
    assert button_changes(None, [1, 1], 5.0) == []
    assert button_changes([0], [1, 1], 5.0) == [], "a different layout is a reconnect"


def test_drive_json_unpacks_the_arduino_command():
    assert drive_json(97115) == {"command": 97115, "steering": 97, "throttle": 115}
    assert drive_json(127100) == {"command": 127100, "steering": 127, "throttle": 100}


# HTTP against stand-in ROS nodes


class StandIn(Node):
    """Publishes mission/status, rosout lines, the gamepad and the driver's command, and
    answers the Trigger services."""

    def __init__(self, **kwargs):
        super().__init__("stand_in", **kwargs)
        self.status = self.create_publisher(MissionStatus, "mission/status", STATUS_QOS)
        self.targets = self.create_publisher(ReportedTargets, "perception/reported_targets", STATUS_QOS)
        self.rosout = self.create_publisher(Log, "/rosout", 10)
        self.joy = self.create_publisher(Joy, "joy", 10)
        self.drive = self.create_publisher(Int32, "micro_ros_arduino_subscriber", 10)
        self.grid = self.create_publisher(OccupancyGrid, "mapping/premap_grid", GRID_QOS)
        self.odom = self.create_publisher(Odometry, "odom_test", 10)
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
    options = getattr(request, "param", {})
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
            Parameter("allow_commands", value=options.get("allow_commands", True)),
            Parameter("controller_name", value="stand_in"),
            # Off unless a test asks: the timer would add hub updates the ordering tests count.
            Parameter("machine_stats_period", value=options.get("machine_stats_period", 0.0)),
            Parameter("map_topics", value=["mapping/premap_grid"]),
            Parameter("map_period", value=0.05),
            Parameter("odom_topic", value="odom_test"),
            Parameter("pose_period", value=0.0),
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
    assert "<title>First Responder Mission Control</title>" in page
    assert "<h1>First Responder Mission Control</h1>" in page
    assert "http://" not in page and "https://" not in page


def test_status_snapshot_and_stream(served):
    served.stand_in.status.publish(mission_status())
    wait_for(lambda: served.dashboard.hub.get("status") is not None, "the status")
    _, _, body = get(served.url + "/status")
    snapshot = json.loads(body)
    assert snapshot["commands"] is True
    assert snapshot["status"]["state"] == "RUNNING"
    assert snapshot["gamepad"] is None and snapshot["drive"] is None

    controller_log(served, "Sending exit goal")
    controller_log(served, "debug detail", level=10)
    controller_log(served, "someone else", name="other_node")
    wait_for(lambda: served.dashboard.hub.seq == 2, "the log line")

    events = read_events(served.url, 3)
    assert events[0] == ("config", {"commands": True})
    assert events[1][0] == "status" and events[1][1]["exit_color"] == "blue"
    assert events[2] == ("log", {"stamp": 1_700_000_000.0, "level": "INFO", "text": "Sending exit goal"})


def test_reported_targets_are_streamed_and_status_excludes_the_previous_run(served):
    report = ReportedTargets(run_id=3, targets=[
        ReportedTarget(x=1.0, y=2.0, target_class=StandeeDetection.HOSTAGE)
    ])
    report.header.frame_id = "map"
    served.stand_in.targets.publish(report)
    served.stand_in.status.publish(mission_status())
    hub = served.dashboard.hub
    wait_for(lambda: hub.get("reported_targets") and hub.get("status"), "target report and mission status")

    expected = {"run_id": 3, "frame": "map", "targets": [{"x": 1.0, "y": 2.0, "class": "HOSTAGE"}]}
    assert json.loads(get(served.url + "/status")[2])["reported_targets"] == expected
    assert dict(read_events(served.url, 3))["reported_targets"] == expected

    served.stand_in.status.publish(mission_status(run_id=4, state=MissionStatus.READY))
    wait_for(lambda: hub.get("status")["run_id"] == 4, "the new run")
    assert json.loads(get(served.url + "/status")[2])["reported_targets"] is None


def test_gamepad_and_driver_output_are_streamed(served):
    stand_in, hub = served.stand_in, served.dashboard.hub
    released = Joy(axes=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], buttons=[0, 0, 0])
    pressed = Joy(axes=[0.0, 1.0, 0.0, 0.0, 0.0, 1.0], buttons=[0, 1, 0])
    stand_in.joy.publish(released)
    wait_for(lambda: hub.get("gamepad") is not None, "the first gamepad message")
    stand_in.joy.publish(pressed)
    wait_for(lambda: hub.get("gamepad")["buttons"] == [0, 1, 0], "the button press")
    stand_in.drive.publish(Int32(data=97115))
    wait_for(lambda: hub.get("drive") is not None, "the driver command")

    _, _, body = get(served.url + "/status")
    snapshot = json.loads(body)
    assert snapshot["gamepad"] == {"axes": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "buttons": [0, 1, 0]}
    assert snapshot["drive"] == {"command": 97115, "steering": 97, "throttle": 115}

    events = dict(read_events(served.url, 4))
    assert events["gamepad_event"]["button"] == 1 and events["gamepad_event"]["pressed"]
    assert events["gamepad"]["buttons"] == [0, 1, 0]
    assert events["drive"]["throttle"] == 115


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


@pytest.mark.parametrize("served", [{"allow_commands": False}], indirect=True)
def test_commands_can_be_disabled(served):
    status, body = post(served.url + "/mission/start", {"X-Mission-Dashboard": "1"})
    assert status == 403
    assert served.stand_in.requests == []
    assert read_events(served.url, 1) == [("config", {"commands": False})]


@pytest.mark.parametrize("served", [{"machine_stats_period": 0.05}], indirect=True)
def test_machine_stats_are_streamed(served):
    wait_for(lambda: served.dashboard.hub.get("machine") is not None, "machine stats")
    _, _, body = get(served.url + "/status")
    machine = json.loads(body)["machine"]
    assert machine["ram_total_mib"] > 0
    assert 0 <= machine["ram_used_mib"] <= machine["ram_total_mib"]
    assert len(machine["cpu_cores"]) >= 1
    events = dict(read_events(served.url, 2))
    assert set(events["machine"]) >= {"cpu_percent", "gpu_percent", "temperatures"}


def test_machine_stats_are_off_when_the_period_is_zero(served):
    time.sleep(0.2)
    assert served.dashboard.hub.get("machine") is None


def test_grid_and_pose_are_streamed(served):
    stand_in, hub = served.stand_in, served.dashboard.hub
    grid = OccupancyGrid()
    grid.header.frame_id = "odom"
    grid.info.width, grid.info.height, grid.info.resolution = 2, 2, 0.05
    grid.info.origin.orientation.w = 1.0
    grid.data = [-1, 0, 100, 0]
    stand_in.grid.publish(grid)
    wait_for(lambda: hub.get("map mapping/premap_grid") is not None, "the grid")
    odom = Odometry()
    odom.header.frame_id = "odom"
    odom.pose.pose.position.x = 0.5
    odom.pose.pose.orientation.w = 1.0
    wait_for(lambda: stand_in.odom.publish(odom) or hub.get("pose odom_test") is not None, "the pose")

    events = [event for event in read_events(served.url, 3)]
    by_name = {name: body for name, body in events}
    assert by_name["map"]["topic"] == "mapping/premap_grid"
    assert by_name["map"]["counts"] == {"occupied": 1, "free": 2, "unknown": 1}
    assert by_name["pose"] == {"topic": "odom_test", "frame": "odom", "x": 0.5, "y": 0.0, "yaw": 0.0}


def double_array(values):
    from rcl_interfaces.msg import ParameterType, ParameterValue
    return ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=values)


def test_zones_json_reads_the_four_zone_parameters_in_order():
    from mission_control.dashboard import zones_json
    zones = zones_json([double_array([0.0, 0.0, 1.5, 1.5]), double_array([4.88, 8.22, 6.38, 9.72]),
                        double_array([0.0, 8.22, 1.5, 9.72]), double_array([4.88, 0.0, 6.38, 1.5])])
    assert list(zones) == ["red", "blue", "green", "yellow"]
    assert zones["blue"] == {"min_x": 4.88, "min_y": 8.22, "max_x": 6.38, "max_y": 9.72}


def test_zones_json_needs_all_four_valid_zones():
    from rcl_interfaces.msg import ParameterValue
    from mission_control.dashboard import zones_json
    good = double_array([0.0, 0.0, 1.5, 1.5])
    assert zones_json([good, good, good, ParameterValue()]) is None              # not set
    assert zones_json([good, good, good, double_array([1.0, 1.0, 0.0, 0.0])]) is None  # empty box
    assert zones_json([good, good, good, double_array([float("nan")] * 4)]) is None


def test_start_pose_json_empty_frame_means_no_declared_start():
    from geometry_msgs.msg import PoseStamped
    from mission_control.dashboard import start_pose_json
    from mission_control.zones import map_pose
    assert start_pose_json(PoseStamped()) is None
    pose = map_pose(0.75, 0.75, 1.0)
    assert start_pose_json(pose) == {
        "topic": "mission/start_pose", "frame": "map", "x": 0.75, "y": 0.75, "yaw": 1.0}


@pytest.mark.parametrize("body, expected", [
    (b'{"zone": "red", "heading_deg": 90}', ("red", 90.0)),
    (b'{"zone": "", "heading_deg": 0}', ("", 0.0)),
    (b'{}', ("", 0.0)),
])
def test_parse_declare_start(body, expected):
    from mission_control.dashboard import parse_declare_start
    assert parse_declare_start(body) == expected


@pytest.mark.parametrize("body, message", [
    (b"not json", "The request body is not JSON"),
    (b"[1]", "The request body must be a JSON object"),
    (b'{"zone": 3}', "zone must be a string"),
    (b'{"zone": "red", "heading_deg": "north"}', "heading_deg must be a finite number"),
    (b'{"zone": "red", "heading_deg": true}', "heading_deg must be a finite number"),
])
def test_parse_declare_start_refuses_bad_bodies(body, message):
    from mission_control.dashboard import parse_declare_start
    with pytest.raises(ValueError, match=message):
        parse_declare_start(body)


def test_viewpoints_json_keeps_planning_order_and_heading():
    from geometry_msgs.msg import PoseArray
    from mission_control.map_view import viewpoints_json
    from mission_control.zones import map_pose
    message = PoseArray()
    message.header.frame_id = "map"
    message.poses = [map_pose(1.0, 2.0, 0.0).pose, map_pose(3.25, 4.5, 1.5708).pose]
    assert viewpoints_json(message) == {"frame": "map", "points": [
        {"x": 1.0, "y": 2.0, "yaw": 0.0}, {"x": 3.25, "y": 4.5, "yaw": 1.5708}]}


def test_detection_json():
    from first_responder_interfaces.msg import ExitClue, StandeeDetection
    from mission_control.dashboard import clue_json, standee_json
    standee = StandeeDetection(x=1.23456, y=2.0, target_class=StandeeDetection.HOSTAGE)
    standee.header.frame_id = "map"
    standee.header.stamp.sec, standee.header.stamp.nanosec = 10, 500000000
    assert standee_json(standee) == {
        "kind": "standee", "class": "HOSTAGE", "frame": "map", "x": 1.235, "y": 2.0, "stamp": 10.5}
    clue = ExitClue(color=ExitClue.GREEN)
    assert clue_json(clue) == {"kind": "clue", "color": "green", "stamp": 0.0}


ANSWER = "INJURED, 24, 37\nHOSTAGE, 130, 248\n"


def test_report_csv_downloads_the_file_as_written(served, tmp_path):
    path = tmp_path / "targets.csv"
    path.write_text(ANSWER)
    served.dashboard.report_path = str(path)
    status, headers, body = get(served.url + "/report.csv")
    assert status == 200
    assert body == ANSWER.encode()
    assert headers["Content-Type"].startswith("text/csv")
    assert headers["Content-Disposition"] == 'attachment; filename="targets.csv"'
    status, _, body = get(served.url + "/report.json")
    report = json.loads(body)
    assert (report["exists"], report["lines"], report["text"]) == (True, 2, ANSWER)


def test_report_csv_without_a_file_is_not_found(served, tmp_path):
    served.dashboard.report_path = str(tmp_path / "missing.csv")
    with pytest.raises(urllib.error.HTTPError) as error:
        get(served.url + "/report.csv")
    assert error.value.code == 404
    assert json.loads(get(served.url + "/report.json")[2]) == {"path": str(tmp_path / "missing.csv"), "exists": False}


def test_write_report_without_a_report_node_is_unavailable(served):
    status, body = post(served.url + "/perception/write_report", {"X-Mission-Dashboard": "1"})
    assert (status, body) == (503, {"success": False, "message": "The report node is not running"})

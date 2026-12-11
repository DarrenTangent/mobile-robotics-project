from __future__ import annotations

from math import atan2, cos, degrees, hypot, isfinite, pi, sin
from time import monotonic
from typing import Any, List, Optional, Tuple

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from first_responder_interfaces.msg import ExitClue, MissionStatus, ReportedTargets, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import SetParametersResult
from rclpy.task import Future
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from .scoring import ExitPolicy, Report, SearchLeg, best_search_leg, flat_target_gain
from .state import (
    FINISHED, PREMAPPING, READY, RUNNING, STATE_NAMES, STOPPED, STOPPING, Detour, Done,
    Dwelling, Estimating, Kind, Navigating, Outcome, Phase, Premapping, Requests, Stopped,
    Stopping, WaitingForStart, describe, lifecycle_state,
)
from .zones import ZONE_NAMES, footprint_inside, load_zones, map_pose, parse_start, zone_containing

TICK_SECONDS = 0.05
STATUS_SECONDS = 0.5  # heartbeat, so a silent controller is distinguishable from a quiet one
# Standard deviations sent with the declared start on initialpose: the car is placed by hand.
START_XY_STD = 0.1   # m
START_YAW_STD = 0.1  # rad
START_PARAMETERS = ("start_zone", "start_heading_deg")
ESTIMATE_TIMEOUT_SECONDS = 1.0
RETRY_SECONDS = 0.25  # back-off after a round of estimates finds no usable goal
# Heuristic pre-filter (2026-12-11, the Jetson was CPU-saturated): only the nearest viewpoints get
# a travel-time estimate, each of which runs a path search in navigation's cost service.
TURN_WEIGHT_M = 0.5  # metres of straight line one radian of turning is worth (about the turning radius)
PREMAP_START_TIMEOUT_SECONDS = 5.0
PREMAP_STOP_TIMEOUT_SECONDS = 30.0  # mapping saves the recorded grid before answering
GOAL_STATUS_NAMES = {
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_CANCELED: "canceled",
    GoalStatus.STATUS_ABORTED: "aborted",
}
STATUS_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def travel_seconds(future: Future) -> Optional[float]:
    """The estimated travel time, or None if the estimate is missing or unusable."""
    if not future.done() or future.cancelled() or future.exception() is not None:
        return None
    estimate = future.result()
    seconds = estimate.travel_time.sec + estimate.travel_time.nanosec / 1e9
    return seconds if estimate.status == EstimateTravelTime.Response.OK and seconds >= 0 else None


def fastest(requests: Requests) -> Optional[Tuple[float, PoseStamped]]:
    """(seconds, goal) of the quickest usable estimate; the first wins a tie."""
    reachable = [
        (seconds, goal)
        for goal, future in requests
        if (seconds := travel_seconds(future)) is not None
    ]
    return min(reachable, key=lambda candidate: candidate[0]) if reachable else None


def pose_yaw(pose: PoseStamped) -> float:
    q = pose.pose.orientation
    return atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def nearest_goals(start: PoseStamped, goals: List[PoseStamped], limit: int) -> List[PoseStamped]:
    """The ``limit`` goals cheapest to reach by a straight-line heuristic: distance plus
    TURN_WEIGHT_M per radian the car must turn to face the goal. limit <= 0 keeps them all."""
    if limit <= 0 or len(goals) <= limit:
        return list(goals)
    x0, y0, yaw0 = start.pose.position.x, start.pose.position.y, pose_yaw(start)

    def cost(goal: PoseStamped) -> float:
        dx, dy = goal.pose.position.x - x0, goal.pose.position.y - y0
        turn = abs((atan2(dy, dx) - yaw0 + pi) % (2.0 * pi) - pi) if dx or dy else 0.0
        return hypot(dx, dy) + TURN_WEIGHT_M * turn

    return sorted(goals, key=cost)[:limit]


def xy(pose: PoseStamped) -> str:
    return f"({pose.pose.position.x:.2f}, {pose.pose.position.y:.2f})"


def to_duration(seconds: float) -> Duration:
    nanoseconds = round(max(seconds, 0.0) * 1e9)
    return Duration(sec=nanoseconds // 10**9, nanosec=nanoseconds % 10**9)


def load_exit_policy(node: Node) -> ExitPolicy:
    default = ExitPolicy()
    deadline = node.declare_parameter("deadline_seconds", default.deadline).value
    probability = node.declare_parameter(
        "min_arrival_probability", default.min_arrival_probability
    ).value
    ratios = node.declare_parameter("drive_time_ratios", list(default.drive_time_ratios)).value
    if (
        isfinite(deadline)
        and deadline > 0
        and 0 <= probability <= 1
        and ratios
        and all(ratio > 0 for ratio in ratios)
    ):
        return ExitPolicy(deadline, probability, tuple(ratios))
    node.get_logger().warning("Invalid exit policy parameters; using the defaults.")
    return default


class MissionController(Node):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("mission_controller", **kwargs)
        self.zone_bounds, self.exit_goals = load_zones(self)
        self.scan_seconds = self.declare_parameter("scan_seconds", 0.5).value
        # Travel times are estimated only for this many viewpoints per round, the nearest by a
        # straight-line heuristic (nearest_goals); 0 estimates them all.
        self.max_estimated_viewpoints = int(
            self.declare_parameter("max_estimated_viewpoints", 10).value
        )
        self.pose_timeout = self.declare_parameter("pose_timeout_seconds", 1.0).value
        # On the real car the start must be declared: localization only knows where the car
        # started from the declaration, so a zone inferred from its pose can be wrong.
        # Simulations, whose pose is true, turn this off.
        self.require_declared_start = self.declare_parameter("require_declared_start", True).value
        self.exit_policy = load_exit_policy(self)
        # Expected chance a found standee scores its class and its position points; the
        # flat search gain multiplies the unfound standees by this report's value.
        self.likely_report = Report(
            self.declare_parameter("report_class_probability", 0.5).value,
            self.declare_parameter("report_position_probability", 0.5).value,
        )
        # Detections closer than this to a known standee count as the same standee.
        self.standee_match_radius = self.declare_parameter("standee_match_radius", 0.75).value
        # Exit by footprint (the real sheets, 0.76 x 1.07 m): the exit counts once the WHOLE car
        # is inside the exit zone, whatever Nav2's goal tolerance says; if Nav2 stops with part
        # of the car outside, the goal is sent again slightly deeper. Off by default (the
        # shared zone file switches it on); then Nav2's result decides, as before.
        self.exit_by_footprint = bool(self.declare_parameter("exit_require_containment", False).value)
        self.car = tuple(self.declare_parameter(name, default).value for name, default in (
            ("car_length", 0.40), ("car_width", 0.30), ("car_base_link_to_center", 0.085)))
        self.exit_margin = self.declare_parameter("exit_containment_margin", 0.0).value
        self.exit_retries = int(self.declare_parameter("exit_retries", 2).value)
        self.exit_goal: Optional[PoseStamped] = None
        self.exit_attempts = 0
        # Foxy's bt_navigator can crash on the goal right after one that failed at once
        # ("send_goal failed", seen in the integration test). After a goal fails within
        # quick_failure_seconds, wait quick_failure_pause before the next goal, so the
        # navigation stack (respawned if it crashed) is ready. 0 = off (the default).
        self.quick_failure_pause = float(self.declare_parameter("quick_failure_pause", 0.0).value)
        self.quick_failure_seconds = float(self.declare_parameter("quick_failure_seconds", 0.5).value)
        self.goal_sent_at: Optional[float] = None

        self.run_id = 1
        self._phase: Phase = WaitingForStart()
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None  # freezes the clock once a run stops or ends
        self.goal_outstanding = False
        self.clue_epoch_ns = 0  # perception results captured before this belong to an old run
        self.start_zone: Optional[int] = None
        # (zone, heading in rad) declared by the operator; None: the zone follows the pose.
        self.declared_start: Optional[Tuple[int, float]] = None
        self.pose: Optional[PoseStamped] = None
        self.pose_received_at: Optional[float] = None
        self.viewpoints: List[PoseStamped] = []
        self.attempted_viewpoints: List[Pose] = []
        self.standees: List[Tuple[float, float]] = []  # one (x, y) per distinct standee seen
        self.reported_targets: Optional[ReportedTargets] = None
        self.observed_clues: List[int] = []
        self.exit_color: Optional[int] = None

        self.status = self.create_publisher(MissionStatus, "mission/status", STATUS_QOS)
        # car_control lets the gamepad drive only while this stays fresh and true.
        self.manual_control = self.create_publisher(Bool, "mission/manual_control", 1)
        # The declared start: resets localization, and is kept for the dashboard
        # (an empty frame_id means no declared start).
        self.initial_pose = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 1)
        self.start_pose = self.create_publisher(PoseStamped, "mission/start_pose", STATUS_QOS)
        viewpoints_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            PoseWithCovarianceStamped, "localization/pose", self.on_pose, 10
        )
        self.create_subscription(
            PoseArray, "exploration/viewpoints", self.on_viewpoints, viewpoints_qos
        )
        self.create_subscription(
            StandeeDetection, "perception/standee_detections", self.on_detection, 10
        )
        self.create_subscription(
            ReportedTargets, "perception/reported_targets", self.on_reported_targets, STATUS_QOS
        )
        self.create_subscription(ExitClue, "perception/exit_clue", self.on_clue, 10)
        self.cost = self.create_client(EstimateTravelTime, "navigation/estimate_travel_time")
        self.navigation = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_service(Trigger, "mission/start", self.service(self.start))
        self.create_service(Trigger, "mission/stop", self.service(self.stop))
        self.create_service(Trigger, "mission/reset", self.service(self.reset))
        self.mapping_start = self.create_client(Trigger, "mapping/premap_start")
        self.mapping_stop = self.create_client(Trigger, "mapping/premap_stop")
        self.create_service(Trigger, "mission/premap_start", self.service(self.premap_start))
        self.create_service(Trigger, "mission/premap_stop", self.service(self.premap_stop))
        self.create_timer(TICK_SECONDS, self.tick)
        self.create_timer(STATUS_SECONDS, self.publish_status)
        # The operator declares the start (dashboard or `ros2 param set`). Declared before the
        # callback is added, so a value given at launch goes through declare_start below.
        start_zone = self.declare_parameter("start_zone", "").value
        start_heading = self.declare_parameter("start_heading_deg", 0.0).value
        self.add_on_set_parameters_callback(self.on_set_parameters)
        if start_zone:
            success, message = self.declare_start(start_zone, start_heading)
            if not success:
                self.get_logger().error(f"Start from the launch parameters: {message}")
        else:
            self.publish_start_pose()
        self.publish_status()

    @property
    def phase(self) -> Phase:
        return self._phase

    @phase.setter
    def phase(self, phase: Phase) -> None:
        now = monotonic()
        before, after = describe(self._phase, now), describe(phase, now)
        self._phase = phase
        if self.state in (STOPPING, STOPPED, FINISHED) and self.ended_at is None:
            self.ended_at = now
        if before != after:
            self.get_logger().debug(f"Phase {before} -> {after}")
            self.publish_status()

    @property
    def state(self) -> int:
        return lifecycle_state(self.phase)

    @property
    def outcome(self) -> Optional[Outcome]:
        return self.phase.outcome if isinstance(self.phase, Done) else None

    # Operator requests

    def service(self, handler):
        def callback(request: Trigger.Request, response: Trigger.Response):
            response.success, response.message = handler()
            name = handler.__name__.replace("_", " ").capitalize()
            line = f"{name} request: {response.message}"
            # Separate call sites: Foxy's logger rejects one site logging at two levels.
            if response.success:
                self.get_logger().info(line)
            else:
                self.get_logger().warning(line)
            return response

        return callback

    def start(self) -> Tuple[bool, str]:
        if self.state == RUNNING:
            return True, f"Run {self.run_id} is already running"
        if self.state == PREMAPPING:
            return False, "Premapping is in progress; stop it first"
        if self.state != READY:
            return False, f"Run {self.run_id} is {STATE_NAMES[self.state]}; reset it first"
        problem = self.start_problem()
        if problem is not None:
            return False, problem
        self.phase = Dwelling()
        self.select_exit_clue()
        return True, f"Run {self.run_id} started in the {ZONE_NAMES[self.start_zone]} zone"

    def start_problem(self) -> Optional[str]:
        """Why a run cannot start now, or None if it can."""
        if not self.zone_bounds:
            return "Zone bounds are not configured"
        if not self.pose_ready(monotonic()):
            return "No fresh pose in the map frame"
        if self.require_declared_start and self.declared_start is None:
            return "Declare the start zone and heading first"
        if self.start_zone is None:
            return "The car is not inside exactly one start zone"
        if not self.navigation.server_is_ready():
            return "The navigate_to_pose server is not available"
        if not self.cost.service_is_ready():
            return "The travel-time service is not available"
        return None

    def stop(self) -> Tuple[bool, str]:
        if self.state != RUNNING:
            return True, f"Run {self.run_id} is {STATE_NAMES[self.state]}; nothing to stop"
        if isinstance(self.phase, Estimating):
            self.phase.cancel()
        if isinstance(self.phase, Navigating) and self.phase.handle is not None:
            self.phase.handle.cancel_goal_async()
        # A goal still awaiting acceptance is cancelled in on_goal_response.
        self.phase = Stopping() if self.goal_outstanding else Stopped()
        return True, f"Stopping run {self.run_id}"

    def reset(self) -> Tuple[bool, str]:
        if self.state not in (STOPPED, FINISHED):
            return False, f"Run {self.run_id} is {STATE_NAMES[self.state]}; stop it first"
        if self.goal_outstanding:
            return False, "Waiting for the last navigation goal to terminate"
        self.run_id += 1
        self.clue_epoch_ns = self.get_clock().now().nanoseconds
        self.started_at = self.ended_at = None
        self.start_zone = None
        self.attempted_viewpoints = []
        self.standees = []
        self.reported_targets = None
        self.observed_clues = []
        self.exit_color = None
        self.exit_goal = None
        self.exit_attempts = 0
        self.phase = WaitingForStart()
        if self.declared_start is not None:
            # A restart puts the car back in its start zone: the same declared start.
            self.start_zone = self.declared_start[0]
            self.publish_start_pose(reset_localization=True)
        elif self.pose is not None:
            self.update_start_zone()
        return True, f"Run {self.run_id} is ready"

    # Premapping: the car is driven by hand while mapping records the prior map.

    def premap_start(self) -> Tuple[bool, str]:
        if self.state == PREMAPPING:
            return True, f"Premapping is already {self.phase.step}"
        if self.state != READY:
            return False, f"Premapping needs READY; run {self.run_id} is {STATE_NAMES[self.state]}"
        if not self.mapping_start.service_is_ready():
            return False, "The mapping/premap_start service is not available"
        request = self.mapping_start.call_async(Trigger.Request())
        self.phase = Premapping("starting", monotonic() + PREMAP_START_TIMEOUT_SECONDS, request)
        request.add_done_callback(self.on_premap_started)
        return True, "Asked mapping to start premapping"

    def premap_stop(self) -> Tuple[bool, str]:
        if self.state != PREMAPPING:
            return True, "Not premapping; nothing to stop"
        if self.phase.step == "starting":
            return False, "Mapping has not confirmed the start yet; try again"
        if self.phase.step == "stopping":
            return True, "Already waiting for mapping to stop"
        if not self.mapping_stop.service_is_ready():
            return False, "The mapping/premap_stop service is not available"
        request = self.mapping_stop.call_async(Trigger.Request())
        self.phase = Premapping("stopping", monotonic() + PREMAP_STOP_TIMEOUT_SECONDS, request)
        request.add_done_callback(self.on_premap_stopped)
        return True, "Asked mapping to stop premapping"

    def on_premap_started(self, future: Future) -> None:
        if not self.awaiting(future, "starting"):
            return
        success, message = self.mapping_reply(future)
        if success:
            self.phase = Premapping("recording")
            self.get_logger().info(f"Premapping started: {message}")
        else:
            self.phase = WaitingForStart()
            self.get_logger().warning(f"Mapping refused to start premapping: {message}")

    def on_premap_stopped(self, future: Future) -> None:
        if not self.awaiting(future, "stopping"):
            return
        success, message = self.mapping_reply(future)
        if success:
            self.phase = WaitingForStart()
            self.get_logger().info(f"Premapping stopped: {message}")
            if self.pose is not None:
                self.update_start_zone()
        else:
            self.phase = Premapping("recording")
            self.get_logger().warning(f"Mapping could not stop premapping: {message}")

    def awaiting(self, future: Future, step: str) -> bool:
        """Whether future is the mapping request the current phase is waiting on."""
        phase = self.phase
        return isinstance(phase, Premapping) and phase.step == step and phase.request is future

    @staticmethod
    def mapping_reply(future: Future) -> Tuple[bool, str]:
        if future.cancelled() or future.exception() is not None or future.result() is None:
            return False, "the service call failed"
        return future.result().success, future.result().message

    def premap_timed_out(self, phase: Premapping) -> None:
        phase.request.cancel()
        if phase.step == "starting":
            self.phase = WaitingForStart()
            self.get_logger().error(
                "Mapping did not confirm the premapping start. Check whether it is recording."
            )
        else:
            self.phase = Premapping("recording")
            self.get_logger().error("Mapping did not confirm the premapping stop; try again.")

    # Inputs

    def on_pose(self, message: PoseWithCovarianceStamped) -> None:
        if message.header.frame_id != "map":
            return
        self.pose = PoseStamped(header=message.header, pose=message.pose.pose)
        self.pose_received_at = monotonic()
        if self.exit_by_footprint and self.car_in_exit_zone() and isinstance(self.phase, Navigating) \
                and self.phase.kind == "exit" and self.goal_outstanding:
            # Inside already: stop here rather than wait for Nav2's tolerance.
            self.get_logger().info(f"Whole car inside the {ZONE_NAMES[self.exit_color]} exit zone")
            self.goal_outstanding = False
            if self.phase.handle is not None:
                self.phase.handle.cancel_goal_async()
            self.phase = Done("exit_goal_reached")
            self.get_logger().info(f"Navigation outcome: {self.phase.outcome}")
        if self.state == READY:
            self.update_start_zone()

    def update_start_zone(self) -> None:
        """Track the zone under the car until a run starts; the run keeps that zone.
        A declared start fixes the zone instead."""
        if self.declared_start is not None:
            return
        zone = zone_containing(self.zone_bounds, self.pose.pose.position)
        if zone == self.start_zone:
            return
        self.start_zone = zone
        if zone is None:
            self.get_logger().info(f"Pose {xy(self.pose)} is not inside exactly one zone")
        else:
            self.get_logger().info(f"Start zone inferred: {ZONE_NAMES[zone]}")
        self.publish_status()

    # The declared start

    def on_set_parameters(self, parameters) -> SetParametersResult:
        changes = {p.name: p.value for p in parameters if p.name in START_PARAMETERS}
        if not changes:
            return SetParametersResult(successful=True)
        zone = changes.get("start_zone", self.get_parameter("start_zone").value)
        heading = changes.get("start_heading_deg", self.get_parameter("start_heading_deg").value)
        success, message = self.declare_start(zone, heading)
        # Separate call sites: Foxy's logger rejects one site logging at two levels.
        if success:
            self.get_logger().info(f"Declare start: {message}")
        else:
            self.get_logger().warning(f"Declare start refused: {message}")
        return SetParametersResult(successful=success, reason=message)

    def declare_start(self, zone_name: Any, heading_deg: Any) -> Tuple[bool, str]:
        """Fix the run's start zone and put localization at its centre with the heading
        (degrees, map frame, counterclockwise from +x). An empty zone name clears it."""
        if self.state != READY:
            return False, f"The start can be declared only in READY; run {self.run_id} is {STATE_NAMES[self.state]}"
        try:
            zone, yaw = parse_start(zone_name, heading_deg)
        except ValueError as error:
            return False, str(error)
        if zone is None:
            self.declared_start = None
            self.start_zone = None
            if self.pose is not None:
                self.update_start_zone()
            self.publish_start_pose()
            self.publish_status()
            return True, "Cleared; the start zone follows the car's pose again"
        if not self.zone_bounds:
            return False, "Zone bounds are not configured"
        self.declared_start = (zone, yaw)
        self.start_zone = zone
        x, y = self.zone_bounds[zone].center()
        self.publish_start_pose(reset_localization=True)
        self.publish_status()
        return True, (
            f"Start in the {ZONE_NAMES[zone]} zone at ({x:.2f}, {y:.2f}), heading {degrees(yaw):.0f} deg; "
            "localization reset to it"
        )

    def publish_start_pose(self, reset_localization: bool = False) -> None:
        """Publish the declared start on mission/start_pose (empty frame_id: none) and, if
        asked, on initialpose so localization restarts from it."""
        if self.declared_start is None:
            self.start_pose.publish(PoseStamped())
            return
        zone, yaw = self.declared_start
        pose = map_pose(*self.zone_bounds[zone].center(), yaw)
        pose.header.stamp = self.get_clock().now().to_msg()
        self.start_pose.publish(pose)
        if reset_localization:
            message = PoseWithCovarianceStamped(header=pose.header)
            message.pose.pose = pose.pose
            covariance = [0.0] * 36
            covariance[0] = covariance[7] = START_XY_STD ** 2
            covariance[35] = START_YAW_STD ** 2
            message.pose.covariance = covariance
            self.initial_pose.publish(message)

    def pose_ready(self, now: float) -> bool:
        return self.pose_received_at is not None and now - self.pose_received_at <= self.pose_timeout

    def on_viewpoints(self, message: PoseArray) -> None:
        if message.header.frame_id == "map":
            self.viewpoints = [
                PoseStamped(header=message.header, pose=pose) for pose in message.poses
            ]
            self.get_logger().debug(f"Received {len(self.viewpoints)} viewpoints")

    def on_detection(self, message: StandeeDetection) -> None:
        if message.header.frame_id != "map" or not self.current(message.header.stamp):
            return
        radius_sq = self.standee_match_radius ** 2
        if all(
            (message.x - x) ** 2 + (message.y - y) ** 2 > radius_sq for x, y in self.standees
        ):
            self.standees.append((message.x, message.y))
            self.get_logger().info(
                f"New standee at ({message.x:.2f}, {message.y:.2f}); {len(self.standees)} found"
            )

    def on_reported_targets(self, message: ReportedTargets) -> None:
        if (message.run_id == self.run_id and message.header.frame_id == "map"
                and self.current(message.header.stamp)):
            self.reported_targets = message

    def on_clue(self, message: ExitClue) -> None:
        if not self.current(message.stamp):
            self.get_logger().debug("Ignoring a clue captured before this run")
        elif message.color not in self.exit_goals:
            self.get_logger().debug(
                f"Ignoring clue {ZONE_NAMES.get(message.color, message.color)}: "
                "no exit goal configured",
                throttle_duration_sec=2.0,
            )
        elif message.color not in self.observed_clues:
            self.observed_clues.append(message.color)
            self.publish_status()
            if self.state == RUNNING:
                self.select_exit_clue()

    def current(self, stamp) -> bool:
        """Whether a perception result was captured after the last reset."""
        return stamp.sec * 10**9 + stamp.nanosec >= self.clue_epoch_ns

    def select_exit_clue(self) -> None:
        if self.start_zone is None or self.exit_color is not None:
            return
        for color in self.observed_clues:
            if color != self.start_zone:
                self.exit_color = color
                self.get_logger().info(f"Exit clue: {ZONE_NAMES[color]}")
                self.publish_status()
                if isinstance(self.phase, Estimating):  # those estimates were for viewpoints
                    self.phase.cancel()
                    self.phase = Dwelling()
                return
        if self.start_zone in self.observed_clues:
            self.get_logger().debug("Only the start zone's clue is known; still searching")

    def elapsed(self, now: float) -> float:
        """Mission seconds since the first goal was sent; the clock stands still before
        and after the run."""
        if self.started_at is None:
            return 0.0
        return (now if self.ended_at is None else self.ended_at) - self.started_at

    def target_gain(self, viewpoint: PoseStamped) -> float:
        """E[V(reports after searching viewpoint) - V(reports)], estimated flat: the unfound
        standees are shared equally among the unvisited viewpoints."""
        unvisited = sum(vp.pose not in self.attempted_viewpoints for vp in self.viewpoints)
        found = self.standees if self.reported_targets is None else self.reported_targets.targets
        return flat_target_gain(len(found), unvisited, self.likely_report)

    # Status

    def publish_status(self) -> None:
        now = monotonic()
        message = MissionStatus(
            run_id=self.run_id,
            state=self.state,
            phase=describe(self.phase, now),
            outcome=self.outcome or "",
            elapsed=to_duration(self.elapsed(now)),
            deadline=to_duration(self.exit_policy.deadline),
            start_zone=self.start_zone or ExitClue.UNKNOWN,
            exit_color=self.exit_color or ExitClue.UNKNOWN,
            observed_clues=list(self.observed_clues),
            viewpoints_total=len(self.viewpoints),
            viewpoints_attempted=len(self.attempted_viewpoints),
            zones_configured=bool(self.zone_bounds),
            pose_ready=self.pose_ready(now),
            navigation_ready=self.navigation.server_is_ready(),
            travel_time_ready=self.cost.service_is_ready(),
            goal_outstanding=self.goal_outstanding,
            mapping_ready=(
                self.mapping_start.service_is_ready() and self.mapping_stop.service_is_ready()
            ),
        )
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        self.status.publish(message)
        self.manual_control.publish(Bool(data=self.state == PREMAPPING))

    # Run

    def tick(self) -> None:
        now = monotonic()
        if self.state == RUNNING and self.elapsed(now) >= self.exit_policy.deadline:
            self.stop_at_deadline(now)
            return
        phase = self.phase
        if isinstance(phase, Premapping):
            if phase.request is not None and now >= phase.deadline:
                self.premap_timed_out(phase)
        elif isinstance(phase, Dwelling):
            if now >= phase.until:
                self.request_estimates(now)
        elif isinstance(phase, Estimating):
            if phase.answered():
                self.decide(phase, now)
            elif now >= phase.deadline:
                if all(future.done() for _, future in phase.requests):
                    self.decide(phase, now)
                else:
                    answered = sum(future.done() for future in phase.futures())
                    self.get_logger().debug(
                        f"Estimates timed out: {answered} of {len(phase.futures())} answered"
                    )
                    phase.cancel()
                    self.phase = Dwelling(now + RETRY_SECONDS)

    def request_estimates(self, now: float) -> None:
        if not self.cost.service_is_ready() or not self.navigation.server_is_ready():
            self.get_logger().debug(
                "Waiting for the travel-time service and navigation server",
                throttle_duration_sec=2.0,
            )
            return
        unattempted = nearest_goals(
            self.pose,
            [vp for vp in self.viewpoints if vp.pose not in self.attempted_viewpoints],
            self.max_estimated_viewpoints,
        )
        detours: Tuple[Detour, ...] = ()
        if self.exit_color is None:
            requests = self.estimates(self.pose, unattempted)
        else:
            exits = self.exit_goals[self.exit_color]
            requests = self.estimates(self.pose, exits)
            detours = tuple(
                Detour(vp, gain, self.estimate(self.pose, vp), self.estimates(vp, exits))
                for vp in unattempted
                if (gain := self.target_gain(vp)) > 0
            )
        if requests:
            self.phase = Estimating(requests, now + ESTIMATE_TIMEOUT_SECONDS, detours)
        else:
            self.get_logger().debug(
                "No unattempted viewpoints to estimate", throttle_duration_sec=2.0
            )

    def estimate(self, start: PoseStamped, goal: PoseStamped) -> Future:
        return self.cost.call_async(EstimateTravelTime.Request(start=start, goal=goal))

    def estimates(self, start: PoseStamped, goals: List[PoseStamped]) -> Requests:
        return [(goal, self.estimate(start, goal)) for goal in goals]

    def decide(self, round_: Estimating, now: float) -> None:
        round_.cancel()
        best_exit_now = fastest(round_.requests)
        if best_exit_now is None:
            self.get_logger().debug(f"None of {len(round_.requests)} goals is reachable")
            self.phase = Dwelling(now + RETRY_SECONDS)
            return
        seconds, goal = best_exit_now
        self.get_logger().debug(f"Fastest goal {xy(goal)}: {seconds:.2f} s")
        if self.exit_color is None:
            self.navigate_to(goal, "search viewpoint", now)
            return
        viewpoints, legs = [], []
        for detour in round_.detours:
            to_viewpoint, to_exit = travel_seconds(detour.to_viewpoint), fastest(detour.to_exit)
            if to_viewpoint is None or to_exit is None or not detour.answered():
                self.get_logger().debug(
                    f"No usable estimate for detour via {xy(detour.viewpoint)}"
                )
                continue
            self.get_logger().debug(
                f"Detour via {xy(detour.viewpoint)}: gain {detour.target_gain:.2f}, "
                f"{to_viewpoint:.2f} s there, {to_exit[0]:.2f} s to the exit"
            )
            viewpoints.append(detour.viewpoint)
            legs.append(SearchLeg(detour.target_gain, to_viewpoint, self.scan_seconds, to_exit[0]))
        choice = best_search_leg(self.elapsed(now), seconds, legs, self.exit_policy)
        if choice is None:
            self.navigate_to(goal, "exit", now)
        else:
            self.navigate_to(viewpoints[choice], "search viewpoint", now)

    def navigate_to(self, goal: PoseStamped, kind: Kind, now: float) -> None:
        if self.started_at is None:
            self.started_at = now
            self.get_logger().debug("Mission clock started")
        if kind == "search viewpoint":
            self.attempted_viewpoints.append(goal.pose)
        elif kind == "exit":
            self.exit_goal = goal
            self.exit_attempts += 1
        self.goal_outstanding = True
        self.goal_sent_at = monotonic()
        self.phase = Navigating(kind)
        self.get_logger().info(f"Sending {kind} goal")
        self.get_logger().debug(f"Goal {xy(goal)} at {self.elapsed(now):.1f} s elapsed")
        self.navigation.send_goal_async(NavigateToPose.Goal(pose=goal)).add_done_callback(
            self.on_goal_response
        )

    def on_goal_response(self, future: Future) -> None:
        goal_handle = future.result() if future.exception() is None else None
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().debug("Goal rejected")
            self.goal_terminated(succeeded=False)
            return
        goal_handle.get_result_async().add_done_callback(self.on_goal_result)
        if isinstance(self.phase, Navigating) and self.phase.handle is None:
            self.get_logger().debug("Goal accepted")
            self.phase = Navigating(self.phase.kind, goal_handle)
        elif self.goal_outstanding:
            # Stopped or past the deadline while the goal awaited acceptance.
            goal_handle.cancel_goal_async()

    def on_goal_result(self, future: Future) -> None:
        result = future.result() if future.exception() is None else None
        status = "no result" if result is None else GOAL_STATUS_NAMES.get(result.status)
        self.get_logger().debug(f"Goal finished: {status or result.status}")
        self.goal_terminated(result is not None and result.status == GoalStatus.STATUS_SUCCEEDED)

    def goal_terminated(self, succeeded: bool) -> None:
        if not self.goal_outstanding:
            return
        self.goal_outstanding = False
        if isinstance(self.phase, Stopping):
            self.phase = Stopped()
            self.get_logger().info(f"Run {self.run_id} stopped")
        elif isinstance(self.phase, Navigating):
            self.finish_goal(succeeded)
        else:
            self.publish_status()

    def car_in_exit_zone(self) -> bool:
        if self.pose is None or self.exit_color is None or self.exit_color not in self.zone_bounds:
            return False
        p, q = self.pose.pose.position, self.pose.pose.orientation
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return footprint_inside(self.zone_bounds[self.exit_color], p.x, p.y, yaw, *self.car, self.exit_margin)

    def failed_at_once(self, succeeded: bool) -> bool:
        return (not succeeded and self.quick_failure_pause > 0 and self.goal_sent_at is not None
                and monotonic() - self.goal_sent_at < self.quick_failure_seconds)

    def finish_goal(self, succeeded: bool) -> None:
        if self.failed_at_once(succeeded) and (self.phase.kind != "exit" or self.exit_by_footprint) \
                and (self.phase.kind != "exit" or self.exit_attempts <= self.exit_retries):
            # Failed at once: let navigation settle (or come back) before the next goal.
            self.get_logger().warning(
                f"{self.phase.kind} goal failed at once; waiting {self.quick_failure_pause:g} s "
                "before the next goal")
            if self.phase.kind == "search viewpoint":
                self.get_logger().warning("Search viewpoint failed")
            self.phase = Dwelling(monotonic() + self.quick_failure_pause)
            return
        if self.phase.kind == "exit" and self.exit_by_footprint:
            if self.car_in_exit_zone():
                self.phase = Done("exit_goal_reached")
            elif self.exit_goal is not None and self.exit_attempts <= self.exit_retries:
                # Part of the car is still outside: go again, a little deeper into the zone.
                g = self.exit_goal.pose
                yaw = atan2(2 * (g.orientation.w * g.orientation.z), 1 - 2 * g.orientation.z ** 2)
                deeper = map_pose(g.position.x + 0.08 * cos(yaw), g.position.y + 0.08 * sin(yaw), yaw)
                self.get_logger().warning(
                    f"Exit goal ended ({'reached' if succeeded else 'failed'}) with part of the car "
                    f"outside the zone; retry {self.exit_attempts} of {self.exit_retries}")
                self.navigate_to(deeper, "exit", monotonic())
                return
            else:
                self.get_logger().warning("The car is not wholly inside the exit zone")
                self.phase = Done("exit_goal_failed")
            self.get_logger().info(f"Navigation outcome: {self.phase.outcome}")
        elif self.phase.kind == "exit":
            self.phase = Done("exit_goal_reached" if succeeded else "exit_goal_failed")
            self.get_logger().info(f"Navigation outcome: {self.phase.outcome}")
        elif succeeded:
            self.phase = Dwelling(monotonic() + self.scan_seconds)
        else:
            self.get_logger().warning("Search viewpoint failed")
            self.phase = Dwelling()

    def stop_at_deadline(self, now: float) -> None:
        if isinstance(self.phase, Estimating):
            self.phase.cancel()
        elif isinstance(self.phase, Navigating) and self.phase.handle is not None:
            self.phase.handle.cancel_goal_async()
        self.phase = Done("deadline_reached")
        self.get_logger().warning(f"Deadline reached after {self.elapsed(now):.1f} s; stopping.")


def shutdown(context=None) -> None:
    """rclpy.try_shutdown for Foxy, which lacks it."""
    if rclpy.ok(context=context):
        rclpy.shutdown(context=context)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MissionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        shutdown()

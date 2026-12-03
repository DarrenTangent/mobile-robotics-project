from math import isfinite
from time import monotonic
from typing import Any

import rclpy
from action_msgs.msg import GoalStatus
from first_responder_interfaces.msg import ExitClue, StandeeDetection
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future

from .scoring import ExitPolicy, SearchLeg, best_search_leg
from .state import (
    Detour, Done, Dwelling, Estimating, Kind, Navigating, Phase, Requests, WaitingForStart,
    describe,
)
from .zones import ZONE_NAMES, load_zones, zone_containing

TICK_SECONDS = 0.05
ESTIMATE_TIMEOUT_SECONDS = 1.0
RETRY_SECONDS = 0.25  # back-off after a round of estimates finds no usable goal
GOAL_STATUS_NAMES = {
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_CANCELED: "canceled",
    GoalStatus.STATUS_ABORTED: "aborted",
}


def travel_seconds(future: Future) -> float | None:
    """The estimated travel time, or None if the estimate is missing or unusable."""
    if not future.done() or future.exception() is not None:
        return None
    estimate = future.result()
    seconds = estimate.travel_time.sec + estimate.travel_time.nanosec / 1e9
    return seconds if estimate.status == EstimateTravelTime.Response.OK and seconds >= 0 else None


def fastest(requests: Requests) -> tuple[float, PoseStamped] | None:
    """(seconds, goal) of the quickest usable estimate; the first wins a tie."""
    reachable = [
        (seconds, goal)
        for goal, future in requests
        if (seconds := travel_seconds(future)) is not None
    ]
    return min(reachable, key=lambda candidate: candidate[0]) if reachable else None


def xy(pose: PoseStamped) -> str:
    return f"({pose.pose.position.x:.2f}, {pose.pose.position.y:.2f})"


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
        self.exit_policy = load_exit_policy(self)
        self.started_at: float | None = None

        self._phase: Phase = WaitingForStart()
        self.start_zone: int | None = None
        self.pose: PoseStamped | None = None
        self.viewpoints: list[PoseStamped] = []
        self.attempted_viewpoints: list[Pose] = []
        self.latest_detection: StandeeDetection | None = None
        self.observed_clues: list[int] = []
        self.exit_color: int | None = None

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
        self.create_subscription(ExitClue, "perception/exit_clue", self.on_clue, 10)
        self.cost = self.create_client(EstimateTravelTime, "navigation/estimate_travel_time")
        self.navigation = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(TICK_SECONDS, self.tick)

    @property
    def phase(self) -> Phase:
        return self._phase

    @phase.setter
    def phase(self, phase: Phase) -> None:
        now = monotonic()
        before, after = describe(self._phase, now), describe(phase, now)
        self._phase = phase
        if before != after:
            self.get_logger().debug(f"Phase {before} -> {after}")

    @property
    def outcome(self) -> str | None:
        return self.phase.outcome if isinstance(self.phase, Done) else None

    def on_pose(self, message: PoseWithCovarianceStamped) -> None:
        if message.header.frame_id != "map":
            return
        self.pose = PoseStamped(header=message.header, pose=message.pose.pose)
        if not isinstance(self.phase, WaitingForStart):
            return

        self.start_zone = zone_containing(self.zone_bounds, self.pose.pose.position)
        if self.start_zone is not None:
            self.get_logger().info(f"Start zone inferred: {ZONE_NAMES[self.start_zone]}")
            self.phase = Dwelling()
            self.select_exit_clue()
        else:
            self.get_logger().debug(
                f"Pose {xy(self.pose)} is not inside exactly one zone", throttle_duration_sec=2.0
            )

    def on_viewpoints(self, message: PoseArray) -> None:
        if message.header.frame_id == "map":
            self.viewpoints = [
                PoseStamped(header=message.header, pose=pose) for pose in message.poses
            ]
            self.get_logger().debug(f"Received {len(self.viewpoints)} viewpoints")

    def on_detection(self, message: StandeeDetection) -> None:
        if message.header.frame_id == "map":
            self.latest_detection = message

    def on_clue(self, message: ExitClue) -> None:
        if message.color not in self.exit_goals:
            self.get_logger().debug(
                f"Ignoring clue {ZONE_NAMES.get(message.color, message.color)}: "
                "no exit goal configured",
                throttle_duration_sec=2.0,
            )
        elif message.color not in self.observed_clues:
            self.observed_clues.append(message.color)
            self.select_exit_clue()

    def select_exit_clue(self) -> None:
        if self.start_zone is None or self.exit_color is not None:
            return
        for color in self.observed_clues:
            if color != self.start_zone:
                self.exit_color = color
                self.get_logger().info(f"Exit clue: {ZONE_NAMES[color]}")
                if isinstance(self.phase, Estimating):  # those estimates were for viewpoints
                    self.phase.cancel()
                    self.phase = Dwelling()
                return
        if self.start_zone in self.observed_clues:
            self.get_logger().debug("Only the start zone's clue is known; still searching")

    def elapsed(self, now: float) -> float:
        """Mission seconds since the first goal was sent; the clock stands still before."""
        return 0.0 if self.started_at is None else now - self.started_at

    def target_gain(self, viewpoint: PoseStamped) -> float:
        """E[V(reports after searching viewpoint) - V(reports)], the hook for perception's
        report set. While it is 0, no search leg can beat exiting now."""
        return 0.0

    def tick(self) -> None:
        now = monotonic()
        if self.outcome is None and self.elapsed(now) >= self.exit_policy.deadline:
            self.stop_at_deadline(now)
            return
        match self.phase:
            case Dwelling(until) if now >= until:
                self.request_estimates(now)
            case Estimating() as round_ if round_.answered():
                self.decide(round_, now)
            case Estimating(requests, deadline) as round_ if now >= deadline:
                if all(future.done() for _, future in requests):
                    self.decide(round_, now)
                else:
                    answered = sum(future.done() for future in round_.futures())
                    self.get_logger().debug(
                        f"Estimates timed out: {answered} of {len(round_.futures())} answered"
                    )
                    round_.cancel()
                    self.phase = Dwelling(now + RETRY_SECONDS)

    def request_estimates(self, now: float) -> None:
        if not self.cost.service_is_ready() or not self.navigation.server_is_ready():
            self.get_logger().debug(
                "Waiting for the travel-time service and navigation server",
                throttle_duration_sec=2.0,
            )
            return
        unattempted = [vp for vp in self.viewpoints if vp.pose not in self.attempted_viewpoints]
        detours: tuple[Detour, ...] = ()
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

    def estimates(self, start: PoseStamped, goals: list[PoseStamped]) -> Requests:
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
            self.finish_goal(succeeded=False)
        elif isinstance(self.phase, Navigating):
            self.get_logger().debug("Goal accepted")
            self.phase = Navigating(self.phase.kind, goal_handle)
            goal_handle.get_result_async().add_done_callback(self.on_goal_result)
        else:
            goal_handle.cancel_goal_async()

    def on_goal_result(self, future: Future) -> None:
        result = future.result() if future.exception() is None else None
        status = "no result" if result is None else GOAL_STATUS_NAMES.get(result.status)
        self.get_logger().debug(f"Goal finished: {status or result.status}")
        self.finish_goal(result is not None and result.status == GoalStatus.STATUS_SUCCEEDED)

    def finish_goal(self, succeeded: bool) -> None:
        if not isinstance(self.phase, Navigating):
            return
        if self.phase.kind == "exit":
            self.phase = Done("exit_goal_reached" if succeeded else "exit_goal_failed")
            self.get_logger().info(f"Navigation outcome: {self.phase.outcome}")
        elif succeeded:
            self.phase = Dwelling(monotonic() + self.scan_seconds)
        else:
            self.get_logger().warning("Search viewpoint failed")
            self.phase = Dwelling()

    def stop_at_deadline(self, now: float) -> None:
        match self.phase:
            case Estimating() as round_:
                round_.cancel()
            case Navigating(handle=handle) if handle is not None:
                handle.cancel_goal_async()
        self.phase = Done("deadline_reached")
        self.get_logger().warning(f"Deadline reached after {self.elapsed(now):.1f} s; stopping.")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MissionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

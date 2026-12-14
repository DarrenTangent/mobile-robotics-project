"""Brings a crashed-and-respawned Nav2 server back into service (Foxy).

Foxy's Nav2 servers can segfault (seen: bt_navigator after a "send_goal failed", the
planner inside the Ceres smoother). navigation.launch.py restarts them (respawn), but
Foxy's lifecycle manager has no bond: it never notices, so a restarted server would stay
"unconfigured" and the car could not navigate. This node asks each server for its
lifecycle state once a second and, for one that has been active before and is now
unconfigured or inactive, calls configure and activate. It logs every recovery.

It also finishes a stalled bringup: Foxy's lifecycle manager waits forever if one reply
to its configure/activate request is lost (seen: controller_server configured, the
manager never heard, nothing else came up). A server still not active `bringup_timeout`
s after this node started is brought up by this node, bt_navigator last.

And it unsticks a hung bt_navigator: after a "send_goal failed" Foxy's tree can also hang
instead of crashing (seen: goal accepted, then nothing). While a NavigateToPose goal is
executing, bt_navigator publishes feedback every loop; if that stops for `hang_timeout`
s, this node kills that bt_navigator (only the one on its own ROS domain and namespace),
so it is respawned and reactivated, and Mission Control's goal ends as failed.

    parameters: node_names (list, bt_navigator last), period (s), bringup_timeout (s),
                hang_timeout (s, 0 = off)
"""

import os
import signal
from typing import Dict, List, Optional

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from lifecycle_msgs.msg import State, Transition
from nav2_msgs.action import NavigateToPose
from rclpy.qos import QoSProfile, ReliabilityPolicy
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node

STATE_NAMES = {State.PRIMARY_STATE_UNKNOWN: "unknown", State.PRIMARY_STATE_UNCONFIGURED: "unconfigured",
               State.PRIMARY_STATE_INACTIVE: "inactive", State.PRIMARY_STATE_ACTIVE: "active",
               State.PRIMARY_STATE_FINALIZED: "finalized"}


def pick_pids(procs, executable: str, domain: str, namespace: str) -> List[int]:
    """procs: [(pid, cmdline args, environ dict)]. The pids running `executable` on this ROS
    domain and namespace only, never another team's or test's copy."""
    out = []
    for pid, args, env in procs:
        if not any(a.endswith(executable) for a in args[:2]):
            continue
        if env.get("ROS_DOMAIN_ID", "0") != domain:
            continue
        ns_args = [a.split(":=", 1)[1] for a in args if a.startswith("__ns:=")]
        if (ns_args[0] if ns_args else "/") != (namespace or "/"):
            continue
        out.append(pid)
    return out


def _processes():
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            with open(f"/proc/{d}/environ", "rb") as f:
                env = dict(kv.decode(errors="replace").split("=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
        except OSError:
            continue
        yield int(d), args, env


def next_transition(state_id: int, was_active: bool, bringup_overdue: bool = False):
    """The transition that brings a server back towards active, or None to leave it alone.
    Before a server was first active the lifecycle manager is still bringing it up, unless
    that bringup is overdue (stalled)."""
    if not was_active and not bringup_overdue:
        return None
    if state_id == State.PRIMARY_STATE_UNCONFIGURED:
        return Transition.TRANSITION_CONFIGURE
    if state_id == State.PRIMARY_STATE_INACTIVE:
        return Transition.TRANSITION_ACTIVATE
    return None


class NavGuardian(Node):
    def __init__(self):
        super().__init__("nav_guardian")
        names: List[str] = list(self.declare_parameter(
            "node_names", ["controller_server", "planner_server", "recoveries_server", "bt_navigator"]).value)
        period = float(self.declare_parameter("period", 1.0).value)
        self.bringup_timeout = float(self.declare_parameter("bringup_timeout", 45.0).value)
        self.started = self.get_clock().now()
        self.names = names
        self.active: Dict[str, bool] = {n: False for n in names}
        ns = self.get_namespace().rstrip("/")
        self.get_state = {n: self.create_client(GetState, f"{ns}/{n}/get_state") for n in names}
        self.change = {n: self.create_client(ChangeState, f"{ns}/{n}/change_state") for n in names}
        self.was_active: Dict[str, bool] = {n: False for n in names}
        self.busy: Dict[str, bool] = {n: False for n in names}
        self.recoveries = 0
        self.hang_timeout = float(self.declare_parameter("hang_timeout", 10.0).value)
        self.executing_since: Optional[float] = None
        self.last_feedback: Optional[float] = None
        self.killed_at: Optional[float] = None
        if self.hang_timeout > 0:
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(GoalStatusArray, f"{ns}/navigate_to_pose/_action/status", self._on_status, qos)
            self.create_subscription(NavigateToPose.Impl.FeedbackMessage, f"{ns}/navigate_to_pose/_action/feedback",
                                     self._on_feedback, qos)
        self.create_timer(period, self._check)
        self.get_logger().info(f"watching {', '.join(names)}: a respawned server is configured and activated again")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _on_status(self, msg):
        executing = any(g.status == GoalStatus.STATUS_EXECUTING for g in msg.status_list)
        if executing and self.executing_since is None:
            self.executing_since = self._now()
        elif not executing:
            self.executing_since = None

    def _on_feedback(self, _msg):
        self.last_feedback = self._now()

    def _check_hang(self):
        if self.hang_timeout <= 0 or self.executing_since is None:
            return
        now = self._now()
        quiet_since = max(self.executing_since, self.last_feedback or 0.0)
        if now - quiet_since < self.hang_timeout:
            return
        if self.killed_at is not None and now - self.killed_at < 3 * self.hang_timeout:
            return   # just restarted it: give it time
        ns = self.get_namespace()
        pids = pick_pids(_processes(), "nav2_bt_navigator/bt_navigator", os.environ.get("ROS_DOMAIN_ID", "0"), ns)
        self.get_logger().error(f"bt_navigator hung: a goal has been executing with no feedback for "
                                f"{now - quiet_since:.0f} s; restarting it (pids {pids})")
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError as e:
                self.get_logger().error(f"could not stop bt_navigator pid {pid}: {e}")
        self.killed_at = now
        self.executing_since = None

    def _check(self):
        self._check_hang()
        for name, client in self.get_state.items():
            if self.busy[name] or not client.service_is_ready():
                continue
            self.busy[name] = True
            client.call_async(GetState.Request()).add_done_callback(
                lambda f, name=name: self._on_state(name, f))

    def _on_state(self, name, future):
        self.busy[name] = False
        if future.exception() is not None or future.result() is None:
            return
        state = future.result().current_state.id
        self.active[name] = state == State.PRIMARY_STATE_ACTIVE
        if state == State.PRIMARY_STATE_ACTIVE:
            self.was_active[name] = True
            return
        overdue = (self.get_clock().now() - self.started).nanoseconds / 1e9 > self.bringup_timeout
        # bt_navigator last: its tree needs the other servers' actions.
        if overdue and not self.was_active[name] and name == self.names[-1] \
                and not all(self.active[n] for n in self.names[:-1]):
            return
        transition = next_transition(state, self.was_active[name], overdue)
        if transition is None or not self.change[name].service_is_ready():
            return
        verb = "configuring" if transition == Transition.TRANSITION_CONFIGURE else "activating"
        why = ("after being active (crashed and respawned?)" if self.was_active[name]
               else f"{self.bringup_timeout:g} s after start (navigation bringup stalled)")
        self.get_logger().warn(f"{name} is {STATE_NAMES.get(state, state)} {why}: {verb} it")
        self.busy[name] = True
        req = ChangeState.Request()
        req.transition.id = transition
        self.change[name].call_async(req).add_done_callback(lambda f, name=name, verb=verb: self._on_change(name, verb, f))

    def _on_change(self, name, verb, future):
        self.busy[name] = False
        ok = future.exception() is None and future.result() is not None and future.result().success
        if not ok:
            self.get_logger().error(f"{verb} {name} failed; will retry")
        elif verb == "activating" and not self.was_active[name]:
            self.get_logger().warn(f"{name} brought up by nav_guardian (stalled bringup)")
            if name == self.names[-1]:
                self.get_logger().warn("navigation is active: bringup completed by nav_guardian")
        elif verb == "activating":
            self.recoveries += 1
            self.get_logger().warn(f"{name} recovered: active again (recovery #{self.recoveries})")


def main(args=None):
    rclpy.init(args=args)
    node = NavGuardian()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

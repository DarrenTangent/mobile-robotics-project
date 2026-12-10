"""Brings a crashed-and-respawned Nav2 server back into service (Foxy).

Foxy's Nav2 servers can segfault (seen: bt_navigator after a "send_goal failed", the
planner inside the Ceres smoother). navigation.launch.py restarts them (respawn), but
Foxy's lifecycle manager has no bond: it never notices, so a restarted server would stay
"unconfigured" and the car could not navigate. This node asks each server for its
lifecycle state once a second and, for one that has been active before and is now
unconfigured or inactive, calls configure and activate. It logs every recovery.

    parameters: node_names (list), period (s)
"""

from typing import Dict, List

import rclpy
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node

STATE_NAMES = {State.PRIMARY_STATE_UNKNOWN: "unknown", State.PRIMARY_STATE_UNCONFIGURED: "unconfigured",
               State.PRIMARY_STATE_INACTIVE: "inactive", State.PRIMARY_STATE_ACTIVE: "active",
               State.PRIMARY_STATE_FINALIZED: "finalized"}


def next_transition(state_id: int, was_active: bool):
    """The transition that brings a server back towards active, or None to leave it alone.
    Before a server was first active the lifecycle manager is still bringing it up."""
    if not was_active:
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
        ns = self.get_namespace().rstrip("/")
        self.get_state = {n: self.create_client(GetState, f"{ns}/{n}/get_state") for n in names}
        self.change = {n: self.create_client(ChangeState, f"{ns}/{n}/change_state") for n in names}
        self.was_active: Dict[str, bool] = {n: False for n in names}
        self.busy: Dict[str, bool] = {n: False for n in names}
        self.recoveries = 0
        self.create_timer(period, self._check)
        self.get_logger().info(f"watching {', '.join(names)}: a respawned server is configured and activated again")

    def _check(self):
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
        if state == State.PRIMARY_STATE_ACTIVE:
            self.was_active[name] = True
            return
        transition = next_transition(state, self.was_active[name])
        if transition is None or not self.change[name].service_is_ready():
            return
        verb = "configuring" if transition == Transition.TRANSITION_CONFIGURE else "activating"
        self.get_logger().warn(f"{name} is {STATE_NAMES.get(state, state)} after being active "
                               f"(crashed and respawned?): {verb} it")
        self.busy[name] = True
        req = ChangeState.Request()
        req.transition.id = transition
        self.change[name].call_async(req).add_done_callback(lambda f, name=name, verb=verb: self._on_change(name, verb, f))

    def _on_change(self, name, verb, future):
        self.busy[name] = False
        ok = future.exception() is None and future.result() is not None and future.result().success
        if not ok:
            self.get_logger().error(f"{verb} {name} failed; will retry")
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

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union

from geometry_msgs.msg import PoseStamped
from rclpy.action.client import ClientGoalHandle
from rclpy.task import Future

Requests = List[Tuple[PoseStamped, Future]]
Kind = Literal["exit", "search viewpoint"]
Outcome = Literal["exit_goal_reached", "exit_goal_failed", "deadline_reached"]

# Run lifecycle states published on mission/status; values match MissionStatus.
READY, RUNNING, STOPPING, STOPPED, FINISHED, PREMAPPING = range(6)
STATE_NAMES = ("READY", "RUNNING", "STOPPING", "STOPPED", "FINISHED", "PREMAPPING")
PremapStep = Literal["starting", "recording", "stopping"]


@dataclass(frozen=True)
class WaitingForStart:
    pass


@dataclass(frozen=True)
class Dwelling:
    until: float = 0.0
    reason: str = ""  # shown on the status topic, e.g. why the last round found no goal


@dataclass(frozen=True)
class Detour:
    """Estimates for searching `viewpoint` on the way to the known exit."""

    viewpoint: PoseStamped
    target_gain: float
    to_viewpoint: Future
    to_exit: Requests

    def futures(self) -> list[Future]:
        return [self.to_viewpoint, *(future for _, future in self.to_exit)]

    def answered(self) -> bool:
        return all(future.done() for future in self.futures())


@dataclass(frozen=True)
class Estimating:
    requests: Requests
    deadline: float
    detours: tuple[Detour, ...] = ()

    def futures(self) -> list[Future]:
        detour_futures = [future for detour in self.detours for future in detour.futures()]
        return [future for _, future in self.requests] + detour_futures

    def answered(self) -> bool:
        return all(future.done() for future in self.futures())

    def cancel(self) -> None:
        for future in self.futures():
            if not future.done():
                future.cancel()


@dataclass(frozen=True)
class Navigating:
    kind: Kind
    handle: Optional[ClientGoalHandle] = None  # kept so a stop or the deadline can cancel


@dataclass(frozen=True)
class Premapping:
    """The car is driven by hand while mapping records the prior map.

    `starting` and `stopping` wait for mapping to answer until `deadline`.
    """

    step: PremapStep
    deadline: float = 0.0
    request: Optional[Future] = None


@dataclass(frozen=True)
class Stopping:
    """An operator stop is waiting for the outstanding navigation goal to terminate."""


@dataclass(frozen=True)
class Stopped:
    pass


@dataclass(frozen=True)
class Done:
    outcome: Outcome


Phase = Union[
    WaitingForStart, Premapping, Dwelling, Estimating, Navigating, Stopping, Stopped, Done
]


def lifecycle_state(phase: Phase) -> int:
    """The operator-facing run state for a controller phase."""
    if isinstance(phase, WaitingForStart):
        return READY
    if isinstance(phase, Premapping):
        return PREMAPPING
    if isinstance(phase, Stopping):
        return STOPPING
    if isinstance(phase, Stopped):
        return STOPPED
    if isinstance(phase, Done):
        return FINISHED
    return RUNNING


def describe(phase: Phase, now: float) -> str:
    """Short phase summary for logs and the status topic."""
    if isinstance(phase, Dwelling):
        reason = f", {phase.reason}" if phase.reason else ""
        return f"Dwelling({max(phase.until - now, 0.0):.2f} s{reason})"
    if isinstance(phase, Estimating):
        return f"Estimating({len(phase.requests)} goals, {len(phase.detours)} detours)"
    if isinstance(phase, Navigating):
        return f"Navigating({phase.kind})"
    if isinstance(phase, Premapping):
        return f"Premapping({phase.step})"
    if isinstance(phase, Done):
        return f"Done({phase.outcome})"
    return type(phase).__name__

from dataclasses import dataclass
from typing import Literal, Union

from geometry_msgs.msg import PoseStamped
from rclpy.action.client import ClientGoalHandle
from rclpy.task import Future

Requests = list[tuple[PoseStamped, Future]]
Kind = Literal["exit", "search viewpoint"]


@dataclass(frozen=True)
class WaitingForStart:
    pass


@dataclass(frozen=True)
class Dwelling:
    until: float = 0.0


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
    handle: ClientGoalHandle | None = None  # kept so the deadline can cancel the goal


@dataclass(frozen=True)
class Done:
    outcome: Literal["exit_goal_reached", "exit_goal_failed", "deadline_reached"]


Phase = Union[WaitingForStart, Dwelling, Estimating, Navigating, Done]


def describe(phase: Phase, now: float) -> str:
    """Short phase summary for logs."""
    match phase:
        case Dwelling(until):
            return f"Dwelling({max(until - now, 0.0):.2f} s)"
        case Estimating(requests, _, detours):
            return f"Estimating({len(requests)} goals, {len(detours)} detours)"
        case Navigating(kind):
            return f"Navigating({kind})"
        case Done(outcome):
            return f"Done({outcome})"
    return type(phase).__name__

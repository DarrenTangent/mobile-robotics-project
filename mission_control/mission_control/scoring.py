"""Scoring-sheet points and the post-star choice between exiting now and one search leg.

Times are elapsed mission seconds; an arrival of inf means the robot never arrives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

FULL_EXIT_POINTS = 25.0
FULL_CREDIT_SECONDS = 300.0
SECONDS_PER_POINT = 30.0
TARGET_POINTS = 40.0
MAX_REPORTS = 12


def exit_points(arrival: float, deadline: float) -> float:
    """G_D(T): points for fully entering the correct zone at elapsed time `arrival`."""
    if arrival > deadline:
        return 0.0
    if arrival <= FULL_CREDIT_SECONDS:
        return FULL_EXIT_POINTS
    return FULL_EXIT_POINTS - (arrival - FULL_CREDIT_SECONDS) / SECONDS_PER_POINT


@dataclass(frozen=True)
class Report:
    p_class: float
    p_position: float


def report_value(reports: Sequence[Report]) -> float:
    """V(R): expected target points for a report set."""
    if len(reports) > MAX_REPORTS:
        raise ValueError(f"at most {MAX_REPORTS} reports are scored, got {len(reports)}")
    return TARGET_POINTS / MAX_REPORTS * sum(r.p_class + r.p_position for r in reports)


def flat_target_gain(found: int, unvisited: int, report: Report) -> float:
    """Expected target points from searching one more viewpoint.

    The unfound standees are shared equally among the unvisited viewpoints, each worth
    the expected value of one `report`. Overlap between views is ignored, so a viewpoint
    looking at ground already seen is overvalued.
    """
    if unvisited <= 0:
        return 0.0
    unfound = max(MAX_REPORTS - found, 0)
    return unfound / unvisited * report_value([report])


@dataclass(frozen=True)
class ExitPolicy:
    """`drive_time_ratios` are equally likely samples of actual / estimated drive time;
    inf is a failed drive. The default trusts the estimates, so Pr(T <= D) is 0 or 1."""

    deadline: float = 600.0
    min_arrival_probability: float = 0.9
    drive_time_ratios: tuple[float, ...] = (1.0,)


@dataclass(frozen=True)
class SearchLeg:
    target_gain: float
    drive_to_viewpoint: float
    observe: float
    drive_to_exit: float


def net_gain(
    target_gain: float,
    leg_arrivals: Sequence[float],
    exit_now_arrivals: Sequence[float],
    deadline: float,
) -> float:
    """Delta(v) = target_gain + E[G_D(T_v)] - E[G_D(T_exit)] over arrival samples."""
    return (
        target_gain
        + mean_exit_points(leg_arrivals, deadline)
        - mean_exit_points(exit_now_arrivals, deadline)
    )


def mean_exit_points(arrivals: Sequence[float], deadline: float) -> float:
    return sum(exit_points(arrival, deadline) for arrival in arrivals) / len(arrivals)


def best_search_leg(
    elapsed: float, drive_to_exit_now: float, legs: Sequence[SearchLeg], policy: ExitPolicy
) -> int | None:
    """Index of the leg worth searching before the exit, or None to exit now.

    A leg is eligible if Delta > 0 and Pr(T_v <= D) >= q. The highest Delta wins; a tie
    goes to the earlier leg. Both plans see the same ratio in each sample.
    """
    ratios = policy.drive_time_ratios
    exit_now = [arrival(elapsed, ratio, drive_to_exit_now) for ratio in ratios]
    best, best_delta = None, 0.0
    for index, leg in enumerate(legs):
        drive = leg.drive_to_viewpoint + leg.drive_to_exit
        arrivals = [arrival(elapsed, ratio, drive) + leg.observe for ratio in ratios]
        on_time = sum(t <= policy.deadline for t in arrivals) / len(arrivals)
        delta = net_gain(leg.target_gain, arrivals, exit_now, policy.deadline)
        if on_time >= policy.min_arrival_probability and delta > best_delta:
            best, best_delta = index, delta
    return best


def arrival(elapsed: float, ratio: float, drive: float) -> float:
    # A drive that takes no time cannot fail; inf * 0 would be nan.
    return elapsed + ratio * drive if drive else elapsed

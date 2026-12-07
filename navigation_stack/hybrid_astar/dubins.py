"""Shortest forward-only Dubins paths (Dubins 1957; formulas after Shkel & Lumelsky 2001).

A Dubins path is the shortest route between two poses for a car that only
drives forward with a minimum turning radius. It is made of three segments,
each a left turn (L), right turn (R) or straight (S): LSL, RSR, LSR, RSL, RLR, LRL.

Used for the planner's analytic expansion and heuristic, and later for the
Cost Service's heading-aware time estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TWO_PI = 2 * math.pi


def mod2pi(a: float) -> float:
    return a - TWO_PI * math.floor(a / TWO_PI)


@dataclass
class DubinsPath:
    start: tuple[float, float, float]
    word: str                          # e.g. "LSR"
    params: tuple[float, float, float]  # segment lengths normalised by rho (turns = angle in rad)
    rho: float                         # turning radius (m)

    @property
    def length(self) -> float:
        return sum(self.params) * self.rho

    def sample(self, step: float) -> np.ndarray:
        """Poses (N, 3) along the path every `step` metres, including both ends."""
        n = max(int(math.ceil(self.length / step)), 1)
        s = np.linspace(0.0, self.length, n + 1)
        return np.array([self.pose_at(si) for si in s])

    def pose_at(self, s: float) -> tuple[float, float, float]:
        x, y, th = self.start
        for seg, p in zip(self.word, self.params):
            seg_len = p * self.rho
            ds = min(s, seg_len)
            x, y, th = _advance(x, y, th, seg, ds, self.rho)
            s -= ds
            if s <= 0:
                break
        return x, y, th


def _advance(x, y, th, seg, ds, rho):
    if seg == "S":
        return x + ds * math.cos(th), y + ds * math.sin(th), th
    k = (1.0 if seg == "L" else -1.0) / rho  # signed curvature
    th2 = th + k * ds
    return x + (math.sin(th2) - math.sin(th)) / k, y - (math.cos(th2) - math.cos(th)) / k, th2


def _words(a: float, b: float, d: float):
    """Yield (word, (t, p, q)) for every feasible word, in normalised form."""
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a - b)

    tmp = 2 + d * d - 2 * cab + 2 * d * (sa - sb)  # LSL
    if tmp >= 0:
        phi = math.atan2(cb - ca, d + sa - sb)
        yield "LSL", (mod2pi(-a + phi), math.sqrt(tmp), mod2pi(b - phi))

    tmp = 2 + d * d - 2 * cab + 2 * d * (sb - sa)  # RSR
    if tmp >= 0:
        phi = math.atan2(ca - cb, d - sa + sb)
        yield "RSR", (mod2pi(a - phi), math.sqrt(tmp), mod2pi(-b + phi))

    tmp = -2 + d * d + 2 * cab + 2 * d * (sa + sb)  # LSR
    if tmp >= 0:
        p = math.sqrt(tmp)
        phi = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        yield "LSR", (mod2pi(-a + phi), p, mod2pi(-mod2pi(b) + phi))

    tmp = d * d - 2 + 2 * cab - 2 * d * (sa + sb)  # RSL
    if tmp >= 0:
        p = math.sqrt(tmp)
        phi = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        yield "RSL", (mod2pi(a - phi), p, mod2pi(b - phi))

    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8  # RLR
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        yield "RLR", (t, p, mod2pi(a - b - t + p))

    tmp = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8  # LRL
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        yield "LRL", (t, p, mod2pi(mod2pi(b) - a - t + p))


def all_paths(start, goal, rho: float) -> list[DubinsPath]:
    x0, y0, th0 = start
    x1, y1, th1 = goal
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy) / rho
    phi = math.atan2(dy, dx) if d > 1e-12 else 0.0
    a, b = mod2pi(th0 - phi), mod2pi(th1 - phi)
    return [DubinsPath(tuple(start), w, prm, rho) for w, prm in _words(a, b, d)]


def shortest_path(start, goal, rho: float) -> DubinsPath:
    paths = all_paths(start, goal, rho)
    return min(paths, key=lambda p: p.length)


def shortest_length(start, goal, rho: float) -> float:
    return shortest_path(start, goal, rho).length

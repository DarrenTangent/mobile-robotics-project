"""Empirical vehicle models for the Navigation Stack.

Each model is fitted by linear least squares to a handful of measured points
(speed, value). The fitted curves feed Nav2 parameters:

- TurningRadiusModel -> Smac Hybrid-A* `minimum_turning_radius`, RPP curvature limits
- AccelerationModel  -> RPP / velocity smoother max acceleration, time-to-speed
- DecelerationModel  -> velocity smoother max deceleration, Collision Monitor stop distance

Only numpy is needed here; plotting lives in the fit_*.py scripts.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_points(csv_path: str | Path | None, cli_points: list[str] | None) -> tuple[np.ndarray, np.ndarray]:
    """Load (speed, value) points from a CSV file and/or `--point v,value` flags.

    CSV format: two columns (speed in m/s, value). Lines starting with '#' and a
    non-numeric header row are skipped.
    """
    speeds: list[float] = []
    values: list[float] = []

    if csv_path is not None:
        with open(csv_path, newline="") as f:
            for row in csv.reader(f):
                if not row or row[0].strip().startswith("#"):
                    continue
                try:
                    v, y = float(row[0]), float(row[1])
                except (ValueError, IndexError):
                    continue  # header or malformed row
                speeds.append(v)
                values.append(y)

    for p in cli_points or []:
        v, y = (float(s) for s in p.split(","))
        speeds.append(v)
        values.append(y)

    if len(speeds) < 2:
        raise ValueError("Need at least 2 points to fit a model (3+ recommended).")
    if any(v < 0 for v in speeds):
        raise ValueError("Speeds must be non-negative (forward driving only).")

    order = np.argsort(speeds)
    return np.asarray(speeds)[order], np.asarray(values)[order]


# --------------------------------------------------------------------------- #
# Generic least-squares fit
# --------------------------------------------------------------------------- #

@dataclass
class FitStats:
    r2: float
    rmse: float
    n: int


def _fit_basis(columns: list[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, FitStats]:
    A = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(ss_res / len(y)))
    return coef, FitStats(r2=r2, rmse=rmse, n=len(y))


# --------------------------------------------------------------------------- #
# Turning radius vs speed
# --------------------------------------------------------------------------- #

@dataclass
class TurningRadiusModel:
    """Understeer model: R(v) = R0 * (1 + K * v^2).

    R0 is the kinematic minimum radius at full steering lock (wheelbase / tan(max
    steer)). K is the understeer gradient: at speed the tyres slip and the car
    runs wide. Fitted as R = a + b*v^2, so R0 = a and K = b / a.
    """

    r0: float
    k: float
    stats: FitStats
    v_range: tuple[float, float]

    @classmethod
    def fit(cls, v: np.ndarray, r: np.ndarray) -> "TurningRadiusModel":
        (a, b), stats = _fit_basis([np.ones_like(v), v**2], r)
        if a <= 0:
            raise ValueError(f"Fitted R0 = {a:.3f} m is not positive; check the data.")
        return cls(r0=a, k=b / a, stats=stats, v_range=(float(v.min()), float(v.max())))

    def radius(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return self.r0 * (1.0 + self.k * v**2)

    def lateral_accel(self, v) -> np.ndarray:
        """Lateral acceleration v^2 / R at full lock (m/s^2)."""
        v = np.asarray(v, dtype=float)
        return v**2 / self.radius(v)

    def equation(self) -> str:
        return f"R(v) = {self.r0:.3f} * (1 + {self.k:.4f} * v^2)   [m]"


# --------------------------------------------------------------------------- #
# Acceleration vs speed
# --------------------------------------------------------------------------- #

@dataclass
class AccelerationModel:
    """DC-motor model: a(v) = a0 * (1 - v / v_top).

    A brushed/brushless motor's torque falls roughly linearly with speed (back
    EMF), so full-throttle acceleration falls linearly to zero at top speed.
    Fitted as a = p + q*v, so a0 = p and v_top = -p / q.
    """

    a0: float
    v_top: float
    stats: FitStats
    v_range: tuple[float, float]

    @classmethod
    def fit(cls, v: np.ndarray, a: np.ndarray) -> "AccelerationModel":
        a = np.abs(a)
        (p, q), stats = _fit_basis([np.ones_like(v), v], a)
        if p <= 0:
            raise ValueError(f"Fitted a0 = {p:.3f} m/s^2 is not positive; check the data.")
        v_top = -p / q if q < 0 else float("inf")
        return cls(a0=p, v_top=v_top, stats=stats, v_range=(float(v.min()), float(v.max())))

    def accel(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if np.isinf(self.v_top):
            return np.full_like(v, self.a0)
        return np.clip(self.a0 * (1.0 - v / self.v_top), 0.0, None)

    def time_and_distance_to(self, v_target: float, steps: int = 2000) -> tuple[float, float]:
        """Time (s) and distance (m) to accelerate from rest to v_target at full throttle."""
        if v_target >= self.v_top:
            return float("inf"), float("inf")
        u = np.linspace(0.0, v_target, steps)
        a = self.accel(u)
        return float(np.trapezoid(1.0 / a, u)), float(np.trapezoid(u / a, u))

    def equation(self) -> str:
        return f"a(v) = {self.a0:.3f} * (1 - v / {self.v_top:.3f})   [m/s^2]"


# --------------------------------------------------------------------------- #
# Deceleration vs speed
# --------------------------------------------------------------------------- #

@dataclass
class DecelerationModel:
    """Friction + drag model: d(v) = d0 + c * v^2  (d is a positive magnitude).

    d0 covers brake / rolling friction (constant), c*v^2 covers air drag and
    speed-dependent motor braking. Stopping distance has a closed form:
        s(v) = ln(1 + c v^2 / d0) / (2c)      (-> v^2 / (2 d0) as c -> 0)
    """

    d0: float
    c: float
    stats: FitStats
    v_range: tuple[float, float]

    @classmethod
    def fit(cls, v: np.ndarray, d: np.ndarray) -> "DecelerationModel":
        d = np.abs(d)
        (d0, c), stats = _fit_basis([np.ones_like(v), v**2], d)
        if d0 <= 0:
            raise ValueError(f"Fitted d0 = {d0:.3f} m/s^2 is not positive; check the data.")
        return cls(d0=d0, c=c, stats=stats, v_range=(float(v.min()), float(v.max())))

    def decel(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return self.d0 + self.c * v**2

    def stopping_distance(self, v) -> np.ndarray:
        """Braking distance (m) from speed v to rest, excluding reaction latency."""
        v = np.asarray(v, dtype=float)
        if abs(self.c) < 1e-9:
            return v**2 / (2.0 * self.d0)
        return np.log1p(self.c * v**2 / self.d0) / (2.0 * self.c)

    def stopping_time(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if abs(self.c) < 1e-9:
            return v / self.d0
        if self.c > 0:
            return np.arctan(v * np.sqrt(self.c / self.d0)) / np.sqrt(self.c * self.d0)
        k = np.sqrt(-self.c / self.d0)  # c < 0: decel shrinks with speed
        return np.arctanh(np.clip(v * k, 0, 0.999999)) / np.sqrt(-self.c * self.d0)

    def equation(self) -> str:
        return f"d(v) = {self.d0:.3f} + {self.c:.4f} * v^2   [m/s^2]"

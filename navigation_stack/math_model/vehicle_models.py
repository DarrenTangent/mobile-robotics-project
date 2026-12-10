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

def load_points(csv_path: str | Path | None, cli_points: list[str] | None,
                x_name: str = "Speeds", min_points: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Load (x, value) points from a CSV file and/or `--point x,value` flags.

    CSV format: two columns (x, value), where x is speed in m/s or time in s.
    Lines starting with '#' and a non-numeric header row are skipped.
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

    if len(speeds) < min_points:
        raise ValueError(f"Need at least {min_points} points to fit a model (3+ recommended).")
    if any(v < 0 for v in speeds):
        raise ValueError(f"{x_name} must be non-negative.")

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

    @classmethod
    def fit_from_stop_times(cls, v: np.ndarray, t_stop: np.ndarray) -> "DecelerationModel":
        """Fit d0 and c from (start speed, time to stop) pairs, e.g. stopwatch runs.

        c may be negative (braking weakens at speed). Then the model has a
        ceiling speed sqrt(d0 / -c) above which it predicts the car never stops.
        """
        if np.any(v <= 0) or np.any(t_stop <= 0):
            raise ValueError("Start speeds and stop times must be positive.")

        def sse(D, C):
            pred = _stop_time(v[None, None, :], D[..., None], C[..., None])
            return np.sum((pred - t_stop[None, None, :]) ** 2, axis=-1)

        d0, c = _grid_search_2d(sse, d0_bounds=(0.01, 30.0), c_bounds=(-5.0, 5.0))
        pred = _stop_time(v, d0, c)
        return cls(d0=d0, c=c, stats=_stats(t_stop, pred), v_range=(float(v.min()), float(v.max())))

    def decel(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return self.d0 + self.c * v**2

    @property
    def v_ceiling(self) -> float:
        """Speed above which the model predicts zero braking (inf when c >= 0)."""
        return float(np.sqrt(self.d0 / -self.c)) if self.c < 0 else float("inf")

    def stopping_distance(self, v) -> np.ndarray:
        """Braking distance (m) from speed v to rest, excluding reaction latency."""
        v = np.asarray(v, dtype=float)
        if abs(self.c) < 1e-9:
            return v**2 / (2.0 * self.d0)
        arg = self.c * v**2 / self.d0
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(arg > -1.0, np.log1p(np.maximum(arg, -1 + 1e-12)) / (2.0 * self.c), np.inf)

    def stopping_time(self, v) -> np.ndarray:
        """Time (s) from speed v to rest, excluding reaction latency."""
        return _stop_time(np.asarray(v, dtype=float), self.d0, self.c)

    def equation(self) -> str:
        return f"d(v) = {self.d0:.3f} {_sgn(self.c)} {abs(self.c):.4f} * v^2   [m/s^2]"

    def stop_time_equation(self) -> str:
        return f"t_stop(v) from d(v) = {self.d0:.3f} {_sgn(self.c)} {abs(self.c):.4f} * v^2   [s]"


def _sgn(x: float) -> str:
    return "-" if x < 0 else "+"


def _stop_time(v, d0, c):
    """Time to stop from speed v under dv/dt = -(d0 + c v^2). Broadcasts over d0, c."""
    v, d0, c = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (v, d0, c)))
    a = np.abs(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        k, w = np.sqrt(a / d0), np.sqrt(a * d0)
        x = v * k
        t_pos = np.arctan(x) / w                                      # c > 0: drag helps
        t_neg = np.where(x < 1.0, np.arctanh(np.minimum(x, 1 - 1e-12)) / w, np.inf)  # c < 0
        t_zero = v / d0                                               # constant decel
        return np.where(c > 1e-9, t_pos, np.where(c < -1e-9, t_neg, t_zero))


def _grid_search_2d(sse_fn, d0_bounds, c_bounds, n=80, iters=6) -> tuple[float, float]:
    """Coarse-to-fine grid search: d0 on a log scale, c linear. sse_fn(D, C) -> SSE grid."""
    ld_lo, ld_hi = np.log(d0_bounds[0]), np.log(d0_bounds[1])
    c_lo, c_hi = c_bounds
    best = (float(d0_bounds[0]), 0.0)
    for _ in range(iters):
        ld, cc = np.linspace(ld_lo, ld_hi, n), np.linspace(c_lo, c_hi, n)
        D, C = np.meshgrid(np.exp(ld), cc, indexing="ij")
        sse = np.nan_to_num(sse_fn(D, C), nan=np.inf)
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        best = (float(np.exp(ld[i])), float(cc[j]))
        ld_lo, ld_hi = ld[max(i - 2, 0)], ld[min(i + 2, n - 1)]
        c_lo, c_hi = cc[max(j - 2, 0)], cc[min(j + 2, n - 1)]
    return best


# --------------------------------------------------------------------------- #
# Speed vs time (step responses)
# --------------------------------------------------------------------------- #
# These fit a speed log v(t) directly. They use the same physics as the
# speed-based models above, so the two methods can be checked against each other.

def _stats(y: np.ndarray, pred: np.ndarray) -> FitStats:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return FitStats(r2=r2, rmse=float(np.sqrt(ss_res / len(y))), n=len(y))


def _shift_to_zero(t: np.ndarray) -> np.ndarray:
    return t - t.min()


@dataclass
class AccelTimeModel:
    """Full-throttle run from rest: v(t) = v_top * (1 - exp(-t / tau)).

    This is the time-domain solution of a(v) = a0 * (1 - v / v_top), with
    a0 = v_top / tau. Time to reach a speed: t(v) = -tau * ln(1 - v / v_top).
    t = 0 is the first point (the throttle command); put the first point at v = 0.
    """

    v_top: float
    tau: float
    stats: FitStats
    t_range: tuple[float, float]

    @classmethod
    def fit(cls, t: np.ndarray, v: np.ndarray, shift_time: bool = True) -> "AccelTimeModel":
        """shift_time=False when points are (time to reach v from rest, v) pairs, not one log."""
        if shift_time:
            t = _shift_to_zero(t)

        def best_for(tau: float) -> tuple[float, float]:
            # For a fixed tau the model is linear in v_top: closed-form least squares.
            b = 1.0 - np.exp(-t / tau)
            v_top = float(b @ v / (b @ b))
            return float(np.sum((v - v_top * b) ** 2)), v_top

        # Coarse-to-fine search over tau on a log scale.
        lo, hi = np.log(1e-3), np.log(60.0)
        for _ in range(6):
            grid = np.exp(np.linspace(lo, hi, 200))
            sse = [best_for(tau)[0] for tau in grid]
            i = int(np.argmin(sse))
            lo, hi = np.log(grid[max(i - 2, 0)]), np.log(grid[min(i + 2, len(grid) - 1)])
        tau = float(grid[i])
        _, v_top = best_for(tau)
        if v_top <= 0:
            raise ValueError("Fitted top speed is not positive; check the data.")
        pred = v_top * (1.0 - np.exp(-t / tau))
        return cls(v_top=v_top, tau=tau, stats=_stats(v, pred), t_range=(0.0, float(t.max())))

    @property
    def a0(self) -> float:
        return self.v_top / self.tau

    def speed(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.v_top * (1.0 - np.exp(-np.clip(t, 0, None) / self.tau))

    def distance(self, t) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=float), 0, None)
        return self.v_top * (t - self.tau * (1.0 - np.exp(-t / self.tau)))

    def time_to(self, v) -> np.ndarray:
        """Time (s) from rest to speed v; inf at or above v_top."""
        v = np.asarray(v, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v < self.v_top, -self.tau * np.log1p(-v / self.v_top), np.inf)

    def equation(self) -> str:
        return f"v(t) = {self.v_top:.3f} * (1 - exp(-t / {self.tau:.3f}))   [m/s]"


@dataclass
class DecelTimeModel:
    """Braking run: dv/dt = -(d0 + c * v^2), starting from v_start at t = 0.

    Solution (c > 0), with k = sqrt(c / d0) and w = sqrt(c * d0):
        v(t)   = tan(atan(v_start * k) - w * t) / k
        t_stop = atan(v_start * k) / w
    Same d0 and c as DecelerationModel. t = 0 is the first point (the brake
    command), and v_start is that point's speed.
    """

    d0: float
    c: float
    v_start: float
    stats: FitStats
    t_range: tuple[float, float]

    @staticmethod
    def _predict(t, v_start, d0, c):
        t, d0, c = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (t, d0, c)))
        a = np.maximum(np.abs(c), 1e-9)
        k, w = np.sqrt(a / d0), np.sqrt(a * d0)
        with np.errstate(divide="ignore", invalid="ignore"):
            # c >= 0: v = tan(atan(v0 k) - w t) / k
            th_pos = np.arctan(v_start * k) - w * t
            v_pos = np.where(th_pos > 0, np.tan(np.clip(th_pos, 0, None)) / k, 0.0)
            # c < 0:  v = tanh(atanh(v0 k) - w t) / k, only valid while v0 k < 1
            th_neg = np.arctanh(np.minimum(v_start * k, 1 - 1e-12)) - w * t
            v_neg = np.where(v_start * k < 1, np.where(th_neg > 0, np.tanh(np.clip(th_neg, 0, None)) / k, 0.0),
                             np.nan)
        return np.where(c < 0, v_neg, v_pos)

    @classmethod
    def fit(cls, t: np.ndarray, v: np.ndarray) -> "DecelTimeModel":
        t = _shift_to_zero(t)
        v = np.abs(v)
        v_start = float(v[0])
        if v_start <= 0:
            raise ValueError("The first braking point must have a positive speed.")

        def sse(D, C):
            pred = cls._predict(t[None, None, :], v_start, D[..., None], C[..., None])
            return np.sum((pred - v[None, None, :]) ** 2, axis=-1)

        d0, c = _grid_search_2d(sse, d0_bounds=(0.01, 30.0), c_bounds=(-5.0, 5.0))
        pred = cls._predict(t, v_start, d0, c)
        return cls(d0=d0, c=c, v_start=v_start, stats=_stats(v, pred), t_range=(0.0, float(t.max())))

    def as_speed_model(self) -> DecelerationModel:
        return DecelerationModel(d0=self.d0, c=self.c, stats=self.stats, v_range=(0.0, self.v_start))

    def speed(self, t) -> np.ndarray:
        return self._predict(np.asarray(t, dtype=float), self.v_start, self.d0, self.c)

    def stopping_time(self, v=None) -> np.ndarray:
        return self.as_speed_model().stopping_time(self.v_start if v is None else v)

    def stopping_distance(self, v=None) -> np.ndarray:
        return self.as_speed_model().stopping_distance(self.v_start if v is None else v)

    def equation(self) -> str:
        return f"dv/dt = -({self.d0:.3f} {_sgn(self.c)} {abs(self.c):.4f} * v^2),  v(0) = {self.v_start:.2f}   [m/s]"

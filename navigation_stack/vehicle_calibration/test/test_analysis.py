"""Analysis checks on synthetic runs with known answers. ROS-free:

    python -m unittest discover -s test -v
"""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vehicle_calibration.analysis import (  # noqa: E402
    Run, Settings, analyse, append_points, fit_circle, read_run, write_run)

TAU, V_TOP = 0.8, 1.5          # accel: v = V_TOP (1 - exp(-t / TAU))  ->  a(v) = (V_TOP - v) / TAU
DECEL = 1.2                    # braking: constant deceleration
RATE = 50.0                    # Hz odometry


def straight_run(with_twist=True, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t_acc, t_brake = 0.5, 0.5 + 4.0
    t = np.arange(0.0, t_brake + V_TOP / DECEL + 1.0, 1 / RATE)
    v = np.where(t < t_acc, 0.0, V_TOP * (1 - np.exp(-(t - t_acc) / TAU)))
    v_b = V_TOP * (1 - math.exp(-(t_brake - t_acc) / TAU))
    v = np.where(t >= t_brake, np.maximum(v_b - DECEL * (t - t_brake), 0.0), v)
    x = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) / RATE)))
    phase = ["preroll" if ti < t_acc else "accel" if ti < 3.5 else "cruise" if ti < t_brake else "brake"
             for ti in t]
    v_meas = v + noise * rng.standard_normal(len(v))
    return Run("straight", V_TOP, t, x, np.zeros_like(x), np.zeros_like(x),
               v_meas if with_twist else np.full_like(v, np.nan), phase), t_acc, t_brake, v_b


def turn_run(radius=0.9, speed=0.6, seconds=12.0):
    t = np.arange(0.0, seconds, 1 / RATE)
    w = speed / radius
    yaw = w * t
    x, y = radius * np.sin(yaw), radius * (1 - np.cos(yaw))
    phase = ["turn"] * len(t)
    return Run("turn", speed, t, x, y, yaw, np.full_like(t, speed), phase)


class TestStraight(unittest.TestCase):
    def test_accel_bands_match_motor_model(self):
        run, *_ = straight_run()
        out, summary = analyse(run)
        for v_mid, a in out["acceleration"]:
            self.assertAlmostEqual(a, (V_TOP - v_mid) / TAU, delta=0.06, msg=f"band at {v_mid}")
        self.assertGreaterEqual(len(out["acceleration"]), 5)

    def test_accel_time_samples_on_interval(self):
        run, *_ = straight_run()
        out, _ = analyse(run, Settings(time_interval=0.5))
        times = [r[0] for r in out["accel_time"]]
        self.assertEqual(times[:3], [0.0, 0.5, 1.0])
        for ti, vi in out["accel_time"]:
            self.assertAlmostEqual(vi, V_TOP * (1 - math.exp(-ti / TAU)), delta=0.05)

    def test_braking_points_and_stop(self):
        run, _, _, v_b = straight_run()
        out, summary = analyse(run)
        for _, d in out["deceleration"]:
            self.assertAlmostEqual(d, DECEL, delta=0.06)
        self.assertAlmostEqual(out["decel_time"][0][1], v_b, delta=0.03)
        self.assertAlmostEqual(summary["stop_time_s"], v_b / DECEL, delta=0.1)
        self.assertAlmostEqual(summary["stop_distance_m"], v_b ** 2 / (2 * DECEL), delta=0.05)
        self.assertLessEqual(out["decel_time"][-1][1], Settings().stop_speed + 0.02)

    def test_speed_from_positions_when_no_twist(self):
        run, *_ = straight_run(with_twist=False)
        out, _ = analyse(run)
        for _, d in out["deceleration"]:
            self.assertAlmostEqual(d, DECEL, delta=0.1)

    def test_noisy_odometry_still_sensible(self):
        run, *_ = straight_run(noise=0.02)
        out, _ = analyse(run)
        for v_mid, a in out["acceleration"]:
            self.assertAlmostEqual(a, (V_TOP - v_mid) / TAU, delta=0.25)


class TestTurn(unittest.TestCase):
    def test_radius_and_speed(self):
        out, summary = analyse(turn_run(radius=0.9, speed=0.6))
        (v, r), = out["turning_radius"]
        self.assertAlmostEqual(r, 0.9, delta=0.01)
        self.assertAlmostEqual(v, 0.6, delta=0.01)
        self.assertNotIn("warning", summary)

    def test_too_little_turn_is_rejected(self):
        out, summary = analyse(turn_run(radius=0.9, speed=0.6, seconds=3.0))
        self.assertEqual(out, {})
        self.assertIn("warning", summary)

    def test_circle_fit(self):
        a = np.linspace(0, 4, 50)
        self.assertAlmostEqual(fit_circle(2 + 1.3 * np.cos(a), -1 + 1.3 * np.sin(a))[2], 1.3, places=6)


class TestFiles(unittest.TestCase):
    def test_raw_round_trip_and_math_model_format(self):
        run, *_ = straight_run()
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d) / "run.csv", run)
            again = read_run(Path(d) / "run.csv")
            self.assertEqual(again.test, "straight")
            self.assertEqual(again.phase, run.phase)
            out, _ = analyse(again)
            path = append_points(d, "deceleration", out["deceleration"], source="run1")
            append_points(d, "deceleration", out["deceleration"], source="run2")   # pooled: appends
            per_run = append_points(d, "acceleration", out["acceleration"], source="v1.50")
            self.assertEqual(per_run.name, "acceleration_v1.50.csv")              # one file per run

            # The math_model loader reads what we wrote.
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "math_model"))
            from vehicle_models import load_points
            v, _ = load_points(path, None)
            self.assertEqual(len(v), 2 * len(out["deceleration"]))


if __name__ == "__main__":
    unittest.main()

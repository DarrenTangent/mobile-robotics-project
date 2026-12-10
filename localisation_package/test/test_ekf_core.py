import math
import numpy as np
from car_localization.core import arena
from car_localization.core.ekf import EKFilterCore
from car_localization.core.sensor_model import LandmarkObservation ,VOSensorModel, VOObservation, wrap


PARAMS = dict(
    init_pose=[0.5, 0.5, 0.0], init_std=[0.2, 0.2, 0.2],
    wheelbase=0.172, process_noise_std=0.05, process_noise_yaw=0.15,
    use_imu=False, gyro_sigma=0.01, gyro_bias=0.0,
    landmarks=dict(arena.LANDMARKS),
    range_sigma_a=0.05, range_sigma_b=0.01, bearing_sigma=0.03,
    gate_chi2=9.21, min_range=0.3, max_range=9.0, vo_sigma_xy=0.05, vo_sigma_yaw=0.03, vo_gate_chi2=11.34,
    vo_cam_in_base=[0.0, 0.0, 0.0],)

def obs_of(x, y, th, lid, lm):
    dx, dy = lm[0] - x, lm[1] - y
    return LandmarkObservation(lid, math.hypot(dx, dy),
                               math.atan2(dy, dx) - th)

def test_covariance_grows_when_driving_blind():
    f = EKFilterCore(PARAMS)
    p0 = np.trace(f.P)
    for _ in range(100):
        f.predict( 0.05, {'speed': 0.5, 'steer': 0.1})
    assert np.trace(f.P) > p0

def test_straight_line_moves_forward():
    f = EKFilterCore(PARAMS)
    for _ in range(20):
        f.predict(0.05, {'speed': 1.0, 'steer': 0.0})
    assert abs(f.state[0] - 1.5) < 1e-6 and abs(f.state[1] - 0.5) < 1e-6

def test_update_shrinks_covariance_and_corrects():
    f = EKFilterCore(PARAMS)
    f.reset([3.0, 4.5, 0.0])                     # mid-court, all four sheets in range
    true = (3.2, 4.6, 0.05)                      # filter starts slightly wrong
    for _ in range(5):
        f.update([obs_of(*true, i, lm) for i, lm in PARAMS['landmarks'].items()])
    assert np.hypot(f.state[0] - true[0], f.state[1] - true[1]) < 0.05
    assert np.trace(f.P) < np.trace(np.diag(np.square(PARAMS['init_std'])))

def test_gate_rejects_outlier():
    f = EKFilterCore(PARAMS)
    before = f.state.copy()
    bad = LandmarkObservation(arena.RED, 5.0, 2.0)   # wildly inconsistent
    res = f.update(bad)
    assert not res[0].accepted
    assert np.allclose(f.state, before)

def test_covariance_stays_symmetric_psd():
    f = EKFilterCore(PARAMS)
    for _ in range(200):
        f.predict( 0.03,{'speed': 0.4, 'steer': 0.3})
    assert np.allclose(f.P, f.P.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(f.P) > -1e-9)
    
def test_observation_at_landmark_is_safe():
    f = EKFilterCore(PARAMS)
    rx, ry = arena.LANDMARKS[arena.RED]
    f.state = np.array([rx, ry, 0.0])          # exactly on the red landmark
    before_P = f.P.copy()
    res = f.update(LandmarkObservation(arena.RED, 0.0, 0.0))
    assert np.all(np.isfinite(f.state)) and np.all(np.isfinite(f.P))
    assert not res[0].accepted
    assert np.allclose(f.P, before_P)
    
def test_vo_first_sample_anchors_only():
    f = EKFilterCore(PARAMS); vo = VOSensorModel()
    s, P, res = vo.update(f.state, f.P, VOObservation(5.0, -2.0, 1.0))
    assert not res.accepted and np.allclose(s, f.state)

def test_vo_consistent_motion_is_accepted_and_shrinks_cov():
    f = EKFilterCore(PARAMS); vo = VOSensorModel()
    vo.update(f.state, f.P, VOObservation(5.0, -2.0, 1.0))      # anchor
    # VO says the car moved 0.1 m forward in its own frame
    obs = VOObservation(5.0 + 0.1 * math.cos(1.0), -2.0 + 0.1 * math.sin(1.0), 1.0)
    s, P, res = vo.update(f.state, f.P, obs)
    assert res.accepted and abs(s[0] - 0.6) < 0.05
    assert np.trace(P) < np.trace(f.P)

def test_vo_jump_rejected():
    f = EKFilterCore(PARAMS); vo = VOSensorModel(max_jump=1.0)
    vo.update(f.state, f.P, VOObservation(0, 0, 0))
    s, P, res = vo.update(f.state, f.P, VOObservation(5, 0, 0))
    assert not res.accepted and np.allclose(P, f.P)

def test_bearing_innovation_wraps_across_pi():
    f = EKFilterCore(PARAMS)
    rx, ry = arena.LANDMARKS[arena.RED]
    f.state = np.array([rx - 1.0, ry, 3.1])    # red landmark 1 m away along +x
    # true heading 3.2 rad -> sensor reports a wrapped bearing near +3.08
    res = f.update(LandmarkObservation(arena.RED, 1.0, wrap(0.0 - 3.2)))
    assert res[0].accepted
    
def test_covariance_floor_prevents_collapse():
    f = EKFilterCore(PARAMS)
    for _ in range(2000):                       # 2000 updates at rest
        f.predict(0.03, {'speed': 0.0, 'steer': 0.0})
        f.update_vo(VOObservation(0.0, 0.0, 0.0))
    assert f.P[0, 0] > 1e-6                     # did not collapse to ~0
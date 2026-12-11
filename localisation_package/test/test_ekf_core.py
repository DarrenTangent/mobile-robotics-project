import math
import numpy as np
from car_localization.localization_node import EKFilterCore   # adjust to your module path
from car_localization.core.sensor_model import LandmarkObservation ,VOSensorModel, VOObservation, wrap, WallSensorModel
from car_localization.core.motion_model import IMUMotionModel

PARAMS = dict(
    init_pose=[0.5, 0.5, 0.0], init_std=[0.2, 0.2, 0.2],
    wheelbase=0.172, process_noise_std=0.05, process_noise_yaw=0.15,
    use_imu=False, gyro_sigma=0.01, gyro_bias=0.0,
    landmarks={0: (0.0, 0.0), 1: (7.0, 0.0), 2: (7.0, 10.0), 3: (0.0, 10.0)},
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
    true = (0.7, 0.6, 0.05)                      # filter starts slightly wrong
    for _ in range(5):
        f.update([obs_of(*true, i, lm) for i, lm in PARAMS['landmarks'].items()])
    assert np.hypot(f.state[0] - true[0], f.state[1] - true[1]) < 0.05
    assert np.trace(f.P) < np.trace(np.diag(np.square(PARAMS['init_std'])))

def test_gate_rejects_outlier():
    f = EKFilterCore(PARAMS)
    before = f.state.copy()
    bad = LandmarkObservation(0, 5.0, 2.0)       # wildly inconsistent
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
    f.state = np.array([0.0, 0.0, 0.0])        # exactly on landmark 0
    before_P = f.P.copy()
    res = f.update(LandmarkObservation(0, 0.0, 0.0))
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
    f.state = np.array([-1.0, 0.0, 3.1])       # landmark 0 at (0,0) is straight ahead of +x
    # true heading 3.2 rad -> sensor reports a wrapped bearing near +3.08
    res = f.update(LandmarkObservation(0, 1.0, wrap(0.0 - 3.2)))
    assert res[0].accepted
    
def test_covariance_floor_prevents_collapse():
    f = EKFilterCore(PARAMS)
    for _ in range(2000):                       # 2000 updates at rest
        f.predict(0.03, {'speed': 0.0, 'steer': 0.0})
        f.update_vo(VOObservation(0.0, 0.0, 0.0))
    assert f.P[0, 0] > 1e-6                     # did not collapse to ~0
    
def test_imu_integrates_constant_rate():
    m = IMUMotionModel()
    for i in range(101):
        m.add_sample(0.5, i * 0.01)       # 0.5 rad/s for 1 s
    dth, dt = m.take()
    assert abs(dth - 0.5) < 1e-6 and abs(dt - 1.0) < 1e-6

def test_imu_falls_back_when_stream_patchy():
    m = IMUMotionModel()
    assert m.increment(1.0, 0.05, 0.0, 0.0) is None

def test_imu_bias_removed():
    m = IMUMotionModel(gyro_bias=0.1)
    for i in range(101):
        m.add_sample(0.1, i * 0.01)
    assert abs(m.take()[0]) < 1e-9
    
def _to_base(pose, pts_w):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    d = np.asarray(pts_w) - np.array([x, y])
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

def test_walls_correct_pose_at_corner():
    m = WallSensorModel()
    true = (1.0, 8.0, 0.3)                       # near the x=0 / y=9.72 corner
    pts_w = ([(0.0, y) for y in np.linspace(6.5, 9.5, 40)] +
             [(x, 9.72) for x in np.linspace(0.3, 3.0, 40)])
    pts = _to_base(true, pts_w)
    x = np.array([1.08, 7.93, 0.33]); P = np.diag([0.04, 0.04, 0.02])
    for _ in range(3):
        x, P, res = m.update(x, P, pts)
    assert res.accepted
    assert np.hypot(x[0] - true[0], x[1] - true[1]) < 0.03
    assert abs(x[2] - true[2]) < 0.02

def test_walls_ignore_glass():
    m = WallSensorModel()
    true = (3.0, 2.0, -math.pi / 2)              # facing the glass wall y = 0
    pts = _to_base(true, [(x, 0.0) for x in np.linspace(2.0, 4.0, 60)])
    x0 = np.array(true); P = np.diag([0.04, 0.04, 0.02])
    x, P2, res = m.update(x0, P, pts)
    assert not res.accepted and np.allclose(x, x0)

def test_walls_too_few_points_rejected():
    m = WallSensorModel()
    x, P, res = m.update(np.zeros(3), np.eye(3), np.zeros((3, 2)))
    assert not res.accepted
    
def test_single_wall_leaves_along_wall_coordinate_alone():
    m = WallSensorModel()
    true = (1.0, 5.0, 0.0)
    pts = _to_base(true, [(0.0, y) for y in np.linspace(4.0, 6.0, 60)])
    x0 = np.array([1.1, 5.0, 0.0]); P = np.diag([0.04, 0.04, 0.02])
    x, P2, res = m.update(x0, P, pts)
    assert res.accepted
    assert abs(x[0] - 1.0) < 0.01          # distance to the wall is corrected
    assert abs(x[1] - 5.0) < 1e-9          # sliding along the wall is not

def test_initial_pose_covariance_comes_from_the_message():
    from car_localization.localization_node import initial_cov_from_msg
    fallback = np.diag(np.square(PARAMS['init_std']))
    cov36 = [0.0] * 36
    cov36[0] = cov36[7] = 0.01      # Mission Control's declared start: 0.1 m
    cov36[35] = 0.0025              # 0.05 rad
    P = initial_cov_from_msg(cov36, fallback)
    assert np.allclose(P, np.diag([0.01, 0.01, 0.0025]))
    f = EKFilterCore(PARAMS)
    f.reset([0.38, 0.535, 1.5708], P)
    assert np.allclose(f.P, P)


def test_initial_pose_without_a_usable_covariance_uses_init_std():
    from car_localization.localization_node import initial_cov_from_msg
    fallback = np.diag(np.square(PARAMS['init_std']))
    assert np.allclose(initial_cov_from_msg([0.0] * 36, fallback), fallback)          # none sent
    bad = [0.0] * 36
    bad[0], bad[7], bad[35] = 0.01, -0.01, 0.01                                       # not positive
    assert np.allclose(initial_cov_from_msg(bad, fallback), fallback)
    assert np.allclose(initial_cov_from_msg([float('nan')] * 36, fallback), fallback)

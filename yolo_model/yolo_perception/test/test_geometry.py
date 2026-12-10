import numpy as np
import pytest

from yolo_perception.geometry import apply, box_depth, make_transform, pixel_to_camera, quat_to_matrix, scale_box


def test_box_depth_uses_median_of_valid_centre():
    d = np.full((100, 100), 3.0, np.float32)
    d[40:60, 40:60] = 2.0                      # card in the centre, wall behind it at the edges
    z, frac = box_depth(d, (30, 30, 70, 70))   # central half = 40..60 -> only the card
    assert z == pytest.approx(2.0) and frac == 1.0


def test_box_depth_refuses_mostly_invalid():
    d = np.full((100, 100), np.nan, np.float32)
    d[50, 50] = 2.0
    z, frac = box_depth(d, (30, 30, 70, 70))
    assert z is None and frac < 0.3


def test_box_depth_ignores_inf_and_too_close():
    d = np.full((100, 100), 2.5, np.float32)
    d[40:50, 40:60] = np.inf
    d[50:52, 40:60] = 0.05
    z, _ = box_depth(d, (30, 30, 70, 70))
    assert z == pytest.approx(2.5)


def test_scale_box_to_half_resolution_depth():
    assert scale_box((100, 50, 200, 150), (720, 1280), (360, 640)) == (50, 25, 100, 75)


def test_pixel_to_camera_pinhole():
    K = np.array([[500.0, 0, 320], [0, 500.0, 192], [0, 0, 1]])
    np.testing.assert_allclose(pixel_to_camera(420, 92, 2.0, K), [0.4, -0.4, 2.0])


def test_quaternion_yaw_90():
    s = np.sqrt(0.5)
    np.testing.assert_allclose(quat_to_matrix(0, 0, s, s), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_make_transform_and_apply():
    s = np.sqrt(0.5)
    T = make_transform((1, 2, 0), (0, 0, s, s))          # yaw 90 deg, then shift
    np.testing.assert_allclose(apply(T, np.array([1.0, 0, 0])), [1, 3, 0], atol=1e-12)


def test_optical_to_map_quaternion():
    """The usual camera mount: optical frame (z forward, x right, y down) on a robot facing map +x."""
    # quaternion of R = [[0,0,1],[-1,0,0],[0,-1,0]] (REP 103 optical -> body), i.e. (-0.5, 0.5, -0.5, 0.5)
    R = quat_to_matrix(-0.5, 0.5, -0.5, 0.5)
    np.testing.assert_allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-12)   # forward -> map x
    np.testing.assert_allclose(R @ [1, 0, 0], [0, -1, 0], atol=1e-12)  # right -> map -y


def test_range_bearing_positive_to_the_left():
    from yolo_perception.geometry import range_bearing
    r, b = range_bearing(np.array([3.0, 3.0, -0.2]))     # ahead and to the left; height ignored
    assert r == pytest.approx(np.hypot(3, 3)) and b == pytest.approx(np.pi / 4)
    assert range_bearing(np.array([2.0, -2.0, 0.0]))[1] == pytest.approx(-np.pi / 4)

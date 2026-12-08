import numpy as np
import pytest
from conftest import K, T_MAP_CAM, det, star_image

from yolo_perception.core import CoreParams, PerceptionCore, parse_class_conf

FRAME = np.full((384, 640, 3), 200, np.uint8)
CARD = (370, 142, 470, 242)          # centred at pixel (420, 192): 0.4 m right of the optical axis at 2 m


def test_card_position_in_map(depth_2m):
    res = PerceptionCore().process(0.0, FRAME, [det('SAFE', 0.9, CARD)], depth_2m, K, T_MAP_CAM)
    (s,) = res.standees
    # camera point (0.4, 0, 2.0) -> map: x = 1 + 2.0, y = 2 - 0.4
    assert (s.x, s.y) == pytest.approx((3.0, 1.6))
    assert s.target_class == 1 and s.range_m == pytest.approx(np.hypot(0.4, 2.0))


@pytest.mark.parametrize('name,conf,expected', [
    ('SAFE', 0.55, 1), ('SAFE', 0.45, 0),          # report_conf 0.5
    ('THREAT', 0.55, 0), ('THREAT', 0.65, 4),      # THREAT needs 0.6
    ('INJURED', 0.7, 2), ('HOSTAGE', 0.7, 3)])
def test_class_thresholds(depth_2m, name, conf, expected):
    res = PerceptionCore().process(0.0, FRAME, [det(name, conf, CARD)], depth_2m, K, T_MAP_CAM)
    assert res.standees[0].target_class == expected


def test_never_publishes_a_guessed_position(depth_2m):
    core = PerceptionCore()
    cards = [det('SAFE', 0.9, CARD)]
    assert core.process(0, FRAME, cards, None, K, T_MAP_CAM).dropped == {'no depth image': 1}
    assert core.process(0, FRAME, cards, depth_2m, None, T_MAP_CAM).dropped == {'no camera info': 1}
    assert core.process(0, FRAME, cards, depth_2m, K, None).dropped == {'no transform': 1}
    nan = np.full_like(depth_2m, np.nan)
    assert core.process(0, FRAME, cards, nan, K, T_MAP_CAM).dropped == {'bad depth': 1}
    far = np.full_like(depth_2m, 9.0)
    assert core.process(0, FRAME, cards, far, K, T_MAP_CAM).dropped == {'too far': 1}


def test_depth_at_lower_resolution(depth_2m):
    half = depth_2m[::2, ::2]
    (s,) = PerceptionCore().process(0, FRAME, [det('SAFE', 0.9, CARD)], half, K, T_MAP_CAM).standees
    assert (s.x, s.y) == pytest.approx((3.0, 1.6))


def test_star_decided_once_after_five_agreeing_frames():
    core = PerceptionCore()
    img, star = star_image((30, 30, 220)), [det('star', 0.8, (500, 40, 560, 100))]   # red in BGR
    decided = [core.process(0.2 * i, img, star).exit_colour for i in range(8)]
    assert decided == [None] * 4 + ['RED'] + [None] * 3       # published once, on the 5th reading
    assert core.exit_colour == 'RED'


def test_star_needs_no_depth_or_transform():
    core = PerceptionCore()
    img, star = star_image((200, 120, 30)), [det('star', 0.8, (500, 40, 560, 100))]   # blue
    for i in range(5):
        res = core.process(0.2 * i, img, star)
    assert res.exit_colour == 'BLUE'


def test_reset_run_forgets_the_star():
    core = PerceptionCore()
    img, star = star_image((30, 30, 220)), [det('star', 0.8, (500, 40, 560, 100))]
    for i in range(5):
        core.process(0.2 * i, img, star)
    core.reset_run()
    assert core.exit_colour is None
    assert core.process(10.0, img, star).exit_colour is None   # a new run needs 5 new readings


def test_weak_star_is_not_read():
    core = PerceptionCore(CoreParams(star_conf=0.5))
    res = core.process(0, star_image((30, 30, 220)), [det('star', 0.3, (500, 40, 560, 100))])
    assert res.star_colours == []


def test_floor_sheet_colour_and_position(depth_2m):
    img = FRAME.copy()
    img[250:300, 300:420] = (200, 110, 40)                    # saturated blue sheet (BGR)
    res = PerceptionCore().process(0, img, [det('floor_square', 0.8, (300, 250, 420, 300))], depth_2m, K, T_MAP_CAM)
    (s,) = res.sheets
    assert s.colour == 'BLUE' and s.x == pytest.approx(3.0)


def test_parse_class_conf():
    assert parse_class_conf('THREAT=0.6, INJURED=0.4') == {'THREAT': 0.6, 'INJURED': 0.4}
    assert parse_class_conf('') == {}
    with pytest.raises(ValueError):
        parse_class_conf('threat=0.6')

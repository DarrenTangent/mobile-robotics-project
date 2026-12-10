import math

import pytest

from yolo_perception.report import ReportParams, TargetReport, write_atomic

SAFE, INJURED, HOSTAGE, THREAT, UNKNOWN = 1, 2, 3, 4, 0


def sightings(rep, x, y, cls, n, jitter=0.05):
    for i in range(n):
        rep.add(x + jitter * math.cos(i), y + jitter * math.sin(i), cls, float(i))


def test_metres_to_whole_cm_in_judges_format():
    rep = TargetReport()
    sightings(rep, 0.24, 0.37, INJURED, 3, jitter=0.0)
    assert rep.text() == 'INJURED, 24, 37\n'


def test_sightings_of_one_target_merge_and_vote():
    rep = TargetReport()
    sightings(rep, 2.0, 3.0, HOSTAGE, 6)
    sightings(rep, 2.1, 3.0, THREAT, 2)          # a few wrong-class frames
    sightings(rep, 2.0, 3.1, UNKNOWN, 4)         # unsure frames still help the position
    (e,) = rep.entries()
    assert e.name == 'HOSTAGE' and e.support == 12 and e.agreement == pytest.approx(0.75)


def test_targets_further_apart_than_the_radius_stay_separate():
    rep = TargetReport()
    sightings(rep, 1.0, 1.0, SAFE, 3)
    sightings(rep, 1.0, 2.0, SAFE, 3)
    assert len(rep.entries()) == 2


def test_too_few_votes_and_unknown_only_are_left_out_by_default():
    rep = TargetReport()
    sightings(rep, 1.0, 1.0, SAFE, 2)            # below min_votes
    sightings(rep, 4.0, 4.0, UNKNOWN, 10)
    assert rep.entries() == []


def test_unknown_as_fills_spare_lines_after_known_targets():
    rep = TargetReport(ReportParams(unknown_as='INJURED'))
    sightings(rep, 4.0, 4.0, UNKNOWN, 10)
    sightings(rep, 1.0, 1.0, SAFE, 3)
    assert [e.name for e in rep.entries()] == ['SAFE', 'INJURED']


def test_at_most_12_best_supported_first():
    rep = TargetReport()
    for k in range(15):
        sightings(rep, 0.5 + 0.4 * (k % 5) * 3, 0.5 + 2.0 * (k // 5), SAFE, 3 + k)
    out = rep.entries()
    assert len(out) == 12
    assert [e.support for e in out] == sorted((3 + k for k in range(15)), reverse=True)[:12]


def test_frame_change_offset_rotation_and_flip():
    # map origin at the court centre, map +x along the judges' +y
    rep = TargetReport(ReportParams(origin_x_m=3.19, origin_y_m=4.86, yaw_deg=90.0))
    assert rep.to_judges_cm(1.0, 0.0) == pytest.approx((319.0, 586.0))
    assert rep.to_judges_cm(0.0, 1.0) == pytest.approx((219.0, 486.0))
    flipped = TargetReport(ReportParams(flip_y=True))
    assert flipped.to_judges_cm(1.0, 2.0) == pytest.approx((100.0, -200.0))


def test_off_court_positions_are_clamped_or_dropped():
    rep = TargetReport()
    sightings(rep, -0.3, 5.0, SAFE, 3, jitter=0.0)     # 30 cm outside: clamped onto the edge
    sightings(rep, 3.0, 12.0, THREAT, 3, jitter=0.0)   # 2.3 m outside: a bad position, dropped
    assert rep.text() == 'SAFE, 0, 500\n'


def test_reset_and_bad_numbers():
    rep = TargetReport()
    rep.add(float('nan'), 1.0, SAFE)
    sightings(rep, 1.0, 1.0, SAFE, 3)
    rep.reset()
    assert rep.entries() == []
    with pytest.raises(ValueError):
        TargetReport(ReportParams(unknown_as='CAT'))


def test_write_atomic_replaces_whole_file(tmp_path):
    path = tmp_path / 'sub' / 'targets.csv'
    write_atomic(str(path), 'SAFE, 1, 2\n')
    write_atomic(str(path), 'INJURED, 24, 37\n')
    assert path.read_text() == 'INJURED, 24, 37\n'
    assert [p.name for p in path.parent.iterdir()] == ['targets.csv']

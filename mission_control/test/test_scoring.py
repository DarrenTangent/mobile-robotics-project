from math import inf

import pytest

from mission_control.scoring import (
    ExitPolicy,
    Report,
    SearchLeg,
    best_search_leg,
    exit_points,
    flat_target_gain,
    net_gain,
    report_value,
)

ONE_LIKELY_REPORT = 0.5 * 80 / 12
NINE_ON_TIME_ONE_FAILED = (1.0,) * 9 + (inf,)


@pytest.mark.parametrize(
    ("arrival", "points"),
    [(0, 25), (300, 25), (360, 23), (420, 21), (600, 15), (600.001, 0), (inf, 0)],
)
def test_exit_points_follow_the_scoring_sheet(arrival, points):
    assert exit_points(arrival, 600) == pytest.approx(points)


def test_exit_points_with_a_deadline_before_full_credit_ends():
    assert exit_points(200, 250) == 25
    assert exit_points(250, 250) == 25
    assert exit_points(250.001, 250) == 0


def test_report_value():
    assert report_value([]) == 0
    assert report_value([Report(1.0, 1.0)]) == pytest.approx(80 / 12)
    assert report_value([Report(0.5, 0.25)] * 12) == pytest.approx(30)
    with pytest.raises(ValueError):
        report_value([Report(1.0, 1.0)] * 13)


def test_worked_decision_net_gain():
    assert net_gain(ONE_LIKELY_REPORT, [420], [360], 600) == pytest.approx(4 / 3)
    risky = [420] * 9 + [inf]
    assert net_gain(ONE_LIKELY_REPORT, risky, [360], 600) == pytest.approx(-0.7667, abs=1e-4)


def test_worked_decision_searches_when_the_leg_is_sure():
    leg = SearchLeg(ONE_LIKELY_REPORT, drive_to_viewpoint=20, observe=20, drive_to_exit=20)
    assert best_search_leg(360, 0, [leg], ExitPolicy()) == 0


def test_worked_decision_exits_when_the_leg_may_miss_the_deadline():
    leg = SearchLeg(ONE_LIKELY_REPORT, drive_to_viewpoint=20, observe=20, drive_to_exit=20)
    policy = ExitPolicy(drive_time_ratios=NINE_ON_TIME_ONE_FAILED)
    assert best_search_leg(360, 0, [leg], policy) is None


def test_leg_below_arrival_probability_is_ineligible_despite_positive_gain():
    leg = SearchLeg(20, drive_to_viewpoint=100, observe=0, drive_to_exit=100)
    ratios = (1.0, 4.0)
    assert best_search_leg(0, 60, [leg], ExitPolicy(600, 0.5, ratios)) == 0, (
        "delta is positive once q allows the 50% arrival"
    )
    assert best_search_leg(0, 60, [leg], ExitPolicy(drive_time_ratios=ratios)) is None


def test_highest_net_gain_wins_and_ties_go_to_the_first_leg():
    def leg(gain):
        return SearchLeg(gain, drive_to_viewpoint=10, observe=1, drive_to_exit=10)

    assert best_search_leg(0, 20, [leg(1), leg(3), leg(2)], ExitPolicy()) == 1
    assert best_search_leg(0, 20, [leg(1), leg(3), leg(3)], ExitPolicy()) == 1


def test_no_legs_means_exit():
    assert best_search_leg(0, 20, [], ExitPolicy()) is None


def test_failed_ratio_on_a_zero_second_drive_is_not_nan():
    leg = SearchLeg(5, drive_to_viewpoint=0, observe=0, drive_to_exit=0)
    policy = ExitPolicy(drive_time_ratios=(inf,))
    assert best_search_leg(100, 0, [leg], policy) == 0, "a drive that takes no time cannot fail"


def test_flat_target_gain_shares_the_unfound_standees_among_unvisited_viewpoints():
    likely = Report(0.5, 0.5)
    assert flat_target_gain(0, 4, likely) == pytest.approx(3 * ONE_LIKELY_REPORT)
    assert flat_target_gain(8, 2, likely) == pytest.approx(2 * ONE_LIKELY_REPORT)
    assert flat_target_gain(12, 3, likely) == 0
    assert flat_target_gain(15, 3, likely) == 0, "more distinct standees than slots"
    assert flat_target_gain(0, 0, likely) == 0

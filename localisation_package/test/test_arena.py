"""The landmark map: ExitClue colour codes -> corner-zone sheet centres."""
import pytest

from car_localization.core import arena

# Court 6.38 m (x, red -> yellow) by 9.72 m (y, red -> green); sheets
# 0.76 m along x by 1.07 m along y, one in each corner.
EXPECTED = {
    1: (0.38, 0.535),    # RED, at the map origin corner
    2: (6.00, 9.185),    # BLUE, diagonally opposite red
    3: (0.38, 9.185),    # GREEN, along +y from red
    4: (6.00, 0.535),    # YELLOW, along +x from red
}


def test_ids_are_exit_clue_codes():
    assert (arena.RED, arena.BLUE, arena.GREEN, arena.YELLOW) == (1, 2, 3, 4)
    assert sorted(arena.LANDMARKS) == [1, 2, 3, 4]


@pytest.mark.parametrize('lid', sorted(EXPECTED))
def test_id_maps_to_sheet_centre(lid):
    x, y = arena.LANDMARKS[lid]
    assert x == pytest.approx(EXPECTED[lid][0], abs=1e-9)
    assert y == pytest.approx(EXPECTED[lid][1], abs=1e-9)


def test_parameter_arrays_match_the_map():
    ids, xs, ys = arena.landmark_arrays()
    assert ids == [1, 2, 3, 4]
    assert all(isinstance(v, float) for v in xs + ys)
    for i, x, y in zip(ids, xs, ys):
        assert (x, y) == pytest.approx(EXPECTED[i], abs=1e-9)


def test_config_file_matches_the_map():
    yaml = pytest.importorskip('yaml')
    import os
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'localization.yaml')
    with open(path) as f:
        p = yaml.safe_load(f)['localization_node']['ros__parameters']
    got = {int(i): (x, y) for i, x, y in zip(p['landmark_ids'], p['landmark_x'], p['landmark_y'])}
    assert sorted(got) == [1, 2, 3, 4]
    for i, xy in got.items():
        assert xy == pytest.approx(EXPECTED[i], abs=1e-9)

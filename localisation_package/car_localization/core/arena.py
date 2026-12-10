"""Court geometry in the map frame, and the landmark map derived from it.

The map frame is the one fixed by mapping_package/config/arena.yaml:
  origin  the court corner inside the red zone;
  +x      along the short wall from red to yellow;
  +y      along the long wall, towards green.

Landmarks are the centres of the four coloured corner-zone floor sheets.
Their ids are the ExitClue colour codes that Perception puts in
sensor/landmark_observations: RED=1, BLUE=2, GREEN=3, YELLOW=4.

Assumption: each sheet lies with its 0.76 m side along x (the short wall)
and its 1.07 m side along y (the long wall), flush in its corner. If the
sheets lie the other way round, swap ZONE_X_M and ZONE_Y_M.
"""
import math

COURT_X_M = 6.38          # short side, red -> yellow (arena.yaml court_width_m)
COURT_Y_M = 9.72          # long side, red -> green (arena.yaml court_length_m)
ZONE_X_M = 0.76           # sheet side along x (arena.yaml zone_width_m)
ZONE_Y_M = 1.07           # sheet side along y (arena.yaml zone_length_m)

# ExitClue colour codes (first_responder_interfaces/msg/ExitClue.msg)
RED, BLUE, GREEN, YELLOW = 1, 2, 3, 4
COLOUR_IDS = {'red': RED, 'blue': BLUE, 'green': GREEN, 'yellow': YELLOW}

_NEAR_X = ZONE_X_M / 2.0
_FAR_X = COURT_X_M - ZONE_X_M / 2.0
_NEAR_Y = ZONE_Y_M / 2.0
_FAR_Y = COURT_Y_M - ZONE_Y_M / 2.0

# {ExitClue colour code: (x, y)} of each sheet centre, in metres
LANDMARKS = {
    RED: (_NEAR_X, _NEAR_Y),
    BLUE: (_FAR_X, _FAR_Y),
    GREEN: (_NEAR_X, _FAR_Y),
    YELLOW: (_FAR_X, _NEAR_Y),
}

# Start pose [x, y, yaw] for each zone: the sheet centre, facing down the
# long axis of the court into the arena (+y from the red/yellow end, -y from
# the green/blue end). The sheet's long side runs along y, so that is the
# way a car parked on it is expected to point.
START_POSES = {
    'red': [LANDMARKS[RED][0], LANDMARKS[RED][1], math.pi / 2.0],
    'yellow': [LANDMARKS[YELLOW][0], LANDMARKS[YELLOW][1], math.pi / 2.0],
    'blue': [LANDMARKS[BLUE][0], LANDMARKS[BLUE][1], -math.pi / 2.0],
    'green': [LANDMARKS[GREEN][0], LANDMARKS[GREEN][1], -math.pi / 2.0],
}


def start_pose(zone):
    """Start pose [x, y, yaw] for a zone name (red, yellow, blue, green)."""
    key = zone.strip().lower()
    if key not in START_POSES:
        raise ValueError('unknown start zone %r, expected one of %s'
                         % (zone, ', '.join(sorted(START_POSES))))
    return list(START_POSES[key])


def landmark_arrays():
    """The landmark map as the parallel lists the node takes as parameters."""
    ids = sorted(LANDMARKS)
    return (ids, [float(LANDMARKS[i][0]) for i in ids],
            [float(LANDMARKS[i][1]) for i in ids])

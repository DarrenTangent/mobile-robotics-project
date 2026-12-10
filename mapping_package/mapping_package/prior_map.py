# Copyright 2026 Kiran
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
The prior map for Navigation: the premap grid moved into the court frame.

The court fit (``walls.py``) gives the map frame: origin at the corner of
``corner_zones_ccw[0]``, axes along the court walls, true metres.  This
module resamples the premap grid into that frame and cleans it up:

- outside the fitted court, and on the walls themselves, every cell is
  occupied, so the court is closed even where a wall is glass or was seen
  smeared;
- inside, within ``landmarks.wall_exclusion_band_m`` of a wall, cells are
  free unless unobserved: the smeared wall points there are not obstacles;
- elsewhere inside, the premap grid decides: occupied, free or unknown.

The result is written as a ``nav2_map_server`` map (trinary PGM plus YAML)
and a short report of the fit.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from mapping_package.config import ArenaConfig, MappingConfig
from mapping_package.grid import LogOddsGrid
from mapping_package.io_utils import atomic_write_bytes, save_yaml
from mapping_package.premap import OCCUPANCY_FREE, OCCUPANCY_OCCUPIED, OCCUPANCY_UNKNOWN
from mapping_package.walls import CourtFit
import numpy as np

# Space kept around the court in the map image, metres.
MARGIN_M = 0.5
# Drawn thickness of each court wall, metres (outward from the fitted line).
WALL_THICKNESS_M = 0.10
# Trinary PGM pixel values, as nav2_map_server reads them with negate 0.
PGM_OCCUPIED = 0
PGM_FREE = 254
PGM_UNKNOWN = 205


@dataclasses.dataclass(frozen=True)
class PriorMap:
    """
    The prior map in the court frame.

    Fields
        values:       int8 array [iy, ix]: 100 occupied, 0 free, -1 unknown;
                      row 0 at the lowest y.
        resolution_m: cell edge length.
        origin_xy:    map-frame position of the lower left corner of cell (0, 0).
    """

    values: np.ndarray
    resolution_m: float
    origin_xy: tuple[float, float]

    def counts(self) -> dict[str, int]:
        """Return how many cells are occupied, free and unknown."""
        return {
            'occupied': int((self.values == OCCUPANCY_OCCUPIED).sum()),
            'free': int((self.values == OCCUPANCY_FREE).sum()),
            'unknown': int((self.values == OCCUPANCY_UNKNOWN).sum()),
        }


def build_prior_map(
    grid: LogOddsGrid, fit: CourtFit, arena: ArenaConfig, config: MappingConfig
) -> PriorMap:
    """
    Resample the premap grid into the court frame and clean it (module note).

    Inputs:  the premap grid (in the premap frame), its court fit, and the
             two configs.
    Outputs: a PriorMap covering the court plus MARGIN_M on every side.
    """
    res = grid.resolution_m
    first_long = arena.first_wall == 'long'
    size_x = arena.court_length_m if first_long else arena.court_width_m
    size_y = arena.court_width_m if first_long else arena.court_length_m
    nx = int(math.ceil((size_x + 2 * MARGIN_M) / res))
    ny = int(math.ceil((size_y + 2 * MARGIN_M) / res))
    origin = (-MARGIN_M, -MARGIN_M)
    xs = origin[0] + (np.arange(nx) + 0.5) * res
    ys = origin[1] + (np.arange(ny) + 0.5) * res
    mx, my = np.meshgrid(xs, ys)                       # [iy, ix]
    centres = np.stack([mx.ravel(), my.ravel()], 1)

    # Sample the premap grid at each map cell centre (nearest cell).
    source = np.full(len(centres), OCCUPANCY_UNKNOWN, dtype=np.int8)
    ix, iy, inside = grid.world_to_cell(fit.map_to_odom(centres))
    free = grid.free_mask(config.grid.p_free)
    occupied = grid.occupied_mask(config.grid.p_occupied)
    source[inside & free[iy, ix]] = OCCUPANCY_FREE
    source[inside & occupied[iy, ix]] = OCCUPANCY_OCCUPIED
    source = source.reshape(ny, nx)

    # Distance inside the court from the nearest wall (negative outside).
    inset = np.minimum.reduce([mx, size_x - mx, my, size_y - my])
    values = source.copy()
    band = (inset >= 0.0) & (inset < config.landmarks.wall_exclusion_band_m)
    values[band & (source != OCCUPANCY_UNKNOWN)] = OCCUPANCY_FREE
    values[inset < 0.0] = OCCUPANCY_OCCUPIED
    # The walls: a strip just outside each edge is already occupied above;
    # make sure the strip is at least WALL_THICKNESS_M and on the line.
    values[(inset < 0.0) & (inset > -WALL_THICKNESS_M)] = OCCUPANCY_OCCUPIED
    return PriorMap(values=values, resolution_m=res, origin_xy=origin)


def save_prior_map(prior: PriorMap, folder: str | Path, name: str = 'prior_map') -> Path:
    """
    Write ``<name>.pgm`` and ``<name>.yaml`` for nav2_map_server.

    Inputs:  the map, the output folder, and the file stem.
    Outputs: the path of the YAML file.
    Errors:  DataFileError if a file cannot be written.
    """
    folder = Path(folder)
    pixels = np.full(prior.values.shape, PGM_UNKNOWN, dtype=np.uint8)
    pixels[prior.values == OCCUPANCY_FREE] = PGM_FREE
    pixels[prior.values == OCCUPANCY_OCCUPIED] = PGM_OCCUPIED
    pixels = pixels[::-1]                              # PGM row 0 is the top (highest y)
    height, width = pixels.shape
    header = f'P5\n{width} {height}\n255\n'.encode('ascii')
    atomic_write_bytes(folder / f'{name}.pgm', header + pixels.tobytes())
    yaml_path = folder / f'{name}.yaml'
    save_yaml(yaml_path, {
        'image': f'{name}.pgm',
        'mode': 'trinary',
        'resolution': float(prior.resolution_m),
        'origin': [float(prior.origin_xy[0]), float(prior.origin_xy[1]), 0.0],
        'negate': 0,
        'occupied_thresh': 0.65,
        'free_thresh': 0.25,
    })
    return yaml_path


def fit_report(fit: CourtFit, arena: ArenaConfig, prior: PriorMap) -> dict:
    """Return the court fit and map summary as plain data for a YAML report."""
    t = fit.t_odom_map
    return {
        'court': {
            'length_m': round(fit.length_m / fit.scale, 4),
            'width_m': round(fit.width_m / fit.scale, 4),
            'expected_length_m': arena.court_length_m,
            'expected_width_m': arena.court_width_m,
            'odom_scale': round(fit.scale, 5),
        },
        'walls': [{
            'from': arena.corner_zones_ccw[k],
            'to': arena.corner_zones_ccw[(k + 1) % 4],
            'inferred': w.inferred,
            'inliers': w.n_inliers,
            'rms_m': round(w.rms_m, 4),
        } for k, w in enumerate(fit.walls)],
        'corners_map_m': {c: [round(x, 4), round(y, 4)]
                          for c, (x, y) in fit.corners_map().items()},
        'corners_premap_m': {c: [round(x, 4), round(y, 4)]
                             for c, (x, y) in fit.corners_odom.items()},
        't_premap_map': {'x': round(t.tx, 4), 'y': round(t.ty, 4),
                         'yaw_deg': round(math.degrees(t.yaw), 3)},
        'warnings': list(fit.warnings),
        'map_cells': prior.counts(),
    }


def save_report(report: dict, path: str | Path) -> None:
    """Write the report YAML."""
    save_yaml(path, report)

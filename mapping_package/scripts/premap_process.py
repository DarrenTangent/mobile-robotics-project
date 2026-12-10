#!/usr/bin/env python3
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
Turn a premap recording into the prior map for Navigation.

    ros2 run mapping_package premap_process.py ~/premap/run2/raw_grid.npz

Reads ``raw_grid.npz``, fits the court walls, and writes next to it (or to
``--out``):

- ``prior_map.pgm`` and ``prior_map.yaml``: the map in the court frame
  (origin at the corner of ``corner_zones_ccw[0]``), for nav2_map_server,
  which publishes it as ``/map``;
- ``premap_report.yaml``: the court fit (size, scale, walls, corners) and
  map cell counts.

Not ROS: no node is started.  Exit code 0 on success, 1 on an error (the
message says what to try).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.errors import MappingError
from mapping_package.io_utils import load_raw_grid
from mapping_package.prior_map import build_prior_map, fit_report, save_prior_map, save_report
from mapping_package.walls import fit_court_in_grid
import numpy as np


def _default_config_dir() -> str:
    """Return the installed config folder, or the source one next to this script."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('mapping_package'), 'config')
    except Exception:  # not installed or no ament: use the source tree
        return str(Path(__file__).resolve().parent.parent / 'config')


def main(argv: list[str] | None = None) -> int:
    """Run the tool; see the module note."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('raw_grid', help='raw_grid.npz from premap_builder')
    parser.add_argument('--out', help='output folder (default: the raw_grid folder)')
    parser.add_argument('--config', default=_default_config_dir(),
                        help='folder with arena.yaml and mapping.yaml')
    args = parser.parse_args(argv)

    raw_path = Path(os.path.expanduser(args.raw_grid))
    out = Path(os.path.expanduser(args.out)) if args.out else raw_path.parent
    try:
        arena = load_arena_config(Path(args.config) / 'arena.yaml')
        config = load_mapping_config(Path(args.config) / 'mapping.yaml')
        grid = load_raw_grid(raw_path).to_grid()
        fit = fit_court_in_grid(grid, arena, config, rng=np.random.default_rng(0))
        prior = build_prior_map(grid, fit, arena, config)
        out.mkdir(parents=True, exist_ok=True)
        map_yaml = save_prior_map(prior, out)
        report = fit_report(fit, arena, prior)
        save_report(report, out / 'premap_report.yaml')
    except MappingError as exc:
        print(exc, file=sys.stderr)
        return 1

    court = report['court']
    print(f"court {court['length_m']:.3f} x {court['width_m']:.3f} m "
          f"(expected {court['expected_length_m']} x {court['expected_width_m']}), "
          f"odom scale {court['odom_scale']:.4f}")
    for wall in report['walls']:
        state = 'inferred' if wall['inferred'] else f"{wall['inliers']} points"
        print(f"  wall {wall['from']} -> {wall['to']}: {state}")
    for warning in report['warnings']:
        print(f'  warning: {warning}')
    print(f'map {map_yaml} ({report["map_cells"]})')
    print(f'report {out / "premap_report.yaml"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

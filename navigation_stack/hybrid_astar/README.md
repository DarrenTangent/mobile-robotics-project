# hybrid_astar: path planning prototype

A Python model of the **Nav2 Smac Hybrid-A\*** planner, set up for our car. It doesn't need ROS. Use it to:

- **Tune** turning radius, footprint, inflation and penalties on random arenas before touching Nav2. The parameter names match `SmacPlannerHybrid`, so tuned values copy straight into the Nav2 YAML.
- **Test** the CLAUDE.md rules: no path crosses a lethal or keep-out cell, the car never reverses, the car never turns tighter than it can, and the whole car ends inside the exit zone.
- **Reuse** the Dubins code for the Cost Service. It needs the Dubins length from the car's pose to each goal.

This is a prototype for design and tuning. On the car, Nav2's C++ Smac planner does the planning.

## How it works

| Piece | File | What it does |
| --- | --- | --- |
| Config | [config/hybrid_astar.yaml](config/hybrid_astar.yaml), [config.py](config.py) | All tunables, loaded and checked. Refuses a footprint whose padded half-width is ≥ 0.4 m, and any motion model other than forward-only Dubins |
| Costmap | [costmap.py](costmap.py) | Occupancy grid → Nav2-style costs: lethal 254, inscribed 253, decaying inflation, unknown 255 (blocked). Keep-out zones are lethal |
| Collision | [collision.py](collision.py) | Checks the full padded **rectangle** footprint, not a circle, which is what lets the car fit through the 0.8 m gaps |
| Dubins | [dubins.py](dubins.py) | Shortest forward-only path between two poses (LSL, RSR, LSR, RSL, RLR, LRL) |
| Planner | [planner.py](planner.py) | Hybrid-A*, described below |
| Arena | [arena.py](arena.py) | Random 7 × 10 m arenas following the scoring-sheet rules (demo and tests only) |

How the planner works:

- **Search:** it explores `(x, y, heading)` and moves in three primitives: full left, straight, full right at `minimum_turning_radius`. It never reverses and never spins on the spot.
- **Cost:** each step's cost is its length, raised near obstacles (`cost_penalty`) and for turns (`non_straight_penalty`, `change_penalty`).
- **Heuristic:** it uses the larger of two estimates of distance to the goal: an obstacle-aware 2D grid search and an obstacle-free Dubins length.
- **Finishing:** near the goal it periodically tries a direct Dubins path to the exact goal pose (the analytic expansion), and accepts it if the whole footprint stays clear.

## Usage

```bash
pip install -r requirements.txt

python demo.py                      # random arena: start zone -> random exit zone
python demo.py --seed 7             # reproducible arena
python demo.py --goal viewpoint     # plan to a random free pose
python demo.py --no-exit-known      # all non-start zones are keep-out (before the star is seen)
python demo.py --start red --exit yellow

python -m unittest discover -s tests -v
```

Plots are saved to `output/`, which git ignores.

## ⚠️ Placeholders

Values marked **TBD** in the YAML are guesses: the car's length, width, base_link offset and minimum turning radius, plus standee and obstacle sizes. Measure them before trusting a result. Set `minimum_turning_radius` from `R(v_max)` in [../math_model](../math_model/), plus a margin, not from the low-speed radius.

The arena frame here has its origin at the lower-left corner and is a convenience for testing. On the day, the world frame comes from the start zone and the car's initial heading, so zone positions must come from launch parameters.

## Mapping to Nav2

| Here | Nav2 `SmacPlannerHybrid` / costmap |
| --- | --- |
| `minimum_turning_radius`, `motion_model_for_search: DUBIN`, `angle_quantization_bins` | Same names |
| `non_straight_penalty`, `change_penalty`, `cost_penalty` | Same names |
| `analytic_expansion_ratio`, `analytic_expansion_max_length` | Same names |
| `max_iterations`, `max_planning_time`, `allow_unknown` | Same names (`allow_unknown: false`) |
| `inflation_radius`, `cost_scaling_factor` | `inflation_layer` |
| `footprint_padding`, length / width / base_link offset | `footprint_padding`, `footprint` polygon |
| `primitive_length` | No direct equivalent: Nav2 derives it from the costmap resolution |
| Keep-out rectangles | Keepout costmap filter |

## Next steps

- Smooth paths (Nav2 has a smoother, but this prototype doesn't).
- Load a real `/map` from a ROS bag instead of generated arenas.
- The Cost Service is built in [../first_responder_navigation](../first_responder_navigation/). It uses a copy of `dubins.py`, so keep the two identical (a test checks this).

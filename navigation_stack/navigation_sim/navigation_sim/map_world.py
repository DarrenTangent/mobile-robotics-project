"""The simulated world taken from a Mapping prior map, for the integration test. ROS-free.

The integration test runs Mapping's real nodes (map server, live_map relay,
viewpoint_node) on a prior map file, and the simulator drives the car in the
world that map describes:

- `load_map_yaml`: read a nav2 map_server file (``prior_map.yaml`` + PGM), as
  Mapping's ``premap_process.py`` writes it. Values 100 occupied, 0 free,
  -1 unknown, row 0 at the lowest y.
- `obstacles_from_grid`: occupied blobs inside the court become rectangles
  (what the car can bump into and the camera sees).
- `arena_from_map`: a sim_core Arena on those obstacles, with standees leaning
  on their faces and one carrying the exit star.
- `write_map`: a test prior map in the same file format, from rectangles, so
  the suite also runs without a real premap.

All coordinates are Mapping's court frame (``mapping_package/config/arena.yaml``):
origin at the court corner of the first zone in ``corner_zones_ccw``.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .sim_core import CLASSES, COLOURS, Arena, Rect, rect_distance

OCCUPIED, FREE, UNKNOWN = 100, 0, -1
PGM_OCCUPIED, PGM_FREE, PGM_UNKNOWN = 0, 254, 205   # trinary, negate 0 (as mapping's prior_map.py)


# --------------------------------------------------------------------------- reading
def read_pgm(path: Path) -> np.ndarray:
    """Binary (P5) PGM, 8 bit, as uint8 [row, col], row 0 at the top of the image."""
    data = Path(path).read_bytes()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    if tokens[0] != b"P5":
        raise ValueError(f"{path}: only binary PGM (P5) is supported, got {tokens[0]!r}")
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval > 255:
        raise ValueError(f"{path}: 16-bit PGM not supported")
    pixels = np.frombuffer(data[pos + 1:pos + 1 + width * height], dtype=np.uint8)
    if pixels.size != width * height:
        raise ValueError(f"{path}: image data is shorter than {width} x {height}")
    return pixels.reshape(height, width)


def load_map_yaml(path) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """A nav2 map_server YAML -> (values int8 [iy, ix] row 0 lowest y, resolution, origin_xy)."""
    path = Path(path).expanduser()
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    image = Path(meta["image"])
    if not image.is_absolute():
        image = path.parent / image
    pixels = read_pgm(image).astype(float)
    p = (255.0 - pixels) / 255.0 if not int(meta.get("negate", 0)) else pixels / 255.0
    values = np.full(pixels.shape, UNKNOWN, dtype=np.int8)
    values[p > float(meta.get("occupied_thresh", 0.65))] = OCCUPIED
    values[p < float(meta.get("free_thresh", 0.25))] = FREE
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    if len(origin) > 2 and abs(float(origin[2])) > 1e-9:
        raise ValueError(f"{path}: rotated map origins are not supported")
    return values[::-1].copy(), float(meta["resolution"]), (float(origin[0]), float(origin[1]))


# --------------------------------------------------------------------------- obstacles
def obstacles_from_grid(values: np.ndarray, resolution: float, origin: Tuple[float, float], court: Rect,
                        wall_band: float = 0.15, min_area: float = 0.02) -> List[Rect]:
    """8-connected occupied blobs whose cells lie inside the court, less `wall_band` along the
    walls (the walls themselves come from the court rectangle), as bounding rectangles.
    Blobs smaller than `min_area` m^2 are noise."""
    ny, nx = values.shape
    xs = origin[0] + (np.arange(nx) + 0.5) * resolution
    ys = origin[1] + (np.arange(ny) + 0.5) * resolution
    x0, y0, x1, y1 = court
    inside_x = (xs > x0 + wall_band) & (xs < x1 - wall_band)
    inside_y = (ys > y0 + wall_band) & (ys < y1 - wall_band)
    occ = (values == OCCUPIED) & inside_y[:, None] & inside_x[None, :]
    seen = np.zeros_like(occ)
    rects: List[Rect] = []
    for iy, ix in zip(*np.nonzero(occ)):
        if seen[iy, ix]:
            continue
        seen[iy, ix] = True
        queue, cells = deque([(iy, ix)]), []
        while queue:
            cy, cx = queue.popleft()
            cells.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny_, nx_ = cy + dy, cx + dx
                    if 0 <= ny_ < ny and 0 <= nx_ < nx and occ[ny_, nx_] and not seen[ny_, nx_]:
                        seen[ny_, nx_] = True
                        queue.append((ny_, nx_))
        if len(cells) * resolution * resolution < min_area:
            continue
        cy, cx = np.array(cells).T
        rects.append((float(origin[0] + cx.min() * resolution), float(origin[1] + cy.min() * resolution),
                      float(origin[0] + (cx.max() + 1) * resolution), float(origin[1] + (cy.max() + 1) * resolution)))
    return rects


def cell_rects(values: np.ndarray, resolution: float, origin: Tuple[float, float], court: Rect,
               wall_band: float = 0.15, min_area: float = 0.02) -> List[Rect]:
    """The occupied cells inside the court (less `wall_band`) as rectangles: runs of cells along
    each row, merged with identical runs in the rows above. Follows the map's real shapes, so
    the simulated world matches /map exactly (bounding boxes of irregular blobs do not)."""
    ny, nx = values.shape
    xs = origin[0] + (np.arange(nx) + 0.5) * resolution
    ys = origin[1] + (np.arange(ny) + 0.5) * resolution
    x0, y0, x1, y1 = court
    occ = (values == OCCUPIED) & ((ys > y0 + wall_band) & (ys < y1 - wall_band))[:, None] \
        & ((xs > x0 + wall_band) & (xs < x1 - wall_band))[None, :]
    occ = _drop_small_blobs(occ, int(math.ceil(min_area / (resolution * resolution))))
    open_runs: dict = {}   # (c0, c1) -> [r0, r1]
    rects: List[Rect] = []

    def close(key, rows):
        c0, c1 = key
        rects.append((float(origin[0] + c0 * resolution), float(origin[1] + rows[0] * resolution),
                      float(origin[0] + (c1 + 1) * resolution), float(origin[1] + (rows[1] + 1) * resolution)))

    for r in range(ny):
        runs, c = [], 0
        row = occ[r]
        while c < nx:
            if row[c]:
                s = c
                while c + 1 < nx and row[c + 1]:
                    c += 1
                runs.append((s, c))
            c += 1
        nxt = {}
        for key in runs:
            nxt[key] = [open_runs[key][0], r] if key in open_runs else [r, r]
        for key, rows in open_runs.items():
            if key not in nxt:
                close(key, rows)
        open_runs = nxt
    for key, rows in open_runs.items():
        close(key, rows)
    return rects


def _drop_small_blobs(occ: np.ndarray, min_cells: int) -> np.ndarray:
    """occ without 8-connected blobs of fewer than min_cells cells (mapping noise: specks the
    car would never really hit; Navigation still keeps clear of them, they stay in /map)."""
    ny, nx = occ.shape
    keep = np.zeros_like(occ)
    seen = np.zeros_like(occ)
    for iy, ix in zip(*np.nonzero(occ)):
        if seen[iy, ix]:
            continue
        seen[iy, ix] = True
        queue, cells = deque([(iy, ix)]), []
        while queue:
            cy, cx = queue.popleft()
            cells.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a, b = cy + dy, cx + dx
                    if 0 <= a < ny and 0 <= b < nx and occ[a, b] and not seen[a, b]:
                        seen[a, b] = True
                        queue.append((a, b))
        if len(cells) >= min_cells:
            for cy, cx in cells:
                keep[cy, cx] = True
    return keep


def _occupied_fraction(values, resolution, origin, rect: Rect) -> float:
    ny, nx = values.shape
    c0 = max(0, int(math.floor((rect[0] - origin[0]) / resolution)))
    c1 = min(nx - 1, int(math.ceil((rect[2] - origin[0]) / resolution)) - 1)
    r0 = max(0, int(math.floor((rect[1] - origin[1]) / resolution)))
    r1 = min(ny - 1, int(math.ceil((rect[3] - origin[1]) / resolution)) - 1)
    if c0 > c1 or r0 > r1:
        return 0.0
    return float((values[r0:r1 + 1, c0:c1 + 1] == OCCUPIED).mean())


def _cells_occupied(values, resolution, origin, rect: Rect) -> bool:
    ny, nx = values.shape
    c0 = max(0, int(math.floor((rect[0] - origin[0]) / resolution)))
    c1 = min(nx - 1, int(math.floor((rect[2] - origin[0]) / resolution)))
    r0 = max(0, int(math.floor((rect[1] - origin[1]) / resolution)))
    r1 = min(ny - 1, int(math.floor((rect[3] - origin[1]) / resolution)))
    if c0 > c1 or r0 > r1:
        return True   # off the map
    return bool((values[r0:r1 + 1, c0:c1 + 1] == OCCUPIED).any())


def _standee_against_face(values, resolution, origin, o: Rect, face: int, width: float = 0.4,
                          depth: float = 0.1) -> Optional[Rect]:
    """A standee on free floor touching the real outline of blob o on one face (0 +x, 1 -x,
    2 +y, 3 -y): slid in from the bounding box edge until it meets occupied cells, so it leans
    against the object even when the blob is irregular. None if no free spot exists."""
    x0, y0, x1, y1 = o
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = min(width, (y1 - y0) if face in (0, 1) else (x1 - x0))
    if w < 0.2:
        return None
    step, best = resolution / 2, None
    for k in range(0, int(max(x1 - x0, y1 - y0) / step) + 1):
        d = k * step   # how far inside the bounding box the standee's inner edge is
        if face == 0:
            s = (x1 - d + 0.01, cy - w / 2, x1 - d + 0.01 + depth, cy + w / 2)
        elif face == 1:
            s = (x0 + d - 0.01 - depth, cy - w / 2, x0 + d - 0.01, cy + w / 2)
        elif face == 2:
            s = (cx - w / 2, y1 - d + 0.01, cx + w / 2, y1 - d + 0.01 + depth)
        else:
            s = (cx - w / 2, y0 + d - 0.01 - depth, cx + w / 2, y0 + d - 0.01)
        if _occupied_fraction(values, resolution, origin, s) > 0:
            break      # touched the object: the previous position leans against it
        best = s
    return best


def _standee_inside_face(o: Rect, face: int, width: float = 0.4, depth: float = 0.1) -> Rect:
    """A standee lying flush INSIDE obstacle o along one face (0 +x, 1 -x, 2 +y, 3 -y), no wider
    than the face: standees stand in the arena during the premap drive, so the prior map
    already contains them as part of the occupied blob."""
    x0, y0, x1, y1 = o
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if face in (0, 1):
        w, d = min(width, y1 - y0), min(depth, (x1 - x0) / 2)
        return (x1 - d, cy - w / 2, x1, cy + w / 2) if face == 0 else (x0, cy - w / 2, x0 + d, cy + w / 2)
    w, d = min(width, x1 - x0), min(depth, (y1 - y0) / 2)
    return (cx - w / 2, y1 - d, cx + w / 2, y1) if face == 2 else (cx - w / 2, y0, cx + w / 2, y0 + d)


def arena_from_map(values: np.ndarray, resolution: float, origin: Tuple[float, float], zones: dict,
                   start_zone: str, seed: Optional[int] = None, n_standees: int = 12,
                   zone_clearance: float = 0.5, wall_band: float = 0.15) -> Arena:
    """A sim Arena whose obstacles are the map's occupied cells. Standees stand on FREE floor
    against obstacle faces, as on the day: they are put out for each run after the premap, so
    /map does not hold them. Navigation learns of them only from the camera (point cloud) and
    Perception (YOLO, simulated); a different `seed` gives a different layout. Each standee is
    inside the court and `zone_clearance` from every zone; a random star and exit."""
    rng = np.random.default_rng(seed)
    b = np.array(list(zones.values()))
    court = (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))
    blobs = obstacles_from_grid(values, resolution, origin, court, wall_band=wall_band)
    if not blobs:
        raise ValueError("the map has no obstacles inside the court")
    # What the car can hit and the camera sees: the map's occupied cells themselves, so the
    # world matches /map exactly (a blob's bounding box is bigger than an irregular blob).
    obstacles = cell_rects(values, resolution, origin, court, wall_band=wall_band)
    candidates = [(i, f) for i in range(len(blobs)) for f in range(4)]
    rng.shuffle(candidates)
    groups: List[List[Rect]] = [[o] for o in blobs]
    standees: List[Rect] = []
    for i, face in candidates:
        if len(standees) >= n_standees:
            break
        s = _standee_against_face(values, resolution, origin, blobs[i], face)
        if s is None:
            continue                                   # no free floor against that face
        if not (court[0] + 0.05 <= s[0] and s[2] <= court[2] - 0.05 and court[1] + 0.05 <= s[1] and s[3] <= court[3] - 0.05):
            continue
        if any(rect_distance(s, z) < zone_clearance for z in zones.values()):
            continue
        if any(rect_distance(s, t) < 0.02 for t in standees):
            continue
        standees.append(s)
        groups[i].append(s)
    if not standees:
        raise ValueError("no obstacle face in the map has room for a standee")
    exits = [c for c in COLOURS if c in zones and c != start_zone]
    return Arena(court, dict(zones), start_zone, obstacles, standees,
                 [CLASSES[int(k)] for k in rng.integers(0, 4, len(standees))],
                 int(rng.integers(len(standees))), exits[int(rng.integers(len(exits)))], groups)


# --------------------------------------------------------------------------- writing
def rasterise(court: Rect, obstacles: Iterable[Rect], resolution: float = 0.05, margin: float = 0.5,
              unknown: Sequence[Rect] = ()) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Grid like Mapping's prior map: outside the court occupied, obstacles occupied, `unknown`
    rectangles -1, the rest free. Returns (values [iy, ix], origin_xy)."""
    x0, y0, x1, y1 = court
    origin = (x0 - margin, y0 - margin)
    nx = int(math.ceil((x1 - x0 + 2 * margin) / resolution))
    ny = int(math.ceil((y1 - y0 + 2 * margin) / resolution))
    xs = origin[0] + (np.arange(nx) + 0.5) * resolution
    ys = origin[1] + (np.arange(ny) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    values = np.full((ny, nx), FREE, dtype=np.int8)
    values[~((gx > x0) & (gx < x1) & (gy > y0) & (gy < y1))] = OCCUPIED

    def fill(rects, v, grow):
        for r0, s0, r1, s1 in rects:
            values[(gx >= r0 - grow) & (gx <= r1 + grow) & (gy >= s0 - grow) & (gy <= s1 + grow)] = v

    fill(unknown, UNKNOWN, 0.0)
    fill(obstacles, OCCUPIED, resolution / 2)   # cells touched, not just cells centred inside
    return values, origin


def write_map(values: np.ndarray, resolution: float, origin: Tuple[float, float], folder, name: str = "prior_map") -> Path:
    """Write ``<name>.pgm`` + ``<name>.yaml`` exactly as mapping_package.prior_map.save_prior_map."""
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    pixels = np.full(values.shape, PGM_UNKNOWN, dtype=np.uint8)
    pixels[values == FREE] = PGM_FREE
    pixels[values == OCCUPIED] = PGM_OCCUPIED
    pixels = pixels[::-1]
    height, width = pixels.shape
    (folder / f"{name}.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + pixels.tobytes())
    meta = {"image": f"{name}.pgm", "mode": "trinary", "resolution": float(resolution),
            "origin": [float(origin[0]), float(origin[1]), 0.0], "negate": 0,
            "occupied_thresh": 0.65, "free_thresh": 0.25}
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return path


def court_of(zones: dict) -> Rect:
    b = np.array([zones[c] for c in COLOURS if c in zones])
    return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())


def start_pose_in(zones: dict, colour: str) -> Tuple[float, float, float]:
    """The centre of `colour`'s zone, facing the court centre."""
    x0, y0, x1, y1 = zones[colour]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    k = court_of(zones)
    return cx, cy, math.atan2((k[1] + k[3]) / 2 - cy, (k[0] + k[2]) / 2 - cx)


# --------------------------------------------------------------------------- CLI
def zones_from_file(path) -> dict:
    """<colour>_zone_bounds from a shared zone file (``/**: ros__parameters:``)."""
    d = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    params = d.get("/**", {}).get("ros__parameters", d)
    return {c: tuple(float(v) for v in params[f"{c}_zone_bounds"]) for c in COLOURS if f"{c}_zone_bounds" in params}


def main(argv=None) -> int:
    """make_test_map: a prior map in Mapping's format from a random simulated arena.

        ros2 run navigation_sim make_test_map --zones arena_zones_court.yaml --seed 1 -o ~/itest_map
    """
    import argparse
    from .sim_core import generate_arena

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", required=True, help="zone file in the map (court) frame")
    ap.add_argument("--start", default="red", help="start zone (obstacles keep 1 m from every zone)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--unknown-strips", action="store_true",
                    help="add unknown strips along the walls, like the real premap (about 12%% unknown)")
    ap.add_argument("-o", "--output", required=True, help="folder for prior_map.pgm / prior_map.yaml")
    a = ap.parse_args(argv)
    zones = zones_from_file(a.zones)
    arena = generate_arena(zones, a.start, seed=a.seed)
    unknown = []
    if a.unknown_strips:
        x0, y0, x1, y1 = arena.court
        w = 0.35
        unknown = [(x0, y0 + 1.6, x0 + w, y1 - 1.6), (x1 - w, y0 + 1.6, x1, y1 - 1.6), (x0 + 1.6, y1 - w, x1 - 1.6, y1)]
    values, origin = rasterise(arena.court, arena.obstacles, unknown=unknown)
    path = write_map(values, 0.05, origin, a.output)
    n = values.size
    print(f"wrote {path}: court {arena.court}, {len(arena.obstacles)} obstacles, "
          f"{(values == UNKNOWN).sum() / n:.0%} unknown")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

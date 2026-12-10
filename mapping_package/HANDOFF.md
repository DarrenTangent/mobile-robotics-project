# HANDOFF: mapping_package (50.047 Mobile Robotics SAR car)

Snapshot: 2026-12-10, 13:10 SGT, fourth session. Source of truth: branch `feat/mapping` on `DarrenTangent/mobile-robotics-project`. Code head before this file: `d800ff3`. This file is the only change in its commit.

The previous handoff (third session, head `b9d494d`) still holds for architecture, frames, conventions and the twin. This file covers what changed since and where the work stands. Where they differ, this file wins.

## How to resume

- First message: "Read mapping_package/HANDOFF.md, verify it against feat/mapping, then continue with Next Steps."
- Standing rules from Kiran (keep them):
  - Go through the plan and get explicit approval before writing code, committing or pushing.
  - Write code only on `feat/mapping`. Other branches may be read.
  - Push only when Kiran says so, even if a stop hook asks. Approval to commit is not approval to push.
  - Style: direct and minimal, British spelling, no em dashes, no emoji, decisions as 2 or 3 options with a pick, mark unverified claims, never invent numbers, show results (numbers, images) before committing, Conventional Commits, leave README alone.
- Gates: as in the previous handoff (ament flake8 config from ament_lint humble, pydocstyle, pytest on sandbox Python and on 3.8 with numpy 1.17.4/PyYAML 5.3.1 and numpy 1.24.4/PyYAML 6.0.3, no new ruff findings in changed files). raw.githubusercontent.com sometimes returns 429 for the flake8 ini: retry after a pause and check the file starts with `[flake8]`.
- State at `d800ff3`: 622 tests pass on all three setups; flake8 and pydocstyle clean.

## Commits this session

- `11b3e91` feat(mapping): publish the heading correction from premap_builder
  - new `ros.premap_frame: premap` (must differ from map, odom and base frames);
  - node sends `odom -> premap` on `/tf_static` at start and whenever the correction changes; preview, `raw_grid.npz` frame_id and RViz fixed frame are `premap`;
  - status line ends with `heading: turned N/M, correction x y yaw, axis ...`.
- `d800ff3` fix(mapping): lock the court axis from pooled frames and limit grid range
  - `heading.lock_frames: 5`: axis found on the last 5 frames pooled, set once two pooled estimates agree;
  - `heading.relock_frames: 30`: after 30 window-edge frames, drop a lock that never turned a frame, or turn out an error past the window from a wide search (gain 1);
  - `cloud.grid_max_range_m: 4.0`: only points this close are marked; heading still uses `max_range_m: 8.0`;
  - node logs lock, unlock and recovery events.

## What the real runs showed (Jetson, empty court, all 2026-12-10)

1. Run with `max_range_m: 4.0` (before `d800ff3`): axis locked at -26.3 deg from one sparse early frame, `turned 0/1580`, map sheared. Fixed by the pooled lock.
2. Run with `d800ff3` defaults: recovery fired 10 times with turns of +-10 to 20 deg alternating in sign, final correction +22.9 deg, ghost walls. **The recovery step is harmful on real data: keep `relock_frames: 0`.**
3. Run with the bag (`relock_frames` 0 not yet applied, but no recoveries fired): lock at -2.5 deg, then `turned 0/523`. Per-frame tracking never matches on real data.

## Bag analysis (run 3, the decisive data)

Bag: `/mnt/project-files/bag.tgz` (405 MB; 705 clouds, /tf, /tf_static, 72 s, 31 m path). Cloud frame `zed_left_camera_frame`, 320x180. Analysis scripts in `/mnt/project-files/mapping/analysis/` (`extract.py` reads the bag with the pure-Python `rosbags` package and writes per-cloud xyz plus the interpolated `T_odom_cloud`; `replay.py` feeds them to `PremapRecorder`; the rest are the diagnostics below). Image: `/mnt/project-files/mapping/bag-run1-analysis.png`.

Findings:
- **Each frame is good.** Wall points within 4 m are crisp (p10 to p90 about 0.1 to 0.3 m at 3 to 4 m range) and vertical at all heights.
- **Odom position drifts about 0.7 to 0.9 m per lap.** The same top wall sits about 0.9 m apart between lap 1 and lap 2, and the right wall about 0.7 m; within one pass the top wall slides about 0.4 m. This, not heading, is what smears the walls (0.5 to 0.8 m thick in the grid).
- **Per-frame heading estimates scatter about +-5 deg** (near points, contrast > 1). Not explained by a time offset between cloud and TF (fitted lag about 0.13 s, explains almost nothing). No heading setting tried (window 2, 5, 8 deg; gain 0.1 to 0.6; min_contrast 0.25 or 0.5) made the grid better than no correction. **Recommendation: `heading.search_yaw_deg: 0`** until the drift is understood.
- **Odom attitude is unreliable:** pitch swings between -6 and -22 deg and z climbs 1.3 m on a flat floor. Levelling with the fixed start attitude instead of odom roll and pitch made no measurable difference, so it was not pursued.
- `map -> odom` from the ZED stays almost constant (yaw 0.8 to 1.2 deg, xy under 1 cm): the ZED's own map frame gives nothing better.
- **Wall fit on the odom-only grid:** clutter about 2.6 m behind the glass wall was taken for the glass wall. With points at x < -1.0 or -0.7 cut out, the fit passes: scale 0.992 / 1.006, width 6.32 / 6.41 m (arena 6.38), glass wall inferred. This confirms the answer-spec court size.
- On the full grid the fit still fails: faint bands inside the court (50 to 70 points, from smeared walls) get paired as walls. A rule dropping bands under half the strongest band fixed this grid but broke `test_skewed_wall_raises`, so it was reverted.
- Jetson time per frame with the node: mean about 105 to 135 ms, max about 320 ms, at a 10 Hz cloud.

## Uncommitted work (NOT on the branch; Kiran has not yet approved the commit)

Patch saved below and at `/mnt/project-files/mapping/commit5-wall-fit-and-court-size.diff`. 623 tests pass on all three setups; flake8, pydocstyle clean; no new ruff findings. Apply with `git apply` from the repo root, show Kiran, commit on approval.
- `arena.yaml`: court 9.72 x 6.38 m (Kiran: the answer spec is right; the 2026-12-09 tape gave 10.2 x 6.25).
- `walls._court_axis_angle`: reference is the line most inlier points agree with, not the longest line (a skewed wall copy had 199 points vs 198 for the true wall and set the axis 8 deg off).
- `walls._pick_axis`: a pair must leave the start within the corner-zone diagonal (times 1 + scale_error, plus the RANSAC threshold) of one wall; otherwise one wall is taken and the other inferred; falls back to the old choice so the corner check still reports a bad start.
- `walls._pick_walls`: chooses long/short by summed relative spacing error, an inferred wall counting as `scale_error`.
- New test `test_clutter_behind_the_glass_wall_is_not_taken_for_it` (fails on `d800ff3`, passes with the patch); `test_steeply_skewed_wall_is_not_a_wall` now passes with the new court size only because of the vote.

## Answer format (from Kiran, settled)

- Origin at the red court corner; +x along the short edge (638 cm) to yellow; +y along the long edge (972 cm) to green. This is exactly the mapping `map` frame, so the report converts metres to cm.
- CSV lines `CLASS, x, y` in cm, for example `INJURED, 24, 37`. Integer or decimal cm not stated.

## Hardware facts learnt

- Jetson has no hardware video encoder (`/dev/nvhost-msenc` missing): H264/H265 SVO recording crashes the ZED wrapper. Only lossless SVO (mode 0, CPU) is possible; untested.
- ZED wrapper 4.0.x, SDK 4.0.8, `zed_interfaces` package. SDK clamps min depth to 0.3 m, so `cloud.min_range_m: 0.3` is right.
- Odom start pitch was -15.8 deg, roll -3.5 deg in run 3 (the mount differs from the -11.5 deg in the previous handoff). `set_gravity_as_origin: true` in common.yaml.
- Kiran's workspace on the Jetson is `~/rc_prod_ws`; the node loads mapping.yaml from its install space, so rebuild or pass `mapping_config:=<src yaml>`.
- A rosbag of cloud + /tf + /tf_static recorded fine on the last run (624 MB for 72 s); an earlier attempt lagged the joystick.

## Current State

- Kiran was asked to do **option A**: `search_yaw_deg: 0.0`, drive one smooth lap from the red zone back to a tape mark, record the bag, measure the end offset, and send node.log, raw_grid.npz, bag.tgz and the offset. Not received yet. A decision card also offered B (correct position from walls online) and C (fit walls per pass offline); Kiran has not picked.

## Next Steps

1. When the one-lap data arrives: extract and replay it (`analysis/extract.py`, `replay.py`); compare the end offset with the replayed odom; measure wall thickness per pass (`thick.py`). Decide with Kiran whether one lap is clean enough.
2. Get approval and commit the uncommitted patch above; set `heading.search_yaw_deg: 0` and `relock_frames: 0` in the shipped mapping.yaml if Kiran agrees.
3. Make the wall fit robust to faint interior bands without breaking `test_skewed_wall_raises` (for example weight bands by length along the wall, or fit only bands near RANSAC lines).
4. If drift is still too large: option B or C. Note the previous handoff's rejected approaches (correlative scan-to-map was biased by partial overlap).
5. Then the original plan: `premap_process` CLI, viewpoints, `report.py` writing the CSV in cm.

Open questions still with the team: landmarks.yaml format (Localisation), `mapping/reset_coverage` contract (mission control), who writes the answer CSV and whether on board, `base_link` choice and camera offsets, `robot.radius_m`.

## Appendix: uncommitted patch

```diff
diff --git a/mapping_package/config/arena.yaml b/mapping_package/config/arena.yaml
index 26a6e1c..08181fe 100644
--- a/mapping_package/config/arena.yaml
+++ b/mapping_package/config/arena.yaml
@@ -12,11 +12,13 @@
 # Every key is required.  Unknown keys are rejected, so a typo cannot be
 # silently ignored.
 
-# Long side of the court, wall to wall, in metres.  Measured 2026-12-09.
-court_length_m: 10.2
+# Long side of the court, wall to wall, in metres.  From the answer spec
+# (972 cm), 2026-12-10; the 2026-12-09 tape measure gave 10.2.
+court_length_m: 9.72
 
-# Short side of the court, wall to wall, in metres.  Measured 2026-12-09.
-court_width_m: 6.25
+# Short side of the court, wall to wall, in metres.  From the answer spec
+# (638 cm), 2026-12-10; the 2026-12-09 tape measure gave 6.25.
+court_width_m: 6.38
 
 # Size of each coloured corner zone sheet, in metres.  Measured 2026-12-09
 # (76 cm x 107 cm).  Which side lies along which wall is not needed.
diff --git a/mapping_package/mapping_package/walls.py b/mapping_package/mapping_package/walls.py
index 5e3361d..9fa0af2 100644
--- a/mapping_package/mapping_package/walls.py
+++ b/mapping_package/mapping_package/walls.py
@@ -373,8 +373,17 @@ def _ransac_lines(
 
 
 def _court_axis_angle(lines: list[tuple[float, int]], tol: float) -> float:
-    """Return the court axis angle in [-pi/4, pi/4) from the RANSAC lines."""
-    reference = lines[0][0]
+    """
+    Return the court axis angle in [-pi/4, pi/4) from the RANSAC lines.
+
+    The reference is the line that the most inlier points agree with
+    (within ``tol``, modulo 90 degrees), not simply the longest line: a
+    skewed copy of a wall can be the single longest line.
+    """
+    def support(reference: float) -> int:
+        return sum(count for angle, count in lines
+                   if abs(_wrap_quarter(angle - reference)) <= tol)
+    reference = max((angle for angle, _ in lines), key=support)
     total = 0j
     for angle, count in lines:
         if abs(_wrap_quarter(angle - reference)) <= tol:
@@ -401,20 +410,36 @@ def _bands(values: np.ndarray, walls: WallsConfig) -> list[_Band]:
 
 
 def _pick_axis(
-    values: np.ndarray, start: float, expected: float, walls: WallsConfig
+    values: np.ndarray, start: float, expected: float, corner_m: float, walls: WallsConfig
 ) -> tuple[_Band | None, _Band | None, float | None]:
     """
     Pick the two walls of one axis, either side of the start.
 
-    Returns (low, high, spacing error).  When one side has no band, it is
-    None, the other side is its strongest band and the error is None.
+    Returns (low, high, spacing error).  The start is in a corner zone, so
+    a wall pair is only accepted when the start is within ``corner_m`` of
+    one of them; clutter seen through the glass wall lies beyond that wall
+    and would put the start mid-court.  Without such a pair, one wall is
+    taken (the strongest band that leaves the start within ``corner_m``
+    of a wall, the other placed ``expected`` away) and the other is
+    returned as None, to be inferred; the error is then None.
     """
     bands = _bands(values, walls)
     low = [b for b in bands if b.centre < start]
     high = [b for b in bands if b.centre > start]
-    if low and high:
-        pairs = [(abs(h.centre - lo.centre - expected), -(lo.count + h.count), lo, h)
-                 for lo in low for h in high]
+    pairs = [(abs(h.centre - lo.centre - expected), -(lo.count + h.count), lo, h)
+             for lo in low for h in high]
+    near = [p for p in pairs if min(start - p[2].centre, p[3].centre - start) <= corner_m]
+    if near:
+        error, _, lo, h = min(near, key=lambda p: (p[0], p[1]))
+        return lo, h, error
+    singles = [b for b in low if min(start - b.centre, b.centre + expected - start) <= corner_m]
+    singles += [b for b in high if min(b.centre - start, start - b.centre + expected) <= corner_m]
+    if singles:
+        best = max(singles, key=lambda b: b.count)
+        return (best, None, None) if best.centre < start else (None, best, None)
+    # Nothing fits a start in a corner: take the best pair anyway and let
+    # the corner check in fit_court report it.
+    if pairs:
         error, _, lo, h = min(pairs, key=lambda p: (p[0], p[1]))
         return lo, h, error
     strongest = max(low + high, key=lambda b: b.count, default=None)
@@ -427,14 +452,20 @@ def _pick_walls(
     rot: np.ndarray, start: np.ndarray, arena: ArenaConfig, walls: WallsConfig
 ) -> tuple[bool, tuple, tuple]:
     """Choose which court axis is long and the wall bands on each axis."""
+    # Odom scale is not known yet: allow scale_error on the zone size.
+    corner_m = (arena.zone_diagonal_m * (1.0 + walls.scale_error)
+                + walls.ransac_threshold_m)
     options = []
     for u_long in (True, False):
         u_size = arena.court_length_m if u_long else arena.court_width_m
         v_size = arena.court_width_m if u_long else arena.court_length_m
-        u_pick = _pick_axis(rot[:, 0], start[0], u_size, walls)
-        v_pick = _pick_axis(rot[:, 1], start[1], v_size, walls)
-        errors = [p[2] for p in (u_pick, v_pick) if p[2] is not None]
-        options.append((sum(errors), u_long, u_pick, v_pick))
+        u_pick = _pick_axis(rot[:, 0], start[0], u_size, corner_m, walls)
+        v_pick = _pick_axis(rot[:, 1], start[1], v_size, corner_m, walls)
+        # Relative spacing error per axis; an axis with a wall to infer
+        # counts as scale_error, the most a found pair may be off by.
+        cost = sum(walls.scale_error if pick[2] is None else pick[2] / size
+                   for pick, size in ((u_pick, u_size), (v_pick, v_size)))
+        options.append((cost, u_long, u_pick, v_pick))
     _, u_long, u_pick, v_pick = min(options, key=lambda o: o[0])
 
     missing = [name for name, band in zip(
diff --git a/mapping_package/test/test_config.py b/mapping_package/test/test_config.py
index 0e866ab..1896540 100644
--- a/mapping_package/test/test_config.py
+++ b/mapping_package/test/test_config.py
@@ -500,7 +500,7 @@ def test_windows_line_endings_are_accepted(tmp_path):
 
 @pytest.mark.parametrize('literal', ['.nan', '.inf', '-.inf'])
 def test_yaml_nan_and_inf_are_rejected(tmp_path, literal):
-    text = ARENA_YAML.read_text().replace('court_width_m: 6.25', f'court_width_m: {literal}')
+    text = ARENA_YAML.read_text().replace('court_width_m: 6.38', f'court_width_m: {literal}')
     err = problems_of(load_arena_config, write(tmp_path, text))
     assert 'court_width_m' in err.message and 'finite' in err.message
 
diff --git a/mapping_package/test/test_walls.py b/mapping_package/test/test_walls.py
index ee67c47..c530606 100644
--- a/mapping_package/test/test_walls.py
+++ b/mapping_package/test/test_walls.py
@@ -398,3 +398,17 @@ def test_steeply_skewed_wall_is_not_a_wall():
     points = np.concatenate([points, skewed])
     fit = fit_court(points, ARENA, WALLS, start_xy=_start_map('red'))
     assert fit.walls[1].inferred
+
+
+def test_clutter_behind_the_glass_wall_is_not_taken_for_it():
+    # Seen on the real court: the glass wall gives no points, but clutter
+    # 2 m behind it forms a band.  That band would put the start mid-court,
+    # so the glass wall is inferred instead.
+    points = _wall_points(skip=(0,))
+    s = np.arange(0.2, X - 0.2, STEP)
+    clutter = np.stack([s, np.full_like(s, -2.0)], 1)
+    fit = fit_court(np.concatenate([points, clutter]), ARENA, WALLS,
+                    start_xy=_start_map('red'))
+    assert fit.walls[0].inferred
+    for k, colour in enumerate(ARENA.corner_zones_ccw):
+        np.testing.assert_allclose(fit.corners_odom[colour], _map_corners()[k], atol=0.05)
```

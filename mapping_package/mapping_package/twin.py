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
A simple digital twin of the court for testing the premap pipeline offline.

It stands in for the ZED and the car: it drives a lap of the court and, for
each frame, returns a point cloud in the camera frame together with the
camera pose, both the true pose and the pose odometry reports.  Feed the
cloud and the odometry pose to ``PremapRecorder.add_frame`` exactly as the
node does with a PointCloud2 and its TF.

World (map frame, as in arena.yaml)
    The court rectangle with tall walls, the wall from ``corner_zones_ccw[0]``
    to ``[1]`` optionally made of glass (rays pass through it), obstacles as
    vertical prisms, clutter outside the court, and a flat floor at z = 0.

Camera
    A pinhole depth camera at ``height_m`` above the floor, pitched up by
    ``pitch_up_deg``, looking along the car's heading.  Points are in the
    camera's ROS body frame (x forward, y left, z up), like the ZED's
    ``zed_left_camera_frame``.  Depth outside [min_depth_m, max_depth_m] is
    NaN, as the ZED gives.  Depth noise grows with the square of the depth,
    as stereo noise does.

Odometry
    ``DriftModel`` integrates the true motion with a heading scale error
    (turns are over- or under-counted), a heading bias, a distance scale
    error, and a slow pitch drift.  The odom frame starts at the camera's
    start position and heading, keeps gravity as z, and keeps the camera
    tilt in the pose, as the ZED odom does.

The numbers marked [TUNE] or [CHECK] are guesses, not measurements.  They
are set so the recorded map looks like the arena runs; tune them as real
data comes in.

Pure Python and numpy, no ROS.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import math

from mapping_package.config import ArenaConfig
from mapping_package.geometry import Rigid2D
import numpy as np

__all__ = [
    'DriftModel',
    'Prism',
    'TwinCamera',
    'TwinFrame',
    'TwinWorld',
    'court_corners',
    'default_obstacles',
    'lap_path',
    'simulate',
]


# ------------------------------------------------------------------ world

@dataclasses.dataclass(frozen=True)
class Prism:
    """
    A vertical prism: a closed polygon footprint (map frame) and a height.

    ``polygon`` is a tuple of (x, y) vertices; the last joins the first.
    """

    polygon: tuple[tuple[float, float], ...]
    height_m: float

    @classmethod
    def box(cls, cx: float, cy: float, size_x: float, size_y: float,
            height_m: float, yaw: float = 0.0) -> Prism:
        """Return a box centred on (cx, cy), turned by ``yaw`` radians."""
        hx, hy = size_x / 2, size_y / 2
        c, s = math.cos(yaw), math.sin(yaw)
        corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        return cls(tuple((cx + c * x - s * y, cy + s * x + c * y) for x, y in corners),
                   height_m)

    @classmethod
    def cylinder(cls, cx: float, cy: float, radius: float, height_m: float,
                 sides: int = 12) -> Prism:
        """Return a round footprint (roughly a cone's base) as a regular polygon."""
        angles = np.arange(sides) * 2 * math.pi / sides
        return cls(tuple((cx + radius * math.cos(a), cy + radius * math.sin(a))
                         for a in angles), height_m)


def court_corners(arena: ArenaConfig) -> np.ndarray:
    """
    Return the court corners in the map frame, (4, 2), in ``corner_zones_ccw`` order.

    Map frame as in arena.yaml: corner 0 at the origin, corner 1 along x
    (``first_wall`` long or short), corner 3 along y.
    """
    long_first = arena.first_wall == 'long'
    x = arena.court_length_m if long_first else arena.court_width_m
    y = arena.court_width_m if long_first else arena.court_length_m
    return np.array([(0.0, 0.0), (x, 0.0), (x, y), (0.0, y)])


def default_obstacles(arena: ArenaConfig) -> tuple[Prism, ...]:
    """
    Return a few boxes and cones inside the court, placed as fractions of it.

    Sizes and heights are rough guesses for the course obstacles [CHECK].
    """
    corners = court_corners(arena)
    sx, sy = corners[2]
    return (
        Prism.box(0.30 * sx, 0.30 * sy, 0.60, 0.40, 0.8, yaw=0.3),
        Prism.box(0.70 * sx, 0.55 * sy, 0.50, 0.50, 0.8),
        Prism.box(0.40 * sx, 0.75 * sy, 0.80, 0.40, 0.8, yaw=-0.5),
        Prism.cylinder(0.65 * sx, 0.25 * sy, 0.15, 0.5),
        Prism.cylinder(0.25 * sx, 0.55 * sy, 0.15, 0.5),
    )


@dataclasses.dataclass(frozen=True)
class TwinWorld:
    """
    Everything a camera ray can hit, as vertical faces plus the floor.

    ``faces`` is (M, 5): x0, y0, x1, y1, height for each vertical face, in
    the map frame.  Build it with ``from_arena``.
    """

    arena: ArenaConfig
    faces: np.ndarray

    @classmethod
    def from_arena(
        cls,
        arena: ArenaConfig,
        *,
        obstacles: Sequence[Prism] = (),
        wall_height_m: float = 10.0,
        glass_wall: int | None = 0,
        clutter: Sequence[Prism] | None = None,
    ) -> TwinWorld:
        """
        Build the world for an arena.

        ``glass_wall`` is the index k of the wall from corner k to k + 1 that
        rays pass through (0: from ``corner_zones_ccw[0]`` to ``[1]``, the
        glass entrance from red to yellow), or None for four solid walls.
        ``clutter`` defaults to a few boxes 1 to 3 m behind the glass wall.
        """
        corners = court_corners(arena)
        faces = []
        for k in range(4):
            if k == glass_wall:
                continue
            a, b = corners[k], corners[(k + 1) % 4]
            faces.append((a[0], a[1], b[0], b[1], wall_height_m))
        if clutter is None:
            clutter = _clutter_behind(corners, glass_wall)
        for prism in list(obstacles) + list(clutter):
            poly = prism.polygon
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                faces.append((a[0], a[1], b[0], b[1], prism.height_m))
        return cls(arena=arena, faces=np.array(faces, dtype=np.float64).reshape(-1, 5))

    def cast(self, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """
        Return the ray length to the first hit for each ray, or inf.

        ``origins`` (3,) or (N, 3) and ``directions`` (N, 3) in the map frame;
        the length is in units of the direction vector.  The floor (z = 0)
        and every face count; a face is hit only below its height.
        """
        o = np.broadcast_to(np.asarray(origins, dtype=np.float64), directions.shape)
        d = np.asarray(directions, dtype=np.float64)
        best = np.full(len(d), np.inf)
        down = d[:, 2] < 0
        best[down] = -o[down, 2] / d[down, 2]

        if len(self.faces):
            a = self.faces[:, 0:2]
            e = self.faces[:, 2:4] - a
            h = self.faces[:, 4]
            ox, oy = o[:, 0:1], o[:, 1:2]
            dx, dy = d[:, 0:1], d[:, 1:2]
            denom = dx * e[:, 1] - dy * e[:, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                rx, ry = a[:, 0] - ox, a[:, 1] - oy
                t = (rx * e[:, 1] - ry * e[:, 0]) / denom
                s = (rx * dy - ry * dx) / denom
                z = o[:, 2:3] + t * d[:, 2:3]
                hit = (np.abs(denom) > 1e-12) & (t > 1e-9) & (s >= 0) & (s <= 1) \
                    & (z >= 0) & (z <= h)
                t = np.where(hit, t, np.inf)
            best = np.minimum(best, t.min(axis=1))
        return best


def _clutter_behind(corners: np.ndarray, glass_wall: int | None) -> tuple[Prism, ...]:
    """Return a few boxes 1 to 3 m behind the glass wall, outside the court."""
    if glass_wall is None:
        return ()
    a, b = corners[glass_wall], corners[(glass_wall + 1) % 4]
    along = (b - a) / np.hypot(*(b - a))
    outward = np.array([along[1], -along[0]])  # right of a CCW edge is outside
    span = float(np.hypot(*(b - a)))
    out = []
    for frac, depth, size in [(0.15, 1.2, 0.6), (0.45, 2.5, 1.0), (0.8, 1.6, 0.5),
                              (0.6, 3.0, 0.8)]:
        c = a + along * frac * span + outward * depth
        out.append(Prism.box(float(c[0]), float(c[1]), size, size, 1.0))
    return tuple(out)


# ----------------------------------------------------------------- camera

@dataclasses.dataclass(frozen=True)
class TwinCamera:
    """
    The simulated ZED depth camera, a pinhole camera.

    Defaults: the ZED 2i depth camera_info of the 320 x 180 published image
    (fx = fy = 245.37 px, principal point (162.73, 91.74); about 66 x 40
    degrees field of view), read on the car on 2026-12-09.  Height 0.135 m
    and 11.5 degrees up, as measured on the car and seen in the ZED's
    initial odom pitch.  Use ``scaled`` for a smaller test image with the
    same field of view.
    """

    width: int = 320
    height: int = 180
    fx: float = 245.365966796875
    fy: float = 245.365966796875
    cx: float = 162.72776794433594
    cy: float = 91.7396011352539
    height_m: float = 0.135
    pitch_up_deg: float = 11.5
    roll_deg: float = 0.0
    min_depth_m: float = 0.3
    max_depth_m: float = 10.0
    noise_per_m2: float = 0.002       # [TUNE] depth noise sigma = this * depth^2

    def scaled(self, width: int, height: int) -> TwinCamera:
        """Return the same camera with a smaller or larger image (same field of view)."""
        sx, sy = width / self.width, height / self.height
        return dataclasses.replace(
            self, width=width, height=height, fx=self.fx * sx, fy=self.fy * sy,
            cx=self.cx * sx, cy=self.cy * sy)

    def field_of_view_deg(self) -> tuple[float, float]:
        """Return the full horizontal and vertical field of view, degrees."""
        h = math.atan(self.cx / self.fx) + math.atan((self.width - self.cx) / self.fx)
        v = math.atan(self.cy / self.fy) + math.atan((self.height - self.cy) / self.fy)
        return math.degrees(h), math.degrees(v)

    def ray_directions(self) -> np.ndarray:
        """
        Return unit ray directions (H * W, 3) in the camera body frame, row by row.

        Pixel (u, v) looks along the optical ray through (u - cx, v - cy),
        with pixel centres at whole numbers as in ROS camera_info.  Body
        frame: x forward (optical z), y left (-optical x), z up (-optical y).
        """
        u = np.arange(self.width) - self.cx
        v = np.arange(self.height) - self.cy
        uu, vv = np.meshgrid(u, v)
        d = np.stack([np.ones_like(uu), -uu / self.fx, -vv / self.fy], axis=-1).reshape(-1, 3)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def mount_rotation(self) -> np.ndarray:
        """Return the camera rotation relative to a level frame with the car's heading."""
        return _rotation(math.radians(self.roll_deg), -math.radians(self.pitch_up_deg), 0.0)


# ---------------------------------------------------------------- odometry

@dataclasses.dataclass(frozen=True)
class DriftModel:
    """
    Odometry errors, applied to each step of the true motion.

    ``yaw_scale_error``: fraction by which turns are over-counted.
    ``yaw_bias_deg_per_s``: heading drift while moving or not.
    ``distance_scale_error``: fraction by which distance is over-counted.
    ``pitch_drift_deg_per_m``: tilt error growing with distance travelled
    (the ZED odom climbed 0.7 m on a flat floor in arena run 2).
    ``yaw_noise_deg``, ``distance_noise_m``: random noise per step.
    """

    yaw_scale_error: float = 0.0
    yaw_bias_deg_per_s: float = 0.0
    distance_scale_error: float = 0.0
    pitch_drift_deg_per_m: float = 0.0
    yaw_noise_deg: float = 0.0
    distance_noise_m: float = 0.0
    seed: int = 0

    @classmethod
    def run3_like(cls) -> DriftModel:
        """
        Return drift that gives maps like arena run 3 [TUNE].

        On the default lap (about 26 m) this ends about 10 degrees and 1.3 m
        off.  Run 3's map shows wall copies about 8 degrees apart; run 2's
        lap ended 3.5 m off.  Guessed from those, not fitted to a pose log.
        """
        return cls(yaw_scale_error=0.04, yaw_bias_deg_per_s=0.02,
                   distance_scale_error=0.05, pitch_drift_deg_per_m=0.03,
                   yaw_noise_deg=0.05, distance_noise_m=0.002)


# ------------------------------------------------------------------- path

def lap_path(
    arena: ArenaConfig,
    *,
    start_inset: tuple[float, float] = (0.45, 0.35),
    lap_inset_m: float = 1.0,
    turn_radius_m: float = 0.6,
    speed_mps: float = 0.3,
    rate_hz: float = 10.0,
) -> np.ndarray:
    """
    Return true car poses (N, 3) of x, y, yaw in the map frame, one per frame.

    The car starts in the ``premap_start_zone`` corner, ``start_inset`` from
    both walls, drives counter-clockwise round the court ``lap_inset_m``
    from the walls with rounded corners, and returns to the start.
    """
    corners = court_corners(arena)
    centre = corners[2] / 2
    k0 = arena.corner_zones_ccw.index(arena.premap_start_zone)
    start = corners[k0] + np.sign(centre - corners[k0]) * np.array(start_inset)
    ring = [corners[(k0 + i) % 4] + np.sign(centre - corners[(k0 + i) % 4]) * lap_inset_m
            for i in range(1, 5)]
    points = np.array([start] + ring + [start])
    return _sample_polyline(points, turn_radius_m, speed_mps / rate_hz)


def _sample_polyline(points: np.ndarray, radius: float, step: float) -> np.ndarray:
    """Sample a polyline with circular fillets at its inner vertices, every ``step`` m."""
    segments = []   # ('line', a, b) or ('arc', centre, r, a0, sweep)
    current = points[0]
    for i in range(1, len(points) - 1):
        a, v, b = points[i - 1], points[i], points[i + 1]
        u_in = (v - a) / np.hypot(*(v - a))
        u_out = (b - v) / np.hypot(*(b - v))
        turn = math.atan2(u_in[0] * u_out[1] - u_in[1] * u_out[0], float(u_in @ u_out))
        if abs(turn) < 1e-6:
            continue
        cut = radius * math.tan(abs(turn) / 2)
        cut = min(cut, 0.45 * np.hypot(*(v - a)), 0.45 * np.hypot(*(b - v)))
        r = cut / math.tan(abs(turn) / 2)
        p_in, p_out = v - u_in * cut, v + u_out * cut
        side = 1.0 if turn > 0 else -1.0
        normal = np.array([-u_in[1], u_in[0]]) * side
        centre = p_in + normal * r
        segments.append(('line', current, p_in))
        a0 = math.atan2(*(p_in - centre)[::-1])
        segments.append(('arc', centre, r, a0, turn))
        current = p_out
    segments.append(('line', current, points[-1]))

    poses = []
    carry = 0.0
    for seg in segments:
        if seg[0] == 'line':
            _, a, b = seg
            length = float(np.hypot(*(b - a)))
            heading = math.atan2(*(b - a)[::-1])
            s = np.arange(carry, length, step)
            for d in s:
                p = a + (b - a) * (d / length)
                poses.append((p[0], p[1], heading))
        else:
            _, centre, r, a0, sweep = seg
            length = abs(sweep) * r
            s = np.arange(carry, length, step)
            for d in s:
                ang = a0 + math.copysign(d / r, sweep)
                p = centre + r * np.array([math.cos(ang), math.sin(ang)])
                poses.append((p[0], p[1], ang + math.copysign(math.pi / 2, sweep)))
        carry = (s[-1] + step - length) if len(s) else carry - length
    out = np.array(poses)
    out[:, 2] = (out[:, 2] + math.pi) % (2 * math.pi) - math.pi
    return out


# --------------------------------------------------------------- simulate

@dataclasses.dataclass(frozen=True)
class TwinFrame:
    """
    One simulated camera frame.

    ``xyz_camera`` (H * W, 3) points in the camera body frame, NaN where
    there is no valid depth.  ``odom_translation`` and ``odom_quaternion``
    are ``T_odom_camera`` as odometry reports it (pass these to the
    recorder); ``true_translation`` and ``true_quaternion`` are the same
    transform without drift.  Quaternions are (x, y, z, w).
    """

    xyz_camera: np.ndarray
    odom_translation: tuple[float, float, float]
    odom_quaternion: tuple[float, float, float, float]
    true_translation: tuple[float, float, float]
    true_quaternion: tuple[float, float, float, float]


def simulate(
    world: TwinWorld,
    camera: TwinCamera,
    path: np.ndarray,
    drift: DriftModel = DriftModel(),
    *,
    rate_hz: float = 10.0,
) -> tuple[Rigid2D, Iterator[TwinFrame]]:
    """
    Simulate the camera along ``path`` (from ``lap_path``).

    Returns ``(t_map_odom, frames)``: the true pose of the odom frame in the
    map frame (the start pose), and an iterator of ``TwinFrame``.  Frames
    are made one at a time, so a long lap does not fill memory.
    """
    path = np.asarray(path, dtype=np.float64)
    t_map_odom = Rigid2D.from_yaw(float(path[0, 2]), float(path[0, 0]), float(path[0, 1]))
    return t_map_odom, _frames(world, camera, path, drift, rate_hz, t_map_odom)


def _frames(world: TwinWorld, camera: TwinCamera, path: np.ndarray, drift: DriftModel,
            rate_hz: float, t_map_odom: Rigid2D) -> Iterator[TwinFrame]:
    rng = np.random.default_rng(drift.seed)
    rays = camera.ray_directions()
    mount = camera.mount_rotation()
    t_odom_map = t_map_odom.inverse()
    dt = 1.0 / rate_hz

    # Odometry state in the odom frame: x, y, yaw, z, pitch error.
    ox = oy = oyaw = oz = opitch = 0.0
    for i, (x, y, yaw) in enumerate(path):
        if i:
            px, py, pyaw = path[i - 1]
            dist = math.hypot(x - px, y - py)
            dyaw = math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw))
            dyaw_est = (dyaw * (1 + drift.yaw_scale_error)
                        + math.radians(drift.yaw_bias_deg_per_s) * dt
                        + math.radians(drift.yaw_noise_deg) * rng.standard_normal())
            dist_est = (dist * (1 + drift.distance_scale_error)
                        + drift.distance_noise_m * rng.standard_normal())
            heading = oyaw + dyaw_est / 2
            ox += dist_est * math.cos(heading)
            oy += dist_est * math.sin(heading)
            oyaw += dyaw_est
            opitch += math.radians(drift.pitch_drift_deg_per_m) * dist
            oz += dist * math.sin(opitch)

        # True camera pose in the map frame, then the cloud in the camera frame.
        r_true = _rotation(0.0, 0.0, yaw) @ mount
        origin = np.array([x, y, camera.height_m])
        world_rays = rays @ r_true.T
        length = world.cast(origin, world_rays)
        depth = length * rays[:, 0]       # forward distance, as the ZED reports
        if camera.noise_per_m2 > 0:
            sigma = camera.noise_per_m2 * np.where(np.isfinite(depth), depth, 0.0) ** 2
            noisy = depth + sigma * rng.standard_normal(len(depth))
            with np.errstate(invalid='ignore'):
                length = length * (noisy / depth)
            depth = noisy
        valid = np.isfinite(depth) & (depth >= camera.min_depth_m) & (depth <= camera.max_depth_m)
        xyz = np.full(rays.shape, np.nan)
        xyz[valid] = rays[valid] * length[valid, None]

        # Poses: true in the true odom frame, and the drifted odometry.
        tx, ty = t_odom_map.apply((x, y))
        true_yaw = yaw - t_map_odom.yaw
        true_q = _quaternion(_rotation(0.0, 0.0, true_yaw) @ mount)
        odom_rot = _rotation(0.0, -opitch, oyaw) @ mount
        yield TwinFrame(
            xyz_camera=xyz,
            odom_translation=(ox, oy, camera.height_m + oz),
            odom_quaternion=_quaternion(odom_rot),
            true_translation=(float(tx), float(ty), camera.height_m),
            true_quaternion=true_q,
        )


# ---------------------------------------------------------------- helpers

def _rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def _quaternion(m: np.ndarray) -> tuple[float, float, float, float]:
    """Return the (x, y, z, w) quaternion of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = math.copysign(x, m[2, 1] - m[1, 2])
    y = math.copysign(y, m[0, 2] - m[2, 0])
    z = math.copysign(z, m[1, 0] - m[0, 1])
    return (x, y, z, w)

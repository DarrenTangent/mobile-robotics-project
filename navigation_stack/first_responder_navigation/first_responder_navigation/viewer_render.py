"""Drawing for plan_viewer: map, costmap, markers, plan, car -> PNG. ROS-free (numpy + zlib).

World coordinates are metres in the map frame. The image has +y up (row 0 at the
top is the largest y), like a map seen from above.
"""

import math
import struct
import zlib
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

RGB = Tuple[int, int, int]


def encode_png(rgb: np.ndarray) -> bytes:
    """uint8 [h, w, 3] -> PNG bytes."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Canvas:
    """An image over a rectangle of the map frame."""

    def __init__(self, origin_x: float, origin_y: float, width_m: float, height_m: float, px_per_m: float):
        self.ox, self.oy, self.k = origin_x, origin_y, px_per_m
        self.w = max(1, int(round(width_m * px_per_m)))
        self.h = max(1, int(round(height_m * px_per_m)))
        self.img = np.full((self.h, self.w, 3), 255, dtype=np.uint8)

    # ------------------------------------------------------------------ coordinates
    def px(self, x: float, y: float) -> Tuple[float, float]:
        """World (x, y) -> pixel (col, row), row 0 at the top."""
        return (x - self.ox) * self.k, self.h - (y - self.oy) * self.k

    def _blend(self, mask: np.ndarray, colour: RGB, alpha: float) -> None:
        if alpha >= 1.0:
            self.img[mask] = colour
        else:
            sel = self.img[mask].astype(float)
            self.img[mask] = (sel * (1 - alpha) + np.array(colour, dtype=float) * alpha).astype(np.uint8)

    # ------------------------------------------------------------------ grids
    def grid(self, data: np.ndarray, origin_x: float, origin_y: float, resolution: float, colour_of) -> None:
        """Paint an occupancy-style grid (row 0 at origin_y). colour_of(values) -> (rgb [n,3] uint8, alpha [n])."""
        rows, cols = data.shape
        cc, rr = np.meshgrid(np.arange(self.w), np.arange(self.h))
        wx = self.ox + (cc + 0.5) / self.k
        wy = self.oy + (self.h - rr - 0.5) / self.k
        gc = np.floor((wx - origin_x) / resolution).astype(int)
        gr = np.floor((wy - origin_y) / resolution).astype(int)
        inside = (gc >= 0) & (gc < cols) & (gr >= 0) & (gr < rows)
        vals = data[gr[inside], gc[inside]]
        rgb, alpha = colour_of(vals)
        cur = self.img[inside].astype(float)
        a = alpha[:, None]
        self.img[inside] = (cur * (1 - a) + rgb.astype(float) * a).astype(np.uint8)

    # ------------------------------------------------------------------ shapes
    def polygon(self, pts: Sequence[Tuple[float, float]], colour: RGB, alpha: float = 1.0) -> None:
        """Filled polygon (world points)."""
        p = np.array([self.px(x, y) for x, y in pts])
        c0, c1 = int(max(0, np.floor(p[:, 0].min()))), int(min(self.w, np.ceil(p[:, 0].max()) + 1))
        r0, r1 = int(max(0, np.floor(p[:, 1].min()))), int(min(self.h, np.ceil(p[:, 1].max()) + 1))
        if c0 >= c1 or r0 >= r1:
            return
        cc, rr = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
        inside = np.zeros(cc.shape, dtype=bool)
        for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, axis=0)):
            crosses = (y0 > rr) != (y1 > rr)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = x0 + (rr - y0) * (x1 - x0) / (y1 - y0)
            inside ^= crosses & (cc < xc)
        mask = np.zeros((self.h, self.w), dtype=bool)
        mask[r0:r1, c0:c1] = inside
        self._blend(mask, colour, alpha)

    def rect(self, cx: float, cy: float, sx: float, sy: float, yaw: float, colour: RGB, alpha: float = 1.0) -> None:
        c, s = math.cos(yaw), math.sin(yaw)
        hx, hy = sx / 2, sy / 2
        pts = [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy))]
        self.polygon(pts, colour, alpha)

    def disk(self, x: float, y: float, radius_px: float, colour: RGB, alpha: float = 1.0) -> None:
        cx, cy = self.px(x, y)
        r = max(radius_px, 0.5)
        c0, c1 = int(max(0, cx - r - 1)), int(min(self.w, cx + r + 2))
        r0, r1 = int(max(0, cy - r - 1)), int(min(self.h, cy + r + 2))
        if c0 >= c1 or r0 >= r1:
            return
        cc, rr = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
        mask = np.zeros((self.h, self.w), dtype=bool)
        mask[r0:r1, c0:c1] = (cc - cx) ** 2 + (rr - cy) ** 2 <= r * r
        self._blend(mask, colour, alpha)

    def line(self, pts: Iterable[Tuple[float, float]], colour: RGB, width_px: float = 2.0, alpha: float = 1.0) -> None:
        """Polyline through world points."""
        pts = list(pts)
        mask = np.zeros((self.h, self.w), dtype=bool)
        r = width_px / 2
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            a, b = np.array(self.px(x0, y0)), np.array(self.px(x1, y1))
            n = int(max(2, np.hypot(*(b - a)) * 1.5))
            for t in np.linspace(0, 1, n):
                cx, cy = a + (b - a) * t
                c0, c1 = int(max(0, cx - r)), int(min(self.w, cx + r + 1))
                r0, r1 = int(max(0, cy - r)), int(min(self.h, cy + r + 1))
                mask[r0:r1, c0:c1] = True
        self._blend(mask, colour, alpha)

    def arrow(self, x: float, y: float, yaw: float, length: float, colour: RGB, width_px: float = 3.0) -> None:
        tx, ty = x + length * math.cos(yaw), y + length * math.sin(yaw)
        head = length * 0.35
        left = (tx - head * math.cos(yaw - 0.5), ty - head * math.sin(yaw - 0.5))
        right = (tx - head * math.cos(yaw + 0.5), ty - head * math.sin(yaw + 0.5))
        self.line([(x, y), (tx, ty)], colour, width_px)
        self.line([left, (tx, ty), right], colour, width_px)

    def png(self) -> bytes:
        return encode_png(self.img)


# ---------------------------------------------------------------------- colour maps
def map_colours(vals: np.ndarray):
    """nav_msgs/OccupancyGrid: -1 unknown (grey), 0 free (white), 100 occupied (black)."""
    v = vals.astype(int)
    shade = np.where(v < 0, 170, 255 - np.clip(v, 0, 100) * 2.25).astype(np.uint8)
    return np.repeat(shade[:, None], 3, axis=1), np.ones(len(v))


def costmap_colours(vals: np.ndarray):
    """Nav2 costmap as OccupancyGrid (0-100): inflation in blue, lethal in red, free/unknown untouched."""
    v = vals.astype(int)
    rgb = np.zeros((len(v), 3), dtype=np.uint8)
    rgb[:] = (40, 90, 230)
    lethal = v >= 99
    rgb[lethal] = (200, 30, 30)
    alpha = np.where(v <= 0, 0.0, np.where(lethal, 0.8, 0.15 + 0.45 * v / 100.0))
    return rgb, alpha


def yaw_of(qz: float, qw: float, qx: float = 0.0, qy: float = 0.0) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def car_outline(x: float, y: float, yaw: float, length: float, width: float, base_to_center: float):
    """Car rectangle corners (world) for base_link at (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    f, r, h = base_to_center + length / 2, base_to_center - length / 2, width / 2
    return [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((f, h), (f, -h), (r, -h), (r, h))]


def fit_scale(width_m: float, height_m: float, max_px: int = 1000) -> float:
    """Pixels per metre so the larger side is at most max_px."""
    return max(10.0, min(max_px / max(width_m, 1e-6), max_px / max(height_m, 1e-6)))


def clip_text(s: str, n: int = 160) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def colour255(r: float, g: float, b: float) -> RGB:
    return int(max(0, min(1, r)) * 255), int(max(0, min(1, g)) * 255), int(max(0, min(1, b)) * 255)


def bounds_of(info: Optional[tuple]):
    """(origin_x, origin_y, width_m, height_m) of a grid info tuple (w, h, res, ox, oy)."""
    if info is None:
        return None
    w, h, res, ox, oy = info
    return ox, oy, w * res, h * res

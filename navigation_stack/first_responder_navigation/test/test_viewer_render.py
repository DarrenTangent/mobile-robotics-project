"""plan_viewer drawing (ROS-free)."""

import math
import struct
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from first_responder_navigation.viewer_render import (  # noqa: E402
    Canvas, car_outline, costmap_colours, encode_png, map_colours)


def decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat = 8, b""
    w = h = 0
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[r * (3 * w + 1) + 1:(r + 1) * (3 * w + 1)] for r in range(h)]
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(h, w, 3)


class TestViewerRender(unittest.TestCase):
    def test_png_round_trip(self):
        img = np.random.default_rng(0).integers(0, 255, (7, 5, 3), dtype=np.uint8)
        np.testing.assert_array_equal(decode_png(encode_png(img)), img)

    def test_y_is_up(self):
        c = Canvas(0.0, 0.0, 10.0, 5.0, 10.0)
        col, row = c.px(0.0, 5.0)
        self.assertEqual((col, row), (0.0, 0.0))     # top-left is (min x, max y)
        self.assertEqual(c.px(10.0, 0.0), (100.0, 50.0))

    def test_grid_drawn_in_place(self):
        c = Canvas(0.0, 0.0, 2.0, 1.0, 20.0)
        data = np.zeros((10, 20), dtype=int)          # 0.1 m cells, row 0 at y=0
        data[0, :] = 100                              # bottom row occupied
        c.grid(data, 0.0, 0.0, 0.1, map_colours)
        self.assertTrue((c.img[-1, 5] < 50).all())    # bottom of the image is dark
        self.assertTrue((c.img[0, 5] > 200).all())    # top is white

    def test_costmap_free_cells_untouched(self):
        rgb, alpha = costmap_colours(np.array([0, -1, 50, 100]))
        self.assertEqual(list(alpha[:2]), [0.0, 0.0])
        self.assertGreater(alpha[2], 0)
        self.assertEqual(tuple(rgb[3]), (200, 30, 30))

    def test_shapes_land_where_expected(self):
        c = Canvas(0.0, 0.0, 4.0, 4.0, 25.0)
        c.rect(1.0, 1.0, 0.4, 0.4, 0.0, (255, 0, 0))
        col, row = c.px(1.0, 1.0)
        self.assertEqual(tuple(c.img[int(row), int(col)]), (255, 0, 0))
        c.disk(3.0, 3.0, 4, (0, 255, 0))
        col, row = c.px(3.0, 3.0)
        self.assertEqual(tuple(c.img[int(row), int(col)]), (0, 255, 0))
        c.line([(0.5, 3.5), (3.5, 3.5)], (0, 0, 255), 3)
        col, row = c.px(2.0, 3.5)
        self.assertEqual(tuple(c.img[int(row), int(col)]), (0, 0, 255))
        c.arrow(2.0, 2.0, math.pi / 2, 0.8, (0, 0, 0))
        self.assertTrue(c.png().startswith(b"\x89PNG"))

    def test_car_outline_front_is_ahead(self):
        pts = car_outline(0.0, 0.0, 0.0, 0.40, 0.30, 0.085)
        self.assertAlmostEqual(max(p[0] for p in pts), 0.285)
        self.assertAlmostEqual(min(p[0] for p in pts), -0.115)


if __name__ == "__main__":
    unittest.main()

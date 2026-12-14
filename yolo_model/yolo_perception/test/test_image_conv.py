from types import SimpleNamespace

import numpy as np

from yolo_perception.image_conv import bgr_to_image_fields, depth_to_metres, image_to_bgr


def msg(arr, encoding, pad=0):
    h, w = arr.shape[:2]
    row = arr.reshape(h, -1).view(np.uint8)
    padded = np.zeros((h, row.shape[1] + pad), np.uint8)
    padded[:, :row.shape[1]] = row
    return SimpleNamespace(height=h, width=w, encoding=encoding, step=padded.shape[1], is_bigendian=0,
                           data=padded.tobytes())


def test_bgra8_with_row_padding():
    bgra = np.random.default_rng(0).integers(0, 255, (4, 5, 4), dtype=np.uint8)
    np.testing.assert_array_equal(image_to_bgr(msg(bgra, 'bgra8', pad=12)), bgra[:, :, :3])


def test_rgb8_is_swapped():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0] = 255
    assert image_to_bgr(msg(rgb, 'rgb8'))[0, 0].tolist() == [0, 0, 255]


def test_depth_32fc1_keeps_nan():
    d = np.array([[1.5, np.nan], [np.inf, 0.7]], np.float32)
    out = depth_to_metres(msg(d, '32FC1', pad=8))
    assert out[0, 0] == 1.5 and np.isnan(out[0, 1]) and np.isinf(out[1, 0])


def test_depth_16uc1_millimetres_zero_invalid():
    d = np.array([[1500, 0]], np.uint16)
    out = depth_to_metres(msg(d, '16UC1'))
    assert out[0, 0] == 1.5 and np.isnan(out[0, 1])


def test_round_trip_debug_image():
    bgr = np.random.default_rng(1).integers(0, 255, (3, 4, 3), dtype=np.uint8)
    f = bgr_to_image_fields(bgr)
    np.testing.assert_array_equal(image_to_bgr(SimpleNamespace(**f)), bgr)


def test_overlay_labels_each_star_with_its_colour_reading(monkeypatch):
    from yolo_perception import image_conv
    from yolo_perception.core import FrameResult
    labels = []
    monkeypatch.setattr(image_conv.cv2, 'putText', lambda img, text, *a, **k: labels.append(text))
    star = SimpleNamespace(name='star', conf=0.9, box=(10, 10, 40, 40))
    faint = SimpleNamespace(name='star', conf=0.1, box=(50, 10, 60, 20))   # below star_conf: not read
    result = FrameResult(star_colours=['BLUE'], star_boxes=[(10, 10, 40, 40)])
    image_conv.draw_overlay(np.zeros((64, 64, 3), np.uint8), [star, faint], result)
    assert labels == ['star 0.90 BLUE', 'star 0.10']

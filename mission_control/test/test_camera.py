import threading

import numpy as np
import pytest
from sensor_msgs.msg import Image

from mission_control.camera import FrameStore, encode_jpeg, image_to_bgr


def image(encoding, pixels, pad=0):
    height, width = pixels.shape[:2]
    channels = 1 if pixels.ndim == 2 else pixels.shape[2]
    rows = pixels.reshape(height, width * channels)
    rows = np.hstack([rows, np.zeros((height, pad), np.uint8)])
    return Image(height=height, width=width, encoding=encoding, step=width * channels + pad,
                 data=rows.tobytes())


BGR = np.array([[[1, 2, 3], [4, 5, 6]]], np.uint8)  # 1 x 2


@pytest.mark.parametrize("encoding, pixels", [
    ("bgr8", BGR),
    ("rgb8", BGR[:, :, ::-1]),
    ("bgra8", np.dstack([BGR, np.full((1, 2), 9, np.uint8)])),
    ("rgba8", np.dstack([BGR[:, :, ::-1], np.full((1, 2), 9, np.uint8)])),
])
def test_colour_encodings_become_bgr(encoding, pixels):
    assert np.array_equal(image_to_bgr(image(encoding, pixels, pad=2)), BGR)


def test_mono_is_grey():
    out = image_to_bgr(image("mono8", np.array([[7, 8]], np.uint8)))
    assert out.tolist() == [[[7, 7, 7], [8, 8, 8]]]


@pytest.mark.parametrize("message, reason", [
    (Image(height=1, width=1, encoding="16UC1", step=2, data=b"\0\0"), "Unsupported image encoding"),
    (Image(height=1, width=2, encoding="bgr8", step=3, data=b"\0" * 6), "too small"),
    (Image(height=2, width=1, encoding="bgr8", step=3, data=b"\0" * 3), "shorter"),
])
def test_bad_images_are_refused(message, reason):
    with pytest.raises(ValueError, match=reason):
        image_to_bgr(message)


def test_jpeg_is_shrunk_to_the_maximum_width():
    import cv2
    frame = np.zeros((720, 1280, 3), np.uint8)
    jpeg, width, height = encode_jpeg(frame, 640, 70)
    assert (width, height) == (640, 360)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)
    assert encode_jpeg(frame[:100, :200], 640, 70)[1:] == (200, 100)


def test_frame_store_gives_the_newest_frame_and_times_out():
    store = FrameStore()
    assert store.wait(0, 0.01) == (None, 0)
    store.put(b"a")
    store.put(b"b")
    assert store.wait(0, 1) == (b"b", 2)
    assert store.wait(2, 0.01) == (None, 2)
    threading.Timer(0.05, store.put, [b"c"]).start()
    assert store.wait(2, 2) == (b"c", 3)

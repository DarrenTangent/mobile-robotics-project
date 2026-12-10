"""The torch-free pre/post processing used by the .engine and .onnx backends."""
import numpy as np
import pytest

from yolo_perception.detector import DEFAULT_NAMES, decode, letterbox, load_detector, names_dict


def test_letterbox_scales_and_centres_a_wide_image():
    blob, r, pad = letterbox(np.zeros((720, 1280, 3), np.uint8), 640)
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    assert r == pytest.approx(0.5) and pad == (0, 140)
    assert blob[0, 0, 0, 0] == pytest.approx(114 / 255)          # grey padding


def raw(*boxes, nc=6, n=20):
    """A fake (1, 4+nc, n) model output; boxes = (cx, cy, w, h, cls, score) in letterbox pixels."""
    out = np.zeros((1, 4 + nc, n), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_decode_maps_back_to_image_pixels_with_agnostic_nms():
    names = names_dict(DEFAULT_NAMES)
    out = raw((320, 320, 100, 50, 3, 0.9),        # THREAT
              (322, 321, 100, 50, 2, 0.6),        # HOSTAGE on the same card: removed by agnostic NMS
              (100, 300, 20, 20, 4, 0.2))         # star below min_conf
    dets = decode(out, 0.5, (0, 140), (720, 1280), names, 0.25, 0.5)
    assert len(dets) == 1
    d = dets[0]
    assert d.name == 'THREAT' and d.conf == pytest.approx(0.9)
    assert d.box == pytest.approx((540, 310, 740, 410))           # ((320 -/+ 50) - 0) / 0.5, ((320 -/+ 25) - 140) / 0.5


def test_decode_accepts_transposed_output_and_empty():
    names = names_dict(None)
    out = raw((320, 320, 100, 50, 5, 0.8)).transpose(0, 2, 1)
    assert decode(out, 0.5, (0, 140), (720, 1280), names, 0.25, 0.5)[0].name == 'floor_square'
    assert decode(raw(), 0.5, (0, 140), (720, 1280), names, 0.25, 0.5) == []


def test_unknown_onnx_file_fails_clearly(tmp_path):
    bad = tmp_path / 'x.onnx'
    bad.write_bytes(b'not a model')
    with pytest.raises(Exception):
        load_detector(str(bad))

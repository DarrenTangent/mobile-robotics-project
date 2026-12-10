"""The YOLO model behind one call: BGR image in, boxes out.

Three ways to run the same model, chosen by the weights file:
  .engine  TensorRT (comes with JetPack: nothing to install on the Jetson). Build it ON the Jetson
           from the .onnx with trtexec; an engine only runs on the GPU/TensorRT version it was built on.
  .onnx    onnxruntime if it is installed, otherwise OpenCV's DNN module (CPU, slow, but always there).
  .pt      Ultralytics + PyTorch (the laptop; about 2-3 GB to install on a Jetson).
The .engine and .onnx paths need only numpy and OpenCV, not torch or ultralytics.

NMS is class-agnostic: one physical card gives one box, so a THREAT card cannot also keep an
overlapping HOSTAGE box. Confidence here is only the floor for keeping a box at all; whether a
card's class is trusted is decided later (core.py), so a weak box can still be reported as UNKNOWN.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Class order of the trained models (configs/data.yaml). .engine/.onnx files built with trtexec or
# opened with OpenCV carry no names, so the node passes these in.
DEFAULT_NAMES = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT', 'star', 'floor_square')
MAX_DET = 300


@dataclass
class Detection:
    cls_id: int
    name: str                                   # model class name, e.g. 'THREAT', 'star'
    conf: float
    box: Tuple[float, float, float, float]      # x1, y1, x2, y2 in pixels of the input image


# ---------------------------------------------------------------------- pre / post processing
def letterbox(bgr: np.ndarray, size: int):
    """Resize keeping the aspect ratio and pad to size x size with grey 114, as Ultralytics does.
    Returns the 1x3xSxS float32 RGB blob in 0..1, the scale and the (left, top) padding."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(blob), r, (left, top)


def decode(out: np.ndarray, scale: float, pad: Tuple[int, int], image_hw: Tuple[int, int],
           names: Dict[int, str], min_conf: float, iou: float) -> List[Detection]:
    """Raw YOLOv8/11 detect output (1, 4+nc, N) or (1, N, 4+nc): centre-x, centre-y, w, h in
    letterbox pixels, then one score per class. Class-agnostic NMS, boxes back in image pixels."""
    import cv2
    p = np.asarray(out, dtype=np.float32).reshape(out.shape[-2], out.shape[-1])
    if p.shape[0] < p.shape[1]:                 # (4+nc, N) -> (N, 4+nc)
        p = p.T
    scores = p[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(p)), cls]
    keep = conf >= min_conf
    p, cls, conf = p[keep], cls[keep], conf[keep]
    if not len(p):
        return []
    xywh = p[:, :4].copy()
    xywh[:, 0] -= xywh[:, 2] / 2                # top-left corner, for NMSBoxes
    xywh[:, 1] -= xywh[:, 3] / 2
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), min_conf, iou)
    idx = np.array(idx).reshape(-1)[:MAX_DET]
    idx = idx[np.argsort(-conf[idx])]
    h, w = image_hw
    dets = []
    for i in idx:
        x, y, bw, bh = xywh[i]
        x1 = min(max((x - pad[0]) / scale, 0.0), w)
        y1 = min(max((y - pad[1]) / scale, 0.0), h)
        x2 = min(max((x + bw - pad[0]) / scale, 0.0), w)
        y2 = min(max((y + bh - pad[1]) / scale, 0.0), h)
        c = int(cls[i])
        dets.append(Detection(c, names.get(c, str(c)), float(conf[i]), (float(x1), float(y1), float(x2), float(y2))))
    return dets


def names_dict(names: Optional[Sequence[str]]) -> Dict[int, str]:
    return dict(enumerate(names or DEFAULT_NAMES))


# ---------------------------------------------------------------------- Ultralytics (.pt)
class YoloDetector:
    def __init__(self, weights: str, imgsz: int = 640, min_conf: float = 0.25, iou: float = 0.5,
                 device: Optional[str] = None, half: bool = False):
        from ultralytics import YOLO            # imported here so the other backends need no torch
        self.model = YOLO(weights, task='detect')
        self.names: Dict[int, str] = dict(self.model.names)
        self.imgsz, self.min_conf, self.iou = imgsz, min_conf, iou
        self.device, self.half = (device or None), half
        self.backend = 'ultralytics'

    def __call__(self, bgr: np.ndarray) -> List[Detection]:
        extra = {'half': True} if self.half else {}     # only when asked: newer Ultralytics warns on half=
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.min_conf, iou=self.iou, agnostic_nms=True,
                               device=self.device, verbose=False, **extra)[0]
        return [Detection(int(c), self.names[int(c)], float(s), tuple(float(v) for v in b))
                for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]


# ---------------------------------------------------------------------- ONNX (.onnx)
class OnnxDetector:
    def __init__(self, weights: str, imgsz: int = 640, min_conf: float = 0.25, iou: float = 0.5,
                 names: Optional[Sequence[str]] = None, runtime: str = 'auto'):
        self.names = names_dict(names)
        self.min_conf, self.iou, self.imgsz = min_conf, iou, imgsz
        self.session = self.net = None
        if runtime in ('auto', 'onnxruntime'):
            try:
                import onnxruntime as ort
                prov = [p for p in ('TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider')
                        if p in ort.get_available_providers()]
                self.session = ort.InferenceSession(weights, providers=prov)
                inp = self.session.get_inputs()[0]
                self.input_name = inp.name
                if isinstance(inp.shape[-1], int):
                    self.imgsz = inp.shape[-1]
                self.backend = f'onnxruntime ({prov[0]})'
            except ImportError:
                if runtime == 'onnxruntime':
                    raise
        if self.session is None:
            import cv2
            self.net = cv2.dnn.readNetFromONNX(weights)
            self.backend = 'opencv-dnn (CPU)'

    def __call__(self, bgr: np.ndarray) -> List[Detection]:
        blob, r, pad = letterbox(bgr, self.imgsz)
        if self.session is not None:
            out = self.session.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        return decode(out, r, pad, bgr.shape[:2], self.names, self.min_conf, self.iou)


# ---------------------------------------------------------------------- TensorRT (.engine)
def _load_cudart():
    """The CUDA runtime library, via ctypes (so no pycuda or cuda-python is needed)."""
    cands = []
    found = ctypes.util.find_library('cudart')
    if found:
        cands.append(found)
    cands += ['libcudart.so', 'libcudart.so.12', 'libcudart.so.11.0', '/usr/local/cuda/lib64/libcudart.so']
    if os.name == 'nt':
        cands += [f'cudart64_{v}.dll' for v in ('12', '110', '101')]
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError:
            continue
    raise OSError('CUDA runtime (libcudart) not found; on the Jetson it is in /usr/local/cuda/lib64')


class TrtDetector:
    H2D, D2H = 1, 2                             # cudaMemcpyKind

    def __init__(self, weights: str, imgsz: int = 640, min_conf: float = 0.25, iou: float = 0.5,
                 names: Optional[Sequence[str]] = None):
        import tensorrt as trt
        self.names = names_dict(names)
        self.min_conf, self.iou = min_conf, iou
        self.cudart = _load_cudart()
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(weights, 'rb') as f:
            data = f.read()
        # Engines exported by Ultralytics start with a 4-byte length + JSON metadata; trtexec ones do not.
        n = int.from_bytes(data[:4], 'little')
        if 0 < n < 1_000_000 and data[4:5] == b'{':
            data = data[4 + n:]
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f'{weights}: TensorRT could not load this engine (built on another '
                               'GPU or TensorRT version? rebuild it on this machine with trtexec)')
        self.context = self.engine.create_execution_context()
        self.new_api = hasattr(self.engine, 'num_io_tensors')      # TensorRT >= 8.5
        self.io = []                                # (name, is_input, shape, host array, device ptr)
        if self.new_api:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                is_in = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                self.io.append(self._alloc(name, is_in, tuple(self.engine.get_tensor_shape(name)),
                                           trt.nptype(self.engine.get_tensor_dtype(name))))
        else:
            for i in range(self.engine.num_bindings):
                self.io.append(self._alloc(self.engine.get_binding_name(i), self.engine.binding_is_input(i),
                                           tuple(self.engine.get_binding_shape(i)),
                                           trt.nptype(self.engine.get_binding_dtype(i))))
        inp = next(x for x in self.io if x[1])
        self.imgsz = inp[2][-1]                     # the engine's fixed input size wins over the parameter
        self.stream = ctypes.c_void_p()
        self._check(self.cudart.cudaStreamCreate(ctypes.byref(self.stream)), 'cudaStreamCreate')
        if self.new_api:
            for name, _, _, _, ptr in self.io:
                self.context.set_tensor_address(name, ptr.value)
        self.backend = f'tensorrt {trt.__version__}'

    def _check(self, err, what):
        if err != 0:
            raise RuntimeError(f'{what} failed with CUDA error {err}')

    def _alloc(self, name, is_in, shape, dtype):
        if any(d < 0 for d in shape):
            raise RuntimeError(f'{name} has a dynamic shape {shape}; export the ONNX with a fixed size')
        host = np.empty(shape, dtype=dtype)
        ptr = ctypes.c_void_p()
        self._check(self.cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host.nbytes)), 'cudaMalloc')
        return name, is_in, shape, host, ptr

    def __call__(self, bgr: np.ndarray) -> List[Detection]:
        blob, r, pad = letterbox(bgr, self.imgsz)
        _, _, _, host_in, ptr_in = next(x for x in self.io if x[1])
        np.copyto(host_in, blob.astype(host_in.dtype, copy=False))
        self._check(self.cudart.cudaMemcpy(ptr_in, host_in.ctypes.data_as(ctypes.c_void_p),
                                           ctypes.c_size_t(host_in.nbytes), self.H2D), 'cudaMemcpy in')
        if self.new_api:
            ok = self.context.execute_async_v3(self.stream.value)
            self._check(self.cudart.cudaStreamSynchronize(self.stream), 'cudaStreamSynchronize')
        else:
            ok = self.context.execute_v2([x[4].value for x in self.io])
        if not ok:
            raise RuntimeError('TensorRT inference failed')
        _, _, _, host_out, ptr_out = next(x for x in self.io if not x[1])
        self._check(self.cudart.cudaMemcpy(host_out.ctypes.data_as(ctypes.c_void_p), ptr_out,
                                           ctypes.c_size_t(host_out.nbytes), self.D2H), 'cudaMemcpy out')
        return decode(host_out, r, pad, bgr.shape[:2], self.names, self.min_conf, self.iou)

    def __del__(self):
        for x in getattr(self, 'io', []):
            try:
                self.cudart.cudaFree(x[4])
            except Exception:
                pass


# ---------------------------------------------------------------------- choose by file
def load_detector(weights: str, imgsz: int = 640, min_conf: float = 0.25, iou: float = 0.5,
                  device: Optional[str] = None, half: bool = False, names: Optional[Sequence[str]] = None):
    ext = os.path.splitext(weights)[1].lower()
    if ext == '.engine':
        return TrtDetector(weights, imgsz, min_conf, iou, names)
    if ext == '.onnx':
        return OnnxDetector(weights, imgsz, min_conf, iou, names)
    return YoloDetector(weights, imgsz, min_conf, iou, device, half)

"""YOLO detection pipeline, written out stage by stage to match the architecture diagram.

    image -> preprocess (letterbox) -> YOLO11 network -> decode boxes
          -> NMS + per-class thresholds -> un-letterbox -> detections
          -> consumers: debug overlay, star crops, 3D localisation, health monitor

Each stage is a plain function so it can be tested on its own and later moved into the
ROS 2 detector node unchanged. Output goes to files here (JSON lines + images); on the
robot the ROS 2 node must publish first_responder_interfaces/StandeeDetection (map x, y) instead.

Examples (PowerShell, from the project root):
  # run the trained model on exported frames
  .\\.venv\\Scripts\\python.exe scripts/detect_pipeline.py --source data/frames_all/20261202_1554_c028

  # replay an SVO with depth, our trained model, saving overlays and 3D points
  .\\.venv\\Scripts\\python.exe scripts/detect_pipeline.py --source standee_raw/20261124_1250/20261124_1250_c004.svo \\
      --weights models/v2_synth_best.pt --depth --every 3

Works with .pt, .onnx and TensorRT .engine weights (Ultralytics AutoBackend).
"""
import argparse
import json
import shutil
import tempfile
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

STAR_CLASS = 'star'    # exit clue: colour read from the box by star_colour.py


@dataclass
class Letterbox:
    """What preprocess did, so un-letterbox can undo it exactly."""
    scale: float
    pad_x: float
    pad_y: float
    src_w: int
    src_h: int


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    box: list            # x1, y1, x2, y2 in ORIGINAL image pixels
    xyz_camera: list = field(default=None)   # metres, ZED left camera frame (x right, y down, z forward)
    depth_valid_frac: float = field(default=None)


# ---------------------------------------------------------------- 1. preprocess
def preprocess(bgr, in_hw, device, fp16):
    """Resize keeping aspect ratio, pad to the network size, BGR->RGB, HWC->CHW, 0..1."""
    h, w = bgr.shape[:2]
    H, W = in_hw
    r = min(H / h, W / w)
    nw, nh = round(w * r), round(h * r)
    pad_x, pad_y = (W - nw) / 2, (H - nh) / 2
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    canvas = cv2.copyMakeBorder(resized, top, H - nh - top, left, W - nw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy()).to(device)
    x = (x.half() if fp16 else x.float()) / 255.0
    return x.unsqueeze(0), Letterbox(r, left, top, w, h)


# ---------------------------------------------------------------- 2. network
def infer(model, x):
    """One forward pass. YOLO11's Detect head already turns its DFL bins into box sides,
    so the raw output is (1, 4 + num_classes, num_candidates): cx, cy, w, h, class scores."""
    with torch.inference_mode():
        y = model(x)
    return y[0] if isinstance(y, (list, tuple)) else y


# ---------------------------------------------------------------- 3. decode
def decode(raw):
    """Raw tensor -> per-candidate xyxy box, best class and its score (network pixels)."""
    p = raw[0]
    if p.shape[-1] == 6 and p.shape[0] <= 1000:          # end-to-end (NMS-free) export, e.g. YOLO26
        return p[:, :4].float(), p[:, 4].float(), p[:, 5].long(), True
    p = p.transpose(0, 1).float()                         # (N, 4 + nc)
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=1)
    scores, cls = p[:, 4:].max(dim=1)
    return boxes, scores, cls, False


# ---------------------------------------------------------------- 4. NMS + thresholds
def nms_and_threshold(boxes, scores, cls, class_conf, default_conf, iou, already_nms, max_det=50):
    """Per-class confidence threshold, then class-AGNOSTIC NMS: one physical card -> one box,
    so a THREAT card cannot also keep an overlapping HOSTAGE box."""
    thr = torch.full_like(scores, default_conf)
    for cid, c in class_conf.items():
        thr[cls == cid] = c
    keep = scores >= thr
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    if not already_nms and len(boxes):
        k = torchvision.ops.nms(boxes, scores, iou)[:max_det]
        boxes, scores, cls = boxes[k], scores[k], cls[k]
    return boxes, scores, cls


# ---------------------------------------------------------------- 5. un-letterbox
def unletterbox(boxes, lb):
    """Network pixels -> original image pixels. Depth lookup and intrinsics need these."""
    b = boxes.clone()
    b[:, [0, 2]] = ((b[:, [0, 2]] - lb.pad_x) / lb.scale).clamp(0, lb.src_w)
    b[:, [1, 3]] = ((b[:, [1, 3]] - lb.pad_y) / lb.scale).clamp(0, lb.src_h)
    return b


def detect(model, names, bgr, args, class_conf):
    """Full chain for one frame. Returns detections and per-stage timings in ms."""
    t = [time.perf_counter()]
    x, lb = preprocess(bgr, args.imgsz, model.device, model.fp16); t.append(time.perf_counter())
    raw = infer(model, x)
    if model.device.type == 'cuda':
        torch.cuda.synchronize()
    t.append(time.perf_counter())
    boxes, scores, cls, done = decode(raw)
    boxes, scores, cls = nms_and_threshold(boxes, scores, cls, class_conf, args.conf, args.iou, done)
    boxes = unletterbox(boxes, lb); t.append(time.perf_counter())
    dets = [Detection(int(c), names[int(c)], round(float(s), 4), [round(float(v), 1) for v in b])
            for b, s, c in zip(boxes.cpu(), scores.cpu(), cls.cpu())]
    ms = {k: round((t[i + 1] - t[i]) * 1000, 2) for i, k in enumerate(['preprocess', 'network', 'post'])}
    return dets, ms


# ---------------------------------------------------------------- consumers
def localise_3d(det, depth, intr, min_valid=0.3):
    """Median valid depth in the central half of the box -> camera-frame XYZ (pinhole model).
    Returns None-filled fields when depth is unreliable; never invents a point."""
    x1, y1, x2, y2 = det.box
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    patch = depth[int(cy - hh):int(cy + hh) + 1, int(cx - hw):int(cx + hw) + 1]
    valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 20.0)]
    det.depth_valid_frac = round(valid.size / max(patch.size, 1), 3)
    if valid.size == 0 or det.depth_valid_frac < min_valid:
        return
    z = float(np.median(valid))
    fx, fy, ppx, ppy = intr
    det.xyz_camera = [round((cx - ppx) * z / fx, 3), round((cy - ppy) * z / fy, 3), round(z, 3)]


def draw_overlay(bgr, dets):
    img = bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        colour = (40, 40, 220) if d.cls_name == STAR_CLASS else (36, 160, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        label = f'{d.cls_name} {d.conf:.2f}' + (f' {d.xyz_camera[2]:.1f}m' if d.xyz_camera else '')
        cv2.putText(img, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    return img


def save_star_crops(bgr, dets, out_dir, stem):
    for i, d in enumerate(d for d in dets if d.cls_name == STAR_CLASS):
        x1, y1, x2, y2 = map(int, d.box)
        if x2 > x1 and y2 > y1:
            cv2.imwrite(str(out_dir / f'{stem}_star{i}.jpg'), bgr[y1:y2, x1:x2])


class HealthMonitor:
    def __init__(self):
        self.frames, self.totals, self.worst = 0, {}, 0.0

    def update(self, ms):
        self.frames += 1
        for k, v in ms.items():
            self.totals[k] = self.totals.get(k, 0) + v
        self.worst = max(self.worst, sum(ms.values()))

    def summary(self):
        if not self.frames:
            return 'no frames processed'
        avg = {k: round(v / self.frames, 1) for k, v in self.totals.items()}
        total = sum(avg.values())
        return (f'{self.frames} frames | avg ms {avg} | total {total:.1f} ms '
                f'(~{1000 / total:.0f} Hz) | worst {self.worst:.1f} ms')


# ---------------------------------------------------------------- frame sources
def image_frames(path):
    files = [path] if path.is_file() else sorted(p for p in path.iterdir()
                                                 if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            yield f.stem, img, None, None


def svo_frames(path, every, use_depth, depth_mode):
    """Yield frames from a staged copy (ZED may try to auto-repair, never touch the original)."""
    import pyzed.sl as sl
    # ZED can hold the staged file briefly after close on Windows; leftover temp files are harmless.
    with tempfile.TemporaryDirectory(prefix='zed_detect_', ignore_cleanup_errors=True) as tmp:
        staged = Path(tmp) / path.name
        shutil.copyfile(path, staged)
        init = sl.InitParameters()
        init.set_from_svo_file(str(staged))
        init.svo_real_time_mode = False
        init.coordinate_units = sl.UNIT.METER
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode) if use_depth else sl.DEPTH_MODE.NONE
        cam = sl.Camera()
        status = cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            cam.close()
            hint = (' NEURAL* modes need the ZED AI depth model installed; try --depth-mode ULTRA.'
                    if use_depth and depth_mode.startswith('NEURAL') else '')
            raise SystemExit(f'Cannot open SVO: {status}.{hint}')
        try:
            c = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
            intr = (c.fx, c.fy, c.cx, c.cy)
            image, depth = sl.Mat(), sl.Mat()
            for frame in range(0, cam.get_svo_number_of_frames(), every):
                cam.set_svo_position(frame)
                if cam.grab() != sl.ERROR_CODE.SUCCESS:
                    break
                cam.retrieve_image(image, sl.VIEW.LEFT)
                bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
                d = None
                if use_depth:
                    cam.retrieve_measure(depth, sl.MEASURE.DEPTH)
                    d = depth.get_data().copy()
                yield f'{path.stem}__f{frame:07d}', bgr, d, intr
        finally:
            cam.close()


# ---------------------------------------------------------------- main
def parse_class_conf(text, names):
    out, lookup = {}, {v: k for k, v in names.items()}
    for item in filter(None, (text or '').split(',')):
        name, value = item.split('=')
        if name not in lookup:
            raise SystemExit(f'Unknown class in --class-conf: {name}. Model classes: {list(names.values())}')
        out[lookup[name]] = float(value)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', type=Path, required=True, help='.svo file, image file or folder of images')
    p.add_argument('--weights', default='models/v2_synth_best.pt')
    p.add_argument('--imgsz', type=int, nargs=2, default=[384, 640], metavar=('H', 'W'),
                   help='network input; multiples of 32 (default 384 640 = the 640 training size for 1280x720)')
    p.add_argument('--conf', type=float, default=0.25, help='default confidence threshold')
    p.add_argument('--class-conf', default='', help='per-class overrides, e.g. "THREAT=0.4,star=0.5"')
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--depth', action='store_true', help='SVO only: compute depth and 3D points')
    p.add_argument('--depth-mode', default='ULTRA',
                   choices=['PERFORMANCE', 'QUALITY', 'ULTRA', 'NEURAL_LIGHT', 'NEURAL', 'NEURAL_PLUS'],
                   help='ZED depth mode; NEURAL* need the SDK AI model installed')
    p.add_argument('--every', type=int, default=1, help='SVO only: process every Nth frame')
    p.add_argument('--limit', type=int, default=0, help='stop after N frames (0 = all)')
    p.add_argument('--half', action='store_true', help='FP16 inference (CUDA only)')
    p.add_argument('--out', type=Path, default=Path('runs/detect_pipeline'))
    args = p.parse_args()
    if any(v % 32 for v in args.imgsz):
        p.error('--imgsz values must be multiples of 32')
    if args.depth and args.source.suffix.lower() != '.svo':
        p.error('--depth needs an .svo source')

    from ultralytics.nn.autobackend import AutoBackend
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = AutoBackend(args.weights, device=device, fp16=args.half and device.type == 'cuda', verbose=False)
    model.warmup(imgsz=(1, 3, *args.imgsz))
    names = model.names
    class_conf = parse_class_conf(args.class_conf, names)

    run = args.out / args.source.stem
    (run / 'overlays').mkdir(parents=True, exist_ok=True)
    (run / 'star_crops').mkdir(exist_ok=True)
    frames = (svo_frames(args.source, args.every, args.depth, args.depth_mode) if args.source.suffix.lower() == '.svo'
              else image_frames(args.source))
    health, counts = HealthMonitor(), {}
    with (run / 'detections.jsonl').open('w', encoding='utf-8') as log:
        for n, (stem, bgr, depth, intr) in enumerate(frames, 1):
            dets, ms = detect(model, names, bgr, args, class_conf)
            if depth is not None:
                for d in dets:
                    localise_3d(d, depth, intr)
            health.update(ms)
            for d in dets:
                counts[d.cls_name] = counts.get(d.cls_name, 0) + 1
            log.write(json.dumps({'frame': stem, 'ms': ms, 'detections': [asdict(d) for d in dets]}) + '\n')
            cv2.imwrite(str(run / 'overlays' / f'{stem}.jpg'), draw_overlay(bgr, dets))
            save_star_crops(bgr, dets, run / 'star_crops', stem)
            if args.limit and n >= args.limit:
                break
    print(f'weights: {args.weights} | classes: {len(names)} | input {args.imgsz[0]}x{args.imgsz[1]}')
    print(health.summary())
    print('detections per class:', counts or 'none')
    print(f'output: {run}')


if __name__ == '__main__':
    main()

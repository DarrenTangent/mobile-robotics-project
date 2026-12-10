"""Export trained weights to ONNX for the Jetson (no PyTorch needed there), and check that the
ONNX model gives the same boxes as the .pt on a few saved frames.

  python scripts/export_onnx.py --weights models/v2_synth_best.pt --imgsz 640

Then on the Jetson (trtexec comes with JetPack; builds a TensorRT engine for that exact GPU):
  /usr/src/tensorrt/bin/trtexec --onnx=v2_synth_best.onnx --saveEngine=v2_synth_best.engine --fp16
and launch with weights:=/abs/path/v2_synth_best.engine
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'yolo_perception'))
from yolo_perception.detector import OnnxDetector, YoloDetector  # noqa: E402


def match(a, b, tol=4.0):
    """How many of a's boxes have a same-class box in b with every corner within tol pixels."""
    return sum(any(x.cls_id == y.cls_id and max(abs(p - q) for p, q in zip(x.box, y.box)) <= tol for y in b)
               for x in a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', default='models/v2_synth_best.pt')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--check', type=int, default=40, help='Frames to compare (0 = skip the check)')
    args = p.parse_args()

    from ultralytics import YOLO
    onnx_path = YOLO(args.weights).export(format='onnx', imgsz=args.imgsz, opset=12, simplify=True,
                                          dynamic=False, nms=False)
    print(f'exported {onnx_path}')
    if not args.check:
        return
    frames = sorted(args.frames.rglob('*.jpg'))
    frames = frames[::max(1, len(frames) // args.check)][:args.check]
    pt = YoloDetector(args.weights, args.imgsz)
    names = list(pt.names.values())
    for runtime in ('onnxruntime', 'opencv'):
        on = OnnxDetector(onnx_path, args.imgsz, names=names, runtime=runtime)
        n_pt = n_on = same = 0
        for f in frames:
            img = cv2.imread(str(f))
            a, b = pt(img), on(img)
            n_pt, n_on, same = n_pt + len(a), n_on + len(b), same + match(a, b)
        print(f'{on.backend}: .pt {n_pt} boxes, .onnx {n_on} boxes, {same} of the .pt boxes matched '
              f'(same class, corners within 4 px) on {len(frames)} frames')


if __name__ == '__main__':
    main()

"""Which floor-sheet detections would the node send as each colour? Mainly: are red court lines ever
sent as a RED sheet?

Runs the model on saved frames and reads each floor_square box's colour with the node's own reader
(yolo_perception.star_colour, floor_square preset) and the node's sheet_conf. Each detection is
compared with the hand labels (where the frame has them):
  labelled  = overlaps a labelled floor_square box  -> a real sheet
  NOT labelled = no labelled sheet there            -> worth a look (court line? unlabelled far sheet?)
  no labels = frame was never labelled

Writes a picture sheet per colour (each crop with some context, the box drawn) and a CSV.
Depth is not used, so the node's 3 m limit is not applied: this shows every sheet it COULD send.

  python scripts/sheet_colour_check.py --colour RED
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'yolo_perception'))
from yolo_perception.star_colour import PRESETS, read_star_in_frame  # noqa: E402

FLOOR = 5


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def labelled_sheets(label_file: Path, w, h):
    if not label_file.exists():
        return None
    out = []
    for line in label_file.read_text().split('\n'):
        p = line.split()
        if len(p) == 5 and int(p[0]) == FLOOR:
            x, y, bw, bh = map(float, p[1:])
            out.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def crop(img, box, size=200):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.2 + 20
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    c, d = int(min(w, cx + half)), int(min(h, cy + half))
    view = img[b:d, a:c].copy()
    cv2.rectangle(view, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (255, 255, 255), 1)
    s = size / max(view.shape[:2])
    view = cv2.resize(view, (max(1, int(view.shape[1] * s)), max(1, int(view.shape[0] * s))))
    tile = np.full((size + 30, size, 3), 30, np.uint8)
    tile[:view.shape[0], :view.shape[1]] = view
    return tile


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', default='models/v2_synth_best.pt')
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--colour', nargs='+', default=['RED', 'YELLOW', 'GREEN', 'BLUE'])
    p.add_argument('--sheet-conf', type=float, default=0.5, help='Same as the node\'s sheet_conf')
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--out', type=Path, default=Path('reports/sheet_colour'))
    p.add_argument('--max-tiles', type=int, default=120)
    args = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    frames = sorted(args.frames.rglob('*.jpg'))[::args.every]
    args.out.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], {c: {'NOT labelled': [], 'labelled': [], 'no labels': []} for c in args.colour}
    for i in range(0, len(frames), 16):
        chunk = frames[i:i + 16]
        for path, r in zip(chunk, model.predict([str(x) for x in chunk], imgsz=args.imgsz, conf=args.sheet_conf,
                                                agnostic_nms=True, verbose=False)):
            img = None
            for cls, conf, box in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                if int(cls) != FLOOR:
                    continue
                if img is None:
                    img = cv2.imread(str(path))
                    h, w = img.shape[:2]
                    truth = labelled_sheets(args.labels / path.parent.name / f'{path.stem}.txt', w, h)
                colour = read_star_in_frame(img, box, PRESETS['floor_square']).colour
                status = ('no labels' if truth is None else
                          'labelled' if any(iou(box, t) > 0.3 for t in truth) else 'NOT labelled')
                rows.append([path.parent.name, path.name, colour, f'{conf:.2f}', status] + [round(v) for v in box])
                if colour in tiles:
                    t = crop(img, box)
                    cv2.putText(t, f'{path.stem.split("__")[0][-4:]} {path.stem[-5:]} {conf:.2f}', (3, 218),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
                    tiles[colour][status].append(t)
        print(f'\r{min(i + 16, len(frames))}/{len(frames)} frames', end='', flush=True)
    print()

    with open(args.out / 'detections.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['clip', 'frame', 'colour', 'conf', 'vs_labels', 'x1', 'y1', 'x2', 'y2'])
        wr.writerows(rows)
    for colour, groups in tiles.items():
        counts = {k: len(v) for k, v in groups.items()}
        print(f'{colour}: {counts}')
        order = groups['NOT labelled'] + groups['no labels'] + groups['labelled']
        if not order:
            continue
        order = order[:args.max_tiles]
        cols = 10
        rows_n = (len(order) + cols - 1) // cols
        canvas = np.full((rows_n * 230, cols * 200, 3), 30, np.uint8)
        for k, t in enumerate(order):
            r_, c_ = divmod(k, cols)
            canvas[r_ * 230:(r_ + 1) * 230, c_ * 200:(c_ + 1) * 200] = t
        cv2.imwrite(str(args.out / f'{colour}.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'tiles (NOT labelled first) and detections.csv -> {args.out}')


if __name__ == '__main__':
    main()

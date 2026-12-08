"""Tile every false alarm and wrong class of one model on the real val images, with context.

  python scripts/mistake_sheet.py models/v2_synth_best.pt reports/v2_synth_val_mistakes.jpg
"""
import sys
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
NAMES = ['SAFE', 'INJURED', 'HOSTAGE', 'THREAT', 'star', 'floor_square']
val = Path('data/dataset_v2_real'); out = Path(sys.argv[2])
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix*iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
m = YOLO(sys.argv[1]); tiles = []
imgs = sorted((val/'images/val').glob('*.jpg'))
for i in range(0, len(imgs), 32):
    for p, r in zip(imgs[i:i+32], m.predict([str(x) for x in imgs[i:i+32]], conf=0.25, agnostic_nms=True, verbose=False)):
        gt = []
        for l in (val/'labels/val'/f'{p.stem}.txt').read_text().splitlines():
            if l.strip():
                c, cx, cy, w, h = l.split(); cx, cy, w, h = map(float, (cx, cy, w, h)); gt.append((int(c), (cx-w/2, cy-h/2, cx+w/2, cy+h/2)))
        img = cv2.imread(str(p)); H, W = img.shape[:2]
        for pc, pb, cf in zip(map(int, r.boxes.cls.tolist()), r.boxes.xyxyn.tolist(), r.boxes.conf.tolist()):
            best = max(gt, key=lambda g: iou(pb, g[1]), default=None)
            bi = iou(pb, best[1]) if best else 0
            if bi >= 0.5 and best[0] == pc: continue
            if bi < 0.5: kind = 'FA'
            else: kind = 'was ' + NAMES[best[0]]
            x1, y1, x2, y2 = pb[0]*W, pb[1]*H, pb[2]*W, pb[3]*H
            bw, bh = x2-x1, y2-y1; pad = max(bw, bh)*0.6
            a, b = int(max(0, x1-pad)), int(max(0, y1-pad)); c, d = int(min(W, x2+pad)), int(min(H, y2+pad))
            t = img[b:d, a:c].copy()
            cv2.rectangle(t, (int(x1-a), int(y1-b)), (int(x2-a), int(y2-b)), (0, 0, 255), 2)
            t = cv2.resize(t, (240, 240)); cv2.rectangle(t, (0, 0), (240, 34), (0, 0, 0), -1)
            cv2.putText(t, f'{NAMES[pc]} {cf:.2f} {kind}', (3, 14), 0, 0.45, (255, 255, 255), 1)
            cv2.putText(t, f'{p.stem[-22:]}', (3, 29), 0, 0.38, (200, 200, 200), 1)
            tiles.append((pc, t))
tiles.sort(key=lambda x: x[0]); tiles = [t for _, t in tiles]
while len(tiles) % 8: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[k:k+8]) for k in range(0, len(tiles), 8)]
cv2.imwrite(str(out), np.vstack(rows)); print(len(tiles), '->', out)

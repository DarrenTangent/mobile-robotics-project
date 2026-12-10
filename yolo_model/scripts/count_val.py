"""Per class on the real val images: right class, wrong class, missed, false alarms.

Confidence 0.25 and class-agnostic NMS, like detect_pipeline.py; a label counts as found at IoU >= 0.5.
  python scripts/count_val.py models/v1_real_best.pt models/v2_synth_best.pt
"""
import sys
from pathlib import Path
from ultralytics import YOLO

NAMES = ['SAFE', 'INJURED', 'HOSTAGE', 'THREAT', 'star', 'floor_square']
val = Path('data/dataset_v2_real')
imgs = sorted((val / 'images/val').glob('*.jpg'))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


for w in sys.argv[1:]:
    m = YOLO(w)
    st = {n: [0, 0, 0, 0] for n in NAMES}   # right, wrong class, missed, false alarm
    confusions = {}
    for i in range(0, len(imgs), 32):
        batch = imgs[i:i + 32]
        for p, r in zip(batch, m.predict([str(x) for x in batch], conf=0.25, agnostic_nms=True, imgsz=640, verbose=False)):
            gt = []
            for l in (val / 'labels/val' / f'{p.stem}.txt').read_text().split('\n'):
                if l.strip():
                    c, cx, cy, bw, bh = l.split(); cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
                    gt.append((int(c), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
            pr = list(zip(map(int, r.boxes.cls.tolist()), r.boxes.xyxyn.tolist()))
            used = set()
            for gc, gb in gt:
                best, bi = 0.5, None
                for k, (pc, pb) in enumerate(pr):
                    if k not in used and iou(pb, gb) >= best:
                        best, bi = iou(pb, gb), k
                if bi is None:
                    st[NAMES[gc]][2] += 1
                else:
                    used.add(bi)
                    if pr[bi][0] == gc:
                        st[NAMES[gc]][0] += 1
                    else:
                        st[NAMES[gc]][1] += 1
                        key = f'{NAMES[gc]}->{NAMES[pr[bi][0]]}'
                        confusions[key] = confusions.get(key, 0) + 1
            for k, (pc, pb) in enumerate(pr):
                if k not in used:
                    st[NAMES[pc]][3] += 1
    print(f'== {w}')
    for n, (a, b, c, d) in st.items():
        print(f'  {n:13s} right {a:3d}/{a+b+c:3d}  wrong-class {b:2d}  missed {c:2d}  false-alarm {d:2d}')
    print('  confusions:', confusions)

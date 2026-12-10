"""Per card design: how often does a model find the pasted card, and with the right class?

Runs on a synthetic CHECK set built on val-clip backgrounds (never trained on):
  python scripts/make_synthetic.py --n 300 --out data/synthetic_check --background-split val --seed 1
  python scripts/eval_designs.py --weights models/v1_real_best.pt runs/train/v2_synth/weights/best.pt

The check set comes from the same generator as the synthetic training images, so it flatters a
model trained on them. Use it to see whether a design is detected AT ALL (e.g. designs never
filmed), not as a real accuracy figure; that needs a real test recording.
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def pasted_cards(folder, labels_dir):
    """Yield (image path, design, class id, box xyxy normalised) for every synthetic card."""
    for row in csv.DictReader((folder / 'manifest.csv').open()):
        bg = row['background']
        n_bg = sum(1 for l in (labels_dir / bg.split('__')[0] / f'{bg}.txt').read_text().splitlines() if l.strip())
        lines = [l.split() for l in (folder / 'labels' / f"{row['image']}.txt").read_text().splitlines() if l.strip()]
        cards = [l for l in lines[n_bg:] if int(l[0]) <= 3]          # star lines are skipped
        designs = [c.rsplit(' h', 1)[0] for c in row['cards'].split('; ')]
        for d, l in zip(designs, cards):
            cx, cy, w, h = map(float, l[1:])
            yield folder / 'images' / f"{row['image']}.jpg", d, int(l[0]), (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', type=Path, default=Path('data/synthetic_check'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--weights', nargs='+', required=True)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--out', type=Path, default=Path('reports/design_check.md'))
    args = p.parse_args()

    cards = list(pasted_cards(args.check, args.labels))
    images = sorted({c[0] for c in cards})
    designs = sorted({c[1] for c in cards})
    table = {}
    for wts in args.weights:
        model = YOLO(wts)
        preds = {}
        for i in range(0, len(images), 32):
            batch = images[i:i + 32]
            for path, r in zip(batch, model.predict([str(x) for x in batch], conf=args.conf, imgsz=640, verbose=False)):
                preds[path] = [(int(c), b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxyn.tolist()) if int(c) <= 3]
        found, right, total = {d: 0 for d in designs}, {d: 0 for d in designs}, {d: 0 for d in designs}
        for path, d, cls, box in cards:
            total[d] += 1
            best = max(preds[path], key=lambda pc: iou(pc[1], box), default=None)
            if best is not None and iou(best[1], box) >= 0.5:
                found[d] += 1
                right[d] += best[0] == cls
        table[wts] = (found, right, total)
        print(f'{wts}: found {sum(found.values())}/{len(cards)}, right class {sum(right.values())}/{len(cards)}')

    short = [Path(w).parent.parent.name if 'runs' in w else Path(w).stem for w in args.weights]
    lines = ['# Card designs on the synthetic check set', '',
             f'{len(cards)} cards pasted on val-clip backgrounds (never trained on). Same generator as the '
             'synthetic training images, so it flatters models trained on them. Cell = right class / total '
             f'(found at any class, IoU 0.5, conf {args.conf}).', '',
             '| Design | ' + ' | '.join(short) + ' |', '|---' * (len(short) + 1) + '|']
    for d in designs:
        cells = [f'{table[w][1][d]}/{table[w][2][d]} ({table[w][0][d]})' for w in args.weights]
        lines.append(f'| {d} | ' + ' | '.join(cells) + ' |')
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[4:]))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()

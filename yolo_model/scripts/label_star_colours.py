"""Suggest a colour for every labelled star (or floor_square) box and draw numbered review sheets.

A person then checks the sheets and writes the answer key configs/star_colours.csv
(columns: image, line, colour) where colour is RED, YELLOW, GREEN, BLUE or UNREADABLE
(UNREADABLE = even a person cannot tell; the reader is expected to say UNKNOWN there).

A box is identified by its image stem and its line number (0-based) in the label file.

  python scripts/label_star_colours.py            # -> reports/star_colour/suggested.csv + sheets
  python scripts/label_star_colours.py --cls floor_square   # -> reports/floor_colour/ (key: configs/floor_colours.csv)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

from star_colour import PRESETS, read_star_in_frame, UNKNOWN, COLOURS

TILE = 96


def star_boxes(labels_dir, frames_dir, star_id):
    """Yield (clip, stem, line, bgr, box_px) for every star box."""
    for clip_dir in sorted(p for p in labels_dir.iterdir() if p.is_dir()):
        for f in sorted(clip_dir.glob('*.txt')):
            lines = f.read_text().splitlines()
            rows = [(i, l.split()) for i, l in enumerate(lines) if l.strip()]
            rows = [(i, r) for i, r in rows if int(r[0]) == star_id]
            if not rows:
                continue
            img = cv2.imread(str(frames_dir / clip_dir.name / f'{f.stem}.jpg'))
            if img is None:
                raise SystemExit(f'Missing frame for {f}')
            h, w = img.shape[:2]
            for i, r in rows:
                cx, cy, bw, bh = map(float, r[1:5])
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                yield clip_dir.name, f.stem, i, img, box


def tile(img, box, text):
    x1, y1, x2, y2 = map(int, box)
    crop = img[max(0, y1):y2, max(0, x1):x2]
    t = cv2.resize(crop, (TILE, TILE)) if crop.size else np.zeros((TILE, TILE, 3), np.uint8)
    t = cv2.copyMakeBorder(t, 0, 16, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(t, text, (2, TILE + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return t


def sheet(tiles, cols=12):
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--classes', type=Path, default=Path('configs/data.yaml'))
    p.add_argument('--splits', type=Path, default=Path('configs/splits.csv'))
    p.add_argument('--cls', default='star', choices=sorted(PRESETS), help='which labelled class to read')
    p.add_argument('--out', type=Path, default=None, help='default reports/star_colour or reports/floor_colour')
    args = p.parse_args()
    args.out = args.out or Path('reports/star_colour' if args.cls == 'star' else 'reports/floor_colour')

    names = yaml.safe_load(args.classes.read_text())['names']
    star_id = next(k for k, v in names.items() if v == args.cls)
    split = {r['clip_id']: r['split'] for r in csv.DictReader(args.splits.open())}
    args.out.mkdir(parents=True, exist_ok=True)

    rows, tiles = [], {c: [] for c in (*COLOURS, UNKNOWN)}
    for n, (clip, stem, line, img, box) in enumerate(star_boxes(args.labels, args.frames, star_id)):
        r = read_star_in_frame(img, box, PRESETS[args.cls])
        rows.append({'id': n, 'image': stem, 'line': line, 'clip': clip, 'split': split.get(clip, '?'),
                     'suggested': r.colour, 'confidence': r.confidence, 'ink_frac': r.ink_frac,
                     'hue_median': r.hue_median, 'box_h_px': round(box[3] - box[1]), 'reason': r.reason})
        tiles[r.colour].append(tile(img, box, f'{n} {r.confidence:.2f}'))

    with (args.out / 'suggested.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for colour, ts in tiles.items():
        if ts:
            cv2.imwrite(str(args.out / f'suggested_{colour}.jpg'), sheet(ts))
    print(f'{len(rows)} {args.cls} boxes ->', {c: len(t) for c, t in tiles.items()})
    print(f'review sheets and suggested.csv in {args.out}')


if __name__ == '__main__':
    main()

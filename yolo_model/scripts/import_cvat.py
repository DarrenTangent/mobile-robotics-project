"""Import a CVAT "Ultralytics YOLO Detection 1.0" export into data/labels/<clip>/<image>.txt.

- Checks the export's class names/order match configs/data.yaml exactly.
- Every image listed in the export gets a label file. CVAT writes no .txt for an image without
  boxes; those become EMPTY files (= "reviewed, nothing here", a negative example).
- Images listed in reports/label_skip.txt (one image stem per line, '#' comments allowed) are
  "unsure": no label file is written, and the dataset builder leaves them out.
- Draws the boxes onto copies of the images in reports/label_previews/<task>/ for a visual check.

  .\\.venv\\Scripts\\python.exe scripts/import_cvat.py "C:/Users/me/Downloads/task_123.zip"
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import yaml

COLOURS = [(80, 200, 80), (0, 140, 255), (0, 215, 255), (60, 60, 230), (255, 0, 255), (255, 160, 0)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('zip', type=Path)
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--skip', type=Path, default=Path('reports/label_skip.txt'))
    p.add_argument('--previews', type=Path, default=Path('reports/label_previews'))
    p.add_argument('--overwrite', action='store_true', help='Replace label files that already exist')
    args = p.parse_args()

    names = yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))['names']
    skip = set()
    if args.skip.is_file():
        skip = {l.split('#')[0].strip() for l in args.skip.read_text(encoding='utf-8').splitlines()} - {''}

    with zipfile.ZipFile(args.zip) as z:
        exported = yaml.safe_load(z.read('data.yaml'))['names']
        if {int(k): v for k, v in exported.items()} != {int(k): v for k, v in names.items()}:
            raise SystemExit(f'Class mismatch!\n export: {exported}\n config: {names}\nFix label order in CVAT.')
        listed = [Path(l.strip()).stem for l in z.read('train.txt').decode().splitlines() if l.strip()]
        texts = {Path(n).stem: z.read(n).decode() for n in z.namelist()
                 if n.startswith('labels/') and n.endswith('.txt')}

    task = args.zip.stem[:40].replace(' ', '_')
    preview_dir = args.previews / task
    preview_dir.mkdir(parents=True, exist_ok=True)
    counts, n_written, n_empty, n_skipped = [0] * len(names), 0, 0, 0
    for stem in listed:
        clip = stem.split('__')[0]
        image = args.frames / clip / f'{stem}.jpg'
        if not image.is_file():
            raise SystemExit(f'Image not found for label: {image}')
        if stem in skip:
            n_skipped += 1
            continue
        text = texts.get(stem, '')
        boxes = []
        for line in text.splitlines():
            v = line.split()
            if len(v) != 5:
                raise SystemExit(f'Bad line in {stem}: {line!r}')
            c, (cx, cy, w, h) = int(v[0]), map(float, v[1:])
            if c not in names or not all(0 <= x <= 1 for x in (cx, cy, w, h)) or w == 0 or h == 0:
                raise SystemExit(f'Invalid box in {stem}: {line!r}')
            boxes.append((c, cx, cy, w, h))
            counts[c] += 1
        out = args.labels / clip / f'{stem}.txt'
        if out.exists() and not args.overwrite:
            raise SystemExit(f'{out} exists; pass --overwrite to replace.')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(''.join(f'{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n' for c, cx, cy, w, h in boxes),
                       encoding='utf-8')
        n_written += 1
        n_empty += not boxes
        img = cv2.imread(str(image))
        H, W = img.shape[:2]
        for c, cx, cy, w, h in boxes:
            x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOURS[c], 2)
            cv2.putText(img, names[c], (x1, max(15, y1 - 5)), 0, 0.6, COLOURS[c], 2)
        cv2.imwrite(str(preview_dir / f'{stem}.jpg'), img)

    print(f'{len(listed)} images in export: {n_written} label files written '
          f'({n_empty} empty = negatives), {n_skipped} skipped as unsure')
    for c, n in enumerate(counts):
        print(f'  {c} {names[c]:13s} {n}')
    print(f'previews -> {preview_dir}')


if __name__ == '__main__':
    main()

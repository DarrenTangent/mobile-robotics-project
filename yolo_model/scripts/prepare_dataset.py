"""Build the YOLO dataset folder from reviewed labels, splitting WHOLE CLIPS into train/val/test.

Input
  data/labels/<clip>/<image>.txt   one file per reviewed image (empty file = nothing in it)
  data/frames_all/<clip>/<image>.jpg
  configs/splits.csv               clip_id,split   (split = train / val / test)

Output (the layout Ultralytics expects)
  data/dataset_v1/images/train/*.jpg   data/dataset_v1/labels/train/*.txt
  data/dataset_v1/images/val/*.jpg     data/dataset_v1/labels/val/*.txt
  data/dataset_v1/data.yaml            tells YOLO where the folders are + the class names

Only images that HAVE a label file are used: unselected near-duplicates and the
'unsure' images in reports/label_skip.txt have none, so they are left out automatically.

  .\\.venv\\Scripts\\python.exe scripts/prepare_dataset.py --output data/dataset_v1
  # synthetic images go to TRAIN only (val and test stay real footage):
  .\\.venv\\Scripts\\python.exe scripts/prepare_dataset.py --output data/dataset_v2_synth --extra-train data/synthetic_v1
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import yaml


def read_label(path, n_classes):
    """Return the boxes in one YOLO label file, stopping loudly on anything malformed.

    Each line is: class_id  x_center  y_center  width  height
    with the four numbers as fractions of the image size (0..1), not pixels.
    """
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5:
            raise SystemExit(f'Expected "class cx cy w h": {path}: {line!r}')
        cls, (cx, cy, w, h) = int(v[0]), map(float, v[1:])
        if cls not in range(n_classes):
            raise SystemExit(f'Unknown class id {cls}: {path}')
        if not (0 < w <= 1 and 0 < h <= 1):
            raise SystemExit(f'Box size out of range: {path}: {line!r}')
        # box edges may not stick out of the image (tiny rounding tolerance)
        if cx - w / 2 < -0.001 or cy - h / 2 < -0.001 or cx + w / 2 > 1.001 or cy + h / 2 > 1.001:
            raise SystemExit(f'Box outside image: {path}: {line!r}')
        boxes.append(cls)
    return boxes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--splits', type=Path, default=Path('configs/splits.csv'))
    p.add_argument('--classes', type=Path, default=Path('configs/data.yaml'))
    p.add_argument('--output', type=Path, default=Path('data/dataset_v1'))
    p.add_argument('--extra-train', type=Path, action='append', default=[],
                   help='folder with images/ and labels/ (e.g. synthetic) added to train only; repeatable')
    args = p.parse_args()

    names = yaml.safe_load(args.classes.read_text(encoding='utf-8'))['names']

    # 1. Which split does each clip belong to? Whole clips only: neighbouring frames of one
    #    clip are near-copies, so splitting inside a clip would leak answers into val.
    with args.splits.open(newline='', encoding='utf-8') as f:
        split_of = {r['clip_id']: r['split'] for r in csv.DictReader(f)}
    bad = {c: s for c, s in split_of.items() if s not in ('train', 'val', 'test')}
    if bad:
        raise SystemExit(f'Every clip needs train/val/test: {bad}')

    # 2. Collect (image, label, split) for every reviewed image, checking each label file.
    work = []
    images = Counter()                       # images per split
    boxes = {s: Counter() for s in ('train', 'val', 'test')}  # boxes per split per class
    for clip_dir in sorted(d for d in args.labels.iterdir() if d.is_dir()):
        clip = clip_dir.name
        if clip not in split_of:
            raise SystemExit(f'Clip {clip} has labels but no row in {args.splits}')
        split = split_of[clip]
        for label in sorted(clip_dir.glob('*.txt')):
            image = args.frames / clip / f'{label.stem}.jpg'
            if not image.is_file():
                raise SystemExit(f'Label without image: {label}')
            boxes[split].update(read_label(label, len(names)))
            images[split] += 1
            work.append((image, label, split))

    # Extra images (synthetic) only ever go to train: val and test must stay real footage.
    extra = Counter()
    for folder in args.extra_train:
        for label in sorted((folder / 'labels').glob('*.txt')):
            image = folder / 'images' / f'{label.stem}.jpg'
            if not image.is_file():
                raise SystemExit(f'Label without image: {label}')
            boxes['train'].update(read_label(label, len(names)))
            images['train'] += 1
            extra[folder.name] += 1
            work.append((image, label, 'train'))
    if extra:
        print('extra train images:', dict(extra))

    if not images['train'] or not images['val']:
        raise SystemExit(f'Need images in both train and val: {dict(images)}')

    # 3. Copy into the folder layout YOLO expects. Never mix into an old dataset: a
    #    new revision gets a new folder, so every trained model maps to exact data.
    if args.output.exists():
        raise SystemExit(f'{args.output} already exists. Use a new --output (e.g. dataset_v2).')
    for image, label, split in work:
        for kind, src in (('images', image), ('labels', label)):
            dest = args.output / kind / split / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    # 4. data.yaml: the one file you hand to YOLO.
    config = {'path': str(args.output.resolve()), 'train': 'images/train', 'val': 'images/val'}
    if images['test']:
        config['test'] = 'images/test'
    config['names'] = names
    (args.output / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    # 5. Report: every class should appear in val, or we cannot measure it.
    print(f'{"split":6s} {"images":>6s} ' + ' '.join(f'{n[:7]:>7s}' for n in names.values()))
    for s in ('train', 'val', 'test'):
        if images[s]:
            print(f'{s:6s} {images[s]:6d} ' + ' '.join(f'{boxes[s][i]:7d}' for i in names))
    missing = [names[i] for i in names if boxes['val'][i] == 0]
    if missing:
        print(f'WARNING: no val examples of {missing}; their scores will be meaningless.')
    if not images['test']:
        print('No test split yet: record a fresh squash-court session before claiming final accuracy.')
    print(f'-> {args.output / "data.yaml"}')


if __name__ == '__main__':
    main()

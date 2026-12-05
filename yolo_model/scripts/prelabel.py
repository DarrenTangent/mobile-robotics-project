"""Model-assisted labelling: train a quick 'helper' model on what is labelled so far, let it draw
boxes on the frames still to label, and package them as CVAT batches you only need to correct.

The helper model is a labelling tool only. It is trained and checked on the same few images, so
its scores mean nothing; never report them. The real model is trained later on grouped splits.

  .\\.venv\\Scripts\\python.exe scripts/prelabel.py --batches 4

Outputs in data/cvat_upload/batches/:
  batch_01_images.zip      -> create a CVAT task from this (in the sar-detector project)
  batch_01_prelabels.zip   -> then in that task: Actions > Upload annotations >
                              "Ultralytics YOLO Detection 1.0", pick this zip
"""
import argparse
import csv
import shutil
import zipfile
from pathlib import Path

import yaml


def load_skip(path):
    if not path.is_file():
        return set()
    return {l.split('#')[0].strip() for l in path.read_text(encoding='utf-8').splitlines()} - {''}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--selected', type=Path, default=Path('reports/selected_frames.csv'))
    p.add_argument('--skip', type=Path, default=Path('reports/label_skip.txt'))
    p.add_argument('--model', default='models/yolo11s.pt')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--conf', type=float, default=0.3, help='Draw boxes the helper is at least this sure of')
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--first-batch', type=int, default=1, help='Number of the first batch written (keeps names stable on reruns)')
    p.add_argument('--work', type=Path, default=Path('data/prelabel_work'))
    p.add_argument('--out', type=Path, default=Path('data/cvat_upload/batches'))
    p.add_argument('--weights', type=Path, help='Skip training and use these helper weights')
    args = p.parse_args()

    names = yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))['names']
    skip = load_skip(args.skip)
    with args.selected.open(encoding='utf-8') as f:
        selected = [r for r in csv.DictReader(f) if r['kept'] == '1']
    done, todo = [], []
    for r in selected:
        stem = Path(r['image']).stem
        img = args.frames / r['clip_id'] / r['image']
        lab = args.labels / r['clip_id'] / f'{stem}.txt'
        if lab.is_file():
            done.append((img, lab))
        elif stem not in skip:
            todo.append(img)
    print(f'{len(done)} labelled, {len(todo)} still to label')
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f'{args.out} is not empty; delete it first.')

    from ultralytics import YOLO
    if args.weights:
        weights = args.weights
    else:
        ds = args.work / 'dataset'
        if ds.exists():
            shutil.rmtree(ds)
        for img, lab in done:
            for kind, src in (('images', img), ('labels', lab)):
                d = ds / kind / 'train'
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, d / src.name)
        (ds / 'data.yaml').write_text(yaml.safe_dump(
            {'path': str(ds.resolve()), 'train': 'images/train', 'val': 'images/train', 'names': names},
            sort_keys=False), encoding='utf-8')
        res = YOLO(args.model).train(data=str(ds / 'data.yaml'), epochs=args.epochs, imgsz=640, batch=16,
                                     device=0, workers=0, seed=0, project=str((args.work / 'runs').resolve()),
                                     name='helper', exist_ok=True, plots=False, verbose=False)
        weights = Path(res.save_dir) / 'weights' / 'best.pt'
    model = YOLO(str(weights))

    args.out.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.safe_dump({'names': names, 'path': '.', 'train': 'train.txt'}, sort_keys=False)
    per = -(-len(todo) // args.batches)
    total_boxes = 0
    for b in range(args.batches):
        chunk = todo[b * per:(b + 1) * per]
        if not chunk:
            continue
        tag = f'batch_{b + args.first_batch:02d}'
        with zipfile.ZipFile(args.out / f'{tag}_images.zip', 'w', zipfile.ZIP_STORED) as zi, \
                zipfile.ZipFile(args.out / f'{tag}_prelabels.zip', 'w', zipfile.ZIP_DEFLATED) as zl:
            zl.writestr('data.yaml', yaml_text)
            zl.writestr('train.txt', ''.join(f'data/images/train/{i.name}\n' for i in chunk))
            for i in range(0, len(chunk), 32):
                for img, r in zip(chunk[i:i + 32], model.predict([str(x) for x in chunk[i:i + 32]],
                                                                  conf=args.conf, device=0, verbose=False)):
                    zi.write(img, img.name)
                    lines = [f'{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n'
                             for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]
                    total_boxes += len(lines)
                    zl.writestr(f'labels/train/{img.stem}.txt', ''.join(lines))
        print(f'{tag}: {len(chunk)} images ({chunk[0].parent.name} .. {chunk[-1].parent.name})')
    print(f'{total_boxes} pre-drawn boxes; helper weights: {weights}; zips -> {args.out}')


if __name__ == '__main__':
    main()

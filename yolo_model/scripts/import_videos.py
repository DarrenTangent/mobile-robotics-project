"""Turn plain video clips (AVI/MP4, no depth) into frames with first-guess labels to check.

For each video:
  1. Keep 1 of every --every frames and drop near-copies of the last kept frame
     (same 64x36 grey-thumbnail test as select_frames.py).
  2. Save the frames to data/frames_all/<clip>/<clip>__f<frame>.jpg (same layout as the SVO frames).
  3. Let a trained model draw first-guess boxes. These go to data/labels_pending/<clip>/ - NOT to
     data/labels/ - because nobody has checked them yet.
  4. Write review material:
       reports/label_previews/<tag>/<clip>_NN.jpg   picture sheets with the boxes drawn
       data/cvat_upload/<tag>/<clip>_images.zip      + <clip>_prelabels.zip, to fix boxes in CVAT

After checking, either
  - the boxes are right: run with --accept <clip> to move that clip's labels into data/labels/, or
  - fix them in CVAT and bring them in with import_cvat.py as usual.
Then add the clip to configs/splits.csv and rebuild the dataset.

  python scripts/import_videos.py data/dataset_v1/new_injured_images --tag injured
  python scripts/import_videos.py --accept 20261208_142959_vid
"""
import argparse
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

COLOURS = [(80, 200, 80), (0, 140, 255), (0, 215, 255), (60, 60, 230), (255, 0, 255), (255, 160, 0)]
VIDEO_EXT = {'.avi', '.mp4', '.mov', '.mkv'}


def clip_id(video: Path) -> str:
    # yolo_20261208_142959.avi -> 20261208_142959_vid
    parts = [p for p in video.stem.split('_') if p.isdigit()]
    return '_'.join(parts) + '_vid' if parts else video.stem


def thumb(bgr):
    g = cv2.cvtColor(cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def extract(video: Path, out_dir: Path, every: int, threshold: float, max_gap: int):
    cid = clip_id(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    kept, last, since, i = [], None, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            t = thumb(frame)
            diff = 255.0 if last is None else float(np.abs(t - last).mean())
            if last is None or diff > threshold or since >= max_gap:
                path = out_dir / f'{cid}__f{i:07d}.jpg'
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                kept.append(path)
                last, since = t, 0
            else:
                since += 1
        i += 1
    cap.release()
    return cid, i, kept


def draw(img, boxes, names):
    out = img.copy()
    h, w = out.shape[:2]
    for c, x, y, bw, bh, conf in boxes:
        x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        col = COLOURS[int(c) % len(COLOURS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        cv2.putText(out, f'{names[int(c)]} {conf:.2f}', (x1, max(9, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)
    return out


def sheets(items, names, out_prefix: Path, cols=6, rows=5, tile=(320, 180)):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    per = cols * rows
    written = []
    for n in range(0, len(items), per):
        canvas = np.full((rows * (tile[1] + 14), cols * tile[0], 3), 30, np.uint8)
        for k, (path, boxes) in enumerate(items[n:n + per]):
            img = cv2.resize(draw(cv2.imread(str(path)), boxes, names), tile)
            r, c = divmod(k, cols)
            y0, x0 = r * (tile[1] + 14), c * tile[0]
            canvas[y0:y0 + tile[1], x0:x0 + tile[0]] = img
            cv2.putText(canvas, path.stem.split('__')[-1], (x0 + 3, y0 + tile[1] + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        p = Path(f'{out_prefix}_{n // per + 1:02d}.jpg')
        cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append(p)
    return written


def accept(cid, pending: Path, labels: Path):
    src, dst = pending / cid, labels / cid
    if not src.is_dir():
        raise SystemExit(f'no pending labels for {cid} in {pending}')
    if dst.exists():
        raise SystemExit(f'{dst} already exists; remove it first if you mean to replace it')
    shutil.move(str(src), str(dst))
    print(f'{cid}: {len(list(dst.glob("*.txt")))} label files -> {dst}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('videos', type=Path, nargs='?', help='A video file or a folder of videos')
    p.add_argument('--tag', default='videos', help='Name for the review/upload sub-folders')
    p.add_argument('--every', type=int, default=3, help='Look at 1 of every N frames (15 fps / 3 = 5 img/s)')
    p.add_argument('--threshold', type=float, default=6.0, help='Thumbnail difference (0-255) that counts as a new view')
    p.add_argument('--max-gap', type=int, default=10, help='Keep a frame anyway after this many skipped')
    p.add_argument('--weights', default='models/v2_synth_best.pt')
    p.add_argument('--conf', type=float, default=0.3, help='Draw boxes the model is at least this sure of')
    p.add_argument('--data', type=Path, default=Path('configs/data.yaml'))
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--pending', type=Path, default=Path('data/labels_pending'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--previews', type=Path, default=Path('reports/label_previews'))
    p.add_argument('--upload', type=Path, default=Path('data/cvat_upload'))
    p.add_argument('--accept', nargs='+', metavar='CLIP', help='Move checked pending labels into data/labels/')
    args = p.parse_args()

    if args.accept:
        for cid in args.accept:
            accept(cid, args.pending, args.labels)
        return
    if args.videos is None:
        p.error('give a video or folder, or --accept CLIP')

    vids = sorted(v for v in (args.videos.iterdir() if args.videos.is_dir() else [args.videos])
                  if v.suffix.lower() in VIDEO_EXT)
    names = yaml.safe_load(args.data.read_text())['names']
    from ultralytics import YOLO
    model = YOLO(args.weights)

    total = {}
    for v in vids:
        cid = clip_id(v)
        if (args.frames / cid).exists():
            print(f'{cid}: frames already exist, skipping (delete {args.frames / cid} to redo)')
            continue
        cid, n_src, kept = extract(v, args.frames / cid, args.every, args.threshold, args.max_gap)
        lab_dir = args.pending / cid
        lab_dir.mkdir(parents=True, exist_ok=True)
        items, counts = [], {}
        for i in range(0, len(kept), 32):
            chunk = kept[i:i + 32]
            for path, r in zip(chunk, model.predict([str(x) for x in chunk], conf=args.conf, imgsz=640,
                                                    agnostic_nms=True, verbose=False)):
                boxes = [(int(c), x, y, w, h, cf) for c, (x, y, w, h), cf in
                         zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist())]
                (lab_dir / f'{path.stem}.txt').write_text(
                    ''.join(f'{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n' for c, x, y, w, h, _ in boxes))
                items.append((path, boxes))
                for b in boxes:
                    counts[names[b[0]]] = counts.get(names[b[0]], 0) + 1
        prev = sheets(items, names, args.previews / args.tag / cid)
        up = args.upload / args.tag
        up.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(up / f'{cid}_images.zip', 'w', zipfile.ZIP_STORED) as zi, \
                zipfile.ZipFile(up / f'{cid}_prelabels.zip', 'w', zipfile.ZIP_DEFLATED) as zl:
            zl.writestr('data.yaml', yaml.safe_dump({'names': names}, sort_keys=False))
            zl.writestr('Train.txt', ''.join(f'data/images/Train/{x.name}\n' for x in kept))
            for x in kept:
                zi.write(x, x.name)
                zl.write(lab_dir / f'{x.stem}.txt', f'labels/Train/{x.stem}.txt')
        print(f'{cid}: {n_src} source frames -> {len(kept)} kept; boxes {counts}; {len(prev)} sheets')
        total[cid] = len(kept)
    print(f'done: {sum(total.values())} frames in {len(total)} clips; '
          f'labels are UNCHECKED in {args.pending}, sheets in {args.previews / args.tag}')


if __name__ == '__main__':
    main()

"""Drop near-duplicate frames before labelling, and pick a small 'seed' set to label first.

How it decides (per clip, walking frames in time order):
  1. Shrink each frame to a tiny 64x36 grayscale thumbnail (ignores noise and fine detail).
  2. Compare it with the LAST KEPT frame: mean absolute pixel difference, 0..255.
  3. If the difference is above the threshold, the scene changed enough -> keep it.
     Otherwise it is a near-copy of something we already have -> skip it.
  The first frame of every clip is always kept, and so is any frame --max-gap frames after the
  last kept one (so slow/static clips on plain walls still get sampled). Blurry frames are NOT removed on purpose:
  motion blur is what the robot really sees.

With --target N the script searches for the threshold that keeps about N frames.

Outputs
  reports/selected_frames.csv          every frame, its difference score, kept / seed flags
  data/cvat_upload/seed_<n>.zip        the seed set (label these first, all clips mixed)
  data/cvat_upload/<clip>.zip          the remaining kept frames, one zip per clip = one CVAT task

  .\\.venv\\Scripts\\python.exe scripts/select_frames.py --target 1200 --seed 150
"""
import argparse
import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np


def thumbnails(clip_dir):
    out = []
    for img in sorted(clip_dir.glob('*.jpg')):
        g = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise SystemExit(f'Cannot read {img}')
        out.append((img, cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)))
    return out


def select(thumbs, threshold, max_gap):
    kept, scores, last, gap = [], [], None, 0
    for img, t in thumbs:
        score = 255.0 if last is None else float(np.abs(t - last).mean())
        gap += 1
        keep = score >= threshold or gap >= max_gap
        if keep:
            last, gap = t, 0
        kept.append(keep)
        scores.append(score)
    return kept, scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--threshold', type=float, help='Fixed difference threshold (0-255)')
    p.add_argument('--target', type=int, default=1200, help='Aim for about this many kept frames')
    p.add_argument('--max-gap', type=int, default=6, help='Always keep a frame after this many skipped (6 = 2 s at 3 img/s)')
    p.add_argument('--seed', type=int, default=150, help='Size of the first hand-labelled set')
    p.add_argument('--upload', type=Path, default=Path('data/cvat_upload'))
    p.add_argument('--report', type=Path, default=Path('reports/selected_frames.csv'))
    args = p.parse_args()

    clips = {d.name: thumbnails(d) for d in sorted(args.frames.iterdir()) if d.is_dir()}
    total = sum(len(v) for v in clips.values())

    def run(th):
        return {c: select(t, th, args.max_gap) for c, t in clips.items()}

    if args.threshold is None:  # binary search for the threshold that keeps ~target frames
        lo, hi = 0.0, 60.0
        for _ in range(30):
            mid = (lo + hi) / 2
            n = sum(sum(k) for k, _ in run(mid).values())
            lo, hi = (mid, hi) if n > args.target else (lo, mid)
        args.threshold = round(hi, 2)
    result = run(args.threshold)

    rows = []
    for clip, (kept, scores) in result.items():
        for (img, _), k, s in zip(clips[clip], kept, scores):
            rows.append({'clip_id': clip, 'image': img.name, 'diff': round(s, 2), 'kept': int(k), 'seed': 0})
    kept_rows = [r for r in rows if r['kept']]

    # Seed: evenly spaced through the kept frames, so every clip and moment is represented.
    step = len(kept_rows) / args.seed
    for i in range(args.seed):
        kept_rows[int(i * step)]['seed'] = 1
    seeds = [r for r in kept_rows if r['seed']]

    if args.upload.exists() and any(args.upload.iterdir()):
        raise SystemExit(f'{args.upload} is not empty; delete it or choose another --upload.')
    args.upload.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.upload / f'seed_{len(seeds)}.zip', 'w', zipfile.ZIP_STORED) as z:
        for r in seeds:
            z.write(args.frames / r['clip_id'] / r['image'], r['image'])
    for clip in result:
        rest = [r for r in kept_rows if r['clip_id'] == clip and not r['seed']]
        if rest:
            with zipfile.ZipFile(args.upload / f'{clip}.zip', 'w', zipfile.ZIP_STORED) as z:
                for r in rest:
                    z.write(args.frames / clip / r['image'], r['image'])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f'threshold={args.threshold}  kept {len(kept_rows)} of {total} frames  seed={len(seeds)}')
    print(f'{"clip":32s} {"frames":>6s} {"kept":>5s} {"seed":>5s}')
    for clip, (kept, _) in result.items():
        n_seed = sum(r['seed'] for r in kept_rows if r['clip_id'] == clip)
        print(f'{clip:32s} {len(kept):6d} {sum(kept):5d} {n_seed:5d}')
    print(f'zips -> {args.upload}   report -> {args.report}')


if __name__ == '__main__':
    main()

"""Evaluate the star colour reader.

boxes  Read every labelled star box (perfect boxes from data/labels) and compare with the
       answer key configs/star_colours.csv. Also plots the ink hue of each true colour, and
       with --tune searches the reader thresholds on TRAIN clips only.
clips  Full chain on whole recordings: YOLO -> reader -> StarVoter, as the robot would run it.
       Reports per clip which colour was decided, when, and whether it is a colour that is
       really in that clip. A clip without stars must decide nothing.

  python scripts/eval_star_colour.py boxes --tune
  python scripts/eval_star_colour.py clips --every 2
"""
import argparse
import csv
import itertools
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from label_star_colours import star_boxes
from star_colour import (COLOURS, UNKNOWN, ReaderParams, StarVoter, read_star_colour,
                         read_star_in_frame, trimmed_crop)

FPS = 15.0
TRUTH = (*COLOURS, 'UNREADABLE')
READ = (*COLOURS, UNKNOWN)


def load_key(path):
    return {(r['image'], int(r['line'])): r['colour'] for r in csv.DictReader(path.open())}


def load_splits(path):
    return {r['clip_id']: r['split'] for r in csv.DictReader(path.open())}


def collect(args):
    """All labelled star crops with truth and split (crops kept untrimmed + box for re-reading)."""
    key, split = load_key(args.key), load_splits(args.splits)
    out = []
    for clip, stem, line, img, box in star_boxes(Path('data/labels'), Path('data/frames_all'), 4):
        x1, y1, x2, y2 = map(int, box)
        pad = img[max(0, y1):y2, max(0, x1):x2].copy()
        out.append({'clip': clip, 'stem': stem, 'line': line, 'split': split[clip],
                    'truth': key[(stem, line)], 'crop': pad, 'box_h': y2 - y1})
    return out


def read_all(items, p):
    for it in items:
        h, w = it['crop'].shape[:2]
        it['read'] = read_star_in_frame(it['crop'], [0, 0, w, h], p)
    return items


def score(items):
    """wrong = confident colour that differs from a readable truth (the dangerous error)."""
    readable = [i for i in items if i['truth'] in COLOURS]
    correct = sum(i['read'].colour == i['truth'] for i in readable)
    wrong = sum(i['read'].colour in COLOURS and i['read'].colour != i['truth'] for i in readable)
    guess = sum(i['read'].colour in COLOURS for i in items if i['truth'] == 'UNREADABLE')
    return {'readable': len(readable), 'correct': correct, 'wrong': wrong,
            'unknown': len(readable) - correct - wrong, 'guess_on_unreadable': guess}


def confusion(items):
    m = Counter((i['truth'], i['read'].colour) for i in items)
    lines = ['| truth \\ read | ' + ' | '.join(READ) + ' |', '|' + ' --- |' * (len(READ) + 1)]
    for t in TRUTH:
        if any(m[(t, r)] for r in READ):
            lines.append(f'| {t} | ' + ' | '.join(str(m[(t, r)]) for r in READ) + ' |')
    return '\n'.join(lines)


def hue_plot(items, p, path):
    """Histogram of ink-pixel hue per true colour (train boxes), with the current edges."""
    hists = {c: np.zeros(180) for c in COLOURS}
    for it in items:
        if it['truth'] not in COLOURS or it['split'] != 'train':
            continue
        h, w = it['crop'].shape[:2]
        hsv = cv2.cvtColor(trimmed_crop(it['crop'], [0, 0, w, h], p.trim), cv2.COLOR_BGR2HSV)
        ink = (hsv[..., 1] >= p.s_min) & (hsv[..., 2] >= p.v_min)
        hists[it['truth']] += np.bincount(hsv[..., 0][ink], minlength=180)[:180]
    W, H = 720, 300
    img = np.full((H, W, 3), 255, np.uint8)
    draw = {'RED': (40, 40, 220), 'YELLOW': (0, 190, 230), 'GREEN': (60, 160, 40), 'BLUE': (200, 80, 30)}
    for c, hist in hists.items():
        if hist.sum():
            y = hist / hist.max()
            pts = np.array([[int(x * W / 180), int(H - 30 - v * (H - 50))] for x, v in enumerate(y)])
            cv2.polylines(img, [pts], False, draw[c], 2)
    for edge in (p.red_hi, p.yellow_lo, p.yellow_hi, p.green_hi, p.blue_hi, p.red_lo):
        x = int(edge * W / 180)
        cv2.line(img, (x, 10), (x, H - 30), (120, 120, 120), 1)
        cv2.putText(img, str(edge), (x + 2, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
    cv2.putText(img, 'ink hue per true colour (train boxes, each curve scaled to its peak); grey = edges',
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def tune(items, base):
    """Grid search on TRAIN boxes. Rank: fewest wrong, fewest guesses on unreadable, most correct."""
    train = [i for i in items if i['split'] == 'train']
    grid = itertools.product([30, 40, 50, 60, 70, 90], [40, 60, 80], [0.02, 0.04, 0.06, 0.1], [0.5, 0.6, 0.7])
    best = None
    for s_min, v_min, frac, share in grid:
        p = replace(base, s_min=s_min, v_min=v_min, min_ink_frac=frac, min_share=share)
        s = score(read_all(train, p))
        rank = (s['wrong'], s['guess_on_unreadable'], -s['correct'], -s_min)   # ties -> stricter s_min
        if best is None or rank < best[0]:
            best = (rank, p, s)
    return best[1], best[2]


def cmd_boxes(args):
    out = Path('reports/star_colour')
    items = collect(args)
    p = ReaderParams()
    if args.tune:
        p, s = tune(items, p)
        print('tuned on train:', s)
        print('params:', {k: v for k, v in asdict(p).items() if getattr(ReaderParams(), k) != v} or 'defaults')
    read_all(items, p)
    hue_plot(items, p, out / 'hue_by_colour.png')
    lines = [f'# Star colour reader on labelled boxes\n', f'Params: `{asdict(p)}`\n']
    for sp in ('train', 'val'):
        sub = [i for i in items if i['split'] == sp]
        s = score(sub)
        print(sp, s)
        lines += [f'## {sp} ({len(sub)} boxes)\n', f'{s}\n', confusion(sub), '']
        mistakes = [i for i in sub if i['read'].colour in COLOURS and i['read'].colour != i['truth']]
        for i in mistakes:
            print(f"  {sp} {i['stem']} line {i['line']}: truth {i['truth']} read {i['read'].colour} "
                  f"shares {i['read'].shares}")
    (out / 'boxes_result.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'-> {out / "boxes_result.md"}, {out / "hue_by_colour.png"}')


# ---------------------------------------------------------------- full chain on clips
def inside(star, card, margin=0.1):
    """Star box centre lies inside the card box (grown by margin)."""
    sx, sy = (star[0] + star[2]) / 2, (star[1] + star[3]) / 2
    mx, my = (card[2] - card[0]) * margin, (card[3] - card[1]) * margin
    return card[0] - mx <= sx <= card[2] + mx and card[1] - my <= sy <= card[3] + my


def cmd_clips(args):
    import torch
    from types import SimpleNamespace
    from ultralytics.nn.autobackend import AutoBackend
    from detect_pipeline import detect, svo_frames

    key, split = load_key(args.key), load_splits(args.splits)
    colours_in_clip = defaultdict(set)
    for (stem, _), c in key.items():
        if c in COLOURS:
            colours_in_clip[stem.split('__')[0]].add(c)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = AutoBackend(args.weights, device=device, fp16=False, verbose=False)
    model.warmup(imgsz=(1, 3, 384, 640))
    det_args = SimpleNamespace(imgsz=[384, 640], conf=args.conf, iou=0.5)
    p = ReaderParams()

    svos = sorted(Path('standee_raw').glob('*/*.svo'))
    if args.clips:
        svos = [s for s in svos if s.stem in args.clips.split(',')]
    out = Path('reports/star_colour')
    log = (out / 'clips_readings.jsonl').open('w', encoding='utf-8')
    rows = []
    for svo in svos:
        t0 = time.time()
        voters = {'all stars': StarVoter(), 'on a card': StarVoter()}
        reads = {k: Counter() for k in voters}
        n = 0
        for stem, bgr, _, _ in svo_frames(svo, args.every, False, 'ULTRA'):
            n += 1
            t = int(stem.rsplit('__f', 1)[1]) / FPS
            dets, _ = detect(model, model.names, bgr, det_args, {})
            cards = [d.box for d in dets if d.cls_id <= 3]
            for d in (d for d in dets if d.cls_name == 'star'):
                r = read_star_in_frame(bgr, d.box, p)
                on_card = any(inside(d.box, c) for c in cards)
                log.write(json.dumps({'frame': stem, 'conf': d.conf, 'colour': r.colour,
                                      'share': r.confidence, 'on_card': on_card}) + '\n')
                for k, v in voters.items():
                    if k == 'all stars' or on_card:
                        reads[k][r.colour] += 1
                        v.add(r.colour, t)
        truth = colours_in_clip.get(svo.stem, set())
        for k, v in voters.items():
            ok = ('-' if v.decided is None and not truth else
                  'missed' if v.decided is None else
                  'correct' if v.decided in truth else 'WRONG')
            rows.append({'clip': svo.stem, 'split': split.get(svo.stem, 'not labelled'), 'filter': k,
                         'stars_in_clip': '/'.join(sorted(truth)) or 'none', 'decided': v.decided or '',
                         'at_s': round(v.decided_at, 1) if v.decided_at is not None else '',
                         'result': ok, 'conflicts': v.conflicts,
                         'reads': ' '.join(f'{c}:{n}' for c, n in reads[k].most_common())})
        print(f"{svo.stem}: {n} frames, {time.time() - t0:.0f}s | " +
              ' | '.join(f"{r['filter']}: {r['decided'] or '-'} {r['result']}" for r in rows[-2:]))
    log.close()
    with (out / 'clips_result.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ('all stars', 'on a card'):
        print(k, Counter(r['result'] for r in rows if r['filter'] == k))
    print(f'-> {out / "clips_result.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--key', type=Path, default=Path('configs/star_colours.csv'))
    p.add_argument('--splits', type=Path, default=Path('configs/splits.csv'))
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('boxes')
    b.add_argument('--tune', action='store_true', help='search thresholds on train clips only')
    c = sub.add_parser('clips')
    c.add_argument('--weights', default='models/v1_real_best.pt')
    c.add_argument('--conf', type=float, default=0.25)
    c.add_argument('--every', type=int, default=2, help='process every Nth SVO frame (15 fps)')
    c.add_argument('--clips', default='', help='comma-separated clip ids (default: all recordings)')
    args = p.parse_args()
    {'boxes': cmd_boxes, 'clips': cmd_clips}[args.cmd](args)


if __name__ == '__main__':
    main()

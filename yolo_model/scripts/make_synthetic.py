"""Make synthetic training images: real card artwork pasted onto real arena frames.

Why: the recordings only show some of the 15 card designs (e.g. 2 of the 4 THREAT designs never
appear), so the detector has never seen them. Synthetic images add every design, with labels
that come for free from the geometry.

For each image:
  1. background = a reviewed TRAIN frame (never val/test), its real labels kept; new cards never overlap a labelled box
  2. pick a card design (designs missing from the footage are weighted up)
  3. card size and position sampled from the real labelled cards, so it sits where cards sit
  4. turn it away from the camera (0..65 deg: narrower, far edge shorter), lean it a little
  5. make it look filmed: contrast/brightness matched to the background, colour cast,
     blur or motion blur, noise; JPEG recompression of the whole image at the end
  6. labels: card box from the warped corners, star box from the warped star pixels

Output (git-ignored): data/synthetic_v1/images/*.jpg, labels/*.txt, manifest.csv
and reports/synthetic_v1_preview.jpg (a sample with boxes drawn, to check by eye).

  python scripts/make_synthetic.py --n 1000 --out data/synthetic_v1
  # check set on VAL backgrounds, never trained on (measures unseen designs, optimistic):
  python scripts/make_synthetic.py --n 300 --out data/synthetic_check --background-split val --seed 1
"""
import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

CARD_H = 900        # working resolution of the artwork (portrait height in pixels)

# Weight of each design when picking a card: designs never filmed get the most.
WEIGHTS = {'Threat 4': 3.0, 'Threat': 3.0, 'Injured 2': 2.0, 'Injured': 2.0, 'Threat 2': 1.0, 'Threat 3': 1.0,
           'Hostage': 1.0, 'Hostage 2': 1.0, 'Hostage 3': 1.0, 'Hostage 4': 1.0}
SAFE_WEIGHT = 0.6   # each of the 5 Normal Survivor variants (SAFE is already the commonest class)
UPRIGHT_ALREADY = {'Threat 4'}   # every other original is stored rotated 90 degrees


def design_of(path):
    """'A3 - Normal Survivor (RED Star).jpg' -> ('Normal Survivor', 'SAFE', 'RED')."""
    name = re.sub(r'^A3 - ', '', path.stem)
    star = re.search(r'\((\w+) Star\)', name)
    base = re.sub(r'\s*\(.*\)', '', name).strip()
    cls = ('SAFE' if base.startswith('Normal Survivor') else
           'INJURED' if base.startswith('Injured') else
           'HOSTAGE' if base.startswith('Hostage') else
           'THREAT' if base.startswith('Threat') else None)
    if cls is None:
        raise SystemExit(f'Cannot tell the class of {path.name}')
    return base, cls, star.group(1).upper() if star else None


def load_card(path, base):
    img = cv2.imread(str(path))
    if base not in UPRIGHT_ALREADY:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    s = CARD_H / max(img.shape[:2])
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def star_mask(card):
    """The star sits in the top-right corner of the Normal Survivor card: saturated, bright pixels
    there, grown a little to include its black outline."""
    h, w = card.shape[:2]
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 120) & (hsv[..., 2] > 150)).astype(np.uint8)
    m[int(0.35 * h):, :] = 0
    m[:, :int(0.5 * w)] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise SystemExit('Star not found on a star card')
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cv2.dilate((lab == biggest).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))


def real_card_stats(labels_dir, splits, img_h=720):
    """Heights and bottom edges (pixels) of real target-card boxes in train clips."""
    hs, bottoms = [], []
    for f in labels_dir.glob('*/*.txt'):
        if splits.get(f.parent.name) != 'train':
            continue
        for line in f.read_text().splitlines():
            v = line.split()
            if v and int(v[0]) <= 3:
                cy, h = float(v[2]), float(v[4])
                hs.append(h * img_h)
                bottoms.append((cy + h / 2) * img_h)
    return np.array(hs), np.array(bottoms)


def destination_quad(rng, w_card, h_card, aspect, x_left, y_bottom):
    """Corners (tl, tr, br, bl) of the card after turning it by a yaw angle and leaning it.

    The near vertical edge keeps the full height; the far edge is shorter and centred on the
    same middle line, which is roughly what perspective does to a card standing on the floor."""
    yaw = np.radians(rng.uniform(0, 65)) * rng.choice([-1, 1])
    w = h_card * aspect * np.cos(yaw) * rng.uniform(0.95, 1.05)
    shrink = 1 - 0.30 * abs(np.sin(yaw)) * rng.uniform(0.5, 1.0)
    d = h_card * (1 - shrink) / 2               # how much the far edge loses at top and bottom
    lean = h_card * np.tan(np.radians(rng.uniform(-6, 6)))
    if yaw > 0:   # right edge is the far one
        tl, bl = (x_left + lean, y_bottom - h_card), (x_left, y_bottom)
        tr, br = (x_left + w + lean * shrink, y_bottom - h_card + d), (x_left + w, y_bottom - d)
    else:         # left edge is the far one
        tl, bl = (x_left + lean * shrink, y_bottom - h_card + d), (x_left, y_bottom - d)
        tr, br = (x_left + w + lean, y_bottom - h_card), (x_left + w, y_bottom)
    return np.float32([tl, tr, br, bl])


def motion_kernel(rng, length):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(-25, 25), 1)
    k = cv2.warpAffine(k, rot, (length, length))
    return k / max(k.sum(), 1e-6)


def look_filmed(rng, card, bg_patch):
    """Make clean artwork look like a printed card filmed under the arena lights."""
    c = card.astype(np.float32)
    c = c * rng.uniform(0.55, 0.95) + rng.uniform(5, 45)                  # less contrast, lifted blacks
    grey = c.mean(axis=2, keepdims=True)
    c = c * (1 - rng.uniform(0, 0.35)) + grey * rng.uniform(0, 0.35)      # duller colours
    tint = bg_patch.reshape(-1, 3).mean(0) + 1
    c *= (tint / tint.mean()) ** rng.uniform(0.2, 0.7)                    # take on the room's colour cast
    c *= rng.uniform(0.75, 1.1) * (bg_patch.mean() + 40) / (c.mean() + 1)  # match brightness roughly
    return np.clip(c, 0, 255)


def paste(rng, bg, card, mask_star, quad, blur_sigma, motion):
    """Warp card (and star mask) into bg along quad; returns new image, card box, star box."""
    H, W = bg.shape[:2]
    h, w = card.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, quad)
    x0, y0 = np.floor(quad.min(0)).astype(int)
    x1, y1 = np.ceil(quad.max(0)).astype(int)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if xb - xa < 4 or yb - ya < 8:
        return None
    patch = bg[ya:yb, xa:xb].astype(np.float32)
    layer = look_filmed(rng, card, patch)
    alpha = np.ones((h, w), np.float32)
    T = np.array([[1, 0, -xa], [0, 1, -ya], [0, 0, 1]], np.float32) @ M
    size = (xb - xa, yb - ya)
    layer = cv2.warpPerspective(layer, T, size, flags=cv2.INTER_AREA)
    alpha = cv2.warpPerspective(alpha, T, size, flags=cv2.INTER_LINEAR)
    star = cv2.warpPerspective(mask_star, T, size, flags=cv2.INTER_NEAREST) if mask_star is not None else None
    # blur colour and alpha together so edges smear like the real camera's
    pre = layer * alpha[..., None]
    if motion > 2:
        k = motion_kernel(rng, motion)
        pre, alpha = cv2.filter2D(pre, -1, k), cv2.filter2D(alpha, -1, k)
    if blur_sigma > 0.3:
        pre = cv2.GaussianBlur(pre, (0, 0), blur_sigma)
        alpha = cv2.GaussianBlur(alpha, (0, 0), blur_sigma)
    pre += rng.normal(0, rng.uniform(1, 5), pre.shape) * alpha[..., None]
    out = bg.copy()
    a = np.clip(alpha, 0, 1)[..., None]
    out[ya:yb, xa:xb] = np.clip(pre + patch * (1 - a), 0, 255).astype(np.uint8)
    card_box = (xa, ya, xb, yb)
    star_box = None
    if star is not None and star.any():
        ys, xs = np.nonzero(star)
        star_box = (xa + xs.min(), ya + ys.min(), xa + xs.max() + 1, ya + ys.max() + 1)
    return out, card_box, star_box


def overlap_frac(a, b):
    """Fraction of box b covered by box a (both x1, y1, x2, y2)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)


def yolo_line(cls, box, W, H):
    x1, y1, x2, y2 = box
    return f'{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cards', type=Path, default=Path('data/target_images/target_images_originals'))
    p.add_argument('--labels', type=Path, default=Path('data/labels'))
    p.add_argument('--frames', type=Path, default=Path('data/frames_all'))
    p.add_argument('--splits', type=Path, default=Path('configs/splits.csv'))
    p.add_argument('--classes', type=Path, default=Path('configs/data.yaml'))
    p.add_argument('--out', type=Path, default=Path('data/synthetic_v1'))
    p.add_argument('--n', type=int, default=1000, help='number of images')
    p.add_argument('--court-share', type=float, default=0.67, help='share of squash-court backgrounds')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--background-split', default='train', choices=['train', 'val'],
                   help='val ONLY for a check set that is never trained on')
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; use a new --out so every dataset maps to exact data.')
    rng, prng = np.random.default_rng(args.seed), random.Random(args.seed)

    names = yaml.safe_load(args.classes.read_text())['names']
    cid = {v: k for k, v in names.items()}
    splits = {r['clip_id']: r['split'] for r in csv.DictReader(args.splits.open())}

    # cards
    cards = []
    for f in sorted(args.cards.glob('*.jpg')):
        base, cls, star = design_of(f)
        img = load_card(f, base)
        cards.append({'file': f.name, 'design': base, 'cls': cls, 'star': star, 'img': img,
                      'mask': star_mask(img) if star else None,
                      'weight': SAFE_WEIGHT if cls == 'SAFE' else WEIGHTS[base]})
    weights = np.array([c['weight'] for c in cards])
    weights /= weights.sum()

    # backgrounds: reviewed TRAIN frames only
    court, other = [], []
    for f in sorted(args.labels.glob('*/*.txt')):
        if splits.get(f.parent.name) == args.background_split:
            (court if f.parent.name.startswith('20261202_1554') else other).append(f)
    hs, bottoms = real_card_stats(args.labels, splits)
    print(f'{len(cards)} card designs, backgrounds: {len(court)} court + {len(other)} other train frames, '
          f'{len(hs)} real card boxes for size/position')

    (args.out / 'images').mkdir(parents=True)
    (args.out / 'labels').mkdir()
    manifest, preview = [], []
    made = 0
    while made < args.n:
        lab = prng.choice(court if (rng.random() < args.court_share or not other) else other)
        bg = cv2.imread(str(args.frames / lab.parent.name / f'{lab.stem}.jpg'))
        H, W = bg.shape[:2]
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        boxes = []
        for l in lines:
            _, cx, cy, w, h = map(float, l.split())
            boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        img, used = bg, []
        for _ in range(int(rng.choice([1, 1, 2, 2, 3]))):
            card = cards[rng.choice(len(cards), p=weights)]
            for _try in range(20):
                k = rng.integers(len(hs))
                h_card = float(np.clip(hs[k] * rng.uniform(0.8, 1.25), 30, 0.95 * H))
                y_bottom = float(np.clip(bottoms[k] + rng.normal(0, 15), h_card * 0.6, H * 1.05))
                aspect = card['img'].shape[1] / card['img'].shape[0]
                x_left = rng.uniform(-0.3 * h_card * aspect, W - 0.7 * h_card * aspect)
                quad = destination_quad(rng, card['img'].shape[1], h_card, aspect, x_left, y_bottom)
                qb = (*quad.min(0), *quad.max(0))
                # never cover part of a labelled box, nor sit on top of one (e.g. a card on a card)
                if all(overlap_frac(qb, b) < 0.1 and overlap_frac(b, qb) < 0.1 for b in boxes):
                    break
            else:
                continue
            motion = int(rng.choice([0, 0, 0, 5, 9, 15, 25]) * min(1.0, h_card / 150))
            blur = float(rng.uniform(0, 1.6))
            res = paste(rng, img, card['img'], card['mask'], quad, blur, motion)
            if res is None:
                continue
            img, card_box, star_box = res
            full = (qb[2] - qb[0]) * (qb[3] - qb[1])
            vis = (card_box[2] - card_box[0]) * (card_box[3] - card_box[1])
            if vis < 0.45 * full:            # mostly outside the frame: drop it entirely from labels
                continue
            lines.append(yolo_line(cid[card['cls']], card_box, W, H))
            boxes.append(card_box)
            if star_box is not None and star_box[3] - star_box[1] >= 6:
                lines.append(yolo_line(cid['star'], star_box, W, H))
            used.append(f"{card['design']}{' ' + card['star'] if card['star'] else ''} h{int(h_card)} m{motion}")
        if not used:
            continue
        name = f'syn_{made:05d}'
        q = int(rng.uniform(65, 95))
        cv2.imwrite(str(args.out / 'images' / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        (args.out / 'labels' / f'{name}.txt').write_text('\n'.join(lines) + '\n')
        manifest.append({'image': name, 'background': lab.stem, 'cards': '; '.join(used), 'jpeg_q': q})
        if len(preview) < 24:
            vis_img = img.copy()
            for l in lines:
                c, cx, cy, w, h = l.split()
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                col = (255, 0, 255) if int(c) == cid['star'] else (0, 255, 0)
                cv2.rectangle(vis_img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), col, 2)
                cv2.putText(vis_img, names[int(c)], (int(cx - w / 2), int(cy - h / 2) - 3), 0, 0.6, col, 2)
            preview.append(cv2.resize(vis_img, (426, 240)))
        made += 1

    with (args.out / 'manifest.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    grid = np.vstack([np.hstack(preview[i:i + 4]) for i in range(0, len(preview) - len(preview) % 4, 4)])
    Path('reports').mkdir(exist_ok=True)
    cv2.imwrite(f'reports/{args.out.name}_preview.jpg', grid)
    counts = {}
    for row in manifest:
        for c in row['cards'].split('; '):
            d = c.rsplit(' h', 1)[0]
            counts[d] = counts.get(d, 0) + 1
    print(f'{made} images -> {args.out}; cards pasted per design:', dict(sorted(counts.items())))
    print(f'preview: reports/{args.out.name}_preview.jpg')


if __name__ == '__main__':
    main()

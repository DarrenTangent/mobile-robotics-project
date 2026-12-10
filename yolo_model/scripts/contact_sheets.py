"""Build one review sheet per exported clip; requires Pillow."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, default=Path('data/frames'))
    parser.add_argument('--output', type=Path, default=Path('reports/contact_sheets'))
    parser.add_argument('--samples', type=int, default=12)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    from PIL import Image, ImageDraw, ImageOps
    args.output.mkdir(parents=True, exist_ok=True)
    for clip in sorted(args.frames.iterdir()):
        if not clip.is_dir():
            continue
        frames = sorted(clip.glob('*.jpg'))
        if not frames:
            continue
        n = min(len(frames), args.samples)
        chosen = [frames[round(i * (len(frames) - 1) / max(n - 1, 1))] for i in range(n)]
        sheet = Image.new('RGB', (960, 45 + ((n + 2) // 3) * 210), '#edf2f7')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), clip.name, fill='black')
        for i, frame in enumerate(chosen):
            x, y = (i % 3) * 320, 45 + (i // 3) * 210
            with Image.open(frame) as img:
                sheet.paste(ImageOps.contain(img.convert('RGB'), (312, 176)), (x + 4, y))
            draw.text((x + 4, y + 180), frame.stem[-35:], fill='black')
        sheet.save(args.output / f'{clip.name}.jpg')
        print(clip.name)


if __name__ == '__main__':
    main()

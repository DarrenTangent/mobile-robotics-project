"""Export every SVO under standee_raw/ to JPG frames (resumable batch wrapper around export_svo).

Each clip is copied to a temporary local folder first (ZED may try to "repair" the file it opens,
so it never touches the original). Clips whose output folder already exists are skipped, so you
can stop and re-run safely. Writes reports/export_all.csv with per-clip metadata.

  .\\.venv\\Scripts\\python.exe scripts/export_all.py --every 5
"""
import argparse
import csv
import shutil
import tempfile
from pathlib import Path

from export_svo import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('standee_raw'))
    p.add_argument('--output', type=Path, default=Path('data/frames_all'))
    p.add_argument('--every', type=int, default=5, help='Keep 1 of every N source frames (15 fps / 5 = 3 img/s)')
    p.add_argument('--report', type=Path, default=Path('reports/export_all.csv'))
    args = p.parse_args()
    svos = sorted(x for x in args.root.rglob('*') if x.suffix.lower() in ('.svo', '.svo2'))
    rows = []
    for i, svo in enumerate(svos, 1):
        out = args.output / svo.stem
        status = 'skipped (exists)'
        if not out.exists():
            ns = argparse.Namespace(svo=svo, output=args.output, every=args.every, limit=0)
            try:
                with tempfile.TemporaryDirectory(prefix='zed_export_') as staging:
                    staged = Path(staging) / svo.name
                    shutil.copyfile(svo, staged)
                    export(ns, staged)
                status = 'exported'
            except (Exception, SystemExit) as exc:  # keep going; report the failure
                status = f'FAILED: {exc}'
                if out.exists() and not any(out.glob('*.jpg')):
                    shutil.rmtree(out)
        n = len(list(out.glob('*.jpg'))) if out.exists() else 0
        print(f'[{i}/{len(svos)}] {svo.as_posix()}: {status}, {n} images', flush=True)
        rows.append({'clip_id': svo.stem, 'session': svo.parent.name, 'svo': svo.as_posix(),
                     'every': args.every, 'images': n, 'status': status})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f'Total images: {sum(r["images"] for r in rows)}; report -> {args.report}')


if __name__ == '__main__':
    main()

"""List metadata only: never open or hydrate the original SVO recordings."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('standee_raw'))
    parser.add_argument('--output', type=Path, default=Path('reports/recordings.csv'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.root.rglob('*') if p.suffix.lower() in ('.svo', '.svo2'))
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['clip_id', 'run_id_provisional', 'relative_path', 'bytes', 'windows_attributes', 'coverage_status'])
        for p in files:
            stat = p.stat()
            writer.writerow([p.stem, p.parent.name, p.as_posix(), stat.st_size, getattr(stat, 'st_file_attributes', ''), 'UNREVIEWED'])
    print(f'{len(files)} recordings -> {args.output}')


if __name__ == '__main__':
    main()

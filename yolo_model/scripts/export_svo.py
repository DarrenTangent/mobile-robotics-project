"""Export sampled rectified left images, preserving frame/timestamp provenance."""
import argparse
import csv
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('svo', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/frames'))
    parser.add_argument('--every', type=int, default=30, help='Sample interval in source frames')
    parser.add_argument('--limit', type=int, default=0, help='0 exports all samples')
    args = parser.parse_args()
    if args.every < 1 or args.limit < 0:
        parser.error('--every must be positive; --limit must be nonnegative')
    if (args.output / args.svo.stem).exists():
        parser.error('Clip output already exists; choose a fresh --output.')
    # ZED may auto-repair an SVO on open. Never give it the source recording.
    try:
        with tempfile.TemporaryDirectory(prefix='zed_export_') as staging:
            staged = Path(staging) / args.svo.name
            shutil.copyfile(args.svo, staged)
            export(args, staged)
    except OSError as exc:
        raise SystemExit(f'File access failed: {exc}. Make the recording fully local in OneDrive first.') from exc


def export(args, staged):
    import cv2
    import pyzed.sl as sl
    init = sl.InitParameters()
    init.set_from_svo_file(str(staged))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    camera = sl.Camera()
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        camera.close()
        raise SystemExit(f'Cannot open SVO: {status}. Check local OneDrive availability and ZED Studio playback.')
    out = args.output / args.svo.stem
    try:
        out.mkdir(parents=True, exist_ok=False)
        image = sl.Mat()
        count = 0
        with (out / 'frames.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['image', 'source_svo', 'frame_index', 'timestamp_ns'])
            for frame in range(0, camera.get_svo_number_of_frames(), args.every):
                camera.set_svo_position(frame)
                status = camera.grab()
                if status != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f'Frame {frame}: {status}')
                camera.retrieve_image(image, sl.VIEW.LEFT)
                name = f'{args.svo.stem}__f{frame:07d}.jpg'
                bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
                if not cv2.imwrite(str(out / name), bgr):
                    raise OSError(f'Cannot write {out / name}')
                writer.writerow([name, str(args.svo.resolve()), frame, camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()])
                count += 1
                if args.limit and count >= args.limit:
                    break
        print(f'Exported {count} images to {out}')
    finally:
        camera.close()


if __name__ == '__main__':
    main()

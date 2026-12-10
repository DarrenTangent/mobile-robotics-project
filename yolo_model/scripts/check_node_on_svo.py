"""Run the ROS node's own code (yolo_perception: detector + core) on recorded SVO clips, without ROS.

Same detector, depth-in-box, class thresholds and star voter as the node on the car. There is no
localisation in a recording, so positions are given in a ROBOT frame instead of `map`: the camera
is placed at the origin looking along +x (x forward, y left, metres). Floor sheets are reported as
Localisation's landmark range and bearing (positive to the left) from that point. Use it to check distances
and the exit decision on real ZED depth before testing on the car.

  python scripts/check_node_on_svo.py --clips 20261202_1554_c028,20261202_1554_c031 --every 2
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'yolo_perception'))
from detect_pipeline import svo_frames  # noqa: E402
from yolo_perception.core import TARGET_CLASS, CoreParams, PerceptionCore, parse_class_conf  # noqa: E402
from yolo_perception.detector import YoloDetector  # noqa: E402

FPS = 15
# Camera optical frame (x right, y down, z forward) -> robot frame (x forward, y left, z up), camera at origin.
T_ROBOT_CAM = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
NAME_OF = {v: k for k, v in TARGET_CLASS.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', default='models/v2_synth_best.pt')
    p.add_argument('--clips', required=True, help='comma-separated clip ids in standee_raw/*/')
    p.add_argument('--every', type=int, default=2)
    p.add_argument('--class-conf', default='THREAT=0.6')
    p.add_argument('--max-range', type=float, default=3.0, help='cards and sheets farther than this are dropped')
    args = p.parse_args()

    detector = YoloDetector(args.weights)
    svos = {s.stem: s for s in Path('standee_raw').glob('*/*.svo')}
    for clip in args.clips.split(','):
        core = PerceptionCore(CoreParams(class_conf=parse_class_conf(args.class_conf), max_range_m=args.max_range,
                                         sheet_max_range_m=args.max_range))
        n, ms, decided_at = 0, 0.0, None
        ranges, dropped, positions, sheets = defaultdict(list), Counter(), defaultdict(list), defaultdict(list)
        for stem, bgr, depth, intr in svo_frames(svos[clip], args.every, True, 'ULTRA'):
            fx, fy, cx, cy = intr
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            t = int(stem.rsplit('__f', 1)[1]) / FPS
            t0 = time.perf_counter()
            res = core.process(t, bgr, detector(bgr), depth, K, T_ROBOT_CAM, T_ROBOT_CAM, T_ROBOT_CAM)
            ms += (time.perf_counter() - t0) * 1000
            n += 1
            dropped.update(res.dropped)
            for s in res.standees:
                ranges[NAME_OF.get(s.target_class, 'UNKNOWN')].append(s.range_m)
                positions[NAME_OF.get(s.target_class, 'UNKNOWN')].append((s.x, s.y))
            for sh in res.sheets:
                sheets[sh.colour].append((sh.landmark_range, np.degrees(sh.landmark_bearing)))
            if res.exit_colour:
                decided_at = t
        print(f'== {clip}: {n} frames, {ms / max(n, 1):.0f} ms per frame (detector + core)')
        print(f'   exit: {core.exit_colour or "undecided"}' + (f' at {decided_at:.1f} s' if decided_at is not None else ''))
        for name, r in sorted(ranges.items()):
            xy = np.array(positions[name])
            print(f'   {name:8s} {len(r):4d} published | range m: min {min(r):.2f} median {np.median(r):.2f} '
                  f'max {max(r):.2f} | robot-frame median x {np.median(xy[:, 0]):.2f} y {np.median(xy[:, 1]):.2f}')
        for colour, rb in sorted(sheets.items()):
            rb = np.array(rb)
            print(f'   sheet {colour:6s} {len(rb):4d} frames | landmark range m: min {rb[:, 0].min():.2f} '
                  f'median {np.median(rb[:, 0]):.2f} max {rb[:, 0].max():.2f} | bearing deg median {np.median(rb[:, 1]):+.0f}')
        print(f'   not published: {dict(dropped) or "none"}')


if __name__ == '__main__':
    main()

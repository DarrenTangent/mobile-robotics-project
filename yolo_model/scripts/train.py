"""Fine-tune YOLO11s on our dataset.

"Fine-tune" = start from weights already trained on COCO (80 everyday object classes), so the
network already knows edges, shapes and textures; we only teach it our 6 classes.

  .\\.venv\\Scripts\\python.exe scripts/train.py --data data/dataset_v1/data.yaml --name v1_real
"""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='data/dataset_v1/data.yaml')
    p.add_argument('--model', default='models/yolo11s.pt', help='Starting weights (COCO-pretrained)')
    p.add_argument('--name', default='v1_real', help='Run folder: runs/train/<name>')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=640)
    args = p.parse_args()
    if not Path(args.data).is_file():
        p.error(f'{args.data} not found; run scripts/prepare_dataset.py first.')

    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; run scripts/check_environment.py first.')

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        # --- how long and how big -------------------------------------------------------
        epochs=args.epochs,   # one epoch = the model sees every training image once
        patience=30,          # stop early if val mAP hasn't improved for 30 epochs
        imgsz=args.imgsz,     # images are letterboxed to 640x640 (1280x720 -> 640x360 + grey bars)
        batch=args.batch,     # images per gradient step; lower to 8 if GPU runs out of memory
        # --- augmentation: random changes each time an image is shown, so the model can't
        #     memorise exact pixels. Values shown are the Ultralytics defaults, written out.
        hsv_h=0.015,          # small hue shift. Safe: star/floor_square are colour-agnostic classes;
                              # the colour itself is read later by a separate HSV step
        hsv_s=0.7,            # saturation change (washed-out vs vivid)
        hsv_v=0.4,            # brightness change (dim vs bright lighting)
        translate=0.1,        # shift image up to 10%
        scale=0.5,            # zoom 50%..150%: simulates cards near and far
        fliplr=0.5,           # mirror half the time; a mirrored card is still the same class
        mosaic=1.0,           # stitch 4 images into one: more objects, more small objects per image
        close_mosaic=10,      # turn mosaic off for the last 10 epochs to finish on realistic images
        # --- bookkeeping ------------------------------------------------------------------
        device=0,             # GPU 0 (the RTX 3070)
        workers=0,            # Windows: load data in the main process (avoids multiprocessing issues)
        seed=42,              # same seed -> repeatable run
        project=str(Path('runs/train').resolve()),
        name=args.name,
        exist_ok=False,       # never overwrite an earlier run
        plots=True,           # save loss curves, confusion matrix, sample predictions
    )


if __name__ == '__main__':
    main()

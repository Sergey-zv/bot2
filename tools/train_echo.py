"""Fine-tune YOLOv8n to see the black-mouse 'Эхо высокого утёса' prompt.

Starts from the bundled death-banner detector (same YOLOv8n topology) and
replaces its labels with the echo-prompt dataset.  Run from project root:

    .venv\\Scripts\\python.exe tools\\train_echo.py --epochs 20 --imgsz 640 --batch 8

The best checkpoint is copied to model/echo_prompt.pt only when --promote is
given, so a training experiment cannot silently replace a working model.
"""
from pathlib import Path
import argparse
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--name', default='echo_detector')
    ap.add_argument('--init', default=str(ROOT / 'model' / 'death_msg.pt'))
    ap.add_argument('--data', default=str(ROOT / 'dataset' / 'echo_prompt' / 'data.yaml'))
    ap.add_argument('--freeze', type=int, default=0, help='freeze first N backbone layers')
    ap.add_argument('--promote', action='store_true', help='copy best.pt to model/echo_prompt.pt')
    ap.add_argument('--patience', type=int, default=8)
    args = ap.parse_args()

    from ultralytics import YOLO

    init = Path(args.init)
    if not init.exists():
        raise SystemExit(f'Initial weights not found: {init}')
    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f'Dataset not found: {data}')

    model = YOLO(str(init))
    t0 = time.time()
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=0,
        project=str(ROOT / 'runs'),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        plots=True,
        verbose=True,
        freeze=args.freeze if args.freeze > 0 else None,
        # The prompt contains Cyrillic text and must not be mirrored:
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        mosaic=0.0,
        translate=0.06,
        scale=0.15,
        hsv_h=0.015,
        hsv_s=0.25,
        hsv_v=0.30,
        cache=False,
    )
    print(f'Training finished in {time.time() - t0:.0f}s')
    best = ROOT / 'runs' / args.name / 'weights' / 'best.pt'
    if not best.exists():
        raise SystemExit(f'best.pt not found at {best}')
    if args.promote:
        shutil.copy2(best, ROOT / 'model' / 'echo_prompt.pt')
        print('Promoted', best, '->', ROOT / 'model' / 'echo_prompt.pt')
    else:
        print('Best weights:', best, '(use --promote to install as model/echo_prompt.pt)')


if __name__ == '__main__':
    main()

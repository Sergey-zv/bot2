from pathlib import Path
import time

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
model = YOLO(str(ROOT / 'model' / 'gate.pt'))   # yolov8n backbone (старый gate, голова переучится)
t0 = time.time()
model.train(
    data=str(ROOT / 'dataset' / 'exit_vision' / 'data.yaml'),
    epochs=30, imgsz=480, batch=16, device='cpu', workers=0,
    project=str(ROOT / 'runs'), name='exit_detector1', exist_ok=True,
    patience=20, plots=False, verbose=True,
    mosaic=0.0, fliplr=0.0, flipud=0.0, degrees=0.0, translate=0.0, scale=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, cache=False,
)
print('TRAIN_DONE', time.time() - t0)

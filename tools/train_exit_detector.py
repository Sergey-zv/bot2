"""Обучение YOLOv8n exit/entrance на dataset/exit_vision6 (GPU).

Запуск (нужен CUDA-torch — он в anaconda Python 3.13):
    $env:KMP_DUPLICATE_LIB_OK='TRUE'
    & 'C:\\Users\\Andromeda\\anaconda3\\python.exe' tools\\train_exit_detector.py

База — runs/exit_detector9_gpu/weights/best.pt (тот же базовый чекпойнт, что в v5).
imgsz=640, 50 эпох, batch 16, device=0. Оффлайн-аугментации уже в датасете →
онлайн-аугментация выключена. v6 = v5 + исправленный класс S3 + manual3(6)
+ 18 entrance из s3 (G1/G2) в train; G0(11) в val.
"""
from pathlib import Path
import time

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs' / 'exit_detector9_gpu' / 'weights' / 'best.pt'
DATA = ROOT / 'dataset' / 'exit_vision6' / 'data.yaml'

model = YOLO(str(BASE))
t0 = time.time()
model.train(
    data=str(DATA),
    epochs=50, imgsz=640, batch=16, device=0, workers=0,
    project=str(ROOT / 'runs'), name='exit_detector11_gpu', exist_ok=False,
    patience=50, plots=True, verbose=True,
    mosaic=0.0, fliplr=0.0, flipud=0.0, degrees=0.0, translate=0.0, scale=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, cache=False,
)
print('TRAIN_DONE', time.time() - t0)

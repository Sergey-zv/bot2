from pathlib import Path
import time
ROOT=Path('.').resolve()
from ultralytics import YOLO
model=YOLO(str(ROOT/'model'/'gate.pt'))
t0=time.time()
model.train(data=str(ROOT/'dataset'/'gate_vision3'/'data.yaml'),epochs=18,imgsz=480,batch=16,device='cpu',workers=0,project=str(ROOT/'runs'),name='gate_detector6',exist_ok=True,patience=12,plots=True,verbose=True,freeze=10,lr0=0.0007,mosaic=0.0,fliplr=0.0,flipud=0.0,degrees=4.0,translate=0.08,scale=0.3,hsv_h=0.015,hsv_s=0.25,hsv_v=0.3,cache=False)
print('TRAIN_DONE',time.time()-t0)

from pathlib import Path
import time
ROOT=Path('.').resolve()
from ultralytics import YOLO
model=YOLO(str(ROOT/'runs'/'gate_detector'/'weights'/'best.pt'))
t0=time.time()
model.train(data=str(ROOT/'dataset'/'gate_vision'/'data.yaml'),epochs=100,imgsz=480,batch=8,device='cpu',workers=0,project=str(ROOT/'runs'),name='gate_detector2',exist_ok=True,patience=50,plots=True,verbose=True,freeze=0,mosaic=0.0,fliplr=0.0,flipud=0.0,degrees=4.0,translate=0.12,scale=0.45,hsv_h=0.02,hsv_s=0.25,hsv_v=0.35,cache=False)
print('TRAIN_DONE',time.time()-t0)

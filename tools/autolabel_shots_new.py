"""Авторазметка shots_new/: YOLO (conf>=0.25) + контурный метод для пропущенных.

Пишет docs/metrics/exit_marker_labels_manual_new.json в формате label_marker.py:
    {"имя.jpg": {"bbox": [x1,y1,x2,y2], "center": [cx,cy], "cls": "exit"}}
Дополнительно — отчёт tools_report: docs/metrics/autolabel_new_report.json
"""
from pathlib import Path
import glob
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'shots_new'
MODEL = ROOT / 'profiles' / 'podvodny_klyk' / 'model' / 'exit_entrance.pt'
OUT = ROOT / 'docs' / 'metrics' / 'exit_marker_labels_manual_new.json'
REPORT = ROOT / 'docs' / 'metrics' / 'autolabel_new_report.json'
CONF = 0.25
IMGSZ = 640
NAMES = {0: 'exit', 1: 'entrance'}


def contour_box(im):
    """Квадрат-портал: 4 четырёхугольных «окна» (квадранты, разделённые плюсом)."""
    b, g, r = cv2.split(im.astype(int))
    m = ((r > 140) & (r - g > 60) & (r - b > 60)).astype('uint8') * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    qs = []
    for c in cnts:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if a >= 1500 and y < 600 and 35 < w < 330 and 35 < h < 330:
            ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(ap) == 4:
                qs.append((x, y, w, h))
    if len(qs) < 2:
        return None
    x1 = min(q[0] for q in qs); y1 = min(q[1] for q in qs)
    x2 = max(q[0] + q[2] for q in qs); y2 = max(q[1] + q[3] for q in qs)
    if (x2 - x1) < 40 or (y2 - y1) < 40:
        return None
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2].mean()
    cls = 'exit' if gray > 110 else 'entrance'
    return (int(x1), int(y1), int(x2), int(y2)), cls, len(qs)


def main():
    from ultralytics import YOLO
    m = YOLO(str(MODEL))
    files = sorted(glob.glob(str(SRC / '*.jpg')))
    out = {}
    report = {}
    for f in files:
        name = Path(f).name
        im = cv2.imread(f)
        h, w = im.shape[:2]
        res = m.predict(im, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        best = None
        for bx in res.boxes:
            c = int(bx.cls[0]); cf = float(bx.conf[0])
            if best is None or cf > best[0]:
                best = (cf, c, [float(v) for v in bx.xyxy[0]])
        if best is not None:
            cf, c, (x1, y1, x2, y2) = best
            x1 = int(max(0, x1)); y1 = int(max(0, y1)); x2 = int(min(w, x2)); y2 = int(min(h, y2))
            cls = NAMES.get(c, 'exit')
            out[name] = {'bbox': [x1, y1, x2, y2], 'center': [(x1 + x2) // 2, (y1 + y2) // 2], 'cls': cls}
            report[name] = {'source': 'yolo', 'conf': round(cf, 3), 'cls': cls}
        else:
            r = contour_box(im)
            if r is not None:
                (x1, y1, x2, y2), cls, nq = r
                out[name] = {'bbox': [x1, y1, x2, y2], 'center': [(x1 + x2) // 2, (y1 + y2) // 2], 'cls': cls}
                report[name] = {'source': 'contour', 'nq': nq, 'cls': cls}
            else:
                report[name] = {'source': 'none'}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    n_y = sum(1 for v in report.values() if v['source'] == 'yolo')
    n_c = sum(1 for v in report.values() if v['source'] == 'contour')
    n_n = sum(1 for v in report.values() if v['source'] == 'none')
    print('files', len(files), 'labeled', len(out), 'yolo', n_y, 'contour', n_c, 'empty', n_n)
    from collections import Counter
    print(Counter(v['cls'] for v in out.values()))


if __name__ == '__main__':
    main()

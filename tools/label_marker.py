"""Ручная разметка «квадрата с плюсом» на неразмеченных скриншотах.

Запуск:
    .venv\\Scripts\\python.exe tools\\label_marker.py
    (или label_marker.bat)

Показывает по очереди скриншоты из C:\\Users\\Andromeda\\Documents\\Screenshots\\2026-12,
для которых ещё нет метки в docs/metrics/exit_marker_labels.json.
Мышью обводишь квадрат с плюсом (зажми ЛКМ и протяни).

Клавиши:
    1 — класс exit (выход)
    2 — класс entrance (вход)
    Enter / Space — сохранить рамку и перейти к следующему
    S / Esc — пропустить кадр (без метки)
    C — сбросить рамку
    D — удалить сохранённую метку этого кадра
    Q — выйти (сохранённое уже в файле)

Метки пишутся в docs/metrics/exit_marker_labels_manual.json:
    { "имя файла": {"bbox": [x1,y1,x2,y2], "center": [cx,cy], "cls": "exit"} }
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r'C:\Users\Andromeda\Documents\Screenshots\2026-12')
AUTO_LABELS = ROOT / 'docs' / 'metrics' / 'exit_marker_labels.json'
MANUAL_LABELS = ROOT / 'docs' / 'metrics' / 'exit_marker_labels_manual.json'

WIN = 'label_marker'


class State:
    def __init__(self):
        self.img = None
        self.name = ''
        self.scale = 1.0
        self.box = None            # (x1,y1,x2,y2) в координатах оригинала
        self.dragging = False
        self.p0 = None
        self.p1 = None
        self.cls = 'exit'


def orig_to_win(p, st):
    return int(round(p[0] * st.scale)), int(round(p[1] * st.scale))


def win_to_orig(p, st):
    return int(round(p[0] / st.scale)), int(round(p[1] / st.scale))


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Разметка квадратов exit/entrance')
    ap.add_argument('--dir', default=str(ROOT / 'shots_new')
                    if (ROOT / 'shots_new').is_dir() else str(SRC))
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'metrics' / 'exit_marker_labels_manual_new.json'))
    args = ap.parse_args()
    src = Path(args.dir)
    out = Path(args.out)
    if not src.is_dir():
        raise SystemExit(f'Папка с кадрами не найдена: {src}')
    files = sorted(glob.glob(str(src / '*.jpg')) + glob.glob(str(src / '*.png')))
    auto = {}
    manual = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
    todo = [f for f in files if Path(f).name not in auto]
    print(f'Всего {len(files)}, уже размечено автоматически {len(auto)}, осталось {len(todo)}')
    if not todo:
        print('Все кадры размечены!')
        return

    st = State()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1600, 900)

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manual, ensure_ascii=False, indent=1), encoding='utf-8')

    def on_mouse(event, x, y, flags, param):
        if st.img is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            st.dragging = True
            st.p0 = st.p1 = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and st.dragging:
            st.p1 = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and st.dragging:
            st.dragging = False
            st.p1 = (x, y)
            a = win_to_orig(st.p0, st); b = win_to_orig(st.p1, st)
            x1, x2 = sorted((a[0], b[0])); y1, y2 = sorted((a[1], b[1]))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                st.box = (x1, y1, x2, y2)
                # класс по яркости внутри рамки (можно переключить клавишей 1/2)
                g = cv2.cvtColor(st.img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).mean()
                st.cls = 'exit' if g > 110 else 'entrance'
            else:
                # короткий клик = центр квадрата; рамка по умолчанию вокруг точки
                cx, cy = a
                st.box = (cx - 60, cy - 60, cx + 60, cy + 60)
                st.cls = 'exit'
            print('box', st.box, 'cls', st.cls)

    cv2.setMouseCallback(WIN, on_mouse)

    i = 0
    while i < len(todo):
        f = todo[i]
        st.name = Path(f).name
        st.img = cv2.imread(f)
        h, w = st.img.shape[:2]
        st.scale = 1600.0 / w
        old = manual.get(st.name)
        st.box = tuple(old['bbox']) if old and 'bbox' in old else None
        st.cls = old.get('cls', 'exit') if old else 'exit'

        while True:
            disp = st.img.copy()
            if st.box is not None:
                x1, y1, x2, y2 = st.box
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.drawMarker(disp, ((x1 + x2) // 2, (y1 + y2) // 2),
                               (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
            if st.dragging and st.p0 and st.p1:
                cv2.rectangle(disp, st.p0, st.p1, (0, 255, 0), 2)
            disp = cv2.resize(disp, (0, 0), fx=st.scale, fy=st.scale)
            cv2.putText(disp, f'{i+1}/{len(todo)}  {st.name}', (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(disp, f'class: {st.cls}   [1]exit [2]entrance  Enter-save  S-skip  C-clear  D-del  Q-quit',
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(WIN, disp)
            key = cv2.waitKey(20) & 0xFF
            if key == ord('1'):
                st.cls = 'exit'
            elif key == ord('2'):
                st.cls = 'entrance'
            elif key == ord('c'):
                st.box = None
            elif key == ord('d'):
                if st.name in manual:
                    del manual[st.name]; save(); print('deleted', st.name)
            elif key in (13, 32):        # Enter / Space
                if st.box is not None:
                    x1, y1, x2, y2 = st.box
                    manual[st.name] = {
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                        'cls': st.cls,
                    }
                    save()
                    print('SAVED', st.name, manual[st.name])
                    break
                else:
                    print('Сначала обведи квадрат мышью!')
            elif key in (ord('s'), 27):  # skip
                print('skip', st.name)
                break
            elif key in (ord('q'),):
                cv2.destroyAllWindows(); return
        i += 1
    cv2.destroyAllWindows()
    print('Готово. Сохранено в', out)


if __name__ == '__main__':
    main()

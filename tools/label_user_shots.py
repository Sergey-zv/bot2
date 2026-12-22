"""Разметка 27 скриншотов владельца (C:\\Users\\Andromeda\\Documents\\Screenshots\\2026-12).

Класс и приблизительная точка (seed) проставлены вручную по контактным листам
(analysis/boss2/shots_sheet_*.jpg).  Точный bbox = компонента маски
(exit = яркий проём, entrance = тёмное жерло пещеры), содержащая seed.
"""
from pathlib import Path
import glob
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r'C:\Users\Andromeda\Documents\Screenshots\2026-12')
OUT = ROOT / 'dataset' / 'exit_vision'

# index -> (cls, seed_x, seed_y)  cls 0=exit (яркий проём), 1=entrance (тёмная пещера)
SEEDS = {
    0: (0, 1063, 287), 1: (1, 1300, 304), 2: (1, 1502, 152),
    3: (0, 1114, 270), 4: (1, 1198, 304), 5: (1, 1468, 152),
    6: (1, 1131, 186), 7: (1, 1367, 152), 8: (0, 759, 270),
    9: (1, 962, 202), 10: (1, 1468, 152), 11: (1, 1266, 169),
    12: (0, 979, 270), 13: (1, 1384, 253), 14: (0, 1013, 287),
    15: (1, 962, 186), 16: (1, 793, 186), 17: (1, 1384, 152),
    18: (0, 861, 236), 19: (1, 1333, 186), 20: (0, 1131, 236),
    21: (0, 878, 219), 22: (0, 1080, 203), 23: (0, 878, 203),
    24: (1, 911, 186), 25: (1, 1266, 186), 26: (0, 928, 236),
}


def find_box(img, cls, sx, sy):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    if cls == 0:                      # exit — яркий проём
        mask = ((v > 175) & (s < 95)).astype('uint8')
    else:                             # entrance — тёмное жерло
        mask = (v < 80).astype('uint8')
    # ограничиваем окно вокруг seed: ±420 x, ±340 y
    x0, x1 = max(0, sx - 420), min(w, sx + 420)
    y0, y1 = max(0, sy - 340), min(h, sy + 340)
    sub = mask[y0:y1, x0:x1]
    n, lab, st, cent = cv2.connectedComponentsWithStats(sub, 8)
    best = None
    nearest = None
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 1500:
            continue
        bx, by, bw, bh = (int(st[i, 0]) + x0, int(st[i, 1]) + y0,
                          int(st[i, 2]), int(st[i, 3]))
        cx, cy = cent[i][0] + x0, cent[i][1] + y0
        d = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5
        inside = (bx <= sx <= bx + bw) and (by <= sy <= by + bh)
        if inside and (best is None or area > best[0]):
            best = (area, bx, by, bw, bh)
        if d < 260 and (nearest is None or d < nearest[0]):
            nearest = (d, area, bx, by, bw, bh)
    if best is not None:
        return best
    if nearest is not None:
        return nearest[1:]
    return None


def main():
    files = sorted(glob.glob(str(SRC / '*.jpg')))
    assert len(files) == 27, len(files)
    rng = np.random.default_rng(7)
    done = []
    for i, f in enumerate(files):
        img = cv2.imread(f)
        cls, sx, sy = SEEDS[i]
        r = find_box(img, cls, sx, sy)
        if r is None:
            print('NO BOX', i, cls, sx, sy)
            continue
        area, bx, by, bw, bh = r
        # слегка расширяем bbox
        bx1 = max(0, bx - 8); by1 = max(0, by - 8)
        bx2 = min(img.shape[1], bx + bw + 8); by2 = min(img.shape[0], by + bh + 8)
        name = f'shot{i:02d}_{"exit" if cls == 0 else "entr"}'
        cv2.imwrite(str(OUT / 'images/train' / (name + '.jpg')), img)
        h, w = img.shape[:2]
        (OUT / 'labels/train' / (name + '.txt')).write_text(
            f'{cls} {(bx1+bx2)/2/w:.6f} {(by1+by2)/2/h:.6f} {(bx2-bx1)/w:.6f} {(by2-by1)/h:.6f}\n')
        done.append((i, cls, bx1, by1, bx2, by2, area))
        print(i, 'exit' if cls == 0 else 'entr', 'bbox', (bx1, by1, bx2, by2), 'area', area)

    # контрольный лист: рисуем боксы
    tiles = []
    for i, cls, bx1, by1, bx2, by2, area in done:
        im = cv2.imread(files[i])
        cv2.rectangle(im, (bx1, by1), (bx2, by2), (0, 0, 255), 4)
        cv2.putText(im, f'{i} {"exit" if cls==0 else "entr"}', (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        tiles.append(cv2.resize(im, (569, 320)))
    while len(tiles) % 9:
        tiles.append(np.zeros((320, 569, 3), np.uint8))
    for s in range(0, len(tiles), 9):
        rows = [np.hstack(tiles[s + r * 3:s + r * 3 + 3]) for r in range(3)]
        cv2.imwrite(str(ROOT / 'analysis' / 'boss2' / f'shots_labeled_sheet_{s//9}.jpg'),
                    np.vstack(rows))
    print('done', len(done))


if __name__ == '__main__':
    main()

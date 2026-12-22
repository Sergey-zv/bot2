"""exit_vision2: чистый датасет только из 20 размеченных скриншотов владельца.

Старые данные (огромные ручные рамки «на весь проём» + SIFT-авторазметка) в
новый датасет НЕ входят — они противоречили маске-разметке скриншотов.
Берём shotXX из dataset/exit_vision (bbox по маске: exit — яркий проём,
entrance — тёмное жерло), делим 16 train / 4 val, добавляем аугментации и
негативы.
"""
from pathlib import Path
import json
import numpy as np
import cv2

from build_exit_dataset import color_aug, geom_aug

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'dataset' / 'exit_vision'
OUT = ROOT / 'dataset' / 'exit_vision2'


def rd_label(path):
    t = path.read_text().split()
    cls = int(t[0])
    cx, cy, w, h = map(float, t[1:5])
    return cls, (cx, cy, w, h)


def main():
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    srcs = sorted((OLD / 'images/train').glob('shot*.jpg'))
    rng = np.random.default_rng(3)
    order = list(range(len(srcs)))
    rng.shuffle(order)
    val_idx = set(order[:4])
    n = 0
    for i, p in enumerate(srcs):
        cls, nb = rd_label(OLD / 'labels/train' / (p.stem + '.txt'))
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        bx = (nb[0] * w, nb[1] * h, nb[2] * w, nb[3] * h)
        box = (bx[0] - bx[2] / 2, bx[1] - bx[3] / 2, bx[0] + bx[2] / 2, bx[1] + bx[3] / 2)
        split = 'val' if i in val_idx else 'train'
        # оригинал
        cv2.imwrite(str(OUT / 'images' / split / (p.stem + '.jpg')), img)
        (OUT / 'labels' / split / (p.stem + '.txt')).write_text(
            f'{cls} {nb[0]} {nb[1]} {nb[2]} {nb[3]}\n')
        n += 1
        if split == 'train':
            for k in range(6):
                a = color_aug(img)
                a, b = geom_aug(a, box)
                if a is None:
                    continue
                cv2.imwrite(str(OUT / 'images/train' / f'{p.stem}_a{k}.jpg'), a,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / 'labels/train' / f'{p.stem}_a{k}.txt').write_text(
                    f'{cls} {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} '
                    f'{(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}\n')
                n += 1
    # негативы: 6 старых фонов
    for p in sorted((OLD / 'images/val').glob('neg*.jpg'))[:6]:
        cv2.imwrite(str(OUT / 'images/train' / (p.stem.replace('neg', 'n2') + '.jpg')),
                    cv2.imread(str(p)))
        (OUT / 'labels/train' / (p.stem.replace('neg', 'n2') + '.txt')).write_text('')
        n += 1
    (OUT / 'data.yaml').write_text(
        f'path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: exit\n  1: entrance\n')
    print('built', n, 'val_idx', sorted(val_idx))


if __name__ == '__main__':
    main()

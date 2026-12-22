"""exit_vision3: датасет по ручной+контурной разметке «квадрата с плюсом» (33 скриншота, декабрь 2026).

Метки: docs/metrics/exit_marker_labels.json (12 авто, контуры) +
docs/metrics/exit_marker_labels_manual.json (15 ручных, label_marker.py).
Остальные 6 кадров — путь к воде без квадрата (не входят).
Аугментации как раньше (build_exit_dataset.color_aug / geom_aug).
"""
from pathlib import Path
import json
import glob
import cv2
import numpy as np

from build_exit_dataset import color_aug, geom_aug

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r'C:\Users\Andromeda\Documents\Screenshots\2026-12')
OUT = ROOT / 'dataset' / 'exit_vision3'


def main():
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    labels = {}
    labels.update(json.loads((ROOT / 'docs/metrics/exit_marker_labels.json').read_text(encoding='utf-8')))
    labels.update(json.loads((ROOT / 'docs/metrics/exit_marker_labels_manual.json').read_text(encoding='utf-8')))
    files = sorted(glob.glob(str(SRC / '*.jpg')))
    rng = np.random.default_rng(11)
    order = list(range(len(files)))
    rng.shuffle(order)
    val_idx = set(order[:5])
    n = 0
    for i, f in enumerate(files):
        name = Path(f).name
        if name not in labels:
            continue
        im = cv2.imread(f)
        h, w = im.shape[:2]
        lb = labels[name]
        x1, y1, x2, y2 = lb['bbox']
        cls = 0 if lb.get('cls', 'exit') == 'exit' else 1
        split = 'val' if i in val_idx else 'train'
        stem = Path(name).stem
        cv2.imwrite(str(OUT / 'images' / split / (stem + '.jpg')), im)
        (OUT / 'labels' / split / (stem + '.txt')).write_text(
            f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')
        n += 1
        if split == 'train':
            for k in range(5):
                a = color_aug(im)
                a, b = geom_aug(a, (x1, y1, x2, y2))
                if a is None:
                    continue
                cv2.imwrite(str(OUT / 'images/train' / f'{stem}_a{k}.jpg'), a,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / 'labels/train' / f'{stem}_a{k}.txt').write_text(
                    f'{cls} {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} '
                    f'{(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}\n')
                n += 1
    # негативы — 6 неразмеченных (путь к воде)
    for f in files:
        if Path(f).name in labels:
            continue
        im = cv2.imread(f)
        cv2.imwrite(str(OUT / 'images/train' / ('neg_' + Path(f).stem + '.jpg')), im)
        (OUT / 'labels/train' / ('neg_' + Path(f).stem + '.txt')).write_text('')
        n += 1
    (OUT / 'data.yaml').write_text(
        f'path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: exit\n  1: entrance\n')
    print('built', n, 'labeled', len(labels), 'val_idx', sorted(val_idx))


if __name__ == '__main__':
    main()

"""Build dataset for the new arena exit/entrance detector (classes: 0 exit, 1 entrance).

Sources are the owner's annotated screenshots (red boxes drawn by hand):
  analysis/boss2/live4_exit_cross_0.jpg     -> exit      box 611,71,1297,689
  analysis/boss2/live4_exit_cross_1.jpg     -> exit      box 892,186,1104,301
  analysis/boss2/live7_entrance_0.jpg       -> entrance  box 834,138,924,208
  analysis/boss2/live7_entrance_1.jpg       -> no box (red arrows only) -> skipped

Every source is expanded by offline augmentation (brightness/contrast/gamma,
noise, blur, JPEG, scale/rotate/shift).  Boxes are transformed with the image.
A few no-label frames are added as hard negatives.
"""
from pathlib import Path
import json
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / 'analysis' / 'boss2'
OUT = ROOT / 'dataset' / 'exit_vision'
rng = np.random.default_rng(20261222)

SOURCES = [
    dict(file='live4_exit_cross_0.jpg', cls=0, box=(611, 71, 1297, 689), split='train', n=30),
    dict(file='live4_exit_cross_1.jpg', cls=0, box=(892, 186, 1104, 301), split='val', n=8),
    dict(file='live7_entrance_0.jpg', cls=1, box=(834, 138, 924, 208), split='train', n=24),
    dict(file='live7_entrance_0.jpg', cls=1, box=(834, 138, 924, 208), split='val', n=8),
]

NEGATIVES = [
    'analysis/day2/frames/f01020.jpg',
    'analysis/day2/frames/f01060.jpg',
    'analysis/boss2/live5_after_W_205508.jpg',
    'analysis/boss2/live6_after_W_220309.jpg',
    'analysis/boss2/live9_after_W_224910.jpg',
    'analysis/boss2/live3_timeout.jpg',
]


def color_aug(img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32) / 255.0
    # brightness / contrast
    out = out * rng.uniform(0.75, 1.3) + rng.uniform(-0.08, 0.08)
    # gamma
    g = rng.uniform(0.7, 1.45)
    out = np.clip(out, 0, 1) ** g
    out = np.clip(out, 0, 1)
    # slight hue-ish channel jitter (day/night tone difference)
    out[..., 0] *= rng.uniform(0.9, 1.1)   # B
    out[..., 2] *= rng.uniform(0.9, 1.1)   # R
    out = np.clip(out, 0, 1)
    img2 = (out * 255).astype(np.uint8)
    r = rng.random()
    if r < 0.35:
        k = int(rng.choice([3, 5]))
        img2 = cv2.GaussianBlur(img2, (k, k), 0)
    if rng.random() < 0.35:                      # noise
        n = rng.normal(0, rng.uniform(3, 12), img2.shape).astype(np.float32)
        img2 = np.clip(img2.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                       # jpeg artifacts
        q = int(rng.integers(35, 90))
        ok, buf = cv2.imencode('.jpg', img2, [cv2.IMWRITE_JPEG_QUALITY, q])
        img2 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img2


def geom_aug(img: np.ndarray, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    ang = float(rng.uniform(-3.0, 3.0))
    sc = float(rng.uniform(0.82, 1.18))
    tx = float(rng.uniform(-0.04, 0.04) * w)
    ty = float(rng.uniform(-0.03, 0.03) * h)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, sc)
    M[0, 2] += tx
    M[1, 2] += ty
    img2 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    p2 = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
    p2[:, 0] = np.clip(p2[:, 0], 0, w - 1)
    p2[:, 1] = np.clip(p2[:, 1], 0, h - 1)
    bx1, by1 = p2.min(axis=0)
    bx2, by2 = p2.max(axis=0)
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return None, None
    return img2, (bx1, by1, bx2, by2)


def norm_label(cls, box, w, h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f'{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}'


def main():
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    stats = {'train': 0, 'val': 0}
    for si, s in enumerate(SOURCES):
        img = cv2.imread(str(SRC_DIR / s['file']))
        assert img is not None, s['file']
        h, w = img.shape[:2]
        cls = s['cls']
        for i in range(s['n']):
            if i == 0:
                aug = img.copy()
                b = s['box']
            else:
                aug = color_aug(img)
                aug, b = geom_aug(aug, s['box'])
                if aug is None:
                    continue
            split = s['split']
            name = f'src{si}_{split}_{i:03d}'
            cv2.imwrite(str(OUT / 'images' / split / (name + '.jpg')), aug,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / 'labels' / split / (name + '.txt')).write_text(
                norm_label(cls, b, w, h) + '\n', encoding='utf-8')
            stats[split] += 1

    # hard negatives (empty label files)
    for i, rel in enumerate(NEGATIVES):
        p = ROOT / rel
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        for j in range(3):
            aug = color_aug(img)
            aug, _ = geom_aug(aug, (w // 2 - 100, h // 2 - 100, w // 2 + 100, h // 2 + 100))
            if aug is None:
                continue
            name = f'neg{i:02d}_{j}'
            split = 'train' if j < 2 else 'val'
            cv2.imwrite(str(OUT / 'images' / split / (name + '.jpg')), aug,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / 'labels' / split / (name + '.txt')).write_text('', encoding='utf-8')
            stats[split] += 1

    (OUT / 'data.yaml').write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: exit\n"
        "  1: entrance\n", encoding='utf-8')
    (OUT / 'dataset_stats.json').write_text(json.dumps(stats), encoding='utf-8')
    print('dataset built', stats)


if __name__ == '__main__':
    main()

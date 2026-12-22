"""Auto-label video frames by similarity-transfer from the owner's annotated photos.

Если кадр видео совпадает по ракурсу с размеченным фото (SIFT + RANSAC
similarity), рамка переносится математически.  Так размечены кадры дневного
видео после победы (exit) и на подходе (entrance) — они совпадают с фото
владельца вплоть до identity-преобразования (scale 1.0).
"""
from pathlib import Path
import json
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'dataset' / 'exit_vision'
SIFT = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
BF = cv2.BFMatcher(cv2.NORM_L2)


def feats(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (960, 540),
                   interpolation=cv2.INTER_AREA)
    return SIFT.detectAndCompute(g, None)


def transfer(im, src_k, src_d, box):
    k2, d2 = feats(im)
    if k2 is None or d2 is None:
        return None
    ms = BF.knnMatch(src_d, d2, k=2)
    good = [m for m, n in ms if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return None
    s = np.float32([src_k[m.queryIdx].pt for m in good])
    t = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(s, t, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M is None:
        return None
    n = int(inl.sum())
    sc = float(np.hypot(M[0, 0], M[1, 0]))
    if n < 8 or not (0.9 <= sc <= 1.1):
        return None
    b = np.float32([[box[0] / 2, box[1] / 2], [box[2] / 2, box[1] / 2],
                    [box[2] / 2, box[3] / 2], [box[0] / 2, box[3] / 2]]).reshape(-1, 1, 2)
    p = cv2.transform(b, M).reshape(-1, 2) * 2
    x1, y1 = p[:, 0].min(), p[:, 1].min()
    x2, y2 = p[:, 0].max(), p[:, 1].max()
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    return (float(x1), float(y1), float(x2), float(y2), n, sc)


def norm(cls, b, w, h):
    x1, y1, x2, y2 = b
    return f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}'


def main():
    ex = cv2.imread(str(ROOT / 'analysis/boss2/live4_exit_cross_0.jpg'))
    ke, de = feats(ex)
    box_e = (611, 71, 1297, 689)
    en = cv2.imread(str(ROOT / 'analysis/boss2/live7_entrance_0.jpg'))
    kn, dn = feats(en)
    box_n = (834, 138, 924, 208)

    # окна дневного видео: после победы (exit) и подход после разворота (entrance)
    # victory times: 48.1, 131.4, 239.7 s; turn ~61.4, 172.0, 262.5; approach to ~67
    fps = 19.9458
    exit_windows = [(49.5, 54.5), (132.5, 137.0), (240.8, 246.0)]
    entr_windows = [(62.2, 66.5), (172.2, 176.5), (262.7, 266.5)]
    added = 0
    for t0, t1 in exit_windows:
        for fi in range(int(t0 * fps), int(t1 * fps), 8):
            p = ROOT / 'analysis/day2/frames' / f'f{fi:05d}.jpg'
            im = cv2.imread(str(p))
            if im is None:
                continue
            r = transfer(im, ke, de, box_e)
            if r is None:
                continue
            h, w = im.shape[:2]
            name = f'auto_exit_{fi}'
            cv2.imwrite(str(OUT / 'images/train' / (name + '.jpg')), im)
            (OUT / 'labels/train' / (name + '.txt')).write_text(norm(0, r[:4], w, h) + '\n')
            added += 1
    for t0, t1 in entr_windows:
        for fi in range(int(t0 * fps), int(t1 * fps), 8):
            p = ROOT / 'analysis/day2/frames' / f'f{fi:05d}.jpg'
            im = cv2.imread(str(p))
            if im is None:
                continue
            r = transfer(im, kn, dn, box_n)
            if r is None:
                continue
            h, w = im.shape[:2]
            name = f'auto_entr_{fi}'
            cv2.imwrite(str(OUT / 'images/train' / (name + '.jpg')), im)
            (OUT / 'labels/train' / (name + '.txt')).write_text(norm(1, r[:4], w, h) + '\n')
            added += 1
    print('auto-labeled added:', added)


if __name__ == '__main__':
    main()

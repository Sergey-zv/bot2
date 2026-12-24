"""exit_vision5 = exit_vision4 (копия, без изменений) + 20 exit из s2 + 8 hard negatives.

- train: v4 train (62 исходных + 260 аугм.) + s2 (20 исходных + 20*5 аугм.) + 8 HN (без меток)
- val: ровно v4 val (13 кадров), без s2 и HN
- dataset/exit_vision4 не изменяется (копируется shutil.copytree)
"""
from pathlib import Path
import json
import shutil

import cv2

from build_exit_dataset import color_aug, geom_aug

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / 'dataset' / 'exit_vision4'
V5 = ROOT / 'dataset' / 'exit_vision5'
S2_JSON = ROOT / 'docs' / 'metrics' / 'exit_marker_labels_manual_s2.json'
S2_DIR = ROOT / 'shots_session_s2'
FRAMES = ROOT / 'analysis' / 'session_check' / 'frames'
HN_DIR = ROOT / 'shots_new_hardneg'
HN_FRAMES = [0, 290, 560, 810, 1160, 1910, 2430, 3560]


def norm(cls, bbox, w, h):
    x1, y1, x2, y2 = bbox
    return (f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} '
            f'{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')


def main():
    assert not V5.exists(), V5
    shutil.copytree(V4, V5)

    s2 = json.loads(S2_JSON.read_text(encoding='utf-8'))
    assert len(s2) == 20 and all(v.get('cls') == 'exit' for v in s2.values())

    # --- s2 exit -> train (+5 аугм. на кадр)
    for k, v in s2.items():
        im = cv2.imread(str(S2_DIR / k))
        h, w = im.shape[:2]
        name = 's2_' + Path(k).stem
        cv2.imwrite(str(V5 / 'images/train' / (name + '.jpg')), im)
        (V5 / 'labels/train' / (name + '.txt')).write_text(
            norm(0, v['bbox'], w, h), encoding='utf-8')
        for i in range(5):
            a, b = geom_aug(color_aug(im), tuple(v['bbox']))
            if a is None:
                continue
            cv2.imwrite(str(V5 / 'images/train' / f'{name}_a{i}.jpg'), a,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (V5 / 'labels/train' / f'{name}_a{i}.txt').write_text(
                norm(0, b, w, h), encoding='utf-8')

    # --- hard negatives: shots_new_hardneg/ (jpg + пустой txt) + train
    HN_DIR.mkdir(exist_ok=True)
    for n in HN_FRAMES:
        src = FRAMES / f'sc_b020G1xC5W_f{n:05d}.jpg'
        dst = HN_DIR / src.name
        shutil.copyfile(src, dst)
        (HN_DIR / (src.stem + '.txt')).write_text('', encoding='utf-8')
        name = 'hn_' + src.stem
        shutil.copyfile(src, V5 / 'images/train' / (name + '.jpg'))
        (V5 / 'labels/train' / (name + '.txt')).write_text('', encoding='utf-8')

    (V5 / 'data.yaml').write_text(
        f"path: {V5}\ntrain: images/train\nval: images/val\n"
        "imgsz: 640\nnames:\n  0: exit\n  1: entrance\n", encoding='utf-8')
    print('built', V5)


if __name__ == '__main__':
    main()

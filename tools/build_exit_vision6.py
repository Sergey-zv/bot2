"""exit_vision6 = exit_vision5 (копия) + правки по решению пользователя.

- S3n6T3Zze2 (ArcheAgeChronicles): класс в v5 был exit(0) -> entrance(1) (во всех его файлах).
- + manual3: 6 entrance из shots_entrance3 (класс 1) -> train
- + s3: 18 entrance из shots_entrance_s3: G1 (500..1700) - 11, G2 (2700..3350) - 7, равномерно
- G0 (0..260, 11 entrance) -> val
- val = прежний v5/v4 val (13) + G0 (11) = 24
- негативы не меняются (10 старых + 8 HN в train)
- аугментации: только train, 5 вариантов на позитив (как v4/v5)
"""
from pathlib import Path
import json
import shutil

import cv2
import numpy as np

from build_exit_dataset import color_aug, geom_aug

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / 'dataset' / 'exit_vision5'
V6 = ROOT / 'dataset' / 'exit_vision6'
S3J = ROOT / 'docs' / 'metrics' / 'entrance_labels_manual_s3.json'
M3J = ROOT / 'docs' / 'metrics' / 'entrance_labels_manual3.json'
S3DIR = ROOT / 'shots_entrance_s3'
M3DIR = ROOT / 'shots_entrance3'
S3_STEM = 'new_ArcheAgeChronicles_S3n6T3Zze2'


def norm(cls, bbox, w, h):
    x1, y1, x2, y2 = bbox
    return (f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} '
            f'{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')


def groups(nums):
    gs = [[nums[0]]]
    for a, b in zip(nums, nums[1:]):
        if b - a > 200:
            gs.append([b])
        else:
            gs[-1].append(b)
    return gs


def pick(arr, k):
    """равномерно k из arr (по индексам), без соседних подряд."""
    idx = sorted(set(np.round(np.linspace(0, len(arr) - 1, k)).astype(int).tolist()))
    assert len(idx) == k
    return [arr[i] for i in idx]


def add_positive(name, img_path, cls, bbox, split, aug):
    im = cv2.imread(str(img_path))
    h, w = im.shape[:2]
    cv2.imwrite(str(V6 / 'images' / split / f'{name}.jpg'), im)
    (V6 / 'labels' / split / f'{name}.txt').write_text(norm(cls, bbox, w, h), encoding='utf-8')
    n_aug = 0
    if aug:
        for i in range(5):
            a, b = geom_aug(color_aug(im), tuple(bbox))
            if a is None:
                continue
            cv2.imwrite(str(V6 / 'images' / split / f'{name}_a{i}.jpg'), a,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (V6 / 'labels' / split / f'{name}_a{i}.txt').write_text(
                norm(cls, b, w, h), encoding='utf-8')
            n_aug += 1
    return n_aug


def main():
    assert not V6.exists(), V6
    shutil.copytree(V5, V6)
    for c in (V6 / 'labels').glob('*.cache'):
        c.unlink()

    # --- 1. S3n6T3Zze2: exit(0) -> entrance(1) во всех его label-файлах
    fixed = 0
    for p in (V6 / 'labels' / 'train').glob(S3_STEM + '*.txt'):
        parts = p.read_text(encoding='utf-8').split()
        assert parts[0] == '0'
        parts[0] = '1'
        p.write_text(' '.join(parts) + '\n', encoding='utf-8')
        fixed += 1
    print('S3 relabeled files:', fixed)

    # --- 2. manual3 -> train как entrance
    m3 = json.loads(M3J.read_text(encoding='utf-8'))
    assert len(m3) == 6 and all(v['cls'] == 'entrance' for v in m3.values())
    n_aug = 0
    for k, v in m3.items():
        n_aug += add_positive('m3_' + Path(k).stem, M3DIR / k, 1, v['bbox'], 'train', True)

    # --- 3. s3: G1=11, G2=7 -> train; G0 -> val (без аугментации)
    s3 = json.loads(S3J.read_text(encoding='utf-8'))
    assert all(v['cls'] == 'entrance' for v in s3.values())
    nums = sorted(int(k.split('_f')[-1].split('.')[0]) for k in s3)
    g0, g1, g2 = groups(nums)
    assert len(g0) == 11 and len(g1) == 62 and len(g2) == 30, (len(g0), len(g1), len(g2))
    sel1, sel2 = pick(g1, 11), pick(g2, 7)
    key = {int(k.split('_f')[-1].split('.')[0]): k for k in s3}
    for n in sel1 + sel2 + g0:
        k = key[n]
        split = 'val' if n in g0 else 'train'
        n_aug += add_positive(Path(k).stem, S3DIR / k, 1, s3[k]['bbox'], split, split == 'train')

    # --- data.yaml
    (V6 / 'data.yaml').write_text(
        f"path: {V6}\ntrain: images/train\nval: images/val\n"
        "imgsz: 640\nnames:\n  0: exit\n  1: entrance\n", encoding='utf-8')

    manifest = {
        'note': 'v6 = v5 + S3n6T3Zze2 exit->entrance + manual3(6) + s3 G1(11)+G2(7) train; G0(11)->val',
        's3_selected_train': {'G1': sel1, 'G2': sel2},
        's3_val_G0': g0,
        'aug_new': n_aug,
    }
    (ROOT / 'docs/metrics/exit_vision6_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    print('built', V6, 'new aug', n_aug)
    print('G1', sel1)
    print('G2', sel2)


if __name__ == '__main__':
    main()

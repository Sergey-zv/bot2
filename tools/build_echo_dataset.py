"""Build the echo-prompt detection dataset from the three farming recordings.

The helper is reproducible: it uses the masked-template scan results (one JSON per
video) to obtain prompt boxes, subsamples adjacent near-duplicate frames and
writes YOLO labels.  Training uses recordings 0/1, validation uses recording 2.

Run from the project root:
    .venv\\Scripts\\python.exe tools\\build_echo_dataset.py
"""
from pathlib import Path
import json
import shutil

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'analysis'
OUT = ROOT / 'dataset' / 'echo_prompt'

# Template top-left (from the scan) -> prompt bounding box, in template pixels.
# The crop is 288x58; icon+text occupies roughly x=8..276, y=4..54.
BOX = (8, 4, 276, 54)

TRAIN_VIDEOS = (0, 1)
VAL_VIDEOS = (2,)

# Subsample rates (keep the dataset manageable: ~600 training screenshots).
POS_STEP = 4
NEG_STEP_TRAIN = 24
NEG_STEP_VAL = 16

SCORE_POS = 0.66       # unambiguous prompt present
SCORE_NEG = 0.46       # unambiguous prompt absent
CLEARANCE = 6          # frames around a positive run excluded from negatives


def load_template():
    """288x58 block cut from v1 frame 180 (the clean prompt example)."""
    frame = cv2.imread(str(ANALYSIS / 'frames' / 'v1' / 'f00180.jpg'))
    tpl = frame[590:648, 1112:1400]
    assert tpl.shape[:2] == (58, 288), tpl.shape
    return tpl


def is_far_from_positive(scores, i):
    lo, hi = max(0, i - CLEARANCE), min(len(scores), i + CLEARANCE + 1)
    return max(scores[lo:hi]) < 0.55


def main():
    meta = json.loads((ROOT / 'analysis' / 'frames' / 'meta.json').read_text())
    assets = ROOT / 'assets'
    assets.mkdir(exist_ok=True)
    cv2.imwrite(str(assets / 'echo_prompt_template.png'), load_template())

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ('train', 'val'):
        (OUT / 'images' / split).mkdir(parents=True)
        (OUT / 'labels' / split).mkdir(parents=True)

    stats = {}
    for vi in (0, 1, 2):
        res = json.loads((ANALYSIS / f'echo_darkmask_v{vi}.json').read_text())
        scores = [r[1] for r in res]
        split = 'train' if vi in TRAIN_VIDEOS else 'val'
        neg_step = NEG_STEP_TRAIN if split == 'train' else NEG_STEP_VAL
        added_pos = added_neg = 0
        for i, (_, score, x, y) in enumerate(res):
            name = f'v{vi}_f{i:05d}'
            if score >= SCORE_POS:
                if i % POS_STEP != 0:
                    continue
                img_path = OUT / 'images' / split / (name + '.jpg')
                # byte-for-byte copy of the cached full-resolution screen grab
                shutil.copyfile(ANALYSIS / 'frames' / f'v{vi}' / f'f{i:05d}.jpg', img_path)
                x1, x2 = x + BOX[0], x + BOX[2]
                y1, y2 = y + BOX[1], y + BOX[3]
                x1, x2 = max(0, x1), min(1920, x2)
                y1, y2 = max(0, y1), min(1080, y2)
                cx, cy = (x1 + x2) / 2 / 1920, (y1 + y2) / 2 / 1080
                w, h = (x2 - x1) / 1920, (y2 - y1) / 1080
                label = f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n'
                (OUT / 'labels' / split / (name + '.txt')).write_text(label)
                added_pos += 1
            elif score <= SCORE_NEG and i % neg_step == 0 and is_far_from_positive(scores, i):
                img_path = OUT / 'images' / split / (name + '.jpg')
                shutil.copyfile(ANALYSIS / 'frames' / f'v{vi}' / f'f{i:05d}.jpg', img_path)
                (OUT / 'labels' / split / (name + '.txt')).write_text('')
                added_neg += 1
        stats[f'v{vi}'] = {'split': split, 'positives': added_pos, 'negatives': added_neg}
        print(f'v{vi} -> {split}: {added_pos} positives, {added_neg} negatives')

    # data.yaml with an absolute root path (Windows) so Ultralytics can find it.
    data_yaml = (
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: echo_prompt\n"
    )
    (OUT / 'data.yaml').write_text(data_yaml, encoding='utf-8')
    (OUT / 'dataset_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')

    # A few annotated examples for visual inspection.
    vis = ROOT / 'analysis' / 'echo_dataset_examples'
    vis.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val'):
        imgs = sorted((OUT / 'images' / split).glob('*.jpg'))
        picked = imgs[::max(1, len(imgs) // 12)][:12]
        thumbs = []
        for p in picked:
            im = cv2.imread(str(p))
            lab = (OUT / 'labels' / split / (p.stem + '.txt')).read_text().strip()
            if lab:
                _, cx, cy, w, h = map(float, lab.split())
                x1 = int((cx - w / 2) * 1920); x2 = int((cx + w / 2) * 1920)
                y1 = int((cy - h / 2) * 1080); y2 = int((cy + h / 2) * 1080)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
            thumb = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, p.stem, (5, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            thumbs.append(thumb)
        if thumbs:
            rows = (len(thumbs) + 3) // 4
            canvas = np.zeros((rows * 270, 4 * 480, 3), np.uint8)
            for k, t in enumerate(thumbs):
                r, c = divmod(k, 4)
                canvas[r * 270:(r + 1) * 270, c * 480:(c + 1) * 480] = t
            cv2.imwrite(str(vis / f'{split}_annotated.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 86])
    print('Dataset written:', OUT)
    print('Training images:', len(list((OUT / 'images' / 'train').glob('*.jpg'))))
    print('Validation images:', len(list((OUT / 'images' / 'val').glob('*.jpg'))))


if __name__ == '__main__':
    main()

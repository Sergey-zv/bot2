"""Create human-readable annotated preview images for docs/screenshots/.

Uses the same detectors as bot.py.  No game/input interaction: works on cached
frames from the supplied recordings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision import DeathDetector, EchoPromptDetector, FinishPromptDetector  # noqa: E402

OUT = ROOT / 'docs' / 'screenshots'
FRAMES = ROOT / 'analysis' / 'frames'


def font(size):
    for name in ('segoeuib.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype('C:/Windows/Fonts/' + name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def cv_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def pil_to_cv(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def label(im_cv, text, sub='', color=(0, 230, 0)):
    """Add a bottom caption bar with Russian text (PIL supports Cyrillic)."""
    h, w = im_cv.shape[:2]
    pim = cv_to_pil(im_cv)
    d = ImageDraw.Draw(pim, 'RGBA')
    f = font(22)
    fs = font(16)
    bar_h = 62 if sub else 36
    d.rectangle([0, h - bar_h, w, h], fill=(0, 0, 0, 205))
    d.text((10, h - bar_h + 4), text, font=f, fill=color)
    if sub:
        d.text((10, h - bar_h + 34), sub, font=fs, fill=(240, 240, 240))
    return pil_to_cv(pim)


def make_echo_grid(det: EchoPromptDetector):
    picks = [(0, 875), (0, 1685), (1, 180), (1, 1350), (2, 300), (2, 1408)]
    cells = []
    for vi, i in picks:
        frame = cv2.imread(str(FRAMES / f'v{vi}' / f'f{i:05d}.jpg'))
        d = det.analyze(frame)
        box = d.template_box
        if box is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        ann = frame.copy()
        cv2.rectangle(ann, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 255, 0), 3)
        cv2.rectangle(ann, (x1 - 4, y1 - 36), (x1 + 290, y1 - 4), (0, 200, 0), -1)
        # ASCII label on the frame (OpenCV); Russian caption is added below via PIL
        cv2.putText(ann, 'ECHO PROMPT', (x1 + 2, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        # crop a generous region around the prompt to make the preview legible
        cx1, cy1 = max(0, x1 - 360), max(0, y1 - 170)
        cx2, cy2 = min(1920, x2 + 360), min(1080, y2 + 190)
        crop = ann[cy1:cy2, cx1:cx2]
        crop = cv2.resize(crop, (640, 360), interpolation=cv2.INTER_AREA)
        sub = f'template={d.template_score:.3f}   YOLO={d.yolo_conf:.3f}   ->  нажать боковую кнопку мыши 5 (X2)'
        crop = label(crop, f'v{vi}  {i}  ({i / [21.253, 21.006, 20.970][vi]:.1f} c)', sub)
        cells.append(crop)
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    canvas = np.zeros((rows * 360, cols * 640, 3), np.uint8) + 18
    for k, c in enumerate(cells):
        r, q = divmod(k, cols)
        canvas[r * 360:(r + 1) * 360, q * 640:(q + 1) * 640] = c
    p = OUT / 'echo_prompt_detected.jpg'
    cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p, canvas.shape)


def make_echo_crop(det: EchoPromptDetector):
    # The original user attachment, 3x upscale for documentation.
    src = ROOT / 'analysis' / 'prompt_user.png'
    if src.exists():
        im = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(OUT / 'echo_prompt_user_attachment_3x.png'), big)


def make_death_grid(det: DeathDetector):
    picks = [(0, 600), (1, 435), (2, 448), (1, 1600)]
    cells = []
    for vi, i in picks:
        frame = cv2.imread(str(FRAMES / f'v{vi}' / f'f{i:05d}.jpg'))
        d = det.detect(frame)
        ann = frame.copy()
        if d.template_xy is not None:
            x, y = d.template_xy
            cv2.rectangle(ann, (x - 8, y - 8), (x + 564 + 8, y + 48 + 8), (0, 230, 0), 3)
        cx1, cy1 = 520, 210
        crop = ann[cy1:cy1 + 300, cx1:cx1 + 900]
        crop = cv2.resize(crop, (640, 213), interpolation=cv2.INTER_AREA)
        # add height to fit caption
        pad = np.zeros((360 - 213, 640, 3), np.uint8)
        crop = np.vstack([crop, pad])
        sub = f'template score = {d.template_score:.3f} (порог {det.threshold:.2f})'
        crop = label(crop, f'Победа: «Уничтожен: [Блуждающий Эйдос]» — v{vi} f{i}', sub)
        cells.append(crop)
    canvas = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:4])])
    p = OUT / 'death_banner_detected.jpg'
    cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p, canvas.shape)


def make_finish_grid(det: FinishPromptDetector):
    picks = [(0, 640), (0, 1350), (1, 1617), (2, 1084)]
    cells = []
    for vi, i in picks:
        frame = cv2.imread(str(FRAMES / f'v{vi}' / f'f{i:05d}.jpg'))
        d = det.detect(frame)
        ann = frame.copy()
        if d.xy is not None:
            x, y = d.xy
            cv2.rectangle(ann, (x - 5, y - 5), (x + 188 + 5, y + 77 + 5), (0, 230, 0), 3)
        x, y = d.xy if d.xy is not None else (1000, 600)
        cx1 = max(0, min(1920 - 900, x - 350))
        cy1 = max(0, min(1080 - 370, y - 150))
        crop = ann[cy1:cy1 + 300, cx1:cx1 + 900]
        crop = cv2.resize(crop, (640, 213), interpolation=cv2.INTER_AREA)
        pad = np.zeros((360 - 213, 640, 3), np.uint8)
        crop = np.vstack([crop, pad])
        sub = f'score={d.score:.3f} (порог {det.threshold:.2f})   ->   нажать F «Завершить»'
        crop = label(crop, f'После победы: «[F] Завершить» — v{vi} f{i}', sub)
        cells.append(crop)
    canvas = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:4])])
    p = OUT / 'finish_prompt_detected.jpg'
    cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p, canvas.shape)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    echo = EchoPromptDetector(cfg['echo'], ROOT)
    death = DeathDetector(cfg['death'], ROOT)
    finish = FinishPromptDetector(cfg['finish'], ROOT)
    make_echo_grid(echo)
    make_echo_crop(echo)
    make_death_grid(death)
    make_finish_grid(finish)
    # Copy dataset annotation sheets made by build_echo_dataset.py
    for name in ('train_annotated.jpg', 'val_annotated.jpg'):
        src = ROOT / 'analysis' / 'echo_dataset_examples' / name
        if src.exists():
            (OUT / f'dataset_{name}').write_bytes(src.read_bytes())


if __name__ == '__main__':
    main()

"""Evaluate the echo-prompt detectors on the held-out validation video (v2).

Ground truth = the YOLO-format labels built from the masked-template scan:
positive when the label file contains a box, negative when it is empty.
The validation screenshots were sampled every 4th frame (positives) and every
16th frame (negatives) from recording v2, which was NOT used in training.

Run:  .venv\\Scripts\\python.exe tools\\evaluate_echo.py [--split val]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import EchoPromptDetector  # noqa: E402


def prf(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': round(precision, 4), 'recall': round(recall, 4),
            'f1': round(f1, 4), 'accuracy': round((tp + tn) / max(1, tp + fp + fn + tn), 4)}


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default=str(ROOT / 'analysis' / 'echo_eval.json'))
    args = ap.parse_args()

    cfg_all = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    det = EchoPromptDetector(cfg_all['echo'], ROOT)
    if det.model is None:
        print('YOLO echo model not loaded:', det.model_error)

    base = ROOT / 'dataset' / 'echo_prompt'
    images = sorted((base / 'images' / args.split).glob('*.jpg'))
    stats = {k: [0, 0, 0, 0] for k in ('template', 'yolo', 'combined')}
    errors = {'template_fp': [], 'template_fn': [], 'yolo_fp': [], 'yolo_fn': []}
    predictions = []
    t0 = time.time()
    for n, p in enumerate(images):
        label = (base / 'labels' / args.split / (p.stem + '.txt')).read_text().strip()
        gt = bool(label)
        frame = cv2.imread(str(p))
        d = det.analyze(frame)
        predictions.append({'name': p.name, 'gt': gt,
                            'template_score': round(d.template_score, 4),
                            'yolo_conf': round(d.yolo_conf, 4)})
        t_hit = d.template_score >= det.template_threshold
        # Same gate as EchoPromptDetector.detect(): YOLO only gets a vote when
        # the template score is not clearly negative.
        y_hit = ((not det.use_template) or d.template_score >= det.yolo_min_template_score) \
            and d.yolo_conf >= det.yolo_confidence
        for key, hit in (('template', t_hit), ('yolo', y_hit), ('combined', t_hit or y_hit)):
            idx = 0 if (gt and hit) else 1 if (not gt and hit) else 2 if (gt and not hit) else 3
            stats[key][idx] += 1
        if t_hit and not gt:
            errors['template_fp'].append((p.name, round(d.template_score, 3)))
        if gt and not t_hit:
            errors['template_fn'].append((p.name, round(d.template_score, 3)))
        if y_hit and not gt:
            errors['yolo_fp'].append((p.name, round(d.yolo_conf, 3)))
        if gt and not y_hit:
            errors['yolo_fn'].append((p.name, round(d.yolo_conf, 3)))
    result = {
        'split': args.split, 'images': len(images),
        'positives': sum(1 for p in images if (base / 'labels' / args.split / (p.stem + '.txt')).read_text().strip()),
        'template_threshold': det.template_threshold,
        'yolo_confidence': det.yolo_confidence,
        'metrics': {k: prf(*v) for k, v in stats.items()},
        'errors': errors,
        'predictions': predictions,
        'seconds': round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('split', 'images', 'positives', 'metrics')}, ensure_ascii=False, indent=2))
    for k, v in errors.items():
        if v:
            print(k, len(v), v[:20])


if __name__ == '__main__':
    main()

"""Оценка кандидата и текущей модели на новой сессии (analysis/session_check).

Для каждого кадра (кадры уже извлечены: analysis/session_check/frames/*.jpg):
  predict ультралитикс YOLO, imgsz=640, conf=0.18 — лучший bbox класса exit(0) и entrance(1).
Пишет:
  analysis/session_check/results_candidate.csv
  analysis/session_check/results_current.csv
  analysis/session_check/summary.json
  analysis/session_check/sheet_*.jpg — обе модели цветами (КРАСНЫЙ = candidate, СИНИЙ = current)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'candidate': ROOT / 'profiles' / 'podvodny_klyk' / 'model' / 'exit_entrance_v9_candidate.pt',
    'current': ROOT / 'profiles' / 'podvodny_klyk' / 'model' / 'exit_entrance.pt',
}
CLASSES = {0: 'exit', 1: 'entrance'}
CONF = 0.18
IMGSZ = 640


def fnum(path: Path) -> int:
    return int(path.stem.split('_f')[-1])


def predict_rows(model, frames):
    rows = []
    for f in frames:
        im = cv2.imread(str(f))
        r = model.predict(im, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        best = {'exit': None, 'entrance': None}
        for b in r.boxes:
            c = CLASSES.get(int(b.cls[0]))
            cf = float(b.conf[0])
            if c is not None and (best[c] is None or cf > best[c][0]):
                best[c] = (cf, [int(v) for v in b.xyxy[0]])
        rows.append({
            'frame': fnum(f),
            'file': f.name,
            'exit_found': int(best['exit'] is not None),
            'exit_conf': round(best['exit'][0], 4) if best['exit'] else '',
            'exit_bbox': ' '.join(map(str, best['exit'][1])) if best['exit'] else '',
            'entrance_found': int(best['entrance'] is not None),
            'entrance_conf': round(best['entrance'][0], 4) if best['entrance'] else '',
            'entrance_bbox': ' '.join(map(str, best['entrance'][1])) if best['entrance'] else '',
        })
    return rows


def summarize(rows, cand_exit, cand_entry):
    def over(sel, key):
        return [r for r in rows if r['frame'] in sel and r[key + '_found'] == 1]

    def recall(sel, key):
        if not sel:
            return None
        return round(sum(r[key + '_found'] for r in rows if r['frame'] in sel) / len(sel), 4)

    exit_rec = over(cand_exit, 'exit')
    non_exit = [r for r in rows if r['frame'] not in cand_exit]
    fp = sum(r['exit_found'] for r in non_exit)
    return {
        'n_cand_exit': len(cand_exit),
        'recall_exit': recall(cand_exit, 'exit'),
        'mean_conf_exit': round(sum(r['exit_conf'] for r in exit_rec) / len(exit_rec), 4) if exit_rec else None,
        'fp_exit_per_frame': round(fp / len(non_exit), 4) if non_exit else None,
        'n_fp_exit': fp, 'n_non_exit': len(non_exit),
        'n_cand_entry': len(cand_entry),
        'recall_entrance': recall(cand_entry, 'entrance'),
        'n_fp_entrance': sum(r['entrance_found'] for r in rows if r['frame'] not in cand_entry),
    }


def draw(f, rows_by_model, frame_row):
    """Лист: кадр с боксами обеих моделей. candidate — красный, current — синий."""
    im = cv2.imread(str(f))
    for key, color in (('current', (255, 128, 0)), ('candidate', (0, 0, 255))):
        r = frame_row[key]
        for cls, col in (('exit', color), ('entrance', color)):
            if r[cls + '_found']:
                x1, y1, x2, y2 = map(int, r[cls + '_bbox'].split())
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 5)
                cv2.putText(im, f"{key[:1].upper()} {cls} {r[cls+'_conf']}",
                            (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 3)
    num = fnum(f)
    cv2.putText(im, f"f{num}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    return cv2.resize(im, (384, 216))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=str(ROOT / 'analysis/session_check/frames'))
    ap.add_argument('--candidates', default=str(ROOT / 'analysis/session_check/candidates.txt'))
    ap.add_argument('--entry-candidates', default=str(ROOT / 'analysis/session_check/entry_candidates.txt'))
    args = ap.parse_args()
    outdir = Path(args.frames).parent
    frames = sorted(Path(args.frames).glob('*.jpg'), key=fnum)
    cand_exit = {int(x) for x in Path(args.candidates).read_text().split() if x.strip()}
    ep = Path(args.entry_candidates)
    cand_entry = {int(x) for x in ep.read_text().split() if x.strip()} if ep.exists() else set()

    from ultralytics import YOLO
    all_rows = {}
    for name, mp in MODELS.items():
        print('predict', name, mp.name)
        model = YOLO(str(mp))
        rows = predict_rows(model, frames)
        all_rows[name] = {r['frame']: r for r in rows}
        with open(outdir / f'results_{name}.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {name: summarize(list(all_rows[name].values()), cand_exit, cand_entry) for name in MODELS}
    (outdir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    for name, s in summary.items():
        print(name, s)

    # sheets: 30 frames — 20 из candidates (равномерно), 10 вне (разные фазы)
    cs = sorted(cand_exit)
    pick = [cs[i] for i in np.linspace(0, len(cs) - 1, 20).astype(int)]
    non = sorted(set(all_rows['candidate']) - cand_exit)
    pick += [non[i] for i in np.linspace(0, len(non) - 1, 10).astype(int)]
    pick = sorted(set(pick))
    tiles = []
    for n in pick:
        f = next(p for p in frames if fnum(p) == n)
        tiles.append(draw(f, all_rows, {k: all_rows[k][n] for k in MODELS}))
    for s in range(0, len(tiles), 15):
        part = tiles[s:s + 15]
        while len(part) % 5:
            part.append(np.zeros((216, 384, 3), np.uint8))
        sheet = np.vstack([np.hstack(part[r * 5:r * 5 + 5]) for r in range(len(part) // 5)])
        cv2.imwrite(str(outdir / f'sheet_{s // 15}.jpg'), sheet)
    print('sheets', (len(tiles) + 14) // 15, 'frames', pick)


if __name__ == '__main__':
    main()

"""exit_vision4 — чистый датасет из старых ручных меток + новых меток shots_new.

Источники (только чтение):
  docs/metrics/exit_marker_labels_manual.json   15 exit      -> Screenshots/2026-12
  docs/metrics/entrance_labels_manual.json       9 entrance  -> analysis/boss2/entrance_shots
  docs/metrics/entrance_labels_manual2.json      6 entrance  -> analysis/boss2/entrance_shots2
  docs/metrics/exit_marker_labels_manual_new.json 33 (18 exit / 15 entrance) -> shots_new
Негативы: 6 «путь к воде» + 6 свежих без квадрата (из shots_new, без метки).

Сплит — ГРУППАМИ (соседние кадры видео не разрываются):
  val = entrance_shots2 (6) + day f02800/f02810/f02840 (3) + night f11800/f11850 (2)
        + 2 негатива (1 «путь к воде» + 1 свежий)  = 13 кадров (17.3%)
  train = всё остальное (62 исходных кадра; для размеченных train делаются аугментации x5).
"""
from pathlib import Path
import json
import cv2
import numpy as np

from build_exit_dataset import color_aug, geom_aug

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'dataset' / 'exit_vision4'
SCREENS = Path(r'C:\Users\Andromeda\Documents\Screenshots\2026-12')
SHOTS = ROOT / 'shots_new'

SOURCES = [
    ('docs/metrics/exit_marker_labels_manual.json', SCREENS, 'old_'),
    ('docs/metrics/entrance_labels_manual.json', ROOT / 'analysis/boss2/entrance_shots', ''),
    ('docs/metrics/entrance_labels_manual2.json', ROOT / 'analysis/boss2/entrance_shots2', 'entr2_'),
    ('docs/metrics/exit_marker_labels_manual_new.json', SHOTS, 'new_'),
]

VAL_PREFIX = ('entr2_',)          # entr2_e0..e5 — вся партия entrance_shots2
VAL_KEYS = {
    'new_day_f02800', 'new_day_f02810', 'new_day_f02840',   # группа day-f02800..2840
    'new_night_f11800', 'new_night_f11850',                  # группа night-f11800..11850
}
VAL_NEG_SUBSTR = ('IIFIQBLSZS', 'ziKwnfwHgj')   # 1 свежий + 1 «путь к воде»

NEG_NAMES = ['2lLLxcvPho', 'AttqJUYD9h', 'il9vrNfr7q', 'Pe7mNLShqD',
             'qZBmovGsJA', 'ziKwnfwHgj', 'IIFIQBLSZS', 'O30McoL3DT',
             'jaJtOQf7A8', 'n3IuN40Cta', 'vqXlS5MJGY', 'ywElCXREaf']


def norm(cls, bbox, w, h):
    x1, y1, x2, y2 = bbox
    return (f'{cls} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} '
            f'{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')


def main():
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    entries = []          # (name, src_path, cls, bbox, group)
    for json_rel, img_dir, prefix in SOURCES:
        d = json.loads((ROOT / json_rel).read_text(encoding='utf-8'))
        for key, v in d.items():
            stem = Path(key).stem
            name = prefix + stem
            src = img_dir / key
            assert src.exists(), src
            cls = 0 if v.get('cls', 'exit') == 'exit' else 1
            entries.append(dict(name=name, src=src, cls=cls, bbox=list(v['bbox'])))

    # negatives из shots_new (файлы есть, метки нет)
    shot_files = {p.name: p for p in SHOTS.glob('*.jpg')}
    negs = []
    for sub in NEG_NAMES:
        hits = [p for n, p in shot_files.items() if sub in n]
        assert len(hits) == 1, (sub, hits)
        negs.append(dict(name='neg_' + hits[0].stem, src=hits[0], cls=None, bbox=None))

    # split
    for e in entries:
        e['val'] = e['name'].startswith(VAL_PREFIX) or e['name'] in VAL_KEYS
    for n in negs:
        n['val'] = any(s in n['name'] for s in VAL_NEG_SUBSTR)
        n['name'] = n['name'] + '.jpg'

    # запись
    counts = {'train': {'exit': 0, 'entrance': 0, 'neg': 0},
              'val': {'exit': 0, 'entrance': 0, 'neg': 0}}
    aug_n = 0
    for e in entries:
        split = 'val' if e['val'] else 'train'
        im = cv2.imread(str(e['src']))
        h, w = im.shape[:2]
        fn = e['name']
        cv2.imwrite(str(OUT / 'images' / split / (fn + '.jpg')), im)
        (OUT / 'labels' / split / (fn + '.txt')).write_text(
            norm(e['cls'], e['bbox'], w, h), encoding='utf-8')
        counts[split]['exit' if e['cls'] == 0 else 'entrance'] += 1
        if split == 'train':
            for k in range(5):
                a = color_aug(im)
                a, b = geom_aug(a, tuple(e['bbox']))
                if a is None:
                    continue
                cv2.imwrite(str(OUT / 'images/train' / f'{fn}_a{k}.jpg'), a,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / 'labels/train' / f'{fn}_a{k}.txt').write_text(
                    norm(e['cls'], b, w, h), encoding='utf-8')
                aug_n += 1
    for n in negs:
        split = 'val' if n['val'] else 'train'
        cv2.imwrite(str(OUT / 'images' / split / n['name']),
                    cv2.imread(str(n['src'])))
        (OUT / 'labels' / split / (Path(n['name']).stem + '.txt')).write_text('', encoding='utf-8')
        counts[split]['neg'] += 1

    (OUT / 'data.yaml').write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: exit\n  1: entrance\n", encoding='utf-8')

    manifest = {'counts_originals': counts, 'augmented_train': aug_n,
                'val_names': sorted([e['name'] for e in entries if e['val']]
                                    + [n['name'] for n in negs if n['val']]),
                'negatives': [n['name'] for n in negs],
                'val_groups': ['entrance_shots2 (entr2_e0..e5)',
                               'day video f02800,f02810,f02840',
                               'night video f11800,f11850',
                               'negatives: IIFIQBLSZS, ziKwnfwHgj']}
    (ROOT / 'docs/metrics/exit_vision4_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    print('originals:', counts)
    print('train labels total (with aug):', sum(counts['train'].values()) + aug_n,
          ' val:', sum(counts['val'].values()))
    print('aug', aug_n)
    print('val_names:', manifest['val_names'])


if __name__ == '__main__':
    main()

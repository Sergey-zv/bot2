#!/usr/bin/env python3
"""Проверка профиля бота ДО запуска игры: конфиг, ассеты, ROI, мёртвые ключи.

Что проверяет:
  1. config.json парсится и содержит нужные секции;
  2. все пути шаблонов/моделей из конфига существуют (и предупреждает, если шаблон
     нужен только выключенной секции);
  3. ROI-прямоугольники влезают в кадр 1920x1080 и не вывернуты (x1 > x0);
  4. банк шаблонов меток компаса и цифр расстояния: чего не хватает;
  5. ключи конфига, которых нет в коде (опечатки/остатки) — по исходникам bot.py/vision.py;
  6. какой режим навигации профиль включает и какие ключи в этом режиме не работают.

Использование:
    python tools/check_profile.py                        # все профили
    python tools/check_profile.py profiles/bluzhdayushchiy
Код возврата: 0 — ошибок нет, 1 — есть критичные (бот не запустится/потеряет точность).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_W, REF_H = 1920, 1080

# секции, у которых почти всегда есть ROI
ROI_SECTIONS = ('echo', 'death', 'death_screen', 'finish', 'boss_bar', 'player_heal',
                'fight_stamina', 'tab_prompt')
# ключи, которые в 3-меточном режиме не читаются вообще
THREE_MARKER_DEAD = (
    'close_distance_m', 'boss_wait_after_return_seconds',
    'marker2_finish_distances_m', 'marker2_finish_distance_m', 'marker2_finish_confirm_frames',
    'marker2_finish_walk_timeout_seconds', 'marker2_tap_on_seconds', 'marker2_tap_off_seconds',
)
TWO_MARKER_DEAD = (
    'marker3_run_seconds', 'close_distance_3_m',
)


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warns: list[str] = []
        self.notes: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def walk_leaves(node, path='') -> list[tuple[str, object]]:
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(walk_leaves(v, f'{path}.{k}' if path else k))
    else:
        out.append((path, node))
    return out


def known_code_keys() -> set[str]:
    """Все строковые литералы, использованные как ключ в .get('...') в bot.py/vision.py."""
    keys: set[str] = set()
    for name in ('bot.py', 'vision.py'):
        src = (ROOT / name).read_text(encoding='utf-8', errors='replace')
        keys.update(re.findall(r"\.get\(\s*'([A-Za-z0-9_]+)'", src))
        keys.update(re.findall(r"\.get\(\s*\"([A-Za-z0-9_]+)\"", src))
        keys.update(re.findall(r"\[\s*'([A-Za-z0-9_]+)'\s*\]", src))
    return keys


def check_roi(rep: Report, where: str, roi, ) -> None:
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        rep.err(f'{where}: ROI должен быть списком из 4 чисел, сейчас {roi!r}')
        return
    try:
        x0, y0, x1, y1 = (int(v) for v in roi)
    except Exception:
        rep.err(f'{where}: ROI содержит не числа: {roi!r}')
        return
    if not (0 <= x0 < x1 <= REF_W):
        rep.err(f'{where}: x вне кадра/вывернут: {x0}..{x1} (кадр 0..{REF_W})')
    if not (0 <= y0 < y1 <= REF_H):
        rep.err(f'{where}: y вне кадра/вывернут: {y0}..{y1} (кадр 0..{REF_H})')


def check_profile(profile_dir: Path, code_keys: set[str], out: list[str]) -> Report:
    rep = Report()
    cfg_path = profile_dir / 'config.json'
    out.append(f'## Профиль `{profile_dir.name}`\n')
    if not cfg_path.exists():
        rep.err(f'нет файла {cfg_path}')
        return rep
    try:
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    except Exception as exc:
        rep.err(f'config.json не парсится: {exc}')
        return rep

    for section in ('echo', 'death', 'boss_bar', 'waypoint_nav', 'player_heal'):
        if section not in cfg:
            rep.warn(f'нет секции `{section}` — код возьмёт дефолты из bot.py')

    # --- пути к файлам -----------------------------------------------------
    for path_key, value in walk_leaves(cfg):
        leaf = path_key.split('.')[-1]
        if not (leaf.endswith('_path') or leaf in ('template_path', 'model_path')):
            continue
        if not isinstance(value, str):
            continue
        full = profile_dir / value
        exists = full.exists()
        section = path_key.split('.')[0]
        sec_cfg = cfg.get(section) or {}
        enabled = bool(sec_cfg.get('enabled', True)) if isinstance(sec_cfg, dict) else True
        # YOLO-модели необязательны, пока в секции выключен соответствующий флаг.
        yolo_optional = leaf == 'yolo_model_path' and isinstance(sec_cfg, dict) and not (
            bool(sec_cfg.get('use_yolo', False)) or bool(sec_cfg.get('use_yolo_fallback', False)))
        if yolo_optional and not exists:
            rep.note(f'`{path_key}`: модели нет, но YOLO в этой секции выключен — ок')
            continue
        if not exists and enabled:
            rep.err(f'`{path_key}`: файл не найден — {full}')
        elif not exists:
            rep.note(f'`{path_key}`: файл не найден, но секция `{section}` выключена')
        elif not enabled:
            rep.note(f'`{path_key}`: файл есть, но секция `{section}` выключена')

    # --- ROI ---------------------------------------------------------------
    for section in ROI_SECTIONS:
        sec = cfg.get(section)
        if not isinstance(sec, dict):
            continue
        for key in ('roi', 'name_roi', 'emblem_roi'):
            if key in sec:
                check_roi(rep, f'{section}.{key}', sec[key])

    # --- метки компаса и цифры расстояния ----------------------------------
    wp = cfg.get('waypoint_nav') or {}
    if bool(wp.get('enabled', False)):
        assets = profile_dir / 'assets'
        markers = {}
        for p in sorted(assets.glob('wp_marker_*.png')):
            parts = p.stem.split('_')
            if len(parts) >= 3 and parts[2].isdigit():
                markers.setdefault(int(parts[2]), []).append(p.name)
        digits = sorted(p.stem.split('_')[-1] for p in assets.glob('wp_digit_*.png'))
        need_markers = int(wp.get('markers', 3))
        for n in range(1, need_markers + 1):
            if n not in markers:
                rep.err(f'нет шаблона метки {n} (wp_marker_{n}.png) — режим ждёт {need_markers} метки')
            elif len(markers[n]) == 1:
                rep.warn(f'у метки {n} только один шаблон — добавь 2–4 варианта из живых кадров '
                         f'(разные фоны/состояния)')
        missing_digits = [d for d in '0123456789' if d not in digits]
        if missing_digits:
            rep.err(f'нет шаблонов цифр: {", ".join(missing_digits)} — расстояния с этими цифрами '
                    f'не читаются (или читаются неверно)')
        rep.note(f'метки: { {n: len(v) for n, v in sorted(markers.items())} }, '
                 f'цифр: {len(digits)}')
        if not (assets / 'swim_hint_template.png').exists():
            rep.note('нет swim_hint_template.png — проверка «мы у воды» останется только по SIFT-эталонам')

    # --- мёртвые/неизвестные ключи ----------------------------------------
    unknown = []
    for path_key, value in walk_leaves(cfg):
        leaf = path_key.split('.')[-1]
        if leaf not in code_keys:
            unknown.append(f'`{path_key}` = {value!r}')
    for u in unknown:
        rep.warn(f'ключ не читается кодом (опечатка или остаток): {u}')

    # --- режим навигации и неактивные ключи -------------------------------
    if bool(wp.get('enabled', False)):
        mode = 'по меткам компаса, 3 метки' if int(wp.get('markers', 3)) >= 3 else 'по меткам компаса, 2 метки'
        rep.note(f'режим навигации: {mode}')
        dead = THREE_MARKER_DEAD if int(wp.get('markers', 3)) >= 3 else TWO_MARKER_DEAD
        inert = [k for k in dead if k in wp]
        if inert:
            rep.note('не работают в этом режиме: ' + ', '.join(f'`{k}`' for k in inert))
        if not wp.get('stop_when_marker_hidden') and 'marker2_finish_distances_m' in wp \
                and not wp.get('marker2_finish_distances_m'):
            rep.note('возврат к ② заканчивается только по расстоянию — проверь `close_distance_m`')
        if str(wp.get('stop_when_marker_hidden')).lower() == 'true':
            min_walk2 = float(wp.get('marker2_min_walk_seconds', 0.0) or 0.0)
            if min_walk2 <= 0:
                rep.warn('возврат к ② подтверждается ИСЧЕЗНОВЕНИЕМ метки, а '
                         '`marker2_min_walk_seconds` не задан (0): ложное пропадание метки '
                         '(перекрытие ①/②, HUD босса) = «прибыл» с недобегом. '
                         'Поставь 0.6–1.0 с.')
            else:
                rep.note(f'возврат к ②: минимальный пробег перед зачётом исчезновения '
                         f'{min_walk2:g} с — ок')
        if float(wp.get('blind_warn_seconds', 0.0) or 0.0) <= 0:
            rep.note('`blind_warn_seconds` не задан: прогоны «бегу без метки» не будут видны в логе')
    else:
        rep.note('waypoint-навигация выключена — профиль пойдёт по старым маршрутам/компасу')

    for sec_name in ('gate', 'gate_vision', 'heading_nav', 'startpoint', 'finish', 'exit_center',
                     'fight_stamina', 'tab_prompt', 'after_victory_pitch'):
        sec = cfg.get(sec_name)
        if isinstance(sec, dict) and not bool(sec.get('enabled', False)):
            rep.note(f'секция `{sec_name}` выключена (ключи внутри не действуют)')

    if bool((cfg.get('death') or {}).get('use_emblem', False)):
        rep.note('death.use_emblem=true — победа засчитывается и по эмблеме; убедись, что она не '
                 'появляется на обычных мобах')
    if bool((cfg.get('tab_prompt') or {}).get('enabled', False)):
        rep.note('tab_prompt работает только для класса «Воин» (--class warrior)')
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Проверка профилей бота')
    ap.add_argument('profiles', nargs='*', help='каталоги профилей (по умолчанию все в profiles/)')
    args = ap.parse_args(argv)

    dirs = [Path(p) for p in args.profiles] if args.profiles else sorted(
        p for p in (ROOT / 'profiles').iterdir() if p.is_dir())
    code_keys = known_code_keys()
    blocks: list[str] = []
    bad = 0
    for d in dirs:
        out: list[str] = []
        rep = check_profile(d, code_keys, out)
        out.append('')
        for e in rep.errors:
            out.append(f'* ❌ {e}')
        for w in rep.warns:
            out.append(f'* ⚠️ {w}')
        for n in rep.notes:
            out.append(f'* ℹ️ {n}')
        if not (rep.errors or rep.warns or rep.notes):
            out.append('* ✅ замечаний нет')
        out.append('')
        blocks.append('\n'.join(out))
        bad += len(rep.errors)
    print('\n'.join(blocks))
    print(f'Итого критичных ошибок: {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())

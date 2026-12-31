#!/usr/bin/env python3
"""Запись маршрута (WASD/Shift/кнопки мыши) в profiles/<профиль>/routes/<имя>.json.

Зачем: подъём по лестнице после падения — это точная последовательность
действий, которую проще один раз записать руками, чем угадывать в коде.
Формат ровно тот, что читает bot.play_route().

Использование:
    python tools/record_route.py ladder_up                     # профиль по умолчанию
    python tools/record_route.py ladder_up --profile bluzhdayushchiy

F9  — начать запись (нажать, когда персонаж стоит внизу у лестницы и камера
      уже смотрит на лестницу — повороты камеры мышь в маршрут НЕ пишутся)
F9  — остановить и сохранить,  F12 — выйти без сохранения

Пишутся только: W A S D, Shift, Space, F (взаимодействие — подсказка у лестницы),
E, R, кнопки мыши и время в секундах от старта записи. Поворот камеры записать нельзя (бот его не
воспроизводит), поэтому перед записью наведите камеру на лестницу руками.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KEYS = {'w', 'a', 's', 'd', 'shift', 'space', 'f', 'e', 'r'}
BUTTONS = {'left', 'middle', 'right', 'x1', 'x2'}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('name', help='имя маршрута, например ladder_up')
    ap.add_argument('--profile', default='bluzhdayushchiy')
    args = ap.parse_args()

    try:
        from pynput import keyboard, mouse
    except Exception as exc:  # pragma: no cover
        print(f'нужен пакет pynput: {exc}')
        return 1

    out_dir = ROOT / 'profiles' / args.profile / 'routes'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{args.name}.json'

    events: list[dict] = []
    state = {'recording': False, 't0': 0.0, 'stop': False}

    def add(kind: str, value: str) -> None:
        if not state['recording']:
            return
        events.append({'t': round(time.monotonic() - state['t0'], 3),
                       'kind': kind, 'value': value})

    def on_press(key):
        if key == keyboard.Key.f9:
            if not state['recording']:
                events.clear()
                state['t0'] = time.monotonic()
                state['recording'] = True
                print('● ЗАПИСЬ. Выполните подъём по лестнице и нажмите F9 ещё раз.')
            else:
                state['recording'] = False
                state['stop'] = True
                return False
            return
        if key == keyboard.Key.f12:
            state['recording'] = False
            state['stop'] = True
            print('Отмена без сохранения.')
            return False
        name = getattr(key, 'char', None) or getattr(key, 'name', None)
        if name:
            name = str(name).lower()
            if name in KEYS:
                add('key_down', name)

    def on_release(key):
        name = getattr(key, 'char', None) or getattr(key, 'name', None)
        if name:
            name = str(name).lower()
            if name in KEYS:
                add('key_up', name)

    def on_click(x, y, button, pressed):
        name = getattr(button, 'name', str(button)).lower()
        if name in BUTTONS:
            add('mouse_down' if pressed else 'mouse_up', name)

    print(f'Файл: {out_path}')
    print('F9 — старт/стоп записи, F12 — выход без сохранения.')
    with keyboard.Listener(on_press=on_press, on_release=on_release) as kl, \
            mouse.Listener(on_click=on_click) as ml:
        kl.join()
        ml.stop()

    if not events:
        print('Событий нет — файл не записан.')
        return 1
    out_path.write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding='utf-8')
    dur = events[-1]['t']
    print(f'Сохранено {len(events)} событий, {dur:.2f} с → {out_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

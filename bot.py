#!/usr/bin/env python3
"""CV-бот для фарма Блуждающего Эйдоса (ArcheAge Chronicles).

Что делает бот:
  1. Проигрывает записанный маршрут approach: WASD + зажатый Shift (бег).
  2. В бою зажимает ЛКМ (основная атака).
  3. Компьютерным зрением ищет подсказку с ЧЁРНОЙ мышью и текстом
     «Эхо высокого утёса». Пока подсказка видна — нажимает боковую кнопку
     мыши 5 (XButton2 / pynput Button.x2) с настраиваемым интервалом.
  4. Ждёт появления надписи «Уничтожен: [Блуждающий Эйдос]» (YOLOv8n),
     затем возвращается по маршруту return, ждёт респаун и повторяет цикл.

Управление: F8 — старт, F10 — пауза/продолжить, F12 — стоп (ключи берутся из config.json).
Аварийный стоп: увести курсор в левый верхний угол (<= 5 px) или снять фокус
с окна игры.  При любом выходе все зажатые клавиши/кнопки отпускаются.

Запуск:  run.bat   (или  .venv\\Scripts\\python.exe bot.py [--cycles N])
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import mss
import numpy as np
import pyautogui
from pynput import keyboard
from pynput.mouse import Button, Controller as MouseController

import win_input
from vision import (BoundaryDetector, BossBarDetector, CompassReader, DeathDetector,
                    DeathScreenDetector, EchoPromptDetector, FinishPromptDetector, GateDetector,
                    CompassReading, ExitEntranceDetector, PlayerHealthDetector,
                    StartPointDetector, WaypointReader, normalize_frame)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / 'config.json'


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
class Logger:
    def __init__(self, log_dir=None):
        logs = Path(log_dir) if log_dir is not None else ROOT / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        self.dir = logs
        self.path = logs / f'session_{datetime.now():%Y%m%d_%H%M%S}.log'
        self._file = self.path.open('a', encoding='utf-8')

    def __call__(self, message: str):
        line = f'[{datetime.now():%H:%M:%S.%f}'[:-3] + f'] {message}'
        print(line, flush=True)
        self._file.write(line + '\n')
        self._file.flush()

    def close(self):
        try:
            self._file.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Global input with clean release / pause snapshot
# ---------------------------------------------------------------------------
BUTTON_MAP = {
    'left': Button.left, 'right': Button.right, 'middle': Button.middle,
    'x1': Button.x1, 'x2': Button.x2,
}
KEY_NAMES = ('w', 'a', 's', 'd', 'shift', 'space', 'ctrl', 'alt', 'f', '1')


class InputController:
    """Keyboard via scan-code SendInput, mouse via pynput Controller.

    The cursor is never moved: mouse buttons are sent at the current position.
    All pressed keys/buttons are tracked so pause and stop release them.
    keyboard_backend='pyautogui' can be set in config.json as a fallback.
    """

    def __init__(self, cfg: dict | None = None, log=None):
        cfg = cfg or {}
        self._log = log if log is not None else (lambda msg: print(msg, flush=True))
        self.keyboard_backend = str(cfg.get('keyboard_backend', 'sendinput')).lower()
        self.mouse = MouseController()
        self.keys_down: set[str] = set()
        self.buttons_down: set[str] = set()
        self._suspended_snapshot = None
        pyautogui.FAILSAFE = False   # our own explicit fail-safe check in Controls
        pyautogui.PAUSE = 0.0

    # -- keys ---------------------------------------------------------------
    def key_down(self, key: str):
        key = key.lower()
        if key not in self.keys_down:
            if self.keyboard_backend == 'pyautogui':
                pyautogui.keyDown(key)
            else:
                # Hardware scan code: works in DirectInput/raw-input games and
                # is independent of the RU/EN keyboard layout.
                if not win_input.key_down(key):
                    raise OSError(f'SendInput не отправил клавишу {key!r} '
                                  f'(код {ctypes.get_last_error()})')
            self.keys_down.add(key)

    def key_up(self, key: str):
        key = key.lower()
        if key not in self.keys_down:
            return True
        for _ in range(2):
            try:
                if self.keyboard_backend == 'pyautogui':
                    pyautogui.keyUp(key)
                    ok = True
                else:
                    ok = bool(win_input.key_up(key))
            except Exception:
                ok = False
            if ok:
                self.keys_down.discard(key)
                return True
        self._log(f'ВНИМАНИЕ: не удалось отпустить клавишу {key!r} после 2 попыток — '
                  'оставляю в списке зажатых.')
        return False

    # -- mouse buttons ------------------------------------------------------
    def button_down(self, button: str):
        button = button.lower()
        if button not in BUTTON_MAP:
            raise ValueError(f'неизвестная кнопка мыши: {button!r}')
        if button not in self.buttons_down:
            self.mouse.press(BUTTON_MAP[button])
            self.buttons_down.add(button)

    def button_up(self, button: str):
        button = button.lower()
        if button in self.buttons_down:
            try:
                self.mouse.release(BUTTON_MAP[button])
            except Exception:
                pass
            self.buttons_down.discard(button)

    def tap(self, button: str, hold_seconds: float):
        self.button_down(button)
        try:
            time.sleep(max(0.0, hold_seconds))
        finally:
            self.button_up(button)

    def key_tap(self, key: str, hold_seconds: float):
        self.key_down(key)
        try:
            time.sleep(max(0.0, hold_seconds))
        finally:
            self.key_up(key)

    def mouse_turn(self, dx: int, micro_step: int = 36, delay: float = 0.002):
        """Relative mouse motion used to turn the camera after a kill."""
        if not win_input.mouse_move_relative(int(dx), 0, micro_step, delay):
            raise OSError(f'SendInput не выполнил поворот мыши dx={dx}')

    # -- pause snapshot -----------------------------------------------------
    def suspend(self):
        """Remember what is held, then release everything for a pause."""
        if self._suspended_snapshot is None:
            self._suspended_snapshot = (set(self.keys_down), set(self.buttons_down))
        self.release_all()

    def resume(self):
        snap = self._suspended_snapshot
        self._suspended_snapshot = None
        if not snap:
            return
        keys, buttons = snap
        for key in keys:
            self.key_down(key)
        for button in buttons:
            self.button_down(button)

    def release_all(self):
        for button in list(self.buttons_down):
            try:
                self.mouse.release(BUTTON_MAP[button])
            except Exception:
                pass
        self.buttons_down.clear()
        for key in list(self.keys_down):
            for _ in range(3):
                try:
                    if self.keyboard_backend == 'pyautogui':
                        pyautogui.keyUp(key)
                        ok = True
                    else:
                        ok = bool(win_input.key_up(key))
                except Exception:
                    ok = False
                if ok:
                    self.keys_down.discard(key)
                    break
        # Belt and braces: release anything we might have lost track of.
        for key in KEY_NAMES:
            ok = False
            try:
                pyautogui.keyUp(key)
                ok = True
            except Exception:
                pass
            try:
                if win_input.key_up(key):
                    ok = True
            except Exception:
                pass
            if ok:
                self.keys_down.discard(key)
        if self.keys_down:
            self._log(f'ВНИМАНИЕ: после release_all всё ещё числятся зажатыми: '
                      f'{sorted(self.keys_down)}')
        for button in BUTTON_MAP.values():
            try:
                self.mouse.release(button)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Hotkeys / pause clock / fail-safe
# ---------------------------------------------------------------------------
class StopRequested(Exception):
    pass


class FailSafeStop(Exception):
    pass


class FocusLost(Exception):
    pass


def foreground_window_title() -> str:
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ''


def is_user_admin() -> bool:
    """True when the current process has administrator (elevated) rights."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class Controls:
    def __init__(self, cfg: dict, log: Logger):
        keys = cfg.get('keys', {})
        self.start_key = str(keys.get('start', 'f9')).lower()
        self.pause_key = str(keys.get('pause', 'f10')).lower()
        self.stop_key = str(keys.get('stop', 'f12')).lower()
        self.require_focus = bool(cfg.get('require_focus', True))
        self.window_title = str(cfg.get('window_title_contains', 'ArcheAge Chronicles'))
        self.fail_safe = bool(cfg.get('fail_safe_corner', True))
        self.start_event = threading.Event()
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.log = log
        self._lock = threading.Lock()
        self._pause_started = None
        self._paused_total = 0.0
        self._down_names = set()
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)

    def start(self):
        self.listener.start()

    def stop(self):
        try:
            self.listener.stop()
        except Exception:
            pass

    @staticmethod
    def _name(key):
        try:
            if isinstance(key, keyboard.Key):
                return key.name.lower()
            if key.char:
                return key.char.lower()
            return str(key).replace('Key.', '').lower()
        except Exception:
            return str(key).replace('Key.', '').lower()

    def _on_press(self, key):
        name = self._name(key)
        if name in self._down_names:
            return
        self._down_names.add(name)
        if name == self.start_key:
            self.start_event.set()
            self.log(f'{self.start_key.upper()} — старт получен')
        elif name == self.pause_key:
            if self.start_event.is_set():
                self.toggle_pause()
            else:
                self.log(f'{self.pause_key.upper()} работает после запуска '
                         f'({self.start_key.upper()})')
        elif name == self.stop_key:
            self.stop_event.set()
            self.log(f'{self.stop_key.upper()} — запрошена остановка')

    def _on_release(self, key):
        self._down_names.discard(self._name(key))

    def toggle_pause(self):
        with self._lock:
            now = time.monotonic()
            if self.pause_event.is_set():
                if self._pause_started is not None:
                    self._paused_total += now - self._pause_started
                    self._pause_started = None
                    self.pause_event.clear()
                    self.log(f'{self.pause_key.upper()} — продолжение')
            else:
                self._pause_started = now
                self.pause_event.set()
                self.log(f'{self.pause_key.upper()} — пауза (все кнопки будут отпущены '
                         'до продолжения)')

    def active_time(self) -> float:
        """Monotonic clock that stands still while paused."""
        with self._lock:
            if self.pause_event.is_set() and self._pause_started is not None:
                return self._pause_started - self._paused_total
            return time.monotonic() - self._paused_total

    def _check_fail_safe(self):
        if self.fail_safe:
            try:
                px, py = pyautogui.position()
                if px <= 5 and py <= 5:
                    self.stop_event.set()
                    raise FailSafeStop('курсор в левом верхнем углу (fail-safe)')
            except FailSafeStop:
                raise
            except Exception:
                pass

    def _check_focus(self):
        if self.require_focus:
            title = foreground_window_title()
            if self.window_title.lower() not in title.lower():
                self.stop_event.set()
                raise FocusLost(f'окно игры не в фокусе (активно: {title!r})')

    def checkpoint(self, inputs: InputController):
        """Called from every wait loop: handles stop, fail-safe, pause, focus."""
        if self.stop_event.is_set():
            raise StopRequested()
        self._check_fail_safe()
        self._check_focus()
        if self.pause_event.is_set():
            inputs.suspend()
            self.log('ПАУЗА: ввод приостановлен')
            while self.pause_event.is_set():
                if self.stop_event.is_set():
                    raise StopRequested()
                # Пауза не отключает защиту: потеря фокуса или курсор в углу
                # должны остановить бота, пока ввод ещё отпущен.
                self._check_fail_safe()
                self._check_focus()
                time.sleep(0.03)
            if self.stop_event.is_set():
                raise StopRequested()
            # Повторная проверка непосредственно перед восстановлением ввода:
            # не зажимаем клавиши/ЛКМ, если игра уже потеряла фокус.
            self._check_fail_safe()
            self._check_focus()
            inputs.resume()
            self.log('ПАУЗА снята: ввод восстановлен')

    def wait(self, seconds: float, inputs: InputController):
        deadline = self.active_time() + max(0.0, float(seconds))
        while True:
            self.checkpoint(inputs)
            remaining = deadline - self.active_time()
            if remaining <= 0:
                break
            time.sleep(min(0.008, remaining))
        self.checkpoint(inputs)

    def wait_for_start(self) -> bool:
        while not self.stop_event.is_set():
            if self.start_event.wait(0.05):
                return True
        return False


# ---------------------------------------------------------------------------
# Screen capture / routes
# ---------------------------------------------------------------------------
class ScreenGrabber:
    def __init__(self, monitor_index: int):
        self.sct = mss.MSS()
        monitors = self.sct.monitors
        idx = int(monitor_index)
        if idx < 1 or idx >= len(monitors):
            idx = 1 if len(monitors) > 1 else 0
        self.monitor = monitors[idx]

    def grab(self):
        raw = np.asarray(self.sct.grab(self.monitor))
        frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return frame

    def close(self):
        try:
            self.sct.close()
        except Exception:
            pass


def load_route(name: str, root=None):
    base = Path(root) if root is not None else ROOT
    path = base / 'routes' / f'{name}.json'
    if not path.exists():
        raise FileNotFoundError(f'нет маршрута {path}')
    events = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(events, list) or not events:
        raise ValueError(f'маршрут {name} пуст')
    return sorted(events, key=lambda e: float(e.get('t', 0.0)))


def play_route(name: str, inputs: InputController, controls: Controls, cfg: dict, log: Logger,
               on_tick=None, tick_interval: float = 0.07, root=None):
    """Replay a recorded route on the pause-aware clock.

    Keys: WASD + Shift.  Mouse buttons are accepted too (left/middle/right/x1/x2)
    so a route recorded by record_route.py can still be replayed.  If a route
    has no explicit Shift events and auto_run is enabled, Shift is held
    automatically whenever a movement key is down.
    """
    events = load_route(name, root)
    run_key = str(cfg.get('run_key', 'shift')).lower()
    auto_run = bool(cfg.get('auto_run', True))
    movement = {'w', 'a', 's', 'd'}
    allowed_keys = movement | {run_key}
    allowed_buttons = set(BUTTON_MAP)
    has_explicit_run = any(
        str(e.get('kind', '')).startswith('key_') and str(e.get('value', '')).lower().strip() == run_key
        for e in events)
    auto_shift = auto_run and not has_explicit_run

    log(f'Маршрут {name}: {len(events)} событий, ~{float(events[-1].get("t", 0)):.2f} с'
        + (', Shift удерживается автоматически' if auto_shift else ''))
    base = controls.active_time()
    next_tick = base
    try:
        for e in events:
            target = base + float(e.get('t', 0.0))
            while True:
                controls.checkpoint(inputs)
                now = controls.active_time()
                if now >= target:
                    break
                # Vision callback (e.g. the post-kill "F Завершить" prompt)
                # runs between route events.  Do not start a slow scan right
                # before a scheduled key event, so the key timing stays exact.
                if (on_tick is not None and now >= next_tick
                        and (target - now) > 0.12):
                    on_tick()
                    next_tick = controls.active_time() + max(0.01, tick_interval)
                    continue
                time.sleep(min(0.006, max(0.0, target - now)))
            controls.checkpoint(inputs)
            kind = e.get('kind')
            val = str(e.get('value', '')).lower().strip()
            if kind not in ('key_down', 'key_up', 'mouse_down', 'mouse_up'):
                continue
            if kind in ('key_down', 'key_up'):
                if val not in allowed_keys:
                    log(f'  пропущено событие маршрута: {kind} {val!r}')
                    continue
                if auto_shift and val in movement:
                    any_move = bool(inputs.keys_down & movement)
                    if kind == 'key_down':
                        inputs.key_down(val)
                        if not any_move:
                            inputs.key_down(run_key)
                    else:
                        inputs.key_up(val)
                        if not (inputs.keys_down & movement):
                            inputs.key_up(run_key)
                    continue
                if kind == 'key_down':
                    inputs.key_down(val)
                else:
                    inputs.key_up(val)
            else:
                if val not in allowed_buttons:
                    log(f'  пропущена кнопка маршрута: {val!r}')
                    continue
                if kind == 'mouse_down':
                    inputs.button_down(val)
                else:
                    inputs.button_up(val)
    finally:
        inputs.release_all()


# ---------------------------------------------------------------------------
# Bot logic
# ---------------------------------------------------------------------------
class BossFarmBot:
    def __init__(self, cfg: dict, log: Logger, profile_root=None):
        self.cfg = cfg
        self.log = log
        self.profile_root = Path(profile_root) if profile_root is not None else ROOT
        self.logs_dir = getattr(log, 'dir', ROOT / 'logs')
        self.inputs = InputController(cfg, log)
        self.controls = Controls(cfg, log)
        self.echo = EchoPromptDetector(cfg.get('echo', {}), self.profile_root)
        self.death = DeathDetector(cfg.get('death', {}), self.profile_root)
        ds_cfg = cfg.get('death_screen') or {}
        self.death_screen_cfg = ds_cfg
        self.death_screen = (DeathScreenDetector(ds_cfg, self.profile_root)
                             if bool(ds_cfg.get('enabled', False)) else None)
        self.bossbar = BossBarDetector(cfg.get('boss_bar', {}), self.profile_root)
        self.heal_cfg = cfg.get('player_heal') or {}
        self.player_health = (PlayerHealthDetector(self.heal_cfg)
                              if bool(self.heal_cfg.get('enabled', False)) else None)
        self.finish = FinishPromptDetector(cfg.get('finish', {}), self.profile_root)
        self.finish_cfg = cfg.get('finish', {})
        self.nav_cfg = cfg.get('heading_nav', {})
        self.exit_letter = str(self.nav_cfg.get('exit_letter', 'S')).upper()
        self.approach_letter = str(self.nav_cfg.get('approach_letter', 'N')).upper()
        self.compass = CompassReader(self.profile_root, float(self.nav_cfg.get('score_threshold', 0.60)))
        self.gate_cfg = cfg.get('gate', {})
        self.gate = GateDetector(self.gate_cfg, self.profile_root)
        self.boundary = BoundaryDetector(self.profile_root, self.gate_cfg)
        self.startpoint_cfg = cfg.get('startpoint', {})
        self.startpoint = StartPointDetector(self.profile_root, self.startpoint_cfg)
        self.gate_vision = ExitEntranceDetector(self.cfg.get('gate_vision') or {},
                                                  self.profile_root)
        wp_cfg = cfg.get('waypoint_nav') or {}
        self.waypoints = WaypointReader(self.profile_root) if bool(wp_cfg.get('enabled', False)) else None
        # Daytime "we reached water" cue: the game shows a swimming hint panel
        # («Движение | Поворот обзора | Подъём Q | Погружение и спуск E»)
        # while the character is in the lake.  Template from a live screenshot.
        self.swim_hint_tpl = None
        swim_path = self.profile_root / 'assets' / 'swim_hint_template.png'
        if swim_path.exists():
            self.swim_hint_tpl = cv2.imread(str(swim_path), cv2.IMREAD_GRAYSCALE)
        if self.gate.model_error:
            print(f'[vision] gate-модель: {self.gate.model_error}')
        self._finish_last_press = -1e9
        self._finish_frame_visible = False
        self._finish_seen = False
        self.screen = ScreenGrabber(cfg.get('monitor', 1))
        self.checks = 0

    # -- helpers ------------------------------------------------------------
    def _check_focus_now(self):
        if self.controls.require_focus:
            title = foreground_window_title()
            if self.controls.window_title.lower() not in title.lower():
                raise FocusLost(f'окно игры не в фокусе (активно: {title!r})')

    def _boss_diag(self, det) -> str:
        if not self.bossbar.require_name:
            return f'red_row={det.redness}'
        return (f'имя={det.name_score:.3f} (порог {self.bossbar.name_threshold:.2f}), '
                f'полоса={"bbox=" + str(det.bar_box) if det.bar_box else "нет"}, '
                f'red_row={det.redness}')

    def _maybe_heal(self, context: str, frame=None, max_attempts: int | None = None,
                    verbose: bool = True) -> bool:
        """При HP ниже порога нажать 1, проверить HP и повторять, пока не полегчает."""
        if getattr(self, 'player_health', None) is None:
            return False
        self.controls.checkpoint(self.inputs)
        if frame is None:
            frame = normalize_frame(self.screen.grab())
        reading = self.player_health.read(frame)
        if not reading.ok or reading.ratio is None:
            if verbose:
                self.log(f'HP персонажа: не удалось прочитать полосу ({context}) — лечение пропущено.')
            return False
        threshold = float(self.heal_cfg.get('threshold_ratio', 0.7))
        pct = reading.ratio * 100.0
        threshold_pct = threshold * 100.0
        if reading.ratio >= threshold:
            if verbose:
                self.log(f'HP персонажа {pct:.1f}% ({reading.fill_px}/{self.player_health.full_width} px) '
                         f'≥ {threshold_pct:.1f}% ({context}) — лечение не нужно.')
            return False
        key = str(self.heal_cfg.get('key', '1')).lower()
        hold = float(self.heal_cfg.get('hold_seconds', 0.08))
        verify_delay = max(0.0, float(self.heal_cfg.get('verify_delay_seconds', 0.35)))
        attempts = max(1, int(max_attempts if max_attempts is not None
                              else self.heal_cfg.get('max_attempts', 3)))
        current = reading
        for attempt in range(1, attempts + 1):
            self.log(f'HP персонажа {current.ratio * 100.0:.1f}% '
                     f'({current.fill_px}/{self.player_health.full_width} px) '
                     f'< {threshold_pct:.1f}% ({context}) — жму {key} '
                     f'(попытка {attempt}/{attempts}).')
            self.inputs.key_down(key)
            try:
                self.controls.wait(hold, self.inputs)
            finally:
                self.inputs.key_up(key)
            if verify_delay > 0:
                self.controls.wait(verify_delay, self.inputs)
            after = self.player_health.read(normalize_frame(self.screen.grab()))
            if not after.ok or after.ratio is None:
                self.log(f'HP: не удалось проверить лечение после {key} ({context}) — '
                         'пробую ещё раз.')
                continue
            if after.ratio >= threshold:
                self.log(f'HP персонажа {after.ratio * 100.0:.1f}% ≥ {threshold_pct:.1f}% — '
                         f'лечение сработало ({context}).')
                return True
            if after.ratio > current.ratio:
                self.log(f'HP выросло {current.ratio * 100.0:.1f}% → {after.ratio * 100.0:.1f}%, '
                         f'но ещё < {threshold_pct:.1f}% — жму {key} ещё раз.')
            else:
                self.log(f'HP не выросло ({current.ratio * 100.0:.1f}% → '
                         f'{after.ratio * 100.0:.1f}%) — жму {key} ещё раз.')
            current = after
        self.log(f'HP: лечение не довело здоровье до {threshold_pct:.1f}% за {attempts} попыток '
                 f'({context}).')
        return False

    def _respawn_after_death(self) -> bool:
        """Нажать F на экране смерти и дождаться возвращения полосы босса."""
        cfg = self.death_screen_cfg
        key = str(cfg.get('respawn_key', 'f')).lower()
        hold = max(0.0, float(cfg.get('respawn_key_hold_seconds', 0.08)))
        repeat = max(0.05, float(cfg.get('respawn_key_repeat_seconds', 1.0)))
        timeout = float(cfg.get('respawn_timeout_seconds', 20.0))
        bar_need = max(1, int((self.cfg.get('boss_bar') or {}).get('confirm_frames', 3)))
        start = self.controls.active_time()
        next_key = start
        hud_hits = 0
        while True:
            self.controls.checkpoint(self.inputs)
            now = self.controls.active_time()
            if now - start >= timeout:
                self.log(f'Возрождение: полоса босса не вернулась за {timeout:g} с '
                         f'после {key.upper()}.')
                return False
            frame = normalize_frame(self.screen.grab())
            ds = self.death_screen.detect(frame)
            if ds.visible:
                hud_hits = 0
                if now >= next_key:
                    self.log(f'Возрождение: жму {key.upper()} (возродиться поблизости).')
                    self.inputs.key_down(key)
                    try:
                        self.controls.wait(hold, self.inputs)
                    finally:
                        self.inputs.key_up(key)
                    now = self.controls.active_time()
                    next_key = now + repeat
            else:
                det = self.bossbar.analyze(frame)
                hud_hits = hud_hits + 1 if det.present else 0
                if hud_hits >= bar_need:
                    self.log(f'Возрождение выполнено: полоса босса снова видна '
                             f'({hud_hits}/{bar_need} подтверждений).')
                    return True
            self.controls.wait(0.05, self.inputs)

    def _turn_at_cycle_start(self) -> None:
        """Фиксированный разворот камеры в начале каждого цикла (по умолчанию 175°)."""
        wn = self.cfg.get('waypoint_nav') or {}
        dx = int(wn.get('cycle_start_turn_mouse_dx', 0))
        if dx == 0:
            return
        self.controls.checkpoint(self.inputs)
        degrees = dx * 180.0 / 3600.0
        self.log(f'Старт цикла: фиксированный разворот на {degrees:.0f}° '
                 f'(мышь dx={dx:+d}).')
        self.inputs.mouse_turn(dx, int(self.cfg.get('turn_mouse_micro_step', 36)),
                               float(self.cfg.get('turn_mouse_step_delay_seconds', 0.002)))
        self.controls.wait(float(self.cfg.get('turn_settle_seconds', 0.2)), self.inputs)

    def _tap_middle(self, hold_seconds: float) -> None:
        self.inputs.button_down('middle')
        try:
            self.controls.wait(max(0.0, float(hold_seconds)), self.inputs)
        finally:
            self.inputs.button_up('middle')

    def _engage_middle_target(self) -> None:
        """После остановки подождать engage_delay_seconds и один раз нажать СКМ."""
        self.inputs.key_up('w')
        self.inputs.key_up('shift')
        bar_cfg = self.cfg.get('boss_bar') or {}
        delay = max(0.0, float(bar_cfg.get('engage_delay_seconds', 1.5)))
        hold = float(bar_cfg.get('engage_middle_hold_seconds', 0.08))
        if delay > 0:
            self.log(f'  [СКМ] жду {delay:.1f} с после остановки перед нажатием.')
            self.controls.wait(delay, self.inputs)
        self.log('  [ввод] СКМ (средняя кнопка мыши) — 1 нажатие.')
        self._tap_middle(hold)
        # Атака начинается сразу после СКМ, без ожидания и повторной проверки HUD.
        self.inputs.button_down('left')
        self.log('  [ввод] ЛКМ зажата — атакую сразу после СКМ.')

    # -- compass / visual heading navigation --------------------------------
    def _save_nav_photo(self, frame: np.ndarray, tag: str):
        """Keep a debug frame of what the compass navigation saw."""
        try:
            path = self.logs_dir / f'nav_{datetime.now().strftime("%H%M%S")}_{tag}.jpg'
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return path
        except Exception:
            return None

    def _align_heading(self, letter: str, context: str) -> bool:
        """Turn the camera until compass letter S or N is centred.

        The old fixed mouse turn assumed the camera kept its original yaw.
        In a real fight attacks move the camera, so after victory the heading
        is not guaranteed.  Here we read the compass from the game frame and
        steer in a closed loop: if the wanted letter is visible, send the
        proportional mouse delta; otherwise step clockwise until it appears.
        """
        cfg = self.nav_cfg
        center = float(cfg.get('center_x', 960.0))
        tol = float(cfg.get('tolerance_px', 45.0))
        gain = float(cfg.get('mouse_counts_per_px', 2.2))
        step = int(cfg.get('step_mouse_dx', 300))
        max_pulses = int(cfg.get('max_pulses', 60))
        settle = float(cfg.get('settle_seconds', 0.14))
        pulse_cap = int(cfg.get('max_pulse_mouse_dx', 200))
        micro = int(cfg.get('micro_step', 36))
        delay = float(cfg.get('step_delay_seconds', 0.002))

        self.log(f'Навигация по компасу ({context}): ищу направление «{letter}».')
        best_score = -1.0
        best_x = None
        for attempt in range(max_pulses):
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            rd = self.compass.detect(frame, letter)
            if rd.found and rd.score > best_score:
                best_score = rd.score
                best_x = rd.x
            # Слабые совпадения (score .64–.75) — почти всегда ложные: на прогоне
            # 10:41 из-за них бот мотал камеру влево-вправо (1126→840→608→1173…)
            # и в итоге «нашёл» W на score 0.66 и пошёл в стену.  Такие чтения
            # игнорируем и продолжаем плавный поворот В ОДНУ сторону шагами.
            min_score = float(cfg.get('search_score_threshold', 0.0))
            if rd.found and rd.score < min_score:
                self.log(f'Компас ({context}): «{letter}» слабое совпадение '
                         f'score={rd.score:.2f} < {min_score:.2f} → считаю, что не видна, '
                         f'продолжаю поворот.')
                rd = CompassReading(False, letter, rd.score)
            order_bad = None
            if rd.found and rd.x is not None:
                # Буквы на ленте компаса слева направо идут строго по кругу
                # N → E → S → W → N.  22:49: ложное «W» (0.69, x=1058) встало
                # между N (780) и E (1149) — порядок N,W,E невозможен → это
                # не W.  А в 09:42 настоящие S (686, 0.96) и W (887, 0.91)
                # стоят в правильном порядке S→W: сравнивать score нельзя
                # (S просто совпадает увереннее) — проверяем только порядок.
                idx = {'N': 0, 'E': 1, 'S': 2, 'W': 3}
                shown = [(rd.x, idx[letter])]
                for other in ('N', 'E', 'S', 'W'):
                    if other == letter:
                        continue
                    od = self.compass.detect(frame, other)
                    if od.found and od.x is not None and od.score >= 0.6:
                        shown.append((od.x, idx[other]))
                shown.sort()
                seq = [v for _, v in shown]
                adv = sum((seq[i + 1] - seq[i]) % 4 for i in range(len(seq) - 1))
                if adv > 3:
                    order_bad = adv
            if order_bad is not None:
                self.log(f'Компас ({context}): «{letter}» score={rd.score:.2f} '
                         f'x={rd.x:.0f} отвергнута — порядок букв на ленте '
                         f'невозможен (adv={order_bad}) → ищу дальше, '
                         f'мышь dx={step:+d}.')
                dx = step
            elif rd.found and rd.x is not None and abs(rd.x - center) <= tol:
                self.log(f'Компас: «{letter}» по центру (score={rd.score:.2f}, '
                         f'x={rd.x:.0f}, отклонение {rd.x - center:+.0f} px) — '
                         f'направление найдено, {context}.')
                self._save_nav_photo(frame, f'{context}_{letter}_ok')
                return True

            elif rd.found and rd.x is not None:
                # +dx (mouse to the right) turns the camera clockwise (heading
                # increases); a positive offset means the wanted letter is to
                # the right of centre, so turn right to bring it to the middle.
                # (Live log 14:38: negative dx moved S away; +dx was right.)
                dx = int(round((rd.x - center) * gain))
                dx = max(-pulse_cap, min(pulse_cap, dx))
                if 0 < abs(dx) < 40:
                    dx = 40 if dx > 0 else -40
                self.log(f'Компас ({context}): «{letter}» x={rd.x:.0f}, '
                         f'отклонение {rd.x - center:+.0f} px, score={rd.score:.2f} '
                         f'→ мышь dx={dx:+d}.')
            else:
                dx = step
                self.log(f'Компас ({context}): «{letter}» в кадре не видна '
                         f'(score={rd.score:.2f}) → поиск, мышь dx={dx:+d}.')
            self.inputs.mouse_turn(dx, micro, delay)
            # Поисковый поворот (буква не видна/отвергнута) — пауза 4 с,
            # чтобы осмотреться: повернул → подождал 4 с → ищу снова.
            searching = (order_bad is not None) or (not rd.found) or (rd.x is None)
            self.controls.wait(float(cfg.get('search_pause_seconds', 4.0)) if searching
                               else settle, self.inputs)

        frame = normalize_frame(self.screen.grab())
        self._save_nav_photo(frame, f'{context}_{letter}_fail')
        self.log(f'Компас: НЕ удалось вывести «{letter}» в центр за {max_pulses} импульсов. '
                 f'Лучший score={best_score:.2f} (x={best_x}).')
        return False

    # -- YOLO-детектор выхода/входа -----------------------------------------
    def _align_to_gate(self, cls_id: int, context: str, coarse_limit=None) -> bool:
        """Найти визуально «выход» (0) или «вход» (1) и центрировать его.

        Две фазы:
          1) КОРСЕТНЫЙ ПОИСК — крутим камеру шагом search_mouse_dx (пауза
             search_pause_seconds), пока детектор не увидит bbox цели.
          2) ТОНКАЯ ЦЕНТРОВКА — когда bbox появился, доводим его центр к центру
             экрана МАЛЕНЬКИМИ поворотами, перехватывая кадры подряд. Если
             детектор на пару кадров «мигнул» и bbox пропал, мы НЕ возвращаемся
             к грубому поиску, а делаем крошечный доворот в ту же сторону, что
             уменьшала отклонение, и пробуем снова. Возврат к грубому поиску —
             только после misses_before_research промахов подряд (цель и правда
             потеряна).
        """
        gv = getattr(self, 'gate_vision', None)
        if gv is None or not gv.available():
            return False
        cfg = self.cfg.get('gate_vision') or {}
        center = float(cfg.get('center_x', 960.0))
        tol = float(cfg.get('tolerance_px', 60.0))
        gain = float(self.nav_cfg.get('mouse_counts_per_px', 0.9))
        cap = int(cfg.get('max_pulse_mouse_dx', 80))
        step = int(cfg.get('search_mouse_dx', 120))
        attempts = int(cfg.get('max_pulses', 40))
        coarse_cap = int(cfg.get('coarse_max_pulses', 30))
        if coarse_limit is not None:
            coarse_cap = int(coarse_limit)
        settle = float(cfg.get('settle_seconds', 0.3))
        search_pause = float(cfg.get('search_pause_seconds', 2.0))
        misses_before_research = int(cfg.get('misses_before_research', 3))
        micro = int(self.nav_cfg.get('micro_step', 36))
        delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        name = 'выход' if cls_id == 0 else 'вход'
        self.log(f'Видеопоиск: ищу «{name}» ({context}).')
        found_once = False
        last_dir = 0          # последний нормальный (центрирующий) поворот
        consecutive_miss = 0
        coarse_n = 0
        for attempt in range(attempts):
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            det = gv.detect(frame, cls_id)
            if det is None:
                if not found_once:
                    # --- фаза грубого поиска ---
                    if coarse_n >= coarse_cap:
                        self.log(f'Видеопоиск ({context}): «{name}» не нашёлся за '
                                 f'{coarse_cap} шагов поиска — выход из поиска.')
                        break
                    self.log(f'Видеопоиск ({context}): «{name}» не виден → поворот, '
                             f'мышь dx={step:+d}.')
                    self.inputs.mouse_turn(step, micro, delay)
                    self.controls.wait(search_pause, self.inputs)
                    coarse_n += 1
                    continue
                # --- цель была найдена, но «мигнула»: нежный доворот вперёд ---
                consecutive_miss += 1
                if consecutive_miss >= misses_before_research:
                    found_once = False
                    consecutive_miss = 0
                    coarse_n = 0
                    self.log(f'Видеопоиск ({context}): «{name}» потерян, возврат к '
                             f'поиску (поворот dx={step:+d}).')
                    self.inputs.mouse_turn(step, micro, delay)
                    self.controls.wait(search_pause, self.inputs)
                    coarse_n += 1
                    continue
                nudge = int((last_dir if last_dir != 0 else step) * 0.4)
                self.log(f'Видеопоиск ({context}): «{name}» мигнул — нежный '
                         f'доворот dx={nudge:+d} (удержание).')
                self.inputs.mouse_turn(nudge, micro, delay)
                self.controls.wait(settle, self.inputs)
                continue
            # --- bbox есть ---
            consecutive_miss = 0
            if not found_once:
                found_once = True
                self._save_nav_photo(frame, f'{context}_{name}_first')
            x1, y1, x2, y2, cfd, _ = det
            cx = (x1 + x2) / 2.0
            off = cx - center
            if abs(off) <= tol:
                self.log(f'Видеопоиск: «{name}» по центру (conf={cfd:.2f}, '
                         f'bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}), '
                         f'отклонение {off:+.0f} px) — {context}.')
                self._save_nav_photo(frame, f'{context}_{name}_vision_ok')
                return True
            dx = int(round(off * gain))
            dx = max(-cap, min(cap, dx))
            if 0 < abs(dx) < 40:
                dx = 40 if dx > 0 else -40
            self.log(f'Видеопоиск ({context}): «{name}» conf={cfd:.2f} '
                     f'x={cx:.0f}, отклонение {off:+.0f} px → мышь dx={dx:+d}.')
            self.inputs.mouse_turn(dx, micro, delay)
            last_dir = dx
            self.controls.wait(settle, self.inputs)
        self.log(f'Видеопоиск: «{name}» не удалось отцентрировать за {attempts} импульсов.')
        return False

    # -- вход после воды: YOLO-поиск / разворот по компасу / визуальный проход ---
    def _entrance_phase_after_water(self) -> bool:
        """После воды: YOLO-поиск входа → (опц.) компас E → полный YOLO-поиск → ход к входу.

        Порядок (решение владельца):
          1) короткий YOLO-поиск входа (класс 1) — до 12 импульсов поворота;
          2) если не найден и gate_vision.entrance_compass_fallback=true — один
             разворот по компасу на approach_letter (E) через _align_heading
             (только стартовый ориентир; в ходьбе компас не участвует);
          3) после разворота — снова YOLO-поиск входа полным сектором
             (coarse_max_pulses = 32);
          4) если и тогда не найден — лог «вход не найден, продолжаю по маршруту»,
             выход из фазы без исключения.
        При успехе — _walk_to_entrance_yolo(): W+Shift с подруливанием по YOLO.
        """
        gv_cfg = self.cfg.get('gate_vision') or {}
        short_pulses = int(gv_cfg.get('entrance_search_pulses', 12))
        self.log(f'Вход после воды: YOLO-поиск входа (класс 1), стартовый сектор '
                 f'{short_pulses} импульсов.')
        found = self._align_to_gate(1, 'вход после воды (стартовый сектор)',
                                    coarse_limit=short_pulses)

        if not found and bool(gv_cfg.get('entrance_compass_fallback', False)):
            self.log('Вход после воды: YOLO не нашёл вход в стартовом секторе — '
                     f'один разворот по компасу «{self.approach_letter}» '
                     '(стартовый ориентир на вход).')
            turned = False
            try:
                turned = bool(self._align_heading(self.approach_letter,
                                                  'стартовый ориентир на вход'))
            except Exception as exc:  # RuntimeError компаса не должен ронять цикл
                self.log(f'Компас: разворот на вход не удался ({exc}) — '
                         'продолжаю YOLO-поиск.')
            if not turned:
                self.log('Компас: стартовый ориентир на вход не подтвердился — '
                         'пробую YOLO-поиск полным сектором.')
            found = self._align_to_gate(1, 'вход после разворота по компасу (полный сектор)')

        if not found:
            self.log('вход не найден, продолжаю по маршруту')
            return False

        self._walk_to_entrance_yolo()
        return True

    def _walk_to_entrance_yolo(self) -> bool:
        """Ход к входу по YOLO (класс 1): W+Shift + подруливание каждые 0.5 с.

        Остановка прохода:
          • bbox входа по высоте >= 25% высоты кадра (вход близко/пройден);
          • вход пропал из детекции на 3 с.
        Если вход пропал — до 2 с держим последнее направление (W+Shift, без
        подруливания), затем снова ищем вход через _align_to_gate(1).  Если
        повторный поиск не удался — проход остановлен (без исключения).
        """
        gv = getattr(self, 'gate_vision', None)
        if gv is None or not gv.available():
            return False
        gv_cfg = self.cfg.get('gate_vision') or {}
        wc = self.cfg.get('walk_center') or {}
        center = float(gv_cfg.get('center_x', 960.0))
        tol = float(gv_cfg.get('tolerance_px', 50.0))
        gain = float(self.nav_cfg.get('mouse_counts_per_px', 0.9))
        cap = int(gv_cfg.get('max_pulse_mouse_dx', 80))
        micro = int(self.nav_cfg.get('micro_step', 36))
        delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        interval = float(wc.get('interval_seconds', 0.5))
        stop_height = float(gv_cfg.get('entrance_walk_stop_height', 0.25))
        lost_after = float(gv_cfg.get('entrance_walk_lost_seconds', 3.0))
        hold_dir = float(gv_cfg.get('entrance_walk_hold_seconds', 2.0))
        max_walk = float(gv_cfg.get('entrance_walk_max_seconds', 120.0))
        shift_gap = float(self.cfg.get('shift_delay_seconds', 0.08))
        shift_repress = float(self.cfg.get('shift_repress_seconds', 3.0))

        start = self.controls.active_time()
        self.log('Вход найден (YOLO): иду W+Shift к входу, подруливаю каждые '
                 f'{interval:.1f} с, стоп при bbox ≥ {stop_height*100:.0f}% высоты кадра '
                 f'или потере входа на {lost_after:.0f} с.')
        self.inputs.key_down('w')
        self.controls.wait(shift_gap, self.inputs)
        self.inputs.key_down('shift')
        self.log(f'  [ввод] зажаты: {sorted(self.inputs.keys_down)}')
        last_seen = start
        next_nudge = 0.0
        next_shift = start + shift_repress
        researched = False
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                now = self.controls.active_time()
                if now - start >= max_walk:
                    self.log(f'Вход: проход не завершился за {max_walk:.0f} с — стоп (страховка).')
                    break
                frame = normalize_frame(self.screen.grab())
                det = gv.detect(frame, 1)
                if det is not None:
                    last_seen = now
                    researched = False
                    x1, y1, x2, y2, cfd, _ = det
                    box_h = y2 - y1
                    if box_h >= stop_height * frame.shape[0]:
                        self.log(f'Вход: bbox {box_h:.0f} px ≥ {stop_height*100:.0f}% высоты кадра — '
                                 'вход пройден (стоп).')
                        self._save_nav_photo(frame, 'entrance_walk_done')
                        break
                    if now >= next_nudge:
                        cx = (x1 + x2) / 2.0
                        err = cx - center
                        if abs(err) > tol:
                            dx = int(round(err * gain))
                            dx = max(-cap, min(cap, dx))
                            if 0 < abs(dx) < 20:
                                dx = 20 if dx > 0 else -20
                            self.log(f'Вход: ВИЗУАЛЬНО центрирую вход (bbox x={cx:.0f}, '
                                     f'conf={cfd:.2f}, отклонение {err:+.0f} px) → мышь dx={dx:+d}.')
                            self.inputs.mouse_turn(dx, micro, delay)
                        next_nudge = now + interval
                else:
                    lost_for = now - last_seen
                    if lost_for >= lost_after:
                        self.log(f'Вход: пропал из детекции на {lost_after:.1f} с — '
                                 'останавливаю проход.')
                        self._save_nav_photo(frame, 'entrance_walk_lost')
                        break
                    if lost_for >= hold_dir and not researched:
                        researched = True
                        self.log(f'Вход пропал — держал направление {hold_dir:.0f} с, '
                                 'снова ищу вход.')
                        self.inputs.key_up('w')
                        self.inputs.key_up('shift')
                        ok = self._align_to_gate(1, 'вход пропал — повторный поиск')
                        if not ok:
                            self.log('Вход: повторный поиск не удался — проход остановлен.')
                            break
                        self.inputs.key_down('w')
                        self.controls.wait(shift_gap, self.inputs)
                        self.inputs.key_down('shift')
                        now = self.controls.active_time()
                        last_seen = now
                        next_nudge = now
                        next_shift = now + shift_repress
                if now >= next_shift:
                    self.inputs.key_up('shift')
                    self.controls.wait(0.03, self.inputs)
                    self.inputs.key_down('shift')
                    self.log(f'  Shift перезажат повторно (каждые {shift_repress:.0f} с).')
                    next_shift = now + shift_repress
                time.sleep(0.02)
        finally:
            self.inputs.key_up('w')
            self.inputs.key_up('shift')
        return True

    # ===== v7: навигация по пронумерованным меткам компаса (1, 2, 3) =======
    def _wp_steer_once(self, num: int, context: str, frame=None):
        """Один кадр: если метка num видна — довернуть к центру (малый шаг мыши)."""
        if frame is None:
            frame = normalize_frame(self.screen.grab())
        # Для подруливания нужен только x метки, цифры расстояния не читаем.
        det = self.waypoints.detect(frame, read_distance=False).get(num)
        if det is None:
            return None
        cfg = self.cfg.get('waypoint_nav') or {}
        center = float(cfg.get('center_x', 960.0))
        tol = float(cfg.get('tolerance_px', 30.0))
        cap = int(cfg.get('steer_max_dx', 80))
        gain = float(cfg.get('steer_gain', 0.9))
        err = det.center_x - center
        if abs(err) > tol:
            dx = int(round(err * gain))
            dx = max(-cap, min(cap, dx))
            if 0 < abs(dx) < 6:
                dx = 6 if dx > 0 else -6
            self.log(f'{context}: метка {num} x={det.center_x:.0f} '
                     f'(отклонение {err:+.0f} px) → мышь dx={dx:+d}.')
            self.inputs.mouse_turn(dx, int(self.nav_cfg.get('micro_step', 36)),
                                   float(self.nav_cfg.get('step_delay_seconds', 0.002)))
        return det

    def _wp_align(self, num: int, context: str, attempts: int = 60, proxy_marker=None):
        """Развернуть камеру так, чтобы метка num встала в центр (x=center_x).

        Если метки не видно на полосе — быстрый поиск поворотом мыши
        (search_mouse_dx за импульс). Возвращает Waypoint или None.

        proxy_marker используется только после возврата по метке 2: если метка
        num полностью скрыта за соседней меткой (например, ① за ②), наводимся
        по её видимому положению. Как только num снова видна, приоритет у неё.
        """
        cfg = self.cfg.get('waypoint_nav') or {}
        center = float(cfg.get('center_x', 960.0))
        tol = float(cfg.get('tolerance_px', 30.0))
        search_dx = int(cfg.get('search_mouse_dx', 240))
        settle = float(cfg.get('settle_seconds', 0.12))
        search_settle = float(cfg.get('search_settle_seconds', 0.35))
        cap = int(cfg.get('steer_max_dx', 80))
        gain = float(cfg.get('steer_gain', 0.9))
        micro = int(self.nav_cfg.get('micro_step', 36))
        delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        proxy_radius = float(cfg.get('overlap_proxy_radius_px', 80.0))
        proxy_logged = False
        for _ in range(attempts):
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            # Для наведения на метку расстояние над ней не требуется.
            marks = self.waypoints.detect(frame, read_distance=False)
            d = marks.get(num)
            used_proxy = False
            if d is None and proxy_marker is not None:
                p = marks.get(proxy_marker)
                # Только рядом с центром: значит ② и ① действительно сошлись
                # на компасе, а не просто ② видна где-то в стороне.
                if p is not None and abs(p.center_x - center) <= proxy_radius:
                    d = p
                    used_proxy = True
                if used_proxy and not proxy_logged:
                    self.log(f'{context}: метка {num} скрыта/совпадает с меткой {proxy_marker} — '
                             f'навожусь по метке {proxy_marker} как по ориентиру.')
                    proxy_logged = True
            if d is not None:
                err = d.center_x - center
                if abs(err) <= tol:
                    if used_proxy:
                        self.log(f'{context}: ориентир {proxy_marker} в центре '
                                 f'(x={d.center_x:.0f}); начинаю движение, метка {num} появится по пути.')
                    else:
                        self.log(f'{context}: метка {num} в центре (x={d.center_x:.0f}).')
                    return d
                dx = int(round(err * gain))
                dx = max(-cap, min(cap, dx))
                if 0 < abs(dx) < 6:
                    dx = 6 if dx > 0 else -6
                self.inputs.mouse_turn(dx, micro, delay)
            else:
                self.inputs.mouse_turn(search_dx, micro, delay)
                self.controls.wait(search_settle, self.inputs)
                continue
            self.controls.wait(settle, self.inputs)
        self.log(f'{context}: метка {num} не найдена за {attempts} попыток.')
        return None

    def _wp_align_retry(self, num: int, context: str, rounds: int = 3, proxy_marker=None):
        """Несколько раундов _wp_align (поиск метки); None — не нашли."""
        for k in range(rounds):
            d = self._wp_align(num, context if k == 0 else f'{context} (попытка {k + 1})',
                               proxy_marker=proxy_marker)
            if d is not None:
                return d
            self.log(f'{context}: метка {num} не найдена (попытка {k + 1}/{rounds}).')
        return None
    def _wp_walk_to_boss(self, num: int = 1, timeout: float | None = None) -> bool:
        """W+Shift к метке num (①) до появления полосы босса (+ extra секунд).

        timeout=None — использовать boss_appear_timeout_seconds; число — явный
        лимит активного времени (10 с для подхода после возврата по метке 2).
        """
        cfg = self.cfg
        timeout = float(timeout if timeout is not None
                        else cfg.get('boss_appear_timeout_seconds', 30.0))
        extra = float(cfg.get('approach_after_bar_seconds', 0.0))
        bar_need = max(1, int((cfg.get('boss_bar') or {}).get('confirm_frames', 2)))
        wc = cfg.get('walk_center') or {}
        interval = float(wc.get('interval_seconds', 0.5))
        shift_repress = float(cfg.get('shift_repress_seconds', 3.0))
        start = self.controls.active_time()
        self.inputs.key_down('w')
        self.controls.wait(float(cfg.get('shift_delay_seconds', 0.08)), self.inputs)
        self.inputs.key_down('shift')
        self.log(f'Подход к боссу: иду по метке компаса {num} (W+Shift, подруливание каждые {interval:.1f} с).')
        self.log(f'  [ввод] зажаты: {sorted(self.inputs.keys_down)}')
        bar_seen_at = None
        bb_streak = 0
        next_steer = 0.0
        next_shift = shift_repress
        stuck_after = float((cfg.get('waypoint_nav') or {}).get('stuck_seconds', 5.0))
        shift_gap = float(cfg.get('shift_delay_seconds', 0.08))
        last_dist = None
        last_change = 0.0
        prev_small = None
        last_motion = 0.0
        escape_scenario = 0
        full_unstick = bool((cfg.get('waypoint_nav') or {}).get(
            'unstick_three_stage_enabled', False))
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                elapsed = self.controls.active_time() - start
                if elapsed >= timeout:
                    self.log(f'Подход: полоса босса не появилась за {timeout:.0f} с — стоп.')
                    self._save_nav_photo(normalize_frame(self.screen.grab()), 'wp_approach_timeout')
                    return False
                frame = normalize_frame(self.screen.grab())
                d_now = self.waypoints.detect(frame).get(num)
                dist_now = d_now.distance if d_now is not None else None
                distance_stuck = False
                if dist_now is not None:
                    if last_dist is None or dist_now != last_dist:
                        last_dist = dist_now
                        last_change = elapsed
                    elif elapsed - last_change >= stuck_after:
                        distance_stuck = True
                small = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_small is not None and float(np.mean(np.abs(small - prev_small))) > 0.8:
                    last_motion = elapsed
                prev_small = small
                motion_stuck = elapsed - last_motion >= stuck_after
                if distance_stuck or motion_stuck:
                    reasons = []
                    if distance_stuck:
                        reasons.append(f'расстояние до метки {num} не меняется '
                                       f'({dist_now} м, {elapsed - last_change:.0f} с)')
                    if motion_stuck:
                        reasons.append(f'картинка не меняется ({elapsed - last_motion:.0f} с)')
                    if full_unstick:
                        self.log(f'Подход: застревание — {"; ".join(reasons)}; '
                                 f'сценарий выхода {escape_scenario + 1}/4.')
                        escape_scenario = self._wp_unstick(escape_scenario)
                    else:
                        self.log(f'Подход: застревание — {"; ".join(reasons)}; жму Space ×3.')
                        self._wp_jump_unstick()
                    # После манёвра снова бежим к цели и заново замеряем прогресс.
                    self.inputs.key_down('w')
                    self.controls.wait(shift_gap, self.inputs)
                    self.inputs.key_down('shift')
                    elapsed = self.controls.active_time() - start
                    last_dist = None
                    last_change = elapsed
                    last_motion = elapsed
                    prev_small = None
                    next_shift = elapsed + shift_repress
                    continue
                if bar_seen_at is None:
                    det = self.bossbar.analyze(frame)
                    bb_streak = bb_streak + 1 if det.present else 0
                    if bb_streak >= bar_need:
                        bar_seen_at = elapsed
                        label = ('босс подтверждён (имя + полоса)'
                                 if self.bossbar.require_name else 'полоса босса появилась')
                        self.log(f'Подход: {label} через {elapsed:.2f} с '
                                 f'(подтверждений {bb_streak}/{bar_need}, {self._boss_diag(det)}).')
                        self._save_nav_photo(frame, 'boss_confirmed')
                        bar_cfg = cfg.get('boss_bar') or {}
                        if bool(bar_cfg.get('engage_middle_click', False)):
                            self.inputs.key_up('w')
                            self.inputs.key_up('shift')
                            self._engage_middle_target()
                        if extra <= 0:
                            return True
                if bar_seen_at is not None and elapsed >= bar_seen_at + extra:
                    self.log(f'Подход: добежал до босса (ещё {extra:.1f} с после полосы) — начинаю бой.')
                    return True
                if elapsed >= next_shift:
                    self.inputs.key_up('shift')
                    self.controls.wait(0.03, self.inputs)
                    self.inputs.key_down('shift')
                    self.log(f'  Shift перезажат повторно (каждые {shift_repress:.0f} с).')
                    next_shift = elapsed + shift_repress
                if elapsed >= next_steer:
                    self._wp_steer_once(num, 'Вход к боссу (метка 1)', frame)
                    next_steer = elapsed + interval
                time.sleep(0.03)
        finally:
            self.inputs.key_up('w')
            self.inputs.key_up('shift')

    def _unstick_delay(self, seconds: float, jitter: bool) -> float:
        """Небольшой случайный разброс длительности нажатия для выхода у метки 2."""
        seconds = max(0.0, float(seconds))
        if not jitter:
            return seconds
        wn = self.cfg.get('waypoint_nav') or {}
        ratio = min(0.9, max(0.0, float(wn.get('unstick_jitter_ratio', 0.15))))
        if ratio <= 0:
            return seconds
        return max(0.0, seconds * (1.0 + random.uniform(-ratio, ratio)))

    def _wp_jump_unstick(self, jitter: bool = False) -> None:
        """Space ×N на месте; W+Shift отпускаются, вызывающий код зажимает их снова."""
        wn = self.cfg.get('waypoint_nav') or {}
        jumps = max(1, int(wn.get('unstick_jumps', 3)))
        hold = float(wn.get('unstick_jump_hold_seconds', 0.08))
        pause = float(wn.get('unstick_jump_pause_seconds', 0.15))
        self.inputs.key_up('w')
        self.inputs.key_up('shift')
        try:
            for _ in range(jumps):
                self.inputs.key_down('space')
                self.controls.wait(self._unstick_delay(hold, jitter), self.inputs)
                self.inputs.key_up('space')
                self.controls.wait(self._unstick_delay(pause, jitter), self.inputs)
        finally:
            self.inputs.key_up('space')

    def _wp_unstick(self, scenario: int = 0) -> int:
        """Один из четырёх сценариев выхода из застревания.

        0 — три прыжка на месте (Space ×3);
        1 — шаг влево (A) с прыжком;
        2 — шаг вправо (D) с прыжком;
        3 — одновременно назад-влево (S+A) на unstick_sa_seconds (1.7 с).
        Возвращает номер следующего сценария (0→1→2→3→0). Длительности немного
        рандомизируются (unstick_jitter_ratio). W+Shift отпускаются; вызывающий
        код снова зажимает их после манёвра.
        """
        wn = self.cfg.get('waypoint_nav') or {}
        scenarios = 4
        scenario = int(scenario) % scenarios
        jumps = max(1, int(wn.get('unstick_jumps', 3)))
        hold = float(wn.get('unstick_jump_hold_seconds', 0.08))
        side_seconds = max(0.0, float(wn.get('unstick_side_seconds', 1.6)))
        sa_seconds = max(0.0, float(wn.get('unstick_sa_seconds', 1.7)))
        self.inputs.key_up('w')
        self.inputs.key_up('shift')
        try:
            if scenario == 0:
                self.log(f'  Выход [1/{scenarios}]: прыжки на месте Space ×{jumps}.')
                self._wp_jump_unstick(jitter=True)
            elif scenario in (1, 2):
                side_key = 'a' if scenario == 1 else 'd'
                side_name = 'влево' if scenario == 1 else 'вправо'
                actual_side = self._unstick_delay(side_seconds, True)
                self.log(f'  Выход [{scenario + 1}/{scenarios}]: {side_key.upper()} + прыжок, '
                         f'{side_name} {actual_side:.2f} с.')
                self.inputs.key_down(side_key)
                self.inputs.key_down('space')
                jump_hold = min(self._unstick_delay(hold, True), actual_side)
                self.controls.wait(jump_hold, self.inputs)
                self.inputs.key_up('space')
                rest = actual_side - jump_hold
                if rest > 0:
                    self.controls.wait(rest, self.inputs)
            else:
                actual_sa = self._unstick_delay(sa_seconds, True)
                self.log(f'  Выход [4/{scenarios}]: S+A одновременно, назад-влево '
                         f'{actual_sa:.2f} с.')
                self.inputs.key_down('s')
                self.inputs.key_down('a')
                try:
                    self.controls.wait(actual_sa, self.inputs)
                finally:
                    self.inputs.key_up('a')
                    self.inputs.key_up('s')
            return (scenario + 1) % scenarios
        finally:
            self.inputs.key_up('space')
            self.inputs.key_up('a')
            self.inputs.key_up('d')
            self.inputs.key_up('s')

    def _wp_walk(self, num: int, context: str, timeout: float, stop_check,
                 min_walk: float = 0.0, read_distance: bool = True) -> bool:
        """W+Shift к метке num; stop_check(frame) -> True — остановиться.

        Если расстояние или картинка не меняются stuck_seconds: для метки 2
        в профиле с waypoint_nav.unstick_three_stage_enabled выполняем сценарии
        Space×3 → A+прыжок → D+прыжок (с небольшим разбросом длительностей);
        для остальных целей и профилей — только Space×3, как раньше.
        Для метки 3: если пробежали её (расстояние выросло после близкого или
        метка пропала после дистанции <= 5 м) — останавливаемся; дальше цикл
        сам разворачивает камеру на метку 1.

        read_distance=False — не читать цифры над метками (остановка по
        исчезновению самой метки 2).
        """
        cfg = self.cfg
        wc = cfg.get('walk_center') or {}
        interval = float(wc.get('interval_seconds', 0.5))
        shift_repress = float(cfg.get('shift_repress_seconds', 3.0))
        shift_gap = float(cfg.get('shift_delay_seconds', 0.08))
        stuck_after = float((cfg.get('waypoint_nav') or {}).get('stuck_seconds', 5.0))
        start = self.controls.active_time()
        self.inputs.key_down('w')
        self.controls.wait(shift_gap, self.inputs)
        self.inputs.key_down('shift')
        self.log(f'{context}: иду W+Shift по метке компаса {num}, '
                 f'подруливание каждые {interval:.1f} с.')
        next_steer = 0.0
        next_shift = shift_repress
        last_dist = None
        last_change = 0.0
        min3 = None
        prev_small = None
        last_motion = 0.0
        escape_scenario = 0
        last_unstick_at = 0.0
        full_unstick = bool((cfg.get('waypoint_nav') or {}).get(
            'unstick_three_stage_enabled', False))
        three_stage_unstick = (num == 2 and full_unstick)
        unstick_fallback_after = float((cfg.get('waypoint_nav') or {}).get(
            'unstick_fallback_seconds', 0.0))
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                elapsed = self.controls.active_time() - start
                if elapsed >= timeout:
                    self.log(f'{context}: таймаут {timeout:.0f} с у метки {num} — стоп.')
                    return False
                if escape_scenario != 0 and elapsed - last_unstick_at >= 2.0 * stuck_after:
                    escape_scenario = 0
                frame = normalize_frame(self.screen.grab())
                if elapsed >= min_walk and stop_check(frame):
                    self.log(f'{context}: условие остановки выполнено (метка {num}).')
                    return True
                d_now = self.waypoints.detect(frame, read_distance=read_distance).get(num)
                dist_now = d_now.distance if d_now is not None else None
                distance_stuck = False
                if dist_now is not None:
                    if last_dist is None or dist_now != last_dist:
                        last_dist = dist_now
                        last_change = elapsed
                    elif elapsed - last_change >= stuck_after:
                        distance_stuck = True
                small = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_small is not None and float(np.mean(np.abs(small - prev_small))) > 0.8:
                    last_motion = elapsed
                prev_small = small
                motion_stuck = elapsed - last_motion >= stuck_after
                # Страховка для метки 2: анимации травы/пыли/щита могут постоянно
                # менять картинку, поэтому таймер без реального исчезновения метки
                # заставляет пробовать сценарии выхода даже при «живой» картинке.
                watchdog_stuck = (three_stage_unstick and unstick_fallback_after > 0 and
                                  elapsed - last_unstick_at >= unstick_fallback_after)
                if distance_stuck or motion_stuck or watchdog_stuck:
                    reasons = []
                    if distance_stuck:
                        reasons.append(f'расстояние до метки {num} не меняется '
                                       f'({dist_now} м, {elapsed - last_change:.0f} с)')
                    if motion_stuck:
                        reasons.append(f'картинка не меняется ({elapsed - last_motion:.0f} с)')
                    if watchdog_stuck:
                        reasons.append(f'страховочный таймер {unstick_fallback_after:g} с '
                                       'без исчезновения метки 2')
                    if full_unstick:
                        self.log(f'{context}: застревание — {"; ".join(reasons)}; '
                                 f'сценарий {escape_scenario + 1}/4.')
                        escape_scenario = self._wp_unstick(escape_scenario)
                        last_unstick_at = self.controls.active_time() - start
                    else:
                        self.log(f'{context}: застревание — {"; ".join(reasons)}; жму Space ×3.')
                        self._wp_jump_unstick()
                    # Снова бежим к метке num и заново замеряем прогресс.
                    self.inputs.key_down('w')
                    self.controls.wait(shift_gap, self.inputs)
                    self.inputs.key_down('shift')
                    elapsed = self.controls.active_time() - start
                    last_dist = None
                    last_change = elapsed
                    last_motion = elapsed
                    prev_small = None
                    min3 = None
                    next_shift = elapsed + shift_repress
                    continue
                # --- метка 3: проскочили (расстояние пошло вверх после близкого)
                if num == 3:
                    passed3 = False
                    if dist_now is not None:
                        if min3 is None or dist_now < min3:
                            min3 = dist_now
                        elif min3 <= 5 and dist_now > min3:
                            passed3 = True
                    elif min3 is not None and min3 <= 5:
                        passed3 = True
                    if passed3:
                        self.log(f'{context}: метка 3 пройдена/исчезла (мин. {min3} м) — цикл сначала (разворот на 1).')
                        return True
                if elapsed >= next_shift:
                    self.inputs.key_up('shift')
                    self.controls.wait(0.03, self.inputs)
                    self.inputs.key_down('shift')
                    self.log(f'  Shift перезажат повторно (каждые {shift_repress:.0f} с).')
                    next_shift = elapsed + shift_repress
                if elapsed >= next_steer:
                    self._wp_steer_once(num, context, frame)
                    next_steer = elapsed + interval
                time.sleep(0.03)
        finally:
            self.inputs.key_up('w')
            self.inputs.key_up('shift')

    def _wp_reached_water(self, frame) -> bool:
        """Мы у воды: SIFT-эталон разворота или подсказка плавания (как в v5)."""
        reached, score = self.boundary.reached(frame)
        if reached:
            self.log(f'Вода: кадр совпал с эталоном границы (SIFT {score:.0f}) — стоп у воды.')
            return True
        if self.swim_hint_tpl is not None:
            hs = self._swim_hint_score(frame)
            if hs >= float(self.cfg.get('swim_hint_threshold', 0.60)):
                self.log(f'Вода: видна подсказка плавания (score {hs:.2f}) — стоп у воды.')
                return True
        return False

    def _wp_close_to_marker(self, frame, num: int = 2, below: float = 10.0) -> bool:
        d = self.waypoints.detect(frame).get(num)
        if d is not None and d.distance is not None and d.distance < below:
            self.log(f'Метка {num}: расстояние {d.distance} м < {below:.0f} м — переключаюсь.')
            return True
        return False

    def _wp_go_to_marker2(self, context: str) -> bool:
        """Найти ② и бежать к ней до исчезновения/дистанции; True — цель достигнута.

        При waypoint_nav.return_to_marker2_retry_forever=true (профиль
        Блуждающего) неудачный поиск/таймаут не фатален: пауза и повтор без
        ограничения. Наружу выходят только StopRequested/FocusLost/FailSafe.
        """
        wn = self.cfg.get('waypoint_nav') or {}
        close_m = float(wn.get('close_distance_m', 8.0))
        marker_hidden_stop = bool(wn.get('stop_when_marker_hidden', False))
        retry_forever = bool(wn.get('return_to_marker2_retry_forever', False))
        retry_pause = float(wn.get('marker2_retry_pause_seconds', 1.0))
        confirm_missing = max(1, int(wn.get('marker2_hidden_confirm_frames', 3)))
        stop_text = ('исчезновения метки 2 с компаса' if marker_hidden_stop
                     else f'расстояния < {close_m:g} м')
        attempt = 0
        while True:
            attempt += 1
            suffix = f' [попытка {attempt}]' if attempt > 1 else ''
            self.log(f'{context}: иду к метке компаса 2 (жду {stop_text}){suffix}.')
            if self._wp_align_retry(2, context) is None:
                if not retry_forever:
                    raise RuntimeError(f'{context}: метка 2 не найдена на компасе — цикл остановлен.')
                self.log(f'{context}: метка 2 не найдена — пробую ещё раз через '
                         f'{retry_pause:g} с.')
                self.controls.wait(retry_pause, self.inputs)
                continue

            missing_streak = 0

            def _stop_marker2(fr):
                nonlocal missing_streak
                d = self.waypoints.detect(fr, read_distance=not marker_hidden_stop).get(2)
                if marker_hidden_stop:
                    if d is None:
                        missing_streak += 1
                        if missing_streak < confirm_missing:
                            return False
                        self.log(f'Метка 2 исчезла с компаса ({confirm_missing} кадра подряд) — '
                                 'останавливаюсь.')
                        return True
                    missing_streak = 0
                    return False
                if d is not None and d.distance is not None and d.distance < close_m:
                    self.log(f'Метка 2: расстояние {d.distance} м < {close_m:.0f} м — переключаюсь.')
                    return True
                return False

            # При остановке по исчезновению метки проверяем кадр сразу с первого
            # шага; 2-секундная задержка нужна только старому режиму по расстоянию.
            close = self._wp_walk(2, context, 60.0, _stop_marker2,
                                  min_walk=0.0 if marker_hidden_stop else 2.0,
                                  read_distance=not marker_hidden_stop)
            if close:
                return True
            if marker_hidden_stop:
                self.log('Метка 2: исчезновение не дождались за 60 с — возврат не завершён.')
            else:
                self.log(f'Метка 2: расстояние < {close_m:g} м не достигнуто за 60 с — '
                         'возврат не завершён.')
            if not retry_forever:
                return False
            self.log(f'{context}: возврат к метке 2 не завершён — пробую ещё раз через '
                     f'{retry_pause:g} с.')
            self.controls.wait(retry_pause, self.inputs)

    def _cycle_waypoints(self, n: int):
        """Цикл по меткам компаса (без YOLO).

        Две метки: ① → бой → ② → исчезновение ② → сразу новый цикл.
        Три метки: ① → бой → ② → ③ → вода/новый цикл.
        """
        cfg = self.cfg
        self.log(f'===== Цикл {n} (навигация по меткам компаса) =====')
        self._echo_war_done = False
        self._turn_at_cycle_start()
        self._maybe_heal('в начале нового цикла')
        wn = cfg.get('waypoint_nav') or {}
        two_markers = int(wn.get('markers', 3)) <= 2
        wait_after_return = float(wn.get('boss_wait_after_return_seconds', 10.0))
        # 1) к боссу по метке ①
        # После возврата по ② метка ① может быть полностью скрыта под ней на
        # компасе. В этом случае первый раз наводимся по видимой ② (они совпали).
        proxy_marker = 2 if getattr(self, '_wp1_use_marker2_proxy', False) else None
        after_return = proxy_marker == 2 and two_markers
        self._wp1_use_marker2_proxy = False
        recovery_attempts = 0
        while True:
            if self._wp_align_retry(1, 'Вход к боссу (метка 1)',
                                    proxy_marker=proxy_marker) is None:
                raise RuntimeError('Метка 1 не найдена на компасе — цикл остановлен.')
            approach_timeout = wait_after_return if after_return else None
            if self._wp_walk_to_boss(1, timeout=approach_timeout):
                if bool((cfg.get('boss_bar') or {}).get('engage_middle_click', False)):
                    # _engage_middle_target уже нажал СКМ и сразу зажал ЛКМ —
                    # никаких пауз и повторных проверок HUD перед _fight().
                    break
                self.controls.wait(float(cfg.get('fight_start_delay_seconds', 0.12)), self.inputs)
                if self._wait_for_boss_bar(float(cfg.get('boss_appear_timeout_seconds', 15.0))):
                    break
                self.log('Полоса босса пропала (ложное срабатывание) — продолжаю подход по метке 1.')
                # Босс уже подтверждался, поэтому это не случай «выход не завершён».
                after_return = False
                continue
            if not after_return or not two_markers:
                raise RuntimeError('Полоса босса не появилась во время подхода по метке 1. '
                                   'Проверьте положение/метку компаса; цикл остановлен.')
            recovery_attempts += 1
            self.log(f'Босс не появился за {wait_after_return:g} с после возврата — вероятно, '
                     f'выход не завершён. Возвращаюсь к метке 2 '
                     f'(попытка {recovery_attempts}, ограничения нет).')
            while not self._wp_go_to_marker2('Повторный выход (босс не появился)'):
                self.log('Повторный выход к метке 2 не завершён — пробую снова.')
                self.controls.wait(float(wn.get('marker2_retry_pause_seconds', 1.0)), self.inputs)
            self._maybe_heal('после повторного возврата к метке 2')
            self._wp1_use_marker2_proxy = True
            proxy_marker = 2
            after_return = True
            self.log('Повторный выход выполнен — снова иду к метке 1.')
            continue
        ok = self._fight()
        self.inputs.release_all()
        if not ok:
            return False
        self._reset_finish_state()
        # Лечимся только после окончания боя, когда босс уже пропал.
        self._maybe_heal('после окончания боя (босс пропал)')
        self.controls.wait(float(cfg.get('post_kill_wait_seconds', 0.0)), self.inputs)

        # 2) после победы — к метке ②. В двухметочном режиме ждём пропадания
        # самой метки ② с компаса; цифры над ней не читаем.
        returned = self._wp_go_to_marker2('После победы (метка 2)')
        if not returned and two_markers:
            raise RuntimeError('Не удалось дойти до метки 2 после победы — цикл остановлен.')

        # Двухметочный профиль: после ② сразу начинаем новый цикл, без метки ③.
        if two_markers:
            self._wp1_use_marker2_proxy = True
            self.log('Метка 2: цикл по 2 меткам завершён — начинаю новый цикл (разворот на 1).')
            return True

        # 3) метка ③ → когда расстояние до неё < 15 м — цикл сначала (разворот на ①)
        if self._wp_align_retry(3, 'После метки 2 (метка 3)') is None:
            raise RuntimeError('Метка 3 не найдена на компасе — цикл остановлен.')
        close3_m = float(wn.get('close_distance_3_m', 15.0))
        near3 = self._wp_walk(3, 'К метке 3 (до < 15 м)',
                              float(cfg.get('return_walk_timeout_seconds', 45.0)),
                              lambda fr: (self._wp_close_to_marker(fr, 3, close3_m)
                                          or self._wp_reached_water(fr)))
        if not near3:
            self.log('Метка 3: расстояние < 15 м не достигнуто за отведённое время — цикл продолжен.')
        return True

    def _compass_nudge(self, letter: str, context: str) -> None:
        """Динамическое удержание прицела: пока бот идёт, компасная буква цели
        (W — выход/спуск к воде, E — вход) должна оставаться в центре.
        Каждые walk_center.interval_seconds: если уверенно видна и ушла от
        центра больше tolerance_px — маленький доворот мышью.
        """
        wc = self.cfg.get('walk_center') or {}
        frame = normalize_frame(self.screen.grab())
        # Сначала — визуальный детектор (YOLO): видим bbox входа/выхода → ведём
        # его центр к центру экрана.  Если детектор ничего не видит — откат к
        # компасу (ниже).
        gv = getattr(self, 'gate_vision', None)
        if gv is not None and gv.available():
            cls_id = 0 if letter == getattr(self, 'exit_letter', 'S') else 1
            det = gv.detect(frame, cls_id)
            if det is not None:
                x1, y1, x2, y2, cfd, _ = det
                cx = (x1 + x2) / 2.0
                gcenter = float((self.cfg.get('gate_vision') or {}).get('center_x', 960.0))
                err = cx - gcenter
                if abs(err) <= float(wc.get('visual_tolerance_px', 120.0)):
                    return
                gain = float(self.nav_cfg.get('mouse_counts_per_px', 2.2))
                cap = int(wc.get('max_dx', 40))
                dx = int(round(err * gain))
                dx = max(-cap, min(cap, dx))
                if 0 < abs(dx) < 20:
                    dx = 20 if dx > 0 else -20
                self.log(f'{context}: ВИЗУАЛЬНО центрирую '
                         f'{"выход" if cls_id == 0 else "вход"} (bbox x={cx:.0f}, '
                         f'conf={cfd:.2f}, отклонение {err:+.0f} px) → мышь dx={dx:+d}.')
                self.inputs.mouse_turn(dx, int(self.nav_cfg.get('micro_step', 36)),
                                       float(self.nav_cfg.get('step_delay_seconds', 0.002)))
                return
        if not bool(self.nav_cfg.get('enabled', True)):
            return
        rd = self.compass.detect(frame, letter)
        min_score = float(self.nav_cfg.get('search_score_threshold', 0.78))
        if not rd.found or rd.x is None or rd.score < min_score:
            return
        center = float(self.nav_cfg.get('center_x', 1040.0))
        tol = float(wc.get('tolerance_px', 20.0))
        err = rd.x - center
        if abs(err) <= tol:
            return
        gain = float(self.nav_cfg.get('mouse_counts_per_px', 2.2))
        cap = int(wc.get('max_dx', 40))
        dx = int(round(err * gain))
        dx = max(-cap, min(cap, dx))
        if 0 < abs(dx) < 20:
            dx = 20 if dx > 0 else -20
        self.log(f'{context}: динамически центрирую по компасу «{letter}» '
                 f'x={rd.x:.0f} (отклонение {err:+.0f} px, score={rd.score:.2f}) '
                 f'→ мышь dx={dx:+d}.')
        self.inputs.mouse_turn(dx, int(self.nav_cfg.get('micro_step', 36)),
                               float(self.nav_cfg.get('step_delay_seconds', 0.002)))

    # -- наведение прицела на выход (яркий проём в палисаде) ---------------
    def _exit_bright_x(self, frame, around=None):
        """Горизонтальный центр яркого проёма выхода (туман/небо за палисадом).

        Яркие малонасыщенные пиксели верхней части экрана дают оценку x центра
        выхода.  На фото владельца с красным прицелом центр бокса ~954/997 px,
        а яркостный центр в этот момент 1061/1078 → цель target_x = 1060.
        around — окно слежения вокруг прошлого центра (иначе после поворота
        в кадр попадает другой яркий участок и центр скачет на ±500 px —
        живой прогон 22:03: 834 → 1312 → 832 → 1309 …).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lo, hi = 100, 1700
        if around is not None:
            lo = max(100, int(around) - 320)
            hi = min(1700, int(around) + 320)
        v = hsv[60:620, lo:hi, 2].astype(np.float32)
        s = hsv[60:620, lo:hi, 1].astype(np.float32)
        w = np.clip(v - 190.0, 0.0, None) * (np.clip(100.0 - s, 0.0, None) / 100.0)
        total = float(w.sum())
        if total < 1.0:
            return None
        xs = np.arange(lo, hi, dtype=np.float32)[None, :]
        return float((w * xs).sum() / total)

    def _center_exit_view(self) -> bool:
        """После выравнивания на W довернуть камеру так, чтобы выход был по центру.

        Цель — яркостный центр проёма; по вашим фото с красным прицелом он
        равен 1061/1078, когда прицел стоит на выходе → target_x=1060.
        Никогда не роняет цикл: при неудаче бот идёт как раньше.
        """
        cfg = self.cfg.get('exit_center') or {}
        if not bool(cfg.get('enabled', False)):
            return True
        target = float(cfg.get('target_x', 1060.0))
        tol = float(cfg.get('tolerance_px', 150.0))
        gain = float(cfg.get('gain', 2.2))
        cap = int(cfg.get('max_dx', 220))
        attempts = int(cfg.get('max_attempts', 8))
        settle = float(cfg.get('settle_seconds', 0.16))
        micro = int(self.nav_cfg.get('micro_step', 36))
        delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        cx_prev = None
        for _ in range(attempts):
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            cx = self._exit_bright_x(frame, around=cx_prev)
            if cx is None:
                return False
            cx_prev = cx
            err = cx - target
            if abs(err) <= tol:
                self.log(f'Выход по центру: яркостный центр x={cx:.0f} '
                         f'(цель {target:.0f} ±{tol:.0f}) — прицел на выходе.')
                return True
            dx = int(round(err * gain))
            dx = max(-cap, min(cap, dx))
            self.log(f'Выход: центрирую прицел — яркостный центр x={cx:.0f}, '
                     f'отклонение {err:+.0f} px → мышь dx={dx:+d}.')
            self.inputs.mouse_turn(dx, micro, delay)
            self.controls.wait(settle, self.inputs)
        self.log('Выход: не удалось точно отцентрировать проём за отведённые попытки — '
                 'иду как раньше.')
        return False

    def _run_to_gate_visual_v2(self) -> bool:
        """Centre on the gate while standing, then walk straight through it.

        First the bot stops and centres the gate with mouse pulses while no
        movement key is held.  Then it holds W+Shift and keeps the gate near
        the screen centre with *small* proportional corrections (the manual
        recording does the same).  The corrections are deliberately gentle
        (gain 0.45, at most 60 counts per step) so detector jitter cannot
        throw the camera far away from the gate as it did at 16:04.
        """
        gcfg = self.gate_cfg
        if not bool(gcfg.get('enabled', True)) or self.gate.model is None:
            self.log('Gate-детектор недоступен — возврат по старому маршруту.')
            return False

        # ---- 0. Do not aim/confirm the gate through the fading victory banner ----
        # Live 16:49 (cycle 2): while the huge red victory banner was still on
        # screen the detector confirmed a partial narrow box (width 193), then
        # lost it immediately after starting to walk and the bot turned back
        # after only 2.7 s.  Wait until the death banner is no longer visible.
        banner_wait = float(gcfg.get('wait_banner_gone_seconds', 8.0))
        banner_t0 = self.controls.active_time()
        banner_waited = False
        while self.controls.active_time() - banner_t0 < banner_wait:
            self.controls.checkpoint(self.inputs)
            _frame = normalize_frame(self.screen.grab())
            if not self.death.detect(_frame).visible:
                banner_waited = True
                break
            time.sleep(0.12)
        self.log(f'Баннер победы исчез — начинаю искать ворота ({banner_waited}).' if banner_waited
                 else 'Баннер победы не исчез за отведённое время — ищу ворота как есть.')

        # ---- 1. Find/confirm the gate (banner may still be fading) ----
        # Only a confident PRIMARY detection may become the aim target.  The
        # multi-scale fallback in GateDetector returns boxes with confidence as
        # low as 0.04; those flicker on the wrong side of the arch (live 16:55
        # cycle 2: conf 0.12, x=1305) and must not be confirmed.  The full gate
        # at approach distance is only ~200-220 px wide, so we do NOT demand
        # confirm_min_width_px=250 here (that rejected real gates at 213-217 px);
        # the 90-700 px width sanity is already enforced in GateDetector.
        confirm_min_conf = float(gcfg.get('confirm_min_confidence', self.gate.confidence))
        base = self.controls.active_time()
        wait_until = base + float(gcfg.get('detect_wait_seconds', 4.2))
        first_det = None
        det = None
        frame = None
        while self.controls.active_time() < wait_until:
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            d = self.gate.detect(frame)
            if d.found and d.confidence >= confirm_min_conf:
                if first_det is None:
                    first_det = d
                    continue
                if abs(d.centre_x - first_det.centre_x) <= float(gcfg.get('confirm_px', 160.0)):
                    det = d
                    break
                first_det = d
            time.sleep(0.04)
        if det is None:
            self.log('Gate-детектор: ворота не подтверждены после разворота — '
                     'использую запасной маршрут return.')
            if frame is not None:
                self._save_nav_photo(frame, 'gate_not_found_fallback')
            return False

        # ---- 2. Centre the gate while standing (closed-loop mouse aim) ----
        tol = float(gcfg.get('steer_tolerance_px', 60.0))
        gain = float(gcfg.get('steer_gain', 1.0))
        cap = int(gcfg.get('steer_max_dx', 120))
        settle = float(gcfg.get('aim_settle_seconds', 0.18))
        max_aim = int(gcfg.get('max_aim_attempts', 9))
        micro = int(gcfg.get('micro_step', 36))
        delay = float(gcfg.get('step_delay_seconds', 0.002))

        self.log(f'Gate-детектор: ворота подтверждены (conf={det.confidence:.2f}, '
                 f'центр x={det.centre_x:.0f}, ширина {det.width:.0f} px). '
                 f'Центрирую мышь на воротах, пока стою.')
        aimed = False
        last_det = det
        px_per_count = float(gcfg.get('mouse_px_per_count', 0.58))
        # Last measured / predicted centre.  A single missed detection (score
        # just below the threshold) must not abort aiming: while the camera is
        # static we can keep steering by the last known centre and the known
        # screen shift per mouse count.  Live 16:19 lost the gate right after
        # confirmation and entered the corridor 85 px off-centre.
        estimate_x = float(det.centre_x)
        for attempt in range(max_aim + 6):
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            d = self.gate.detect(frame)
            if not d.found or d.confidence < float(gcfg.get('aim_min_confidence', 0.18)):
                # keep the predicted estimate; just wait a bit longer for a
                # fresh measurement rather than giving up immediately.  Weak
                # fallback boxes (0.04-0.17) flicker to the wrong side of the
                # gate (live 16:42: x=720 conf 0.11 after a good turn) and must
                # not corrupt the aim estimate.
                pass
            else:
                last_det = d
                estimate_x = float(d.centre_x)
            error = float(estimate_x - 960.0)
            if abs(error) <= tol:
                aimed = True
                src = f'conf={d.confidence:.2f}' if (d.found and d.confidence >= float(gcfg.get('aim_min_confidence', 0.18))) else 'по расчётной оценке'
                self.log(f'Gate-детектор: ворота по центру (x={estimate_x:.0f}, '
                         f'отклонение {error:+.0f} px, {src}) — захожу в проход.')
                break
            dx = int(round(error * gain))
            dx = max(-cap, min(cap, dx))
            if 0 < abs(dx) < 20:
                dx = 20 if dx > 0 else -20
            src = f'conf={d.confidence:.2f}' if (d.found and d.confidence >= float(gcfg.get('aim_min_confidence', 0.18))) else 'детектор мигнул, оценка по сдвигу'
            self.log(f'Gate-детектор: центрирую — ворота x={estimate_x:.0f} '
                     f'(ошибка {error:+.0f} px, {src}) → мышь dx={dx:+d}.')
            self.inputs.mouse_turn(dx, micro, delay)
            # +dx turns the camera right, the gate shifts left on screen.
            estimate_x -= dx * px_per_count
            self.controls.wait(settle, self.inputs)

        if not aimed:
            self.log(f'Gate-детектор: не удалось точно отцентрировать ворота '
                     f'(последний x={last_det.centre_x:.0f}); всё равно начинаю движение '
                     f'по ним — скорость будет небольшой.')
        self._save_nav_photo(frame, 'gate_aimed' if aimed else 'gate_aim_partial')

        # ---- 3. Walk through the gate with gentle on-move gate tracking ----
        max_walk = float(gcfg.get('max_walk_seconds', 12.0))
        lost_grace = float(gcfg.get('lost_grace_seconds', 2.1))
        stop_width = float(gcfg.get('stop_width_px', 330.0))
        min_walk = float(gcfg.get('min_walk_seconds', 2.0))
        jump_tol = float(gcfg.get('max_jump_px', 200.0))

        walk_start = self.controls.active_time()
        last_seen = None
        last_width = last_det.width
        anchor_x = float(estimate_x)
        was_close = False
        next_log = walk_start
        seen_while_walking = 0
        walk_gain = float(gcfg.get('walk_steer_gain', 0.45))
        walk_cap = int(gcfg.get('walk_steer_max_dx', 60))
        walk_deadband = float(gcfg.get('walk_steer_deadband_px', 30.0))
        walk_alpha = float(gcfg.get('walk_anchor_new_weight', 0.2))
        stop_conf = float(gcfg.get('stop_confidence', 0.18))
        walk_conf = float(gcfg.get('walk_min_confidence', 0.18))
        boundary_on = bool(gcfg.get('boundary_enabled', True)) and bool(self.boundary._refs)
        boundary_min_walk = float(gcfg.get('boundary_min_walk_seconds', 5.0))
        next_boundary_check = walk_start + boundary_min_walk
        self.log('Gate-детектор: иду вперёд W+Shift и плавно подруливаю к центру ворот.')
        self.inputs.key_down('w')
        self.inputs.key_down('shift')
        stop_reason = 'max_walk'
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                now = self.controls.active_time()
                elapsed = now - walk_start
                if elapsed >= max_walk:
                    stop_reason = 'max_walk'
                    break

                frame = normalize_frame(self.screen.grab())
                d = self.gate.detect(frame)
                now = self.controls.active_time()
                if d.found and d.confidence >= walk_conf:
                    if abs(d.centre_x - anchor_x) > jump_tol:
                        if now >= next_log:
                            self.log(f'Gate-детектор: вижу посторонний объект x={d.centre_x:.0f} '
                                     f'(ожидаю ворота около x={anchor_x:.0f}) — не реагирую, иду дальше.')
                            next_log = now + 0.6
                    else:
                        anchor_x = anchor_x * (1.0 - walk_alpha) + d.centre_x * walk_alpha
                        # Weak fallback detections may still help steering, but
                        # only a reasonably confident box restarts the stop
                        # timer — otherwise a stray low-score hit near the
                        # gate could postpone the stop beyond the safe edge.
                        if d.confidence >= stop_conf:
                            last_seen = now
                            last_width = d.width
                            if d.width >= stop_width:
                                was_close = True
                        seen_while_walking += 1
                        error = float(anchor_x - 960.0)
                        if abs(error) > walk_deadband:
                            dx = int(round(error * walk_gain))
                            dx = max(-walk_cap, min(walk_cap, dx))
                            if 0 < abs(dx) < 12:
                                dx = 12 if dx > 0 else -12
                            self.inputs.mouse_turn(dx, micro, delay)
                            # +dx turns right, so the gate moves LEFT on screen.
                            anchor_x -= dx * px_per_count
                            self.log(f'Gate-детектор: подруливаю к воротам — видимый центр '
                                     f'x~{anchor_x + dx * px_per_count:.0f} (ошибка {error:+.0f} px), '
                                     f'conf={d.confidence:.2f}, ширина {d.width:.0f} px → мышь dx={dx:+d}.')
                            next_log = now + 0.2
                        elif now >= next_log:
                            self.log(f'Gate-детектор: ворота по центру x={anchor_x:.0f}, '
                                     f'conf={d.confidence:.2f}, ширина {d.width:.0f} px — иду вперёд.')
                            next_log = now + 0.7
                # Once the gate was confirmed we started walking towards it.
                # Stop on "lost sight" only after we actually got close to the
                # gate while walking (was_close) and then lost it for
                # lost_grace seconds.  Without was_close the bot stopped after
                # ~2 s when the detector never fired on the move (live 16:49).
                if (was_close and last_seen is not None and elapsed >= min_walk
                        and (now - last_seen) >= lost_grace):
                    stop_reason = 'passed_gate_lost'
                    break
                if boundary_on and now >= next_boundary_check:
                    reached, bscore = self.boundary.reached(frame)
                    next_boundary_check = now + 0.10
                    if reached:
                        stop_reason = 'boundary_view'
                        self.log(f'Граница выхода: кадр совпал с эталоном границы '
                                 f'(SIFT {bscore:.0f} ≥ {self.boundary.threshold:.0f}) — '
                                 f'останавливаюсь до обрыва.')
                        break
                time.sleep(0.025)
        finally:
            self.inputs.key_up('w')
            self.inputs.key_up('shift')

        elapsed = self.controls.active_time() - walk_start
        self.log(f'Gate-детектор: остановка ({stop_reason}), шёл {elapsed:.2f} с, '
                 f'последняя ширина ворот {last_width:.0f} px, видел ворот на ходу {seen_while_walking} раз.')
        self._save_nav_photo(normalize_frame(self.screen.grab()), 'gate_walk_end')
        if stop_reason == 'max_walk':
            self.log('ВНИМАНИЕ: остановился по таймауту, не по потере ворот — возможно, '
                     'не дошёл до арки. Проверьте logs/nav_*_gate_walk_end.jpg.')
        return True

    def _wait_for_boss_bar(self, max_seconds: float) -> bool:
        """After arrival wait until the boss health bar is visible."""
        cfg = self.cfg.get('boss_bar', {})
        if not bool(cfg.get('enabled', True)):
            return True
        deadline = self.controls.active_time() + max_seconds
        need = max(1, int(cfg.get('confirm_frames', 1)))
        hits = 0
        logged = False
        while True:
            self.controls.checkpoint(self.inputs)
            frame = normalize_frame(self.screen.grab())
            det = self.bossbar.analyze(frame)
            hits = hits + 1 if det.present else 0
            if hits >= need:
                if logged:
                    self.log(f'Босс подтверждён (подтверждений {hits}/{need}, '
                             f'{self._boss_diag(det)}) — начинаю бой.')
                return True
            if self.controls.active_time() >= deadline:
                return False
            if not logged:
                self.log('Жду появления полосы босса...')
                logged = True
            time.sleep(0.05)

    # -- post-kill "F Завершить" prompt ------------------------------------
    def _reset_finish_state(self):
        self._finish_last_press = -1e9
        self._finish_frame_visible = False
        self._finish_seen = False

    def _poll_finish(self):
        """Scan one frame for the post-kill interact prompt and press F."""
        if not self.finish.enabled:
            return
        frame = normalize_frame(self.screen.grab())
        det = self.finish.detect(frame)
        now = self.controls.active_time()
        if det.visible:
            if not self._finish_frame_visible:
                self.log(f'Вижу подсказку «F Завершить» (score {det.score:.3f}) — жму F.')
            self._finish_frame_visible = True
            retry = float(self.finish_cfg.get('retry_seconds', 0.25))
            if now - self._finish_last_press >= retry:
                hold = float(self.finish_cfg.get('hold_seconds', 0.08))
                self.inputs.key_tap('f', hold)
                self._finish_last_press = self.controls.active_time()
                self._finish_seen = True
                self.log(f'  -> клавиша F (Завершить), удержание {hold:.2f} с '
                         f'| score={det.score:.3f} pos={det.xy}')
        else:
            if self._finish_frame_visible:
                self.log('Подсказка «F Завершить» исчезла.')
            self._finish_frame_visible = False

    def _wait_with_finish_scan(self, seconds: float):
        """Pause-aware wait that keeps looking for «F Завершить»."""
        deadline = self.controls.active_time() + max(0.0, float(seconds))
        interval = float(self.finish_cfg.get('scan_interval_seconds', 0.02))
        next_tick = self.controls.active_time()
        while True:
            self.controls.checkpoint(self.inputs)
            now = self.controls.active_time()
            if now >= deadline:
                break
            if self.finish.enabled and not self._finish_seen and now >= next_tick:
                self._poll_finish()
                next_tick = self.controls.active_time() + interval
                continue
            time.sleep(min(0.01, max(0.0, deadline - now)))

    def _wait_for_finish_prompt(self, max_seconds: float) -> bool:
        """Stand at the loot spot and wait for «F Завершить», then press F.

        In the recordings the prompt appears 2.7-5.0 s after the kill banner;
        leaving the spot too early makes it disappear.  We therefore do not
        start the return route until F has been pressed (or the timeout ends).
        """
        deadline = self.controls.active_time() + max(0.0, float(max_seconds))
        while self.controls.active_time() < deadline:
            self.controls.checkpoint(self.inputs)
            if self._finish_seen:
                return True
            self._poll_finish()
            time.sleep(0.01)
        return self._finish_seen

    def _finish_tick(self):
        """Route callback: keep looking for F until it has been pressed."""
        if self.finish.enabled and not self._finish_seen:
            self._poll_finish()

    # -- fight --------------------------------------------------------------
    def _fight(self) -> bool:
        cfg = self.cfg
        echo_cfg = cfg.get('echo', {})
        death_cfg = cfg.get('death', {})
        bar_cfg = cfg.get('boss_bar', {})
        death_label = str(death_cfg.get('label', 'Уничтожен: [Блуждающий Эйдос]'))
        timeout = float(cfg.get('fight_timeout_seconds', 100.0))
        poll = float(cfg.get('loop_pause_seconds', 0.004))

        # Main attack: hold LMB for the whole fight (as in the recordings).
        self.inputs.button_down('left')
        start = self.controls.active_time()
        self.log('Бой: ЛКМ зажата. Слежу за подсказкой «Эхо высокого утёса» и победой.')

        death_need = max(1, int(death_cfg.get('confirm_hits', 2)))
        death_hits = 0
        last_death_log = 0.0

        press_interval = float(echo_cfg.get('press_interval_seconds', 0.45))
        press_hold = float(echo_cfg.get('press_hold_seconds', 0.08))
        last_press = -1e9
        echo_seen = False
        echo_frames = int(echo_cfg.get('confirm_frames', 1))
        echo_on = 0
        # Optional "hold X2 for N seconds as soon as the prompt appears" mode.
        # 0 keeps the old behaviour: repeated short taps every press_interval.
        echo_hold_seconds = float(echo_cfg.get('hold_on_appear_seconds', 0.0))
        echo_holding = False
        echo_hold_start = 0.0
        echo_hold_triggered = False
        bar_enabled = bool(bar_cfg.get('enabled', True))
        bar_absent_limit = float(bar_cfg.get('abort_after_absent_seconds', 15.0))
        name_sufficient_in_fight = bool(bar_cfg.get('fight_name_sufficient', False))
        bar_absent_since = None
        ds_cfg = cfg.get('death_screen') or {}
        death_screen_enabled = getattr(self, 'death_screen', None) is not None
        death_screen_need = max(1, int(ds_cfg.get('confirm_hits', 2)))
        death_screen_hits = 0
        bar_absent_grace = (max(0.0, float(ds_cfg.get('boss_absent_grace_seconds', 2.0)))
                            if death_screen_enabled else 0.0)
        bar_absent_grace_logged = False

        try:
            while True:
                self.controls.checkpoint(self.inputs)
                now = self.controls.active_time()
                if now - start >= timeout:
                    self.log(f'Таймаут боя {timeout:.0f} с — победа не подтверждена. Безопасная остановка.')
                    return False

                if echo_holding and (now - echo_hold_start) >= echo_hold_seconds:
                    self.inputs.button_up('x2')
                    echo_holding = False
                    self.log(f'  -> боковая кнопка мыши 5 (X2) отпущена '
                             f'(удержание {echo_hold_seconds:.1f} с).')

                frame = normalize_frame(self.screen.grab())
                if death_screen_enabled:
                    ds = self.death_screen.detect(frame)
                    if ds.visible:
                        death_screen_hits += 1
                        if death_screen_hits >= death_screen_need:
                            self.log(f'Персонаж погиб (экран возрождения, score={ds.score:.2f}) — '
                                     'останавливаю атаку и возрождаюсь.')
                            self.inputs.button_up('left')
                            if echo_holding:
                                self.inputs.button_up('x2')
                                echo_holding = False
                            echo_seen = False
                            echo_on = 0
                            echo_hold_triggered = False
                            death_screen_hits = 0
                            death_hits = 0
                            if not self._respawn_after_death():
                                return False
                            # После возрождения босс уже стоит с полосой:
                            # ждём engage_delay_seconds, жмём СКМ и снова атакуем.
                            self._engage_middle_target()
                            self.inputs.button_down('left')
                            start = self.controls.active_time()
                            bar_absent_since = None
                            bar_absent_grace_logged = False
                            echo_seen = False
                            echo_on = 0
                            echo_hold_triggered = False
                            last_press = -1e9
                            self.log('Бой после возрождения: ЛКМ снова зажата.')
                            continue
                    else:
                        death_screen_hits = 0
                # 1) Echo prompt: cheap template first (primary, immediate reaction)
                #    Then YOLO fallback is consulted inside detect().
                det = self.echo.detect(frame)
                _ew = bool((self.cfg.get('waypoint_nav') or {}).get('echo_war_once', False))
                if det is not None and det.visible and _ew and not getattr(self, '_echo_war_done', False):
                    self._echo_war_done = True
                    self.log('Эхо войны: первое появление — 1 нажатие X2 (кнопка мыши 5).')
                    self.inputs.tap('x2', 0.08)
                if det.visible and not _ew:
                    if not echo_seen:
                        src = f'шаблон {det.template_score:.3f}' if det.source == 'template' \
                            else f'YOLO {det.yolo_conf:.3f}'
                        self.log(f'Подсказка «Эхо высокого утёса» появилась ({src}).')
                        echo_seen = True
                        echo_on = 0
                        echo_hold_triggered = False
                    echo_on += 1
                    if echo_hold_seconds > 0:
                        # Каждое новое появление запускает/перезапускает удержание
                        # 2.7 с. Если подсказка появилась снова, пока кнопка ещё
                        # зажата, таймер продлевается от нового появления.
                        if (not echo_hold_triggered) and echo_on >= echo_frames:
                            if not echo_holding:
                                self.inputs.button_down('x2')
                                echo_holding = True
                            echo_hold_start = now
                            echo_hold_triggered = True
                            self.log(f'  -> боковая кнопка мыши 5 (X2) зажата на '
                                     f'{echo_hold_seconds:.1f} с | template={det.template_score:.3f} '
                                     f'yolo={det.yolo_conf:.3f}')
                    elif echo_on >= echo_frames and (now - last_press) >= press_interval:
                        self.inputs.tap('x2', press_hold)
                        last_press = self.controls.active_time()
                        self.log(f'  -> боковая кнопка мыши 5 (X2), удержание {press_hold:.2f} с'
                                 f' | template={det.template_score:.3f} yolo={det.yolo_conf:.3f}')
                else:
                    if echo_seen:
                        self.log('Подсказка «Эхо высокого утёса» исчезла.')
                    echo_seen = False
                    echo_on = 0
                    echo_hold_triggered = False

                # 2) Death banner: masked white-lettering template (primary)
                #    + optional YOLO fallback. Require N consecutive readings.
                death = self.death.detect(frame)
                if death.visible:
                    death_hits += 1
                    if death_hits >= death_need:
                        self.log(f'ПОБЕДА: надпись «{death_label}» '
                                 f'(score={death.template_score:.3f}, {death.source}, '
                                 f'подтверждений {death_hits}/{death_need}).')
                        return True
                    if now - last_death_log > 0.3:
                        self.log(f'  [death] вижу надпись, подтверждение '
                                 f'{death_hits}/{death_need} (score={death.template_score:.3f})')
                        last_death_log = now
                else:
                    death_hits = 0
                now = self.controls.active_time()

                # 3) Boss bar as a supporting safety signal
                if bar_enabled:
                    bar_det = self.bossbar.analyze(frame)
                    # На низком HP красное заполнение сужается и может стать
                    # короче геометрического порога; имя босса остаётся
                    # достаточным признаком, что бой ещё идёт.
                    if bar_det.present or (name_sufficient_in_fight and bar_det.name_ok):
                        bar_absent_since = None
                        bar_absent_grace_logged = False
                    else:
                        if bar_absent_since is None:
                            bar_absent_since = now
                            bar_absent_grace_logged = False
                        else:
                            absent_for = now - bar_absent_since
                            if absent_for >= bar_absent_limit and not bar_absent_grace_logged:
                                bar_absent_grace_logged = True
                                if bar_absent_grace > 0:
                                    self.log(f'Полоса босса отсутствует {absent_for:.1f} с — '
                                             f'ещё жду возможный экран смерти '
                                             f'{bar_absent_grace:g} с.')
                            if (absent_for >= bar_absent_limit + bar_absent_grace and
                                    death_screen_hits == 0):
                                self.log(f'Полоса босса отсутствует {absent_for:.0f} с, '
                                         f'а сообщение о победе не распознано. Безопасная остановка.')
                                return False

                if poll > 0:
                    time.sleep(poll)
        finally:
            if echo_holding:
                self.inputs.button_up('x2')
            self.inputs.button_up('left')

    # -- new boss: walk-until-event helpers (no gate model) -----------------
    def _walk_approach_until_boss_bar(self, timeout: float = 30.0,
                                      extra_after_bar: float = 0.0) -> bool:
        """Approach without a fixed route: hold W+Shift until the boss bar appears.

        Профиль «Подводный клык» работает без модели ворот: после разворота на
        E бот идёт вперёд, пока не появится полоса босса — она и означает, что
        он подошёл к боссу.  Длину маршрута в секундах угадывать не нужно.
        """
        self.log('Подход (до полосы босса): зажимаю W+Shift и бегу вперёд.')
        start = self.controls.active_time()
        bar_seen_at = None
        # Порядок как в старом записанном маршруте: сначала W, затем Shift.
        self.inputs.key_down('w')
        self.controls.wait(float(self.cfg.get('shift_delay_seconds', 0.08)), self.inputs)
        self.inputs.key_down('shift')
        self.log(f'  [ввод] зажаты: {sorted(self.inputs.keys_down)}')
        ac = self.cfg.get('approach_center') or {}
        ac_on = bool(ac.get('enabled', False))
        ac_target = float(ac.get('target_x', 820.0))
        ac_tol = float(ac.get('tolerance_px', 120.0))
        ac_cap = int(ac.get('max_dx', 50))
        ac_interval = float(ac.get('interval_seconds', 0.35))
        ac_gain = float(ac.get('gain', 2.2))
        ac_micro = int(self.nav_cfg.get('micro_step', 36))
        ac_delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        next_ac = 0.0
        ac_prev = None
        shift_repress = float(self.cfg.get('shift_repress_seconds', 3.0))
        next_shift_repress = shift_repress
        wc_cfg = self.cfg.get('walk_center') or {}
        wc_on = bool(wc_cfg.get('enabled', False))
        wc_interval = float(wc_cfg.get('interval_seconds', 0.5))
        next_wc = 0.0
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                elapsed = self.controls.active_time() - start
                if elapsed >= timeout:
                    self.log(f'Подход: полоса босса не появилась за {timeout:.0f} с — стоп.')
                    self._save_nav_photo(normalize_frame(self.screen.grab()),
                                         'approach_timeout')
                    return False
                frame = normalize_frame(self.screen.grab())
                if bar_seen_at is None and self.bossbar.present(frame):
                    bar_seen_at = elapsed
                    self.log(f'Подход: полоса босса появилась через {elapsed:.2f} с.')
                    if extra_after_bar <= 0:
                        return True
                if bar_seen_at is not None and elapsed >= bar_seen_at + extra_after_bar:
                    self.log(f'Подход: добежал до босса (ещё {extra_after_bar:.1f} с после '
                             f'появления полосы) — начинаю бой.')
                    return True
                if elapsed >= next_shift_repress:
                    # «Перезажать» Shift: отпустить и снова зажать каждые 3 с —
                    # игра иногда теряет удержание бега.
                    self.inputs.key_up('shift')
                    self.controls.wait(0.03, self.inputs)
                    self.inputs.key_down('shift')
                    self.log(f'  Shift перезажат повторно (каждые {shift_repress:.0f} с).')
                    next_shift_repress = elapsed + shift_repress
                # «Рамки» для входа: пока полосы босса нет, динамически держим
                # яркостный центр входа/дорожки около цели (живые фото после E:
                # 697…937, фото владельца с рамкой входа — 769 и 923 → цель 820).
                if ac_on and bar_seen_at is None and elapsed >= next_ac:
                    cx = self._exit_bright_x(frame, around=ac_prev)
                    if cx is not None:
                        ac_prev = cx
                        err = cx - ac_target
                        if abs(err) > ac_tol:
                            dx = int(round(err * ac_gain))
                            dx = max(-ac_cap, min(ac_cap, dx))
                            if dx:
                                self.log(f'Вход: динамически центрирую — яркостный центр '
                                         f'x={cx:.0f} (ошибка {err:+.0f}) → мышь dx={dx:+d}.')
                                self.inputs.mouse_turn(dx, ac_micro, ac_delay)
                    next_ac = elapsed + ac_interval
                if wc_on and elapsed >= next_wc:
                    self._compass_nudge(self.approach_letter, 'Вход')
                    next_wc = elapsed + wc_interval
                time.sleep(0.03)
        finally:
            self.inputs.key_up('w')
            self.inputs.key_up('shift')

    def _walk_return_until_boundary(self, timeout: float = 30.0) -> bool:
        """Exit walk for the new boss: hold W+Shift until the turnaround view matches.

        There is no gate model for this arena.  After aligning to the exit
        compass letter the bot walks; BoundaryDetector compares live frames
        with the turnaround reference frames (assets/exit_boundary_*.jpg) and
        stops as soon as the view matches (SIFT).  The caller then aligns to
        the approach letter and starts the next cycle.
        """
        run_out = bool(self.cfg.get('return_walk_run', True))
        self.log('Выход (до точки разворота): зажимаю W'
                 + ('+Shift' if run_out else ' (шагом, без Shift)') + ' и иду вперёд.')
        start = self.controls.active_time()
        self.inputs.key_down('w')
        if run_out:
            # Порядок W → Shift (как в старом записанном маршруте W 0.93 → Shift 1.01).
            self.controls.wait(float(self.cfg.get('shift_delay_seconds', 0.08)), self.inputs)
            self.inputs.key_down('shift')
        self.log(f'  [ввод] зажаты: {sorted(self.inputs.keys_down)}')
        ec = self.cfg.get('exit_center') or {}
        dyn = bool(ec.get('enabled', False)) and bool(ec.get('dynamic', False))
        dyn_target = float(ec.get('target_x', 1060.0))
        dyn_tol = float(ec.get('dynamic_tolerance_px', 90.0))
        dyn_cap = int(ec.get('dynamic_max_dx', 50))
        dyn_interval = float(ec.get('dynamic_interval_seconds', 0.35))
        dyn_gain = float(ec.get('gain', 2.2))
        dyn_micro = int(self.nav_cfg.get('micro_step', 36))
        dyn_delay = float(self.nav_cfg.get('step_delay_seconds', 0.002))
        next_center = 0.0
        dyn_prev = None
        dyn_smooth = None
        shift_repress = float(self.cfg.get('shift_repress_seconds', 3.0))
        next_shift_repress = shift_repress
        wc_cfg = self.cfg.get('walk_center') or {}
        wc_on = bool(wc_cfg.get('enabled', False))
        wc_interval = float(wc_cfg.get('interval_seconds', 0.5))
        next_wc = 0.0
        try:
            while True:
                self.controls.checkpoint(self.inputs)
                elapsed = self.controls.active_time() - start
                if elapsed >= timeout:
                    self.log(f'Выход: эталон/вода не распознаны за {timeout:.0f} с — '
                             f'разворачиваюсь по таймеру (страховка).')
                    self._save_nav_photo(normalize_frame(self.screen.grab()), 'return_walk_timeout')
                    return True
                frame = normalize_frame(self.screen.grab())
                reached, score = self.boundary.reached(frame)
                if reached:
                    self.log(f'Точка разворота: кадр совпал с эталоном (SIFT {score:.0f} ≥ '
                             f'{self.boundary.threshold:.0f}) через {elapsed:.2f} с — разворачиваюсь.')
                    self._save_nav_photo(frame, 'return_walk_ok')
                    return True
                if self.swim_hint_tpl is not None:
                    hs = self._swim_hint_score(frame)
                    if hs >= float(self.cfg.get('swim_hint_threshold', 0.60)):
                        self.log(f'Вода: видна подсказка плавания (score {hs:.2f}) через '
                                 f'{elapsed:.2f} с — мы у воды, разворачиваюсь.')
                        self._save_nav_photo(frame, 'return_walk_water')
                        return True
                if run_out and elapsed >= next_shift_repress:
                    self.inputs.key_up('shift')
                    self.controls.wait(0.03, self.inputs)
                    self.inputs.key_down('shift')
                    self.log(f'  Shift перезажат повторно (каждые {shift_repress:.0f} с).')
                    next_shift_repress = elapsed + shift_repress
                # Динамическое подруливание по ходу: держим яркий проём выхода /
                # путь к воде около цели (target_x) на всём пути, а не только
                # перед началом ходьбы.
                if dyn and elapsed >= next_center:
                    cx = self._exit_bright_x(frame, around=dyn_prev)
                    if cx is not None:
                        dyn_prev = cx
                        # EMA: сырой центр покачивается от кадра к кадру,
                        # поэтому руль считаем по сглаженному значению.
                        dyn_smooth = cx if dyn_smooth is None else 0.6 * dyn_smooth + 0.4 * cx
                        err = dyn_smooth - dyn_target
                        if abs(err) > dyn_tol:
                            dx = int(round(err * dyn_gain))
                            dx = max(-dyn_cap, min(dyn_cap, dx))
                            if dx:
                                self.log(f'Выход: динамически центрирую — яркостный центр '
                                         f'x={cx:.0f} (сглаж. {dyn_smooth:.0f}, '
                                         f'ошибка {err:+.0f}) → мышь dx={dx:+d}.')
                                self.inputs.mouse_turn(dx, dyn_micro, dyn_delay)
                    next_center = elapsed + dyn_interval
                if wc_on and elapsed >= next_wc:
                    self._compass_nudge(self.exit_letter, 'Выход')
                    next_wc = elapsed + wc_interval
                time.sleep(0.02)
        finally:
            self.inputs.key_up('w')
            if run_out:
                self.inputs.key_up('shift')

    def _swim_hint_score(self, frame) -> float:
        """Score of the in-water swimming hint panel (bottom-left part of screen)."""
        if self.swim_hint_tpl is None:
            return 0.0
        roi = frame[430:760, 0:520]
        if roi.shape[0] < self.swim_hint_tpl.shape[0] or roi.shape[1] < self.swim_hint_tpl.shape[1]:
            return 0.0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.swim_hint_tpl, cv2.TM_CCOEFF_NORMED)
        return float(np.nan_to_num(res).max())

    # -- start-point (exit) confirmation -----------------------------------
    def _confirm_start_point(self) -> bool:
        """Verify visually that the bot is really back at the owner's start point.

        The exit-gate walk can stop early (live 17:18 cycle 2: max_walk left
        the bot in the middle of the arena, so the next 'N' heading looked at
        a hut instead of the arch).  The owner's 19 screenshots define the real
        start point; StartPointDetector compares the live frame with that bank.

        While the frame does not match, the bot is still inside the arena: turn
        to S again, repeat the visual gate walk, turn to N and check again.
        Returns True once the start point is confirmed (or the detector is
        disabled / has no references); False when all retries were used up.
        """
        cfg = self.startpoint_cfg
        max_retries = max(0, int(cfg.get('max_exit_retries', 3)))
        attempt = 0
        while True:
            frame = normalize_frame(self.screen.grab())
            ok, score = self.startpoint.reached(frame)
            if ok:
                self.log(f'Исходная точка подтверждена (SIFT {score:.0f} ≥ '
                         f'{self.startpoint.threshold:.0f}) — вышли из арены.')
                return True
            self.log(f'Исходная точка НЕ подтверждена (SIFT {score:.0f} < '
                     f'{self.startpoint.threshold:.0f}) — выход за ворота не состоялся. '
                     f'Попытка {attempt + 1}/{max_retries + 1}.')
            self._save_nav_photo(frame, 'startpoint_not_confirmed')
            if attempt >= max_retries:
                return False
            attempt += 1

            if not self._align_to_gate(0, 'повторный выход'):
                self.log('Не удалось найти выход (детекцию) для повторного выхода.')
                return False
            self.controls.wait(float(self.gate_cfg.get('after_exit_wait_seconds', 0.2)), self.inputs)
            if not self._align_to_gate(1, 'повторная проверка исходной точки'):
                self.log('Не удалось найти вход (детекцию) для повторной проверки исходной точки.')
                return False

    # -- one full cycle -----------------------------------------------------
    def _cycle(self, n: int):
        if getattr(self, 'waypoints', None) is not None:
            return self._cycle_waypoints(n)
        cfg = self.cfg
        self.log(f'===== Цикл {n} =====')
        if bool(cfg.get('walk_approach_until_boss_bar', False)):
            if not self._walk_approach_until_boss_bar(
                    float(cfg.get('boss_appear_timeout_seconds', 30.0)),
                    float(cfg.get('approach_after_bar_seconds', 0.0))):
                raise RuntimeError('Полоса босса не появилась во время подхода. '
                                   'Проверьте стартовую позицию/направление; цикл остановлен.')
        else:
            play_route('approach', self.inputs, self.controls, cfg, self.log,
                       root=self.profile_root)
        self.controls.wait(float(cfg.get('fight_start_delay_seconds', 0.12)), self.inputs)

        if not self._wait_for_boss_bar(float(cfg.get('boss_appear_timeout_seconds', 15.0))):
            raise RuntimeError('Полоса босса не появилась после подхода. '
                               'Проверьте стартовую позицию/маршрут; цикл остановлен.')

        ok = self._fight()
        self.inputs.release_all()
        if not ok:
            return False

        # После победы НЕ ждём подсказку «F Завершить»: по словам владельца
        # игры она появляется не всегда, а для сброса босса достаточно убежать
        # на исходную позицию.  Небольшая пауза 0.5 с компенсирует то, что бот
        # видит баннер победы раньше, чем человек успевает среагировать.
        # Если подсказка всё же попадётся по пути — нажмём F (необязательно).
        self._reset_finish_state()
        self.controls.wait(float(cfg.get('post_kill_wait_seconds', 0.0)), self.inputs)

        # После боя камера может смотреть в любую сторону.  Записанный return —
        # это W+Shift к воротам выхода, то есть на юг (компас S).  Вместо
        # слепого фиксированного разворота читаем компас и доводим S в центр.
        use_compass = bool(self.nav_cfg.get('enabled', True))
        gv_cfg = self.cfg.get('gate_vision') or {}
        gate_vision_on = bool(gv_cfg.get('enabled', False))
        gate_done = False
        if bool(gv_cfg.get('enabled', False)) and bool(gv_cfg.get('use_exit', True)):
            gate_done = self._align_to_gate(0, 'после победы')
        if not gate_done and use_compass:
            if not self._align_heading(self.exit_letter, 'после победы'):
                raise RuntimeError(f'Не удалось развернуть камеру к выходу (компас {self.exit_letter}). '
                                   'Смотрите nav_*.jpg в logs; цикл остановлен.')
        elif not gate_done and not gate_vision_on:
            turn = int(cfg.get('turn_after_kill_mouse_dx', 3600))
            if turn:
                self.log(f'Разворот после победы (фиксированный, без детекции/компаса): мышь dx={turn:+d}.')
                self.inputs.mouse_turn(turn,
                                       int(cfg.get('turn_mouse_micro_step', 36)),
                                       float(cfg.get('turn_mouse_step_delay_seconds', 0.002)))
                self.controls.wait(float(cfg.get('turn_settle_seconds', 0.2)), self.inputs)
        elif not gate_done:
            self.log('Детекция выхода не подтвердилась — продолжаю без точного разворота '
                     '(полагаюсь на детекцию во время ходьбы).')

        if gate_vision_on and not gate_done:
            self._center_exit_view()

        did_visual_return = False
        if gate_vision_on:
            did_visual_return = self._run_to_gate_visual_v2()
        if not did_visual_return:
            if bool(cfg.get('walk_return_until_boundary', False)):
                if not self._walk_return_until_boundary(
                        float(cfg.get('return_walk_timeout_seconds', 30.0))):
                    raise RuntimeError('Точка разворота не распознана за отведённое время. '
                                       'Смотрите nav_*.jpg в logs; цикл остановлен.')
            else:
                tick = float(self.finish_cfg.get('scan_interval_seconds', 0.02))
                play_route('return', self.inputs, self.controls, cfg, self.log,
                           on_tick=self._finish_tick if (self.finish.enabled and not self._finish_seen) else None,
                           tick_interval=tick, root=self.profile_root)
                self._wait_with_finish_scan(float(cfg.get('respawn_wait_seconds', 0.0)))
        else:
            # Ручной референс из видео: сразу после выхода за ворота
            # разворачиваемся и бежим назад к боссу, без паузы 3 с.
            self.controls.wait(float(self.gate_cfg.get('after_exit_wait_seconds', 0.2)), self.inputs)

        # Вернулись к воротам/старту.  Разворачиваемся обратно к арене (N),
        # чтобы следующий approach (W+Shift) снова вёл к боссу.
        if use_compass:
            if not self._align_heading(self.approach_letter, 'перед новым подходом'):
                raise RuntimeError(f'После возврата не удалось развернуться к арене '
                                   f'(компас {self.approach_letter}). '
                                   'Смотрите nav_*.jpg в logs; цикл остановлен.')
        elif not gate_vision_on:
            turn_back = int(cfg.get('turn_before_approach_mouse_dx', -3600))
            if turn_back:
                self.log(f'Разворот перед новым подходом (фиксированный, без детекции/компаса): мышь dx={turn_back:+d}.')
                self.inputs.mouse_turn(turn_back,
                                       int(cfg.get('turn_mouse_micro_step', 36)),
                                       float(cfg.get('turn_mouse_step_delay_seconds', 0.002)))
                self.controls.wait(float(cfg.get('turn_settle_seconds', 0.2)), self.inputs)
        else:
            self.log('Разворот к входу — полагаюсь на детекцию входа (_align_to_gate ниже).')

        if bool(gv_cfg.get('enabled', False)) and bool(gv_cfg.get('use_entrance', True)):
            self._entrance_phase_after_water()

        # Проверка «вышли или нет»: после разворота на N кадр должен совпадать
        # с исходной точкой (мост перед аркой, босс внутри — скриншоты
        # владельца). Если совпадения нет, бот всё ещё в арене: разворачиваемся
        # на S, снова ищем/проходим ворота, разворачиваемся на N и повторяем
        # проверку, пока исходная точка не подтвердится.
        if bool(self.startpoint_cfg.get('enabled', True)) and self.startpoint.has_refs():
            if not self._confirm_start_point():
                raise RuntimeError('Исходная точка так и не подтвердилась после '
                                   'нескольких попыток выхода из арены. '
                                   'Смотрите nav_*startpoint_not_confirmed.jpg в logs; '
                                   'цикл остановлен.')
        return True

    def run(self, max_cycles: int = 0) -> int:
        self.controls.start()
        self.log('Бот готов. Разрешение 1920x1080, '
                 'персонаж — в стартовой точке маршрута approach.')
        self.log(f'{self.controls.pause_key.upper()} — пауза/продолжить | '
                 f'{self.controls.stop_key.upper()} — стоп. '
                 'Аварийный стоп: курсор в левый верхний угол.')
        self.log(f'Эхо-детектор: шаблон={self.echo.use_template}, '
                 f'YOLO={"да" if self.echo.model is not None else "нет"} | '
                 f'Death-детектор: шаблон (порог {self.death.threshold:.2f}), '
                 f'YOLO-fallback={"да" if self.death.model is not None else "нет"}')
        if bool(self.startpoint_cfg.get('enabled', True)) and self.startpoint.has_refs():
            self.log(f'Детектор исходной точки: {self.startpoint.ref_count()} эталонов, '
                     f'SIFT-порог {self.startpoint.threshold:.0f}.')
        else:
            self.log('Детектор исходной точки выключен или нет эталонов — '
                     'подтверждение выхода за ворота не выполняется.')
        try:
            if not self._wait_for_start_signal():
                self.log('Остановлено до старта.')
                return 0
            self.log('СТАРТ!')
            cycle = 0
            while not self.controls.stop_event.is_set():
                cycle += 1
                ok = self._cycle(cycle)
                if not ok:
                    self.log('Цикл прерван. Все кнопки отпущены.')
                    break
                self.log(f'Цикл {cycle} завершён.')
                if max_cycles and cycle >= max_cycles:
                    self.log(f'Достигнут лимит циклов ({max_cycles}) — остановка.')
                    break
            return 0
        except StopRequested:
            self.log(f'Остановлено ({self.controls.stop_key.upper()}).')
            return 0
        except FailSafeStop as exc:
            self.log(f'Аварийная остановка: {exc}.')
            return 2
        except FocusLost as exc:
            self.log(f'Остановка: {exc}. Верните фокус игре и запустите снова.')
            return 3
        except KeyboardInterrupt:
            self.log('Остановлено с клавиатуры.')
            return 0
        except Exception as exc:
            self.log(f'ОШИБКА: {exc}')
            traceback.print_exc()
            return 1
        finally:
            self.inputs.release_all()
            self.controls.stop()
            self.screen.close()
            self.log('Все зажатые кнопки и клавиши отпущены. Бот остановлен.')

    def _wait_for_start_signal(self) -> bool:
        """Auto-start once the game window is in the foreground (or by start hotkey).

        This removes the need to hit a global hotkey: after starting the batch
        file the user simply clicks the game window and the bot starts by
        itself.  With ``auto_start_on_game_focus: false`` only the configured
        start key starts it.
        """
        auto = bool(self.cfg.get('auto_start_on_game_focus', True))
        start_key = self.controls.start_key.upper()
        stop_key = self.controls.stop_key.upper()
        if not auto:
            self.log(f'{start_key} — старт. Переключитесь в окно игры и нажмите {start_key}.')
            return self.controls.wait_for_start()
        self.log('Жду окно игры: переключитесь в ArcheAge Chronicles — бот стартует сам. '
                 f'({start_key} тоже работает, {stop_key} — отмена.)')
        while not self.controls.stop_event.is_set():
            if self.controls.start_event.is_set():
                self.controls.start_event.clear()
                if self.controls.window_title.lower() in foreground_window_title().lower():
                    self.log(f'Старт по {start_key} (окно игры в фокусе).')
                    return True
                self.log(f'{start_key} получен, но окно игры не в фокусе. '
                         'Переключитесь в ArcheAge Chronicles — старт произойдёт сам.')
                continue
            title = foreground_window_title()
            if self.controls.window_title.lower() in title.lower():
                self.log(f'Окно игры в фокусе ({title.strip()}) — автостарт...')
                try:
                    self.controls.wait(0.6, self.inputs)
                except FocusLost:
                    self.log('Фокус снова потерян — снова жду окно игры.')
                    continue
                return True
            time.sleep(0.15)
        return False


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    if argv is None and len(sys.argv) == 1:
        print('=== BossLoop bot ===')
        print('Выбери босса:')
        print('  1. Подводный клык')
        print('  2. Блуждающий')
        print('  0. Выход')
        try:
            choice = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if choice in ('', '0'):
            return 0
        prof = {'1': 'podvodny_klyk', '2': 'bluzhdayushchiy'}.get(choice)
        if prof is None:
            print('Нет такого пункта.')
            return 1
        title = 'Подводный клык' if prof == 'podvodny_klyk' else 'Блуждающий'
        print(f'Профиль: {title}')
        print('  [Enter] — старт')
        print('  [F8]    — старт в игре')
        print('  [F10]   — пауза/продолжить')
        print('  [F12]   — стоп')
        try:
            input('Enter — старт...')
        except (EOFError, KeyboardInterrupt):
            return 0
        argv = ['--profile', prof]
    ap = argparse.ArgumentParser(description='CV-бот фарма боссов (ArcheAge Chronicles)')
    ap.add_argument('--cycles', type=int, default=0, help='остановиться после N циклов (0 = бесконечно)')
    ap.add_argument('--config', default=None,
                    help='путь к config.json (по умолчанию config.json или profiles/<profile>/config.json)')
    ap.add_argument('--profile', default=None,
                    help='имя профиля босса: каталог profiles/<имя>/ '
                         '(config.json, assets, routes, model, logs)')
    args = ap.parse_args(argv)

    profile_root = None
    if args.profile:
        profile_root = ROOT / 'profiles' / args.profile
        if not profile_root.is_dir():
            raise SystemExit(f'Профиль не найден: {profile_root}')
    if args.config:
        config_path = Path(args.config)
    elif profile_root is not None:
        config_path = profile_root / 'config.json'
    else:
        config_path = CONFIG_PATH

    log = Logger(profile_root / 'logs' if profile_root is not None else None)
    try:
        cfg = load_config(config_path)
        if profile_root is not None:
            log(f'Профиль босса: {args.profile} ({profile_root})')
        if not is_user_admin():
            log('ВНИМАНИЕ: бот запущен БЕЗ прав администратора. Если игра запущена '
                'от имени администратора, Windows (UIPI) заблокирует нажатия и '
                'персонаж не сдвинется. Запускайте run.bat / run_one_cycle.bat — '
                'они сами запросят права администратора (UAC).')
        bot = BossFarmBot(cfg, log, profile_root=profile_root)
        rc = bot.run(max_cycles=args.cycles)
    finally:
        log.close()
    return rc


if __name__ == '__main__':
    raise SystemExit(main())

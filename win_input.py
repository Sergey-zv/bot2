"""Low-level Windows keyboard events with hardware scan codes.

PyAutoGUI sends virtual-key events which many games ignore.  ArcheAge
Chronicles, like most action games, reads scan codes.  This small wrapper uses
the documented SendInput() API with KEYEVENTF_SCANCODE, the same approach as
pydirectinput.  The physical WASD keys are sent by scan code and therefore do
not depend on the Windows keyboard layout.

Only the keys used by the routes/combat are mapped: WASD, Shift, Space, Ctrl, Alt,
and the healing key 1.
"""
from __future__ import annotations

import ctypes
import math
import time
from ctypes import wintypes

user32 = ctypes.WinDLL('user32', use_last_error=True)

ULONG_PTR = ctypes.c_size_t
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001

# Set 1 make codes (the low byte is the scan code sent with KEYEVENTF_SCANCODE)
SCAN_CODES = {
    '1': 0x02,
    'w': 0x11, 'a': 0x1E, 's': 0x1F, 'd': 0x20,
    'f': 0x21,
    'shift': 0x2A, 'space': 0x39, 'ctrl': 0x1D, 'alt': 0x38,
    'tab': 0x0F, 'esc': 0x01,
}


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [('wVk', wintypes.WORD),
                ('wScan', wintypes.WORD),
                ('dwFlags', wintypes.DWORD),
                ('time', wintypes.DWORD),
                ('dwExtraInfo', ULONG_PTR)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [('dx', wintypes.LONG),
                ('dy', wintypes.LONG),
                ('mouseData', wintypes.DWORD),
                ('dwFlags', wintypes.DWORD),
                ('time', wintypes.DWORD),
                ('dwExtraInfo', ULONG_PTR)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [('ki', _KEYBDINPUT), ('mi', _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ('u',)
    _fields_ = [('type', wintypes.DWORD), ('u', _INPUTUNION)]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
user32.SendInput.restype = wintypes.UINT
user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
user32.MapVirtualKeyW.restype = wintypes.UINT


def _send_key_scan(scan: int, key_up: bool) -> bool:
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
    inp = _INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki = _KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    return sent == 1


def key_down(key: str) -> bool:
    key = key.lower()
    if key not in SCAN_CODES:
        raise ValueError(f'unsupported key: {key!r}')
    return _send_key_scan(SCAN_CODES[key], False)


def key_up(key: str) -> bool:
    key = key.lower()
    if key not in SCAN_CODES:
        raise ValueError(f'unsupported key: {key!r}')
    return _send_key_scan(SCAN_CODES[key], True)


def mouse_move_relative(dx: int, dy: int = 0, micro_step: int = 36,
                        delay: float = 0.002) -> bool:
    """Move the mouse relatively (camera turn), in small SendInput steps.

    The same smoothing is used by the working turtle bot of this user
    (micro_step 36, delay 0.002 s).  The turn distance is configured in
    config.json: a live compass check showed dx=+1800 turns N->W (90°), so
    180° is dx=+3600 with the current game settings.
    """
    dx, dy = int(dx), int(dy)
    if dx == 0 and dy == 0:
        return True
    steps = max(1, math.ceil(max(abs(dx), abs(dy)) / max(1, int(micro_step))))
    prev_x = prev_y = 0
    for idx in range(1, steps + 1):
        cur_x = round(dx * idx / steps)
        cur_y = round(dy * idx / steps)
        sx, sy = cur_x - prev_x, cur_y - prev_y
        prev_x, prev_y = cur_x, cur_y
        inp = _INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.mi = _MOUSEINPUT(sx, sy, 0, MOUSEEVENTF_MOVE, 0, 0)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            return False
        if idx < steps and delay > 0:
            time.sleep(delay)
    return True


if __name__ == '__main__':
    # Harmless self-check of structure sizes only (does not send any input).
    print('sizeof(INPUT)=', ctypes.sizeof(_INPUT), 'expected 40 on x64')
    print('sizeof(KEYBDINPUT)=', ctypes.sizeof(_KEYBDINPUT))
    print('scan codes:', SCAN_CODES)

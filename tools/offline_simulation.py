"""Offline replay of the bot state machine over the three source recordings.

No game window and no input are touched.  The per-frame vision outputs already
computed in analysis/ (masked-template scores for echo prompt and death banner,
red-row boss-bar score) are sampled at the same cadence as the real bot loop.
Route timing, delays, thresholds and respawn wait are taken from config.json.

Run:  .venv\\Scripts\\python.exe -X utf8 tools\\offline_simulation.py
Output: analysis/final_simulation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    analysis = ROOT / 'analysis'
    meta = json.loads((analysis / 'frames' / 'meta.json').read_text(encoding='utf-8'))
    red_all = json.loads((analysis / 'bossred_all.json').read_text())
    echo_all = [json.loads((analysis / f'echo_darkmask_v{i}.json').read_text()) for i in range(3)]
    death_all = [json.loads((analysis / f'death_template_v{i}.json').read_text()) for i in range(3)]
    approach = json.loads((ROOT / 'routes' / 'approach.json').read_text(encoding='utf-8'))
    ret = json.loads((ROOT / 'routes' / 'return.json').read_text(encoding='utf-8'))
    a_end = max(float(e['t']) for e in approach)
    r_end = max(float(e['t']) for e in ret)
    echo_thr = cfg['echo']['template_threshold']
    death_thr = cfg['death']['template_threshold']
    death_confirm = int(cfg['death']['confirm_hits'])
    bar_thr = cfg['boss_bar']['min_red_row']
    press_int = cfg['echo']['press_interval_seconds']
    timeout = cfg['fight_timeout_seconds']

    def simulate(vi, loop_dt):
        fps = meta[f'v{vi}']['fps']
        n = meta[f'v{vi}']['frames']
        dur = n / fps
        es, ds, rd = echo_all[vi], death_all[vi], red_all[str(vi)]

        def idx(t):
            return max(0, min(n - 1, int(round(t * fps))))

        t = 0.0
        kills, starts = [], []
        presses = 0
        while t < dur:
            fs = t + a_end + cfg['fight_start_delay_seconds']
            # Wait for the boss bar after arrival.
            while fs < dur and rd[idx(fs)] < bar_thr:
                fs += 0.02
            if fs >= dur:
                break
            starts.append(round(fs, 2))
            hits = 0
            last_press = -1e9
            k = 0
            victory = None
            while True:
                tt = fs + k * loop_dt
                if tt >= dur or tt >= fs + timeout:
                    break
                if es[idx(tt)][1] >= echo_thr and tt - last_press >= press_int:
                    last_press = tt
                    presses += 1
                if ds[idx(tt)][1] >= death_thr:
                    hits += 1
                    if hits >= death_confirm:
                        victory = tt
                        break
                else:
                    hits = 0
                k += 1
            if victory is None:
                break
            kills.append(round(victory, 2))
            # F «Завершить» необязательна: после победы бот сразу (с паузой
            # post_kill_wait) бежит по return на исходную позицию, ждёт
            # respawn_wait и снова идёт approach.
            t = victory + cfg['post_kill_wait_seconds'] + r_end + cfg['respawn_wait_seconds']
        return {'kills': kills, 'fight_starts': starts, 'x2_taps': presses}

    rates = (0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
    out = {}
    for dt in rates:
        out[str(dt)] = {f'v{vi}': simulate(vi, dt) for vi in range(3)}
        print(f'loop {dt:.2f}s | ' + ' | '.join(
            f'v{vi}: {len(out[str(dt)][f"v{vi}"]["kills"])} побед, '
            f'{out[str(dt)][f"v{vi}"]["x2_taps"]} X2' for vi in range(3)))
    (analysis / 'final_simulation.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Saved analysis/final_simulation.json')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Разбор логов бота (profiles/<профиль>/logs/session_*.log) в человекочитаемый отчёт.

Зачем: по логу видно, где цикл теряет время и где рвётся навигация. Скрипт не
знает ничего про игру — он только классифицирует строки, которые пишет bot.py.

Использование:
    python tools/analyze_session.py profiles/bluzhdayushchiy/logs
    python tools/analyze_session.py profiles/bluzhdayushchiy/logs/session_20261229_1030.log
    python tools/analyze_session.py <путь> --md report.md      # сохранить отчёт

Печатает:
  * общую сводку (циклы, киллы, смерти, восстановления, среднее время цикла);
  * таблицу по циклам (время, чем закончился, число неудачных поисков меток);
  * топ проблемных мест с номерами строк лога, чтобы сразу прыгнуть в исходник.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

LINE_TS = re.compile(r'^\[(\d{2}):(\d{2}):(\d{2})\.(\d{2})\] (.*)$')

# (regex, ключ события, человекочитаемое имя)
PATTERNS: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r'^===== Цикл (\d+) \(навигация по меткам'), 'cycle_start', 'старт цикла'),
    (re.compile(r'^Цикл (\d+) завершён'), 'cycle_end', 'цикл завершён'),
    (re.compile(r'^ПОБЕДА: надпись'), 'kill', 'КИЛЛ'),
    (re.compile(r'^Таймаут боя'), 'fight_timeout', 'таймаут боя'),
    (re.compile(r'^Персонаж погиб'), 'death_fight', 'смерть в бою'),
    (re.compile(r'^Возрождение: жму'), 'respawn_press', 'нажатие F (возрождение)'),
    (re.compile(r'^Возрождение выполнено'), 'respawn_ok', 'возрождение удалось'),
    (re.compile(r'^Возрождение: полоса босса не вернулась'), 'respawn_fail', 'возрождение не удалось'),
    (re.compile(r'^Восстановление цикла \((.*?), раунд'), 'recovery_round', 'раунд восстановления'),
    (re.compile(r'^Восстановление: полоску босса вернуть не удалось'), 'recovery_fail', 'восстановление провалилось'),
    (re.compile(r'^Метка 2 исчезла с компаса'), 'marker2_arrived', 'прибыл к ②'),
    (re.compile(r'^Метка 2: бегу к ней'), 'marker3_run', 'пробег к ③'),
    (re.compile(r'^Подход: полоса босса появилась'), 'approach_bar', 'полоса босса на подходе'),
    (re.compile(r'^Подход: босс подтверждён'), 'approach_bar', 'полоса босса на подходе'),
    (re.compile(r'^Подход: полоса босса не появилась'), 'approach_timeout', 'подход не дал полосы'),
    (re.compile(r'^Подход: таймаут'), 'approach_timeout', 'подход не дал полосы'),
    (re.compile(r'не найдена за \d+ попыток|не найдена \(попытка'), 'align_fail', 'метка не наведена'),
    (re.compile(r'^Метка 1 не найдена на компасе'), 'marker1_missing', 'метка ① не найдена'),
    (re.compile(r'застревание', re.IGNORECASE), 'stuck', 'застревание'),
    (re.compile(r'— жму 1 \(попытка'), 'heal', 'лечение'),
    (re.compile(r'Безопасная остановка'), 'unsafe_stop', 'безопасная остановка (авария)'),
    (re.compile(r'^ОШИБКА:'), 'error', 'исключение'),
    (re.compile(r'ВНИМАНИЕ'), 'warn', 'ВНИМАНИЕ'),
    (re.compile(r'Детектор исходной точки|Старт по|СТАРТ!|Бот готов'), 'boot', 'старт бота'),
    (re.compile(r'Остановлено|Остановка:|Аварийная остановка'), 'stop', 'остановка'),
    (re.compile(r'Исходная точка'), 'startpoint', 'проверка исходной точки'),
]


@dataclass
class Event:
    ts: datetime | None
    key: str
    text: str
    lineno: int
    detail: str = ''


@dataclass
class Cycle:
    n: int
    start: datetime | None = None
    end: datetime | None = None
    kills: int = 0
    deaths: int = 0
    fight_timeouts: int = 0
    recoveries: int = 0
    align_failures: int = 0
    stuck: int = 0
    heals: int = 0
    result: str = ''
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float | None:
        if self.start and self.end:
            return (self.end - self.start).total_seconds()
        return None


def parse_lines(path: Path) -> tuple[list[Event], list[str]]:
    events: list[Event] = []
    problems: list[str] = []
    day = datetime(2000, 1, 1)
    for lineno, raw in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
        m = LINE_TS.match(raw.strip())
        if m:
            hh, mm, ss, cs, msg = m.groups()
            ts = day.replace(hour=int(hh), minute=int(mm), second=int(ss),
                             microsecond=int(cs) * 10000)
        else:
            ts, msg = None, raw
        for rx, key, _title in PATTERNS:
            mm2 = rx.search(msg)
            if mm2:
                events.append(Event(ts, key, msg, lineno, mm2.group(1) if mm2.groups() else ''))
                break
        else:
            if msg.strip() and ('Traceback' in msg or 'Error' in msg):
                problems.append(f'{lineno}: {msg.strip()[:160]}')
    return events, problems


def build_cycles(events: list[Event]) -> tuple[list[Cycle], list[str]]:
    cycles: list[Cycle] = []
    cur: Cycle | None = None
    tail: list[str] = []
    for ev in events:
        if ev.key == 'cycle_start':
            cur = Cycle(int(ev.detail or 0), start=ev.ts)
            cycles.append(cur)
            continue
        if cur is None:
            tail.append(f'[{ev.key}] {ev.text[:140]} (строка {ev.lineno})')
            continue
        if ev.key == 'cycle_end':
            cur.end = ev.ts
            cur.result = cur.result or 'ok'
        elif ev.key == 'kill':
            cur.kills += 1
        elif ev.key == 'death_fight':
            cur.deaths += 1
        elif ev.key == 'fight_timeout':
            cur.fight_timeouts += 1
            cur.result = cur.result or 'таймаут боя'
        elif ev.key == 'recovery_round':
            cur.recoveries += 1
            cur.result = cur.result or 'восстановление'
        elif ev.key in ('align_fail', 'marker1_missing'):
            cur.align_failures += 1
        elif ev.key == 'stuck':
            cur.stuck += 1
        elif ev.key == 'heal':
            cur.heals += 1
        elif ev.key == 'unsafe_stop':
            cur.result = 'аварийная остановка'
    if cycles and cycles[-1].end is None:
        cycles[-1].result = cycles[-1].result or 'не закончил (лог обрывается)'
    return cycles, tail


def fmt_dur(sec: float | None) -> str:
    if sec is None:
        return '—'
    return f'{sec:.1f} с'


def build_report(path: Path) -> str:
    events, problems = parse_lines(path)
    cycles, tail = build_cycles(events)
    counts = Counter(e.key for e in events)

    out: list[str] = []
    out.append(f'# Разбор лога: {path.name}\n')
    out.append(f'Событий распознано: **{len(events)}**\n')

    kills = counts.get('kill', 0)
    done = [c for c in cycles if c.end]
    total_time = sum(c.duration or 0 for c in done)
    out.append('## Сводка\n')
    out.append('| показатель | значение |')
    out.append('|---|---|')
    out.append(f'| циклов начато | {len(cycles)} |')
    out.append(f'| циклов завершено | {len(done)} |')
    out.append(f'| киллов | {kills} |')
    out.append(f'| смертей | {counts.get("death_fight", 0)} |')
    out.append(f'| таймаутов боя | {counts.get("fight_timeout", 0)} |')
    out.append(f'| раундов восстановления | {counts.get("recovery_round", 0)} |')
    out.append(f'| подходов без полосы босса | {counts.get("approach_timeout", 0)} |')
    out.append(f'| ненаведённых меток (поиск) | {counts.get("align_fail", 0)} |')
    out.append(f'| застреваний/выходов из них | {counts.get("stuck", 0)} |')
    out.append(f'| лечений | {counts.get("heal", 0)} |')
    out.append(f'| «Безопасная остановка» | {counts.get("unsafe_stop", 0)} |')
    out.append(f'| время в завершённых циклах | {fmt_dur(total_time)} |')
    if kills:
        out.append(f'| среднее на килл | {fmt_dur(total_time / kills)} |')
    if done:
        out.append(f'| среднее время цикла | {fmt_dur(total_time / len(done))} |')
    out.append('')

    if cycles:
        out.append('## Циклы\n')
        out.append('| # | время | киллов | смертей | таймаутов | восст. | поиск метки | застреваний | хил | итог |')
        out.append('|---|---|---|---|---|---|---|---|---|---|')
        for c in cycles:
            out.append(f'| {c.n} | {fmt_dur(c.duration)} | {c.kills} | {c.deaths} | '
                       f'{c.fight_timeouts} | {c.recoveries} | {c.align_failures} | '
                       f'{c.stuck} | {c.heals} | {c.result or "—"} |')
        out.append('')

    suspects: list[str] = []
    if counts.get('fight_timeout'):
        suspects.append('таймауты боя → бот стоит с зажатой ЛКМ без цели/вне мили '
                        '(см. `approach_after_bar_seconds`, `boss_stop_distance_m`, логика погони)')
    if counts.get('approach_timeout'):
        suspects.append('подход не дал полосы босса → метка ① наведена не туда либо стоп раньше времени')
    if counts.get('align_fail'):
        suspects.append('ненаведённые метки → банк шаблонов метки беден (у ① один шаблон) или маркер '
                        'перекрыт другим маркером на полосе')
    if counts.get('stuck'):
        suspects.append('застревания → геометрия/маршрут; смотреть nav_*.jpg рядом по времени')
    if counts.get('recovery_round'):
        suspects.append('восстановления → цепочка «ошибка → поиск поворотом»; чем их больше, '
                        'тем важнее watchdog')
    if counts.get('death_fight'):
        suspects.append('смерти в бою → нет лечения во время боя')
    if problems:
        suspects.append(f'в логе {len(problems)} строк с ошибками/traceback')
    if suspects:
        out.append('## На что смотреть\n')
        for s in suspects:
            out.append(f'* {s}')
        out.append('')

    if problems:
        out.append('## Ошибки в тексте лога\n')
        for p in problems[:20]:
            out.append(f'* {p}')
        out.append('')

    if tail:
        out.append('## События вне циклов\n')
        for t in tail[:20]:
            out.append(f'* {t}')
        out.append('')

    out.append('---\n')
    out.append('Полезные строки для ручного разбора (`grep` по логу):')
    out.append('```')
    out.append('grep -n "ПОБЕДА\\|Таймаут боя\\|Восстановление\\|не найдена" session_*.log')
    out.append('```')
    return '\n'.join(out)


def collect_logs(target: Path) -> list[Path]:
    if target.is_dir():
        logs = sorted(target.glob('session_*.log'))
        if not logs:
            logs = sorted(target.glob('*.log'))
        return logs
    return [target]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Разбор логов бота в отчёт')
    ap.add_argument('path', help='каталог с session_*.log или один файл лога')
    ap.add_argument('--md', default=None, help='сохранить отчёт в этот .md файл')
    args = ap.parse_args(argv)

    target = Path(args.path)
    logs = collect_logs(target)
    if not logs:
        print(f'Логи не найдены: {target}', file=sys.stderr)
        return 2

    chunks = [build_report(p) for p in logs]
    report = '\n\n'.join(chunks) if len(chunks) > 1 else chunks[0]
    if args.md:
        Path(args.md).write_text(report, encoding='utf-8')
        print(f'Отчёт сохранён: {args.md}')
    else:
        print(report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

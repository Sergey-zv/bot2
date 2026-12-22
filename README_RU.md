# Бот «Подводный клык» (ArcheAge Chronicles)

Единственный профиль бота — `profiles/podvodny_klyk/` (profile теперь по умолчанию).
Старый профиль «Блуждающий Эйдос» и все его файлы удалены.

## Запуск

- `run_podvodny_klyk.bat` / `run.bat` — бесконечный ферм-цикл.
- `run_podvodny_klyk_one_cycle.bat` / `run_one_cycle.bat` — один цикл (проверка).
- `label_marker.bat` — ручная разметка квадрата на скриншотах.

Требуются права администратора (скрипты сами запросят UAC). Первый запуск — `install.bat`.

## Цикл

1. **Подход**: W+Shift до появления полосы босса, затем ещё `approach_after_bar_seconds` (3 с) → бой.
2. **Бой**: зажата ЛКМ; по подсказке «Эхо высокого утёса» боковая кнопка X2 удерживается 3 с.
3. **Победа**: ждём баннер «Уничтожен: [Подводный клык]».
4. **Выход**: YOLO-детектор ищет «квадрат с плюсом» выхода (класс 0), ведёт его центр к центру экрана;
   между поисковыми поворотами пауза 4 с. Если детектор не видит — откат к компасу (буква W).
5. **Спуск к воде**: W+Shift до панели плавания / SIFT-эталона разворота.
6. **Разворот на E** → поиск квадрата «вход» (класс 1) → центрирование → W+Shift до полосы босса → бой.
7. Shift перезажимается каждые 3 с во время ходьбы; динамическое подруливание `walk_center`
   (визуально по bbox, иначе по компасу).

## Конфиг `profiles/podvodny_klyk/config.json`

- `gate_vision` — YOLO-детектор входа/выхода: `enabled`, `use_exit`, `use_entrance`,
  `model_path: model/exit_entrance.pt`, `confidence: 0.25`, `imgsz: 640`,
  `tolerance_px: 50`, `max_pulses: 40`, `search_mouse_dx: 120`, `search_pause_seconds: 4.0`.
- `walk_center` — динамическое центрирование в ходьбе: `tolerance_px`, `visual_tolerance_px: 50`,
  `interval_seconds: 0.5`.
- `heading_nav` — компас: `exit_letter: W`, `approach_letter: E`, `center_x: 1040`,
  `tolerance_px: 25`, `mouse_counts_per_px: 0.9`, `search_pause_seconds: 4.0`.
- `rollback`: `exit_center.enabled: false`, `approach_center.enabled: false` (яркостные эвристики отключены).
- `shift_repress_seconds: 3.0`, `shift_delay_seconds: 0.08` (порядок W → Shift).
- `echo`, `death`, `boss_bar`, `swim_hint_threshold` и др.

## Модель и датасет

- `profiles/podvodny_klyk/model/exit_entrance.pt` — YOLOv8n `exit_detector8_gpu`
  (класс 0 = exit, 1 = entrance), обучен на 216 изображениях `dataset/exit_vision3` (в git не входит).
- Инструменты разметки/обучения: `tools/label_marker.py`, `tools/label_user_shots.py`,
  `tools/build_exit_*.py`, `tools/autolabel_exit_frames.py`, `tools/train_exit_detector.py`.
- Метрики и разметка: `docs/metrics/`.

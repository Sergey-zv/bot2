# exit/entrance detector — попытка обучения (22.12.2026)

## Датасет `dataset/exit_vision`
- Источники — скриншоты владельца с красными рамками (класс 0 exit, 1 entrance):
  - live4_exit_cross_0.jpg → exit, box (611,71)-(1297,689)
  - live4_exit_cross_1.jpg → exit, box (892,186)-(1104,301)
  - live7_entrance_0.jpg → entrance, box (834,138)-(924,208)
  - live7_entrance_1.jpg — только красные линии, рамки нет → не использован
- Аугментация offline (`tools/build_exit_dataset.py`): яркость/контраст/гамма,
  канальный джиттер, шум, блюр, JPEG, поворот ±3°, масштаб 0.82–1.18, сдвиг.
  + 18 hard-negative кадров (пустые labels).
- Итог: train 66, val 22.
- Train: exit=aug of photo0 (30), entrance=aug of photo2 (24) + negatives.
  Val: exit=aug of photo1 (8), entrance=aug of photo2 (8) + negatives.

## Обучение (`tools/train_exit_detector.py`)
- База: model/gate.pt (yolov8n, старая голова переучилась на nc=2).
- 30 эпох, imgsz 480, CPU, ~9 минут, результат runs/exit_detector1.
- Метрики val: entrance P=0.99 R=1.00 mAP50=1.00; **exit P=1.0 R=0.00 mAP50=0.00**.
- Проверка на реальных кадрах: детектор срабатывает только на исходных фото
  (и их аугментациях), на живых after-W / after-E кадрах — 0 детекций даже при conf 0.10.
- Причина: 3 размеченных кадра — слишком мало; не покрывает разные ракурсы выхода.

## Решение
- `gate_vision.enabled: false` — детектор встроен в код (`_align_to_gate`,
  `ExitEntranceDetector`), но выключен, пока не набрано данных.
- Модель лежит в `profiles/podvodny_klyk/model/exit_entrance.pt`.
- Чтобы включить: `gate_vision.enabled: true` в config.
- Следующий шаг: 20–40 размеченных кадров (разные точки арены/берега, день-ночь).

## Авторазметка (22.12.2026, `tools/autolabel_exit_frames.py`)
- SIFT + `estimateAffinePartial2D` от размеченных фото → кадры дневного видео
  (после победы 49.5–54.5 / 132.5–137 / 240.8–246 с; подход 62.2–66.5 /
  172.2–176.5 / 262.7–266.5 с). Совпадение оказалось identity (scale 1.0)
  — видео/живые скрины после компаса показывают ровно тот же ракурс.
- Добавлено 43 кадра (train 109). Переобучено 15 эпох (`runs/exit_detector2`):
  val по-прежнему exit recall 0 (val — другой ракурс, маленькая рамка),
  на живых after-W/after-E кадрах 0 детекций.
- Вывод: авторазметка работает только для совпадающих ракурсов; для нового
  ракурса нужны ручные рамки.

"""Computer-vision detectors for the ArcheAge Chronicles boss farm.

Three independent signals are produced from a 1920x1080 BGR screen grab:

* EchoPromptDetector -- is the black-mouse "Эхо высокого утёса" prompt visible?
  Primary: trained YOLOv8n model (model/echo_prompt.pt).
  Fast path / fallback: masked NCC template match on the dark text outline.
* DeathDetector -- the YOLOv8n kill-banner model (model/death_msg.pt).
* BossBarDetector -- recognises the boss HUD at the top of the screen.  Legacy
  profiles use a red-row heuristic; the updated profile requires both the boss
  name (masked template match) and a long solid red HP-bar block.

All coordinates are in the 1920x1080 reference frame.  Frames of another size
are resized by normalize_frame().
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REF_W, REF_H = 1920, 1080


def normalize_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Return the frame at the reference resolution used by all detectors."""
    if frame_bgr is None:
        raise ValueError('empty frame')
    if frame_bgr.ndim == 2:
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    if frame_bgr.shape[0] != REF_H or frame_bgr.shape[1] != REF_W:
        frame_bgr = cv2.resize(frame_bgr, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
    return frame_bgr


@dataclass
class EchoDetection:
    visible: bool
    template_score: float = 0.0
    template_xy: tuple | None = None       # top-left of the 288x58 template block
    template_box: tuple | None = None      # x1, y1, x2, y2
    yolo_conf: float = 0.0
    yolo_box: tuple | None = None
    source: str = 'none'


class EchoPromptDetector:
    """Detect the prompt whose row ends with 'Эхо высокого утёса'.

    The template was cut from a clean frame of the supplied recording
    (analysis/frames/v1/f00180.jpg).  The mask uses only the dark ink outline
    (icon + lettering), so the changing arena background contributes nothing.
    On the three recordings the score jumps from ~0.40 (absent) to ~0.70-1.00
    (present); 0.62 is a comfortable threshold.
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.root = Path(root)
        self.template_path = self.root / cfg.get('template_path', 'assets/echo_prompt_template.png')
        tpl = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            raise FileNotFoundError(f'Echo prompt template not found: {self.template_path}')
        self.template = tpl
        # Old (day) screenshots gave a dark-outline mask.  On the new night
        # video the whole crop is dark, so that mask matched almost everything;
        # mask_mode='bright' picks the bright lettering instead (new profile).
        mask_mode = str(cfg.get('mask_mode', 'dark')).lower()
        if mask_mode == 'bright':
            ink = ((tpl > 150).astype(np.uint8) * 255)
        else:
            ink = ((tpl < 75).astype(np.uint8) * 255)
        self.mask = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        self.roi = tuple(int(v) for v in cfg.get('roi', [940, 500, 1560, 790]))
        self.template_threshold = float(cfg.get('template_threshold', 0.62))
        self.use_template = bool(cfg.get('use_template', True))
        self.use_yolo = bool(cfg.get('use_yolo', True))
        self.yolo_confidence = float(cfg.get('yolo_confidence', 0.50))
        self.yolo_imgsz = int(cfg.get('yolo_imgsz', 640))
        # YOLO is a fallback for ambiguous template scores.  On the held-out
        # video it produced 7 false positives only where the template score
        # was 0.37-0.41 (clearly "no prompt"), so it is not allowed to veto or
        # override a clearly absent template.  0.45 was the validated gate.
        self.yolo_min_template_score = float(cfg.get('yolo_min_template_score', 0.45))
        self.model = None
        self.model_error = ''
        self.model_path = self.root / cfg.get('yolo_model_path', 'model/echo_prompt.pt')
        if self.use_yolo and self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            except Exception as exc:  # keep the template fallback usable
                self.model_error = str(exc)
                print(f'[vision] YOLO echo-модель не загрузилась ({exc}); работает OpenCV-шаблон.')
        elif self.use_yolo:
            print(f'[vision] {self.model_path} не найден; пока работает только OpenCV-шаблон.')

    # ---- individual signals -------------------------------------------------
    def template_match(self, frame: np.ndarray):
        if not self.use_template:
            return 0.0, None, None
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < self.template.shape[1] or y1 - y0 < self.template.shape[0]:
            return 0.0, None, None
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        px, py = loc[0] + x0, loc[1] + y0
        return float(mx), (px, py), (px + 8, py + 4, px + 276, py + 54)

    def yolo_match(self, frame: np.ndarray):
        if self.model is None:
            return 0.0, None
        try:
            pred = self.model.predict(
                source=frame, imgsz=self.yolo_imgsz, conf=min(0.05, self.yolo_confidence / 4.0),
                iou=0.5, max_det=5, verbose=False, device='cpu')
            boxes = pred[0].boxes
            if boxes is None or len(boxes) == 0:
                return 0.0, None
            confs = boxes.conf.cpu().numpy()
            j = int(confs.argmax())
            xy = boxes.xyxy.cpu().numpy()[j]
            return float(confs[j]), tuple(float(v) for v in xy)
        except Exception as exc:
            print(f'[vision] Ошибка YOLO (echo): {exc}')
            return 0.0, None

    # ---- combined decision --------------------------------------------------
    def detect(self, frame: np.ndarray) -> EchoDetection:
        """Hybrid decision: template OR YOLO can confirm the prompt.

        Template is evaluated first (cheap).  If it already fires, we do not
        spend CPU time on YOLO for this frame.  If template is below threshold,
        YOLO gets a chance to recover difficult/blurred frames.
        """
        score, xy, box = self.template_match(frame)
        if self.use_template and score >= self.template_threshold:
            return EchoDetection(True, score, xy, box, 0.0, None, 'template')
        if self.model is not None and ((not self.use_template) or score >= self.yolo_min_template_score):
            conf, ybox = self.yolo_match(frame)
            if conf >= self.yolo_confidence:
                ybox_i = tuple(int(round(v)) for v in ybox) if ybox is not None else None
                return EchoDetection(True, score, xy, box, conf, ybox_i, 'yolo')
            return EchoDetection(False, score, xy, box, conf, ybox, 'none')
        # Clearly absent template score: do not even spend CPU on YOLO.
        return EchoDetection(False, score, xy, box, 0.0, None, 'none')

    def analyze(self, frame: np.ndarray) -> EchoDetection:
        """Run BOTH detectors unconditionally (evaluation / diagnostics)."""
        score, xy, box = self.template_match(frame)
        conf, ybox = self.yolo_match(frame)
        ybox_i = tuple(int(round(v)) for v in ybox) if ybox is not None else None
        t_hit = self.use_template and score >= self.template_threshold
        y_hit = self.model is not None and conf >= self.yolo_confidence
        if t_hit and y_hit:
            src = 'both'
        elif t_hit:
            src = 'template'
        elif y_hit:
            src = 'yolo'
        else:
            src = 'none'
        return EchoDetection(t_hit or y_hit, score, xy, box, conf, ybox_i, src)


@dataclass
class TabPromptDetection:
    visible: bool = False
    template_score: float = 0.0
    xy: tuple | None = None


class TabPromptDetector:
    """Подсказка «[Tab] Волна крови» (скилл воина).

    Шаблон вырезан из кропа владельца (image-5): чёрный кейкап Tab + светлые
    буквы. Маска — только чёрный кейкап и яркий текст, фон (снег/скалы/пещера)
    в матч не входит. На 4 кропах владельца с разными фонами score 0.96–1.00.
    Позиция на полном экране измерена по кадру владельца (image-8): строка Tab
    слева на x≈1125, y≈561 — ROI по умолчанию узкий вокруг неё. Порог 0.85:
    строка другого скилла («Мощный удар ногой») набирает лишь ~0.70.
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.threshold = float(cfg.get('template_threshold', 0.85))
        self.roi = tuple(int(v) for v in cfg.get('roi', [1100, 545, 1400, 605]))
        path = Path(root) / cfg.get('template_path', 'assets/tab_wave_template.png')
        self.template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            raise FileNotFoundError(f'Tab wave template not found: {path}')
        ink = (((self.template > 190) | (self.template < 40)).astype(np.uint8) * 255)
        self.mask = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    def detect(self, frame: np.ndarray) -> TabPromptDetection:
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < self.template.shape[1] or y1 - y0 < self.template.shape[0]:
            return TabPromptDetection(False, 0.0, None)
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        score = float(mx)
        return TabPromptDetection(score >= self.threshold, score,
                                  (loc[0] + x0, loc[1] + y0))


@dataclass
class DeathDetection:
    visible: bool
    template_score: float = 0.0
    template_xy: tuple | None = None
    yolo_conf: float = 0.0
    source: str = 'none'


class DeathDetector:
    """Detect the victory banner and, optionally, the persistent defeated emblem.

    Primary detector is a masked template match on the bright lettering.
    It is fast, stable across the whole 3-second fade of the banner and much
    more reliable than the legacy YOLOv8n death_msg weights (which fire only
    intermittently on the animated banner).  The old YOLO model is kept as an
    optional fallback, disabled by default.

    Template is the banner cut from v1 frame 1588 (x=676..1240, y=306..354).
    On all 6278 frames of the recordings the masked bright-text score is
    0.62..0.96 inside the ten kill banners and < 0.55 elsewhere; threshold 0.60.

    For the second boss an optional auxiliary template matches the red emblem
    above «Враг повержен». It stays visible during the fade when the big banner
    has already become too faint for the main detector.
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.root = Path(root)
        self.threshold = float(cfg.get('template_threshold', 0.60))
        self.roi = tuple(int(v) for v in cfg.get('roi', [560, 250, 1340, 380]))
        self.template_path = self.root / cfg.get('template_path', 'assets/death_banner_template.png')
        self.template = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            raise FileNotFoundError(f'Death banner template not found: {self.template_path}')
        bright = ((self.template > 150).astype(np.uint8) * 255)
        self.mask = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        self.model = None
        self.error = ''
        self.use_yolo = bool(cfg.get('use_yolo_fallback', False))
        self.yolo_confidence = float(cfg.get('yolo_confidence', 0.5))
        self.imgsz = int(cfg.get('yolo_imgsz', 640))
        self.model_path = self.root / cfg.get('yolo_model_path', 'model/death_msg.pt')
        self.use_emblem = bool(cfg.get('use_emblem', False))
        self.emblem_threshold = float(cfg.get('emblem_threshold', 0.78))
        self.emblem_roi = tuple(int(v) for v in cfg.get('emblem_roi', [800, 170, 1120, 330]))
        self.emblem_template = None
        if self.use_emblem:
            emblem_path = self.root / cfg.get('emblem_template_path',
                                               'assets/victory_emblem_template.png')
            self.emblem_template = cv2.imread(str(emblem_path), cv2.IMREAD_GRAYSCALE)
            if self.emblem_template is None:
                raise FileNotFoundError(f'Victory emblem template not found: {emblem_path}')
        if self.use_yolo and self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            except Exception as exc:
                self.error = str(exc)

    def template_match(self, frame: np.ndarray):
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < self.template.shape[1] or y1 - y0 < self.template.shape[0]:
            return 0.0, None
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        return float(mx), (loc[0] + x0, loc[1] + y0)

    def emblem_match(self, frame: np.ndarray):
        if self.emblem_template is None:
            return 0.0, None
        x0, y0, x1, y1 = self.emblem_roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        th, tw = self.emblem_template.shape[:2]
        if x1 - x0 < tw or y1 - y0 < th:
            return 0.0, None
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.emblem_template, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        return float(mx), (loc[0] + x0, loc[1] + y0)

    def yolo_match(self, frame: np.ndarray) -> float:
        if self.model is None:
            return 0.0
        try:
            pred = self.model.predict(source=frame, imgsz=self.imgsz, conf=0.005,
                                      max_det=5, verbose=False, device='cpu')[0]
            boxes = pred.boxes
            if boxes is None or len(boxes) == 0:
                return 0.0
            return float(boxes.conf.max())
        except Exception as exc:
            print(f'[vision] Ошибка YOLO (death_msg): {exc}')
            return 0.0

    def detect(self, frame: np.ndarray) -> DeathDetection:
        score, xy = self.template_match(frame)
        if score >= self.threshold:
            return DeathDetection(True, score, xy, 0.0, 'template')
        if self.emblem_template is not None:
            emblem_score, emblem_xy = self.emblem_match(frame)
            if emblem_score >= self.emblem_threshold:
                return DeathDetection(True, emblem_score, emblem_xy, 0.0, 'emblem')
        if self.model is not None:
            conf = self.yolo_match(frame)
            if conf >= self.yolo_confidence:
                return DeathDetection(True, score, xy, conf, 'yolo')
            return DeathDetection(False, score, xy, conf, 'none')
        return DeathDetection(False, score, xy, 0.0, 'none')

    def confidence(self, frame: np.ndarray) -> float:
        """Backward-compatible scalar: the masked-template death score."""
        return self.template_match(frame)[0]


@dataclass
class DeathScreenReading:
    visible: bool = False
    score: float = 0.0
    xy: tuple | None = None


class DeathScreenDetector:
    """Recognise the resurrection screen shown after the player dies."""

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.threshold = float(cfg.get('threshold', 0.60))
        self.roi = tuple(int(v) for v in cfg.get('roi', [100, 760, 850, 1000]))
        path = Path(root) / cfg.get('template_path', 'assets/death_screen_template.png')
        self.template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            raise FileNotFoundError(f'Death screen template not found: {path}')
        ink = ((self.template > 150).astype(np.uint8) * 255)
        self.mask = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    def detect(self, frame: np.ndarray) -> DeathScreenReading:
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        th, tw = self.template.shape[:2]
        if x1 - x0 < tw or y1 - y0 < th:
            return DeathScreenReading()
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        score = float(mx)
        xy = (x0 + loc[0], y0 + loc[1])
        return DeathScreenReading(score >= self.threshold, score, xy)


@dataclass
class BossPresence:
    present: bool = False
    name_ok: bool = False
    bar_ok: bool = False
    name_score: float = 0.0
    name_box: tuple | None = None
    bar_box: tuple | None = None
    redness: int = 0
    strong_bar: bool = False


class BossBarDetector:
    """Detect the boss HUD at the top of the screen.

    Legacy profiles (``require_name`` не задан) use the old cheap heuristic:
    a row of red pixels in the ROI.  If ``require_name=True`` the detector is
    composite: it requires BOTH a masked template match of the boss name AND a
    solid horizontal red HP-bar block.  This prevents random red pixels or a
    single bright HUD element from being taken for a boss bar.
    """

    def __init__(self, cfg: dict, root: Path | None = None):
        self.cfg = cfg
        self.left = int(cfg.get('left', 560))
        self.right = int(cfg.get('right', 1360))
        self.top = int(cfg.get('top', 40))
        self.bottom = int(cfg.get('bottom', 170))
        self.min_red_row = int(cfg.get('min_red_row', 430))

        self.require_name = bool(cfg.get('require_name', False))
        self.name_threshold = float(cfg.get('name_threshold', 0.55))
        self.name_roi = tuple(int(v) for v in cfg.get('name_roi', [720, 45, 1200, 112]))
        self.name_template = None
        self.name_template_gray = None
        self.name_mask = None

        # HP bar geometry: after horizontal opening only wide solid red runs
        # survive; then a connected component must look like a filled bar.
        self.bar_min_width = max(2, int(cfg.get('bar_min_width_px', 32)))
        self.bar_min_height = int(cfg.get('bar_min_height_px', 6))
        self.bar_min_aspect = float(cfg.get('bar_min_aspect', 2.5))
        self.bar_min_fill = float(cfg.get('bar_min_fill_ratio', 0.50))
        self.bar_min_area = int(cfg.get('bar_min_area_px', 180))
        # Широкая сплошная полоска (boss bar во всю ширину HUD) сама по себе
        # однозначна: имя в этот момент может не читаться из-за фона за ним
        # (ткань/деревья), и ждать score>=name_threshold нельзя — подход
        # срывался на 9+ с мерцания имени при уже видимой полосе.
        # НО одна ширина — не критерий: свечение крыши хижины при движении
        # камеры сливалось в компонент >=350 px и давало ложный present 3/3
        # (полоски на экране ещё не было). Поэтому strong-ярус в analyze()
        # дополнительно требует тонкую полосу (h<=bar_strong_max_height),
        # вытянутость (aspect>=bar_strong_min_aspect) и хоть какое-то
        # сходство имени (name_score>=bar_strong_name_min).
        self.bar_strong_width = max(2, int(cfg.get('bar_strong_width_px', 350)))
        self.bar_strong_max_height = int(cfg.get('bar_strong_max_height_px', 40))
        self.bar_strong_min_aspect = float(cfg.get('bar_strong_min_aspect', 12.0))
        self.bar_strong_name_min = float(cfg.get('bar_strong_name_min', 0.30))

        if self.require_name:
            base = Path(root) if root is not None else Path(__file__).resolve().parent
            path = base / cfg.get('name_template_path', 'assets/boss_name_template.png')
            tpl = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if tpl is None:
                raise FileNotFoundError(f'Boss name template not found: {path}')
            self.name_template = tpl
            self.name_template_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            ink = (((h < 15) | (h > 165)) & (s > 60) & (v > 95)).astype(np.uint8) * 255
            self.name_mask = cv2.dilate(
                ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    def _red_mask(self, frame: np.ndarray):
        crop = frame[self.top:self.bottom, self.left:self.right]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        if self.require_name:
            red = ((h < 15) | (h > 165)) & (s > 70) & (v > 40)
        else:
            # Preserve the legacy heuristic for the other boss profile.
            red = ((h < 12) | (h > 165)) & (s > 70) & (v > 60)
        return red.astype(np.uint8)

    def redness(self, frame: np.ndarray) -> int:
        red = self._red_mask(frame)
        return int(red.sum(axis=1).max()) if red is not None else 0

    def _bar_box_from_red(self, red) -> tuple | None:
        if red is None or red.size == 0:
            return None
        kernel = np.ones((1, self.bar_min_width), np.uint8)
        long_rows = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(long_rows, 8)
        best = None
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if w < self.bar_min_width or h < self.bar_min_height:
                continue
            if w / float(max(1, h)) < self.bar_min_aspect:
                continue
            if area < self.bar_min_area or area / float(max(1, w * h)) < self.bar_min_fill:
                continue
            if best is None or area > best[0]:
                box = (self.left + x, self.top + y, self.left + x + w, self.top + y + h)
                best = (area, box)
        return best[1] if best is not None else None

    def _name_match(self, frame: np.ndarray):
        if self.name_template_gray is None:
            return 0.0, None
        x0, y0, x1, y1 = self.name_roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        th, tw = self.name_template_gray.shape[:2]
        if x1 - x0 < tw or y1 - y0 < th:
            return 0.0, None
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self.name_template_gray, cv2.TM_CCOEFF_NORMED,
                                mask=self.name_mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        px, py = x0 + loc[0], y0 + loc[1]
        return float(mx), (px, py, px + tw, py + th)

    def analyze(self, frame: np.ndarray) -> BossPresence:
        red = self._red_mask(frame)
        redness = int(red.sum(axis=1).max()) if red is not None else 0
        if not self.require_name:
            return BossPresence(present=redness >= self.min_red_row, redness=redness)
        bar_box = self._bar_box_from_red(red)
        name_score, name_box = self._name_match(frame)
        name_ok = name_score >= self.name_threshold
        bar_ok = bar_box is not None
        bar_w = (bar_box[2] - bar_box[0]) if bar_box else 0
        bar_h = (bar_box[3] - bar_box[1]) if bar_box else 0
        # Настоящий boss bar на живых кадрах: h<=29, aspect>=18, name>=0.44.
        # Ложный «сильный» компонент (крыша хижины): h=56, aspect<=6, name~0.17.
        strong_bar = (bar_ok and bar_w >= self.bar_strong_width
                      and bar_h <= self.bar_strong_max_height
                      and bar_w / float(max(1, bar_h)) >= self.bar_strong_min_aspect
                      and name_score >= self.bar_strong_name_min)
        return BossPresence(present=bar_ok and (name_ok or strong_bar),
                            name_ok=name_ok, bar_ok=bar_ok,
                            name_score=name_score, name_box=name_box, bar_box=bar_box,
                            redness=redness, strong_bar=strong_bar)

    def present(self, frame: np.ndarray) -> bool:
        return self.analyze(frame).present


@dataclass
class HealthReading:
    ok: bool = False
    ratio: float | None = None
    fill_px: int = 0
    rows: int = 0
    box: tuple | None = None


class PlayerHealthDetector:
    """Чтение красной полосы HP игрока в нижнем HUD (1920x1080).

    Полоса заполняется слева, полная ширина 484 px (x = 415..899), рабочая
    полоса строк — y = 966..974 (проверено по строкам на живом видео).

    Раньше здесь было жёсткое условие «красный пробег начинается ровно на
    левом краю полосы (±4 px)». В тёплых красно-оранжевых локациях (Блуждающий:
    62 % полосы HUD проходит по «красному» порогу детектора) красное начинается
    на 30–40 px ЛЕВЕЕ полосы, корректный пробег отбраковывался, и детектор
    отдавал None либо обрезок в пару пикселей → ложные 0.2 % при полном HP.

    Теперь три независимых оценки, режим задаётся `mode`:
      * 'left_edge' — прежнее поведение (для отката);
      * 'rows'      — медиана ширин по строкам без привязки к левому краю;
      * 'fill_edge' — правый край яркой заливки (устойчив к разрывам в строках);
      * 'robust'    — по умолчанию: если оценки 'rows' и 'fill_edge' близки,
                      берём среднее, иначе большую (обе ошибаются вниз:
                      первая — на разрывах заливки, вторая — на вспышках).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.roi = tuple(int(v) for v in cfg.get('roi', [400, 958, 920, 982]))
        self.bar_left = int(cfg.get('bar_left_x', 415))
        self.full_width = max(1, int(cfg.get('bar_full_width_px', 484)))
        self.min_fill_width = max(1, int(cfg.get('min_fill_width_px', 1)))
        self.left_tolerance = max(0, int(cfg.get('left_tolerance_px', 4)))
        self.mode = str(cfg.get('mode', 'robust')).lower()
        rows = cfg.get('edge_rows') or [966, 975]
        self.edge_rows = (int(rows[0]), int(rows[1]))
        self.edge_min_frac = float(cfg.get('edge_min_column_fill', 0.6))
        self.edge_v_min = int(cfg.get('edge_v_min', 95))
        self.edge_s_min = int(cfg.get('edge_s_min', 60))
        self.edge_max_gap = int(cfg.get('edge_max_gap_px', 8))
        self.agree_tolerance = float(cfg.get('agree_tolerance_ratio', 0.10))

    # --- оценка 1/2: по строкам ------------------------------------------
    def _rows(self, frame: np.ndarray, anchor_left: bool) -> HealthReading:
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            return HealthReading()
        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hh, ss, vv = cv2.split(hsv)
        red = ((hh < 15) | (hh > 165)) & (ss > 70) & (vv > 60)
        widths = []
        boxes = []
        for row in range(red.shape[0]):
            xs = np.flatnonzero(red[row])
            if len(xs) == 0:
                continue
            for run in np.split(xs, np.where(np.diff(xs) > 1)[0] + 1):
                start = x0 + int(run[0])
                end = x0 + int(run[-1]) + 1
                if anchor_left:
                    if abs(start - self.bar_left) > self.left_tolerance:
                        continue
                elif start > self.bar_left + self.left_tolerance:
                    continue
                eff_start = max(start, self.bar_left)
                width = min(end, self.bar_left + self.full_width) - eff_start
                if width < self.min_fill_width:
                    continue
                widths.append(width)
                boxes.append((eff_start, y0 + row, eff_start + width, y0 + row + 1))
        if not widths:
            return HealthReading()
        fill = int(round(float(np.median(widths))))
        ratio = min(1.0, max(0.0, fill / float(self.full_width)))
        tolerance = max(3, int(0.05 * fill))
        good = [box for box, width in zip(boxes, widths) if abs(width - fill) <= tolerance]
        if not good:
            good = boxes
        box = (min(b[0] for b in good), min(b[1] for b in good),
               max(b[2] for b in good), max(b[3] for b in good))
        return HealthReading(True, ratio, fill, len(widths), box)

    # --- оценка 3: правый край яркой заливки ------------------------------
    def _fill_edge(self, frame: np.ndarray) -> HealthReading:
        h, w = frame.shape[:2]
        y0, y1 = self.edge_rows
        bx0, bx1 = self.bar_left, self.bar_left + self.full_width
        y0, y1 = max(0, y0), min(h, y1)
        bx0, bx1 = max(0, bx0), min(w, bx1)
        if y1 - y0 < 4 or bx1 - bx0 < 32:
            return HealthReading()
        band = frame[y0:y1, bx0:bx1]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        hh, ss, vv = cv2.split(hsv)
        bright = (((hh < 15) | (hh > 165)) & (ss >= self.edge_s_min) & (vv >= self.edge_v_min))
        cols = np.flatnonzero(bright.mean(axis=0) >= self.edge_min_frac)
        if cols.size == 0:
            return HealthReading()
        edge = int(cols[0])
        for x in cols[1:]:
            if int(x) - edge <= self.edge_max_gap:
                edge = int(x)
            else:
                break
        fill = edge + 1
        if fill < self.min_fill_width:
            return HealthReading()
        ratio = min(1.0, max(0.0, fill / float(self.full_width)))
        return HealthReading(True, ratio, fill, int(bright.shape[0]), (bx0, y0, bx0 + fill, y1))

    def read(self, frame: np.ndarray) -> HealthReading:
        if self.mode == 'left_edge':
            return self._rows(frame, anchor_left=True)
        rows = self._rows(frame, anchor_left=False)
        if self.mode == 'rows':
            return rows
        edge = self._fill_edge(frame)
        if self.mode == 'fill_edge':
            return edge if edge.ok else rows
        # 'robust'
        if rows.ok and edge.ok:
            lo, hi = sorted((float(rows.ratio), float(edge.ratio)))
            ratio = (lo + hi) / 2.0 if (hi - lo) <= self.agree_tolerance else hi
            return HealthReading(True, ratio, int(round(ratio * self.full_width)),
                                 max(rows.rows, edge.rows), edge.box)
        return rows if rows.ok else edge


@dataclass
class FinishDetection:
    visible: bool
    score: float = 0.0
    xy: tuple | None = None


class FinishPromptDetector:
    """Detect the post-kill interact prompt «[F] Завершить».

    After the boss dies the game shows a glowing spot with a white key-cap «F»
    and the word «Завершить».  The prompt is anchored in the world, so it
    moves around the screen with the camera; the detector therefore searches
    a broad rectangle instead of a fixed UI slot.  Pressing F completes the
    kill; without it the character stays at the glowing spot and the next boss
    never respawns.

    Template: 0.75x crop of the prompt from the user's live screenshot
    (analysis/user_after_kill.jpg), bright-letter mask.  Validated on all 6278
    frames: score >= 0.42 only inside nine real prompt episodes; background
    peaks stay below ~0.30.  A NaN/inf guard is needed because a fully uniform
    region can produce a division by zero in NCC (seen once in v0).
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.enabled = bool(cfg.get('enabled', True))
        self.roi = tuple(int(v) for v in cfg.get('roi', [750, 430, 1750, 930]))
        self.scale = float(cfg.get('scale', 0.75))
        self.threshold = float(cfg.get('threshold', 0.40))
        path = Path(root) / cfg.get('template_path', 'assets/finish_prompt_template_075.png')
        tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            raise FileNotFoundError(f'Finish prompt template not found: {path}')
        self.template = tpl
        bright = ((tpl > 150).astype(np.uint8) * 255)
        self.mask = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    def detect(self, frame: np.ndarray) -> FinishDetection:
        if not self.enabled:
            return FinishDetection(False)
        x0, y0, x1, y1 = self.roi
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        roi = frame[y0:y1, x0:x1]
        if self.scale != 1.0:
            roi = cv2.resize(roi, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < self.template.shape[0] or gray.shape[1] < self.template.shape[1]:
            return FinishDetection(False)
        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        score = float(mx)
        if not np.isfinite(score):
            return FinishDetection(False)
        px = int(round(loc[0] / self.scale + x0))
        py = int(round(loc[1] / self.scale + y0))
        return FinishDetection(score >= self.threshold, score, (px, py))


@dataclass
class CompassReading:
    """Where the requested cardinal letter is on the top HUD compass."""
    found: bool
    letter: str = ''
    score: float = 0.0
    x: float | None = None          # centre x of the matched letter, 1920 px frame
    offset: float | None = None     # x - compass centre; negative = left of centre


class CompassReader:
    """Read direction letters from the in-game compass strip.

    The game camera is mouse-controlled and during a chaotic fight its heading
    can end up different every time.  The compass at the top of the HUD always
    shows the world directions, so a fixed number of mouse counts is not a
    reliable way to turn toward the exit gate.  We locate the white letter
    ``S`` (exit gate) or ``N`` (arena side after returning) with a small
    grayscale template cut from the user's own 1920x1080 screenshots.

    The game has no fixed centre tick in this HUD, but its 1920 px screen centre
    is a reliable reference: heading S/N is aligned when the corresponding
    letter is within about 45 px of the screen centre.
    """

    ROI = (560, 105, 1300, 155)  # x0, y0, x1, y1 below the compass line
    CENTRE_X = 960.0

    def __init__(self, root: Path, score_threshold: float = 0.60):
        self.root = Path(root)
        self.score_threshold = float(score_threshold)
        self.templates: dict[str, list[np.ndarray]] = {}
        for letter in ('N', 'S', 'E', 'W'):
            paths = sorted((self.root / 'assets').glob(f'compass_{letter.lower()}_bank_*.png'))
            if not paths:
                # backwards-compatible single-glyph template
                path = self.root / 'assets' / f'compass_{letter.lower()}.png'
                paths = [path] if path.exists() else []
            bank = []
            for path in paths:
                tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if tpl is not None:
                    bank.append(tpl)
            if not bank:
                # Old profiles only ship N and S glyphs (E/W are optional).
                if letter in ('N', 'S'):
                    raise FileNotFoundError(f'Compass glyph templates not found for {letter}')
                continue
            self.templates[letter] = bank

    def detect(self, frame: np.ndarray, letter: str) -> CompassReading:
        if letter.upper() not in self.templates:
            return CompassReading(False, letter, -1.0)
        x0, y0, x1, y1 = self.ROI
        h, w = frame.shape[:2]
        roi = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        best_score = -1.0
        best_cx = 0.0
        # Several templates cut from the owner's screenshots: the glyph is
        # the same, but backgrounds differ (wood, sky, rock).  The best match
        # of the bank is much more reliable than one fixed template.
        for tpl in self.templates[letter.upper()]:
            if gray.shape[0] < tpl.shape[0] or gray.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mx, _, loc = cv2.minMaxLoc(res)
            score = float(mx)
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_cx = x0 + loc[0] + tpl.shape[1] / 2.0
        if not np.isfinite(best_score) or best_score < self.score_threshold:
            return CompassReading(False, letter, best_score)
        return CompassReading(True, letter, best_score, best_cx, best_cx - self.CENTRE_X)


@dataclass
class GateDetection:
    found: bool
    confidence: float = 0.0
    box: tuple | None = None   # x1, y1, x2, y2 in 1920x1080 frame

    @property
    def centre_x(self):
        return None if self.box is None else (self.box[0] + self.box[2]) / 2.0

    @property
    def width(self):
        return 0.0 if self.box is None else float(self.box[2] - self.box[0])


class GateDetector:
    """YOLOv8n fine-tune for the exit gate arch (class ``gate``).

    The gate is what the user actually wants to reach after a kill; compass S
    alone is not enough, because the fight may leave the character a little
    left/right of the arch.  The model is trained on boxes marked on the
    owner's 1920x1080 screenshots (``dataset/gate_vision``).
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.root = Path(root)
        self.enabled = bool(cfg.get('enabled', True))
        self.confidence = float(cfg.get('confidence', 0.25))
        self.imgsz = int(cfg.get('imgsz', 480))
        self.augment = bool(cfg.get('augment', False))
        # If the primary size misses the gate (a viewpoint not represented
        # in the small training set), retry at other input scales.  A weak
        # candidate is accepted only when it lies in the central part of the
        # screen (after compass S the exit is roughly ahead) and has a
        # plausible gate width — this throws away trees/roofs at the borders.
        self.fallback_sizes = [int(v) for v in cfg.get('fallback_imgsizes', [960, 640])]
        self.fallback_min_confidence = float(cfg.get('fallback_min_confidence', 0.04))
        self.zone_halfwidth_px = float(cfg.get('center_zone_halfwidth_px', 360.0))
        self.min_box_width_px = float(cfg.get('min_box_width_px', 90.0))
        self.max_box_width_px = float(cfg.get('max_box_width_px', 700.0))
        self.model_path = self.root / cfg.get('model_path', 'model/gate.pt')
        self.model = None
        self.model_error = ''
        if self.enabled and self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            except Exception as exc:
                self.model_error = str(exc)
        elif self.enabled:
            self.model_error = f'model not found: {self.model_path}'

    def _raw(self, frame: np.ndarray, imgsz: int, floor: float):
        pred = self.model.predict(
            source=frame, imgsz=imgsz, conf=floor,
            iou=0.45, max_det=12, verbose=False, device='cpu', augment=self.augment)
        boxes = pred[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        return [(float(confs[j]), tuple(float(v) for v in xyxy[j])) for j in range(len(confs))]

    def _plausible(self, conf: float, box: tuple, min_conf: float) -> bool:
        if conf < min_conf:
            return False
        cx = (box[0] + box[2]) / 2.0
        bw = box[2] - box[0]
        if abs(cx - CompassReader.CENTRE_X) > self.zone_halfwidth_px:
            return False
        return self.min_box_width_px <= bw <= self.max_box_width_px

    def detect(self, frame: np.ndarray) -> GateDetection:
        if self.model is None:
            return GateDetection(False)
        try:
            floor = min(0.05, self.confidence / 2.0)
            primary = self._raw(frame, self.imgsz, floor)
            # Fast path: a confident detection at the normal input size.
            good = [(c, b) for c, b in primary if self._plausible(c, b, self.confidence)]
            if good:
                conf, box = max(good, key=lambda x: x[0])
                return GateDetection(True, conf, box)

            # Fallback: multi-scale retry, take the most confident candidate
            # in the central screen zone.  Live 16:27 showed a post-victory
            # view where 480 px gave 0.03-0.06 only, while 960 px found the
            # gate with 0.37 and 640 px with 0.14.
            candidates = []
            for size in self.fallback_sizes:
                raw = self._raw(frame, size, max(0.005, self.fallback_min_confidence * 0.7))
                candidates.extend((c, b) for c, b in raw
                                  if self._plausible(c, b, self.fallback_min_confidence))
            if candidates:
                conf, box = max(candidates, key=lambda x: x[0])
                return GateDetection(True, conf, box)

            best = max((c for c, _ in primary), default=0.0)
            return GateDetection(False, best)
        except Exception as exc:
            self.model_error = str(exc)
            return GateDetection(False)


class BoundaryDetector:
    """Visual "do not go past here" boundary on the bridge behind the gate.

    The owner sent three screenshots of the spot where the bot must stop after
    leaving the arena (wooden bridge with the huge hanging statue).  Timers
    were unreliable: the same code once stopped in time and once ran past the
    bridge.  We therefore compare live frames with those screenshots using
    SIFT feature matches.  Scores on pre-gate frames are ~25-52, on the
    boundary frames 55-71.  The caller enables the check only after at least
    ``min_walk_seconds`` of walking, which excludes the pre-gate high matches.
    """

    def __init__(self, root: Path, cfg: dict | None = None):
        cfg = cfg or {}
        self.root = Path(root)
        self.threshold = float(cfg.get('boundary_sift_threshold', 31.0))
        self.nfeatures = int(cfg.get('nfeatures', 800))
        self.scale = (960, 540)
        self._sift = cv2.SIFT_create(nfeatures=self.nfeatures, contrastThreshold=0.02)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._refs = []
        for path in sorted((self.root / 'assets').glob('exit_boundary_*.jpg')):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, self.scale, interpolation=cv2.INTER_AREA)
            kp, des = self._sift.detectAndCompute(img, None)
            if des is not None and len(kp) > 0:
                self._refs.append((kp, des))

    def score(self, frame_bgr: np.ndarray) -> float:
        if not self._refs:
            return 0.0
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] != self.scale[0] or gray.shape[0] != self.scale[1]:
            gray = cv2.resize(gray, self.scale, interpolation=cv2.INTER_AREA)
        kp, des = self._sift.detectAndCompute(gray, None)
        if des is None or len(kp) == 0:
            return 0.0
        best = 0
        for _, ref_des in self._refs:
            try:
                ms = self._matcher.knnMatch(ref_des, des, k=2)
                good = sum(1 for m, n in ms if m.distance < 0.75 * n.distance)
                best = max(best, good)
            except cv2.error:
                continue
        return float(best)

    def reached(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        s = self.score(frame_bgr, stop_at=self.threshold)
        return s >= self.threshold, s


class StartPointDetector:
    """Recognise the owner's "starting point" — the bridge in front of the
    arena gate (wooden arch with the hanging statue/boss inside).

    After the exit-gate walk the bot has to verify that it really got out of
    the arena.  The old stop heuristics (lost the gate for N seconds / max
    walk) can end while the bot is still inside: live 17:18 cycle 2 stopped by
    ``max_walk`` in the middle of the arena, and the next 'N' heading looked
    at a hut instead of the arch.  The owner sent 19 screenshots of the true
    start point; we match live frames against that bank with SIFT (960x540,
    same idea as BoundaryDetector).

    Calibration on the live screenshots of the same session: the confirmed
    start-point view scored 76-77 good matches, the inside-arena view 28,
    gate walk-end / aimed / boundary views 17-26.  Threshold 45 sits in the
    middle of that gap.
    """

    REF_GLOB = 'startpoint_ref_*.jpg'

    def __init__(self, root: Path, cfg: dict | None = None):
        cfg = cfg or {}
        self.root = Path(root)
        self.threshold = float(cfg.get('threshold', 45.0))
        self.nfeatures = int(cfg.get('nfeatures', 800))
        self.scale = (960, 540)
        self._sift = cv2.SIFT_create(nfeatures=self.nfeatures, contrastThreshold=0.02)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._refs: list = []
        for path in sorted((self.root / 'assets').glob(self.REF_GLOB)):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape[1] != self.scale[0] or img.shape[0] != self.scale[1]:
                img = cv2.resize(img, self.scale, interpolation=cv2.INTER_AREA)
            kp, des = self._sift.detectAndCompute(img, None)
            if des is not None and len(kp) > 0:
                self._refs.append(des)

    def has_refs(self) -> bool:
        return bool(self._refs)

    def ref_count(self) -> int:
        return len(self._refs)

    def score(self, frame_bgr: np.ndarray, stop_at: float | None = None) -> float:
        """Число «хороших» SIFT-пар с лучшим эталоном банка.

        stop_at — ранний выход: как только счёт достиг этого значения, остальные
        эталоны не проверяем. Нужно для скорости: на кадре, где совпадение
        заведомо есть, хватает одного-двух эталонов вместо всех (V29).
        """
        if not self._refs:
            return 0.0
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] != self.scale[0] or gray.shape[0] != self.scale[1]:
            gray = cv2.resize(gray, self.scale, interpolation=cv2.INTER_AREA)
        kp, des = self._sift.detectAndCompute(gray, None)
        if des is None or len(kp) == 0:
            return 0.0
        best = 0
        for ref_des in self._refs:
            try:
                ms = self._matcher.knnMatch(ref_des, des, k=2)
            except cv2.error:
                continue
            good = sum(1 for pair in ms
                       if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
            best = max(best, good)
            if stop_at is not None and best >= stop_at:
                break
        return float(best)

    def reached(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        s = self.score(frame_bgr, stop_at=self.threshold)
        return s >= self.threshold, s


class InteractPromptDetector:
    """Подсказки взаимодействия: «[F] Подняться» и «[F] Спуститься».

    Зачем именно два слова. Кейкап «F» одинаковый и внизу у лестницы, и НАВЕРХУ:
    в записи владельца на t=121 с у верхнего края лестницы игра показывает
    «F Спуститься». Первая версия детектора (V28) смотрела только на кейкап и
    поэтому считала верх низом — бот жал F и отправлял персонажа обратно вниз,
    а потом «поднимался» снова (живой тест 31.12, 11:47). Поэтому теперь
    шаблоны — целые строки с КЕЙКАПОМ И СЛОВОМ, и класс их различает.

    Замеры (1920x1080, ROI 700..1400 x 480..900, TM_CCOEFF_NORMED):
        «Подняться» на кадрах с этой подсказкой        0.31–1.00
        «Подняться» на кадрах без подсказки (45 кадров) 0.19–0.32
        «Спуститься» на кадре верха                     1.00
        «Спуститься» на кадрах с «Подняться»            0.32–0.48

    Порог «Подняться» 0.40 (выше всех негативов 0.32), а «Спуститься»
    дополнительно запрещает считать кадр подъёмом, если его счёт ≥ 0.60.
    Блёклые кадры (0.31–0.33) порог не проходят — это безопасный пропуск:
    бот просто проверит ещё раз через 0.2 с, подсказка видна ~2 с.
    """

    def __init__(self, root, cfg=None):
        cfg = cfg or {}
        self.cfg = cfg
        self.threshold = float(cfg.get('prompt_threshold', 0.40))
        self.down_threshold = float(cfg.get('prompt_down_threshold', 0.60))
        self.roi = tuple(int(v) for v in cfg.get('prompt_roi', [700, 480, 1400, 900]))
        assets = Path(root) / 'assets'
        self.up = [img for img in (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                                   for p in sorted(assets.glob('interact_prompt_up*.png')))
                   if img is not None]
        self.down = [img for img in (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                                     for p in sorted(assets.glob('interact_prompt_down*.png')))
                     if img is not None]
        if not self.up or not self.down:
            raise FileNotFoundError(
                f'prompt templates not found in {assets}: up={len(self.up)}, down={len(self.down)}')

    def _best(self, sub, templates) -> float:
        best = -1.0
        for tpl in templates:
            if tpl.shape[0] > sub.shape[0] or tpl.shape[1] > sub.shape[1]:
                continue
            res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            best = max(best, float(res.max()))
        return best

    def detect(self, frame) -> tuple[str | None, float]:
        """('up' | 'down' | None, счёт).

        'up'   — на экране «F Подняться» (мы внизу у лестницы, можно жать F);
        'down' — на экране «F Спуститься» (мы НАВЕРХУ: F жать нельзя, и это
                 готовое подтверждение, что подъём завершён).
        """
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.roi
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return None, 0.0
        gray = (frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[y0:y1, x0:x1]
        s_up = self._best(gray, self.up)
        s_down = self._best(gray, self.down)
        if s_down >= self.down_threshold and s_down > s_up:
            return 'down', s_down
        if s_up >= self.threshold and s_down < self.down_threshold:
            return 'up', s_up
        return None, max(s_up, s_down)

    def visible(self, frame) -> tuple[bool, float]:
        """Совместимость: «видна ли подсказка ПОДНЯТЬСЯ» (а не «Спуститься»)."""
        kind, score = self.detect(frame)
        return kind == 'up', score


class LadderPitDetector(StartPointDetector):
    """«Мы упали с платформы и стоим внизу у лестницы».

    Тот же SIFT-механизм, что у StartPointDetector, но банк эталонов — кадры
    нижней площадки под лестницей (взяты из записи владельца, где он падает
    и поднимается обратно: t = 7.5…37 с). Замер разделимости:

        живые скрины владельца на месте падения (6)  458–477
        скрины владельца, первый набор (7)            58–466
        кадры внизу у лестницы (видео)                152–469
        верх/арена (то же видео)                      13–35
        старое видео (арена, коридор, бой, 34 кадра)   11–39

    Банк: 8 кадров из записи + 13 скринов владельца, в том числе 6 кадров из
    живого теста падения (яркое солнце) — именно на них первый банк не
    срабатывал (21–53 при пороге 60), из-за чего бот не понял, что упал (V31).
    Порог 48 сидит в разрыве: максимум по рабочей локации 39, по верху 35,
    а внизу у лестницы — 58 и выше. Кадры «смотрю вверх по лестнице» (19–37)
    порог не проходят, поэтому успех подъёма проверяется тремя подряд
    (см. bot._climb_ladder).
    """

    REF_GLOB = 'ladder_ref_*.jpg'

    def __init__(self, root: Path, cfg: dict | None = None):
        cfg = cfg or {}
        merged = {'threshold': 48.0, 'nfeatures': 500}
        merged.update(cfg)
        super().__init__(root, merged)


class ExitEntranceDetector:
    """YOLOv8n-детектор «выход» (класс 0) / «вход» (класс 1) арены Подводного клыка.

    Обучен на размеченных владельцем скриншотах и аугментациях
    (dataset/exit_vision, runs/exit_detector1).  Возвращает bbox лучшего
    совпадения нужного класса.
    """

    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg or {}
        self.root = Path(root)
        self.conf = float(self.cfg.get('confidence', 0.25))
        self.imgsz = int(self.cfg.get('imgsz', 480))
        self.model_path = self.root / self.cfg.get('model_path', 'model/exit_entrance.pt')
        self.model = None
        self.model_error = ''
        if self.cfg.get('enabled', False) and self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            except Exception as exc:  # pragma: no cover
                self.model_error = str(exc)
        else:
            self.model_error = ('disabled' if not self.cfg.get('enabled', False)
                                else f'model not found: {self.model_path}')

    def available(self) -> bool:
        return self.model is not None

    def detect(self, frame: np.ndarray, cls_id: int | None = None):
        """Return (x1, y1, x2, y2, conf, cls) of the best box for cls_id."""
        if self.model is None:
            return None
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf,
                                 verbose=False, device='cpu')[0]
        best = None
        for b in res.boxes:
            c = int(b.cls[0])
            if cls_id is not None and c != cls_id:
                continue
            cfd = float(b.conf[0])
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            if best is None or cfd > best[4]:
                best = (x1, y1, x2, y2, cfd, c)
        return best


@dataclass
class Waypoint:
    """Пронумерованная метка на полосе компаса (① ② ③) + расстояние над ней."""
    number: int
    center_x: float
    score: float = 1.0
    distance: int | None = None


class WaypointReader:
    """Метки 1/2/3 на компасе и расстояние (например «19m») над активной меткой.

    Метка — белое кольцо с цифрой (y≈86–140, x 500–1400). Шаблоны нарезаны из
    скриншотов владельца: assets/wp_marker_{1,2,3}.png (48x48, grayscale) и
    assets/wp_digit_{0,1,2,3,5,6,9}.png (20x20, grayscale) для цифр дистанции.
    """

    ROI = (500, 60, 1400, 180)

    def __init__(self, root):
        from pathlib import Path
        self.root = Path(root)
        # Кэш последнего кадра: в циклах движения один и тот же кадр
        # детектится 2-3 раза (stop_check + внутренний детект + подруливание).
        # Без кэша каждый повторный detect — это повторное OCR/фолбэк-сканирование
        # (~50-150 мс), из-за чего исчезновение метки замечается поздно.
        self._detect_cache = {}
        self._fb_last_t = 0.0
        self._fb_cache = {}
        self.marker_tpl = {}
        for p in sorted((self.root / 'assets').glob('wp_marker_*.png')):
            parts = p.stem.split('_')
            if len(parts) < 3 or not parts[2].isdigit():
                continue
            d = int(parts[2])
            t = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if t is not None:
                self.marker_tpl.setdefault(d, []).append(t)
        self.digit_tpl = {}
        for p in sorted((self.root / 'assets').glob('wp_digit_*.png')):
            t = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if t is not None:
                self.digit_tpl[p.stem.split('_')[-1]] = cv2.resize(t, (20, 20))
        # --- Фолбэк для перекрытых/далёких меток: кольцо на дистанции сильно
        # мельче шаблона (88 м -> ~24 px против ~34 px вблизи), а при
        # наложении ① на ② контуры колец сливаются/разрываются, и контурный
        # метод метку не находит (остаётся только цифра). Для маркеров,
        # не найденных контурами, дополнительно сканируем полосу компаса
        # прямым мультимасштабным матчем шаблонов (размеры кольца 22..40 px).
        self._fallback_tpl = {}
        for num, ts in self.marker_tpl.items():
            by_size = {}
            for sz in (22, 24, 26, 28, 30, 32, 34, 36, 40):
                by_size[sz] = [cv2.resize(t, (sz, sz)) for t in ts]
            self._fallback_tpl[num] = by_size

    def available(self) -> bool:
        return len(self.marker_tpl) == 3 and len(self.digit_tpl) >= 5

    def _read_distance(self, gray, top: int, cx: int):
        """Прочитать число («19m» → 19) из полосы над меткой. None — не распознано.

        Пробуем тёмный фон (белый текст) и светлый фон (тёмный текст): во втором
        случае инвертируем полосу. На снегу/тумане текст тёмный.
        """
        y0 = max(0, top - 45)
        x0 = max(0, cx - 40)
        band = gray[y0:top - 4, x0:cx + 40]
        if band.shape[0] < 10 or band.shape[1] < 20:
            return None
        for invert in (False, True):
            bnd = (255 - band) if invert else band
            for tv in (160, 190, 210, 230, 245):
                _, th = cv2.threshold(bnd, tv, 255, cv2.THRESH_BINARY)
                nl, lab, st, _ = cv2.connectedComponentsWithStats(th, 8)
                comps = [(int(st[i][0]), int(st[i][1]), int(st[i][2]), int(st[i][3]), int(st[i][4]))
                         for i in range(1, nl)]
                comps = [c for c in comps if c[4] >= 6 and c[2] >= 3 and c[3] >= 5 and c[1] > 15]
                comps.sort()
                txt = ''
                saw_m = False
                ok = True
                for c in comps:
                    if c[2] >= 12 and c[3] <= 8:      # буква m
                        saw_m = True
                        break
                    crop = cv2.resize(bnd[c[1]:c[1] + c[3], c[0]:c[0] + c[2]], (20, 20))
                    sc, d = max((float(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED)[0, 0]), d)
                                for d, t in self.digit_tpl.items())
                    if sc < 0.5:
                        ok = False
                        break
                    txt += d
                if ok and saw_m and txt:
                    try:
                        return int(txt)
                    except ValueError:
                        pass
        return None

    def detect(self, frame, read_distance: bool = True) -> dict:
        """→ {номер метки: Waypoint}. Метки, которых нет на полосе, не попадут в словарь.

        read_distance=False — только найти метки и их x; цифры расстояния не читать.
        """
        cache_key = (id(frame), bool(read_distance))
        hit = self._detect_cache.get(cache_key)
        if hit is None and not read_distance:
            # Тот же кадр уже разобран с чтением расстояний — берём его:
            # подход вызывает detect() и с цифрами, и без (подруливание),
            # раньше это был двойной полный проход.
            hit = self._detect_cache.get((id(frame), True))
        if hit is not None and hit[0] is frame:
            return dict(hit[1])
        out = {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = self.ROI
        roi = gray[y0:y1, x0:x1]
        _, th = cv2.threshold(roi, 190, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            a = cv2.contourArea(c)
            if not (18 <= w <= 40 and 18 <= h <= 40 and a / float(w * h) >= 0.6):
                continue
            g = cv2.resize(roi[y:y + h, x:x + w], (48, 48))
            scores = {d: max(float(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)[0, 0]) for t in ts)
                      for d, ts in self.marker_tpl.items()}
            d = max(scores, key=scores.get)
            if scores[d] < 0.75:
                continue
            cx = x0 + x + w / 2.0
            top = y0 + y
            dist = self._read_distance(gray, top, int(cx)) if read_distance else None
            wp = Waypoint(d, cx, scores[d], dist)
            if d not in out or wp.score > out[d].score:
                out[d] = wp

        # --- СВЕТЛЫЙ ФОН (туман/снег/небо): метки тёмные на белом.
        if not out:
            th2 = (roi < 190).astype(np.uint8) * 255
            cnts2, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts2:
                x, y, w, h = cv2.boundingRect(c)
                if w < 14 or h < 14 or w > 60 or h > 65:
                    continue
                if h > w + 3:          # контур слит с текстом сверху — берём нижний квадрат
                    y = y + h - w
                    h = w
                if not (18 <= w <= 44 and 18 <= h <= 44):
                    continue
                g = cv2.resize(roi[y:y + h, x:x + w], (48, 48))
                scores = {d: max(float(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)[0, 0]) for t in ts)
                          for d, ts in self.marker_tpl.items()}
                d = max(scores, key=scores.get)
                if scores[d] < 0.75:
                    continue
                cx = x0 + x + w / 2.0
                dist = self._read_distance(gray, y0 + y, int(cx)) if read_distance else None
                wp = Waypoint(d, cx, scores[d], dist)
                if d not in out or wp.score > out[d].score:
                    out[d] = wp
        # Мультимасштабный фолбэк — 95% времени детекции (81 комбинация
        # matchTemplate). Считаем его не чаще fallback_min_interval секунд:
        # кольца компаса за 0.1 с не убегают, а стоимость падает в разы.
        now = time.monotonic()
        if now - self._fb_last_t >= self.FALLBACK_MIN_INTERVAL:
            out = self._fallback(gray, out)
            self._fb_last_t = now
            self._fb_cache = dict(out)
        else:
            for num, wp in self._fb_cache.items():
                if num not in out:
                    out[num] = wp
        if len(self._detect_cache) > 4:
            self._detect_cache.clear()
        self._detect_cache[cache_key] = (frame, out)
        return dict(out)

    # Порог фолбэка: полностью видимая дальняя ① набирает 0.62-0.77,
    # скрытая за ② метка ① — лишь ~0.42 (такой случай закрывает прокси-②
    # в bot.py, а не детектор).
    FALLBACK_THRESHOLD = 0.60
    FALLBACK_BAND = (75, 130)   # абсолютные y полосы колец на компасе
    FALLBACK_MIN_INTERVAL = 0.10  # сек: не чаще 10 раз в секунду (см. detect)

    def _fallback(self, gray, out):
        """Мультимасштабный поиск маркеров, не найденных контурами.

        Кандидаты в радиусе 14 px от уже найденных меток отбрасываются:
        шаблоны разных цифр на одном месте дают взаимные отклики до ~0.67,
        и без этого подавления на месте ② ложно находилась бы ③/①.
        Дистанция фолбэк-меткам не читается (None): текст над соседней
        меткой мог бы приписаться не той метке.
        """
        x0, _y0, x1, _y1 = self.ROI
        by0, by1 = self.FALLBACK_BAND
        band = gray[by0:by1, x0:x1]
        if band.shape[0] < 24 or band.shape[1] < 24 or not self._fallback_tpl:
            return out
        occupied = [(wp.center_x, 103.0) for wp in out.values()]
        cands = []
        for num, by_size in self._fallback_tpl.items():
            if num in out:
                continue
            for sz, ts in by_size.items():
                for t in ts:
                    res = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    if mx < self.FALLBACK_THRESHOLD:
                        continue
                    cx = x0 + loc[0] + sz / 2.0
                    cy = by0 + loc[1] + sz / 2.0
                    if not (90.0 <= cy <= 118.0):
                        continue
                    if any(abs(cx - bx) < 14.0 for bx, _by in occupied):
                        continue
                    cands.append((float(mx), num, cx, cy))
        cands.sort(reverse=True)
        for mx, num, cx, cy in cands:
            if num in out:
                continue
            if any(abs(cx - ox) < 14.0 and abs(cy - oy) < 16.0
                   for ox, oy in occupied):
                continue
            out[num] = Waypoint(num, cx, mx, None)
            occupied.append((cx, cy))
        return out

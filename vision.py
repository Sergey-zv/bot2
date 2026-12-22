"""Computer-vision detectors for the ArcheAge Chronicles boss farm.

Three independent signals are produced from a 1920x1080 BGR screen grab:

* EchoPromptDetector -- is the black-mouse "Эхо высокого утёса" prompt visible?
  Primary: trained YOLOv8n model (model/echo_prompt.pt).
  Fast path / fallback: masked NCC template match on the dark text outline.
* DeathDetector -- the YOLOv8n kill-banner model (model/death_msg.pt).
* BossBarDetector -- a cheap colour/row heuristic that recognises the long red
  boss health bar at the top of the screen (it is absent while travelling).

All coordinates are in the 1920x1080 reference frame.  Frames of another size
are resized by normalize_frame().
"""
from __future__ import annotations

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
class DeathDetection:
    visible: bool
    template_score: float = 0.0
    template_xy: tuple | None = None
    yolo_conf: float = 0.0
    source: str = 'none'


class DeathDetector:
    """Detect the white 'Уничтожен: [Блуждающий Эйдос]' victory banner.

    Primary detector is a masked template match on the bright lettering.
    It is fast, stable across the whole 3-second fade of the banner and much
    more reliable than the legacy YOLOv8n death_msg weights (which fire only
    intermittently on the animated banner).  The old YOLO model is kept as an
    optional fallback, disabled by default.

    Template is the banner cut from v1 frame 1588 (x=676..1240, y=306..354).
    On all 6278 frames of the recordings the masked bright-text score is
    0.62..0.96 inside the ten kill banners and < 0.55 elsewhere; threshold 0.60.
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
        if self.model is not None:
            conf = self.yolo_match(frame)
            if conf >= self.yolo_confidence:
                return DeathDetection(True, score, xy, conf, 'yolo')
            return DeathDetection(False, score, xy, conf, 'none')
        return DeathDetection(False, score, xy, 0.0, 'none')

    def confidence(self, frame: np.ndarray) -> float:
        """Backward-compatible scalar: the masked-template death score."""
        return self.template_match(frame)[0]


class BossBarDetector:
    """Detect the boss health bar from the concentrated red row at the top.

    During the fight a single scanline of the bar contains 550-700 saturated
    red pixels; outside the fight the maximum is usually < 300.  A threshold of
    430 validated on all 6278 frames of the three recordings.  This is only a
    supporting signal for logging / arrival wait -- the victory decision and
    the Echo prompt detection do not depend on it.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.left = int(cfg.get('left', 560))
        self.right = int(cfg.get('right', 1360))
        self.top = int(cfg.get('top', 40))
        self.bottom = int(cfg.get('bottom', 170))
        self.min_red_row = int(cfg.get('min_red_row', 430))

    def redness(self, frame: np.ndarray) -> int:
        crop = frame[self.top:self.bottom, self.left:self.right]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red = ((h < 12) | (h > 165)) & (s > 70) & (v > 60)
        return int(red.sum(axis=1).max()) if red.size else 0

    def present(self, frame: np.ndarray) -> bool:
        return self.redness(frame) >= self.min_red_row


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
        if self.model_path.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            except Exception as exc:
                self.model_error = str(exc)
        else:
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
        s = self.score(frame_bgr)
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

    def __init__(self, root: Path, cfg: dict | None = None):
        cfg = cfg or {}
        self.root = Path(root)
        self.threshold = float(cfg.get('threshold', 45.0))
        self.nfeatures = int(cfg.get('nfeatures', 800))
        self.scale = (960, 540)
        self._sift = cv2.SIFT_create(nfeatures=self.nfeatures, contrastThreshold=0.02)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._refs: list = []
        for path in sorted((self.root / 'assets').glob('startpoint_ref_*.jpg')):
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
        for ref_des in self._refs:
            try:
                ms = self._matcher.knnMatch(ref_des, des, k=2)
            except cv2.error:
                continue
            good = sum(1 for pair in ms
                       if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
            best = max(best, good)
        return float(best)

    def reached(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        s = self.score(frame_bgr)
        return s >= self.threshold, s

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

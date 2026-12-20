"""ONNX vision detector (vision.onnx) + Turn-Ready stability & state extraction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from carrom_rl.config import AndroidLayout, BoardConfig
from carrom_rl.state_encoder import encode_board_state

CLASSES = ("puck", "striker", "queen")

# Static board markings in canonical [0, 1]^2 (y-up) coordinates: 4 pockets + 8 baseline end-dots
_POCKET_CIRCLES: tuple[tuple[float, float, float], ...] = (
    (0.055, 0.055, 0.032),
    (0.945, 0.055, 0.032),
    (0.055, 0.945, 0.032),
    (0.945, 0.945, 0.032),
)
_BASELINE_DOT_CIRCLES: tuple[tuple[float, float, float], ...] = (
    (0.219, 0.159, 0.032),
    (0.778, 0.159, 0.032),
    (0.157, 0.230, 0.032),
    (0.843, 0.230, 0.032),
    (0.219, 0.845, 0.032),
    (0.778, 0.845, 0.032),
    (0.157, 0.772, 0.032),
    (0.843, 0.772, 0.032),
)


@dataclass
class DetectionResult:
    """Canonical [0, 1]^2 (y-up) board detections from a single screenshot."""

    pucks: list[tuple[float, float]]
    queen: tuple[float, float] | None
    striker: tuple[float, float] | None
    slider_active: bool
    slider_knob_x: float | None
    slider_knob_y: float | None
    raw_boxes: list[tuple[float, float, float, int, float]]  # (cx_px, cy_px, r_px, cls_id, conf) in board crop
    obscured: bool = False
    p0_pucks: list[tuple[float, float]] | None = None
    p1_pucks: list[tuple[float, float]] | None = None
    has_distinct_sides: bool = False

    @property
    def active_player(self) -> int | None:
        """Return 0 if striker is on bottom baseline, 1 if on top baseline, else None."""
        if self.striker is None:
            return None
        sx, sy = self.striker
        if not (0.14 <= sx <= 0.86):
            return None
        if 0.10 <= sy <= 0.23:
            return 0
        if 0.77 <= sy <= 0.90:
            return 1
        return None

    @property
    def striker_on_baseline(self) -> bool:
        return self.active_player == 0

    @property
    def striker_on_any_baseline(self) -> bool:
        return self.active_player is not None

    def to_state_vector(self, cfg: BoardConfig, must_cover_queen: bool = False) -> np.ndarray:
        return encode_board_state(
            cfg,
            striker_pos=self.striker,
            queen_pos=self.queen,
            puck_positions=self.pucks,
            must_cover_queen=must_cover_queen,
        )


def _piece_lab_signature(img_bgr: np.ndarray, cx: float, cy: float, r: float, exclude_black: bool = False) -> np.ndarray:
    """6-D Lab color signature [darkest 10%, non-shine median] for skin-agnostic puck matching."""
    h, w = img_bgr.shape[:2]
    x0, x1 = int(max(0, cx - r)), int(min(w, cx + r + 1))
    y0, y1 = int(max(0, cy - r)), int(min(h, cy + r + 1))
    if x1 <= x0 or y1 <= y0:
        return np.zeros(6, dtype=np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.7 * r) ** 2
    px = img_bgr[y0:y1, x0:x1][inside]
    if len(px) == 0:
        return np.zeros(6, dtype=np.float64)
    lab = cv2.cvtColor(px[None], cv2.COLOR_BGR2LAB)[0].astype(np.float64)
    if exclude_black:
        non_blk = lab[lab[:, 0] >= 15.0]
        if len(non_blk) >= 12:
            lab = non_blk
    k = max(5, int(0.10 * len(lab)))
    dark = lab[np.argsort(lab[:, 0])[:k]].mean(axis=0)
    chroma = np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0)
    non_shine = lab[~((lab[:, 0] > 225.0) & (chroma < 20.0))]
    mid_src = non_shine if len(non_shine) >= 5 else lab
    mid = np.median(mid_src, axis=0)
    return np.concatenate([dark, mid]) / math.sqrt(2.0)


def read_hud_coin_refs(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read Player 0 (left) and Player 1 (right) puck color signatures from top HUD icons."""
    h, w = frame.shape[:2]
    y0, y1 = int(0.142 * h), int(0.160 * h)
    r = 0.45 * min(int(0.04 * w), max(1, y1 - y0))
    cy = 0.5 * (y0 + y1)
    p0_ref = _piece_lab_signature(frame, 0.11 * w, cy, r, exclude_black=True)
    p1_ref = _piece_lab_signature(frame, 0.89 * w, cy, r, exclude_black=True)
    distinct = float(np.linalg.norm(p0_ref - p1_ref)) > 25.0
    return p0_ref, p1_ref, distinct


def read_slider_state(
    frame: np.ndarray, layout: AndroidLayout, player: int = 0
) -> tuple[bool, float | None, float | None, float]:
    """Return (is_active, knob_x_px, knob_y_px, val_diff) from bottom (player=0) or top (player=1) slider."""
    band = max(4, int(0.012 * layout.screen_h))
    y = layout.slider_y if player == 0 else layout.top_slider_y
    x0, x1 = layout.slider_x_min, layout.slider_x_max
    bar = frame[max(0, y - band) : y + band, x0:x1]
    by = min(frame.shape[0] - band - 1, y + int(0.055 * layout.screen_h))
    bg = frame[max(0, by - band) : by + band, x0:x1]
    if bar.size == 0 or bg.size == 0:
        return False, None, None, 0.0

    bar_hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    bg_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    sat_diff = float(np.median(bar_hsv[:, :, 1])) - float(np.median(bg_hsv[:, :, 1]))
    val_diff = float(np.median(bar_hsv[:, :, 2])) - float(np.median(bg_hsv[:, :, 2]))

    lab = cv2.cvtColor(bar, cv2.COLOR_BGR2LAB).astype(np.float32)
    cols = np.median(lab, axis=0)
    w = len(cols)
    # 2-pass robust quadratic detrend absorbs end-to-end track vignette shading so dark/colored
    # knobs (e.g. Lion striker) don't get confused with or pulled off-center by dark rounded ends.
    if w >= 16:
        t = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        X = np.stack([t * t, t, np.ones_like(t)], axis=1)
        b1, *_ = np.linalg.lstsq(X, cols, rcond=None)
        d1 = np.linalg.norm(cols - X @ b1, axis=1)
        inliers = d1 <= float(np.percentile(d1, 65))
        if inliers.sum() >= 8:
            b2, *_ = np.linalg.lstsq(X[inliers], cols[inliers], rcond=None)
            base = X @ b2
        else:
            base = np.median(cols, axis=0)
    else:
        base = np.median(cols, axis=0)
    diff = np.linalg.norm(cols - base, axis=1)
    edge = min(12, w // 12)
    if edge > 0:
        diff[:edge] = 0.0
        diff[-edge:] = 0.0
    knob_diff_max = float(diff.max()) if diff.size else 0.0
    # Isolate the single striker knob peak (~4% bar width) instead of global median across endcaps.
    kw = max(9, int(0.032 * layout.screen_w) | 1)
    sm = np.convolve(diff, np.ones(kw, dtype=np.float32) / kw, mode="same") if w >= kw else diff
    peak = int(np.argmax(sm)) if sm.size else 0
    half_w = int(0.038 * layout.screen_w)
    lo, hi = max(0, peak - half_w), min(w, peak + half_w + 1)
    knob_cols = lo + np.where(diff[lo:hi] > max(12.0, 0.45 * knob_diff_max))[0]
    all_knob_cols = np.where(diff > max(12.0, 0.5 * knob_diff_max))[0]
    knob_x = float(x0 + np.median(knob_cols)) if len(knob_cols) else None
    # Active striker knob pixels (table-color invariant: works on bright green/teal tables where
    # tablecloth brightness >= wooden slider track so val_diff <= 10). Top HUD coins/digits are < 0.6%.
    white_knob_frac = float(((bar_hsv[:, :, 2] >= 195) & (bar_hsv[:, :, 1] <= 90)).mean())
    # Warm opaque wooden track on cool/bright arenas (e.g. 250k green) with dark/colored strikers
    # (Lion striker has wk=0.003 and val_diff~6..30, so neither white_knob_frac nor val_diff>60 fires).
    track_cols = np.where(diff <= max(12.0, 0.45 * knob_diff_max))[0]
    wood_track_active = False
    if knob_x is not None and knob_diff_max >= 25.0 and 0 < len(all_knob_cols) <= 0.35 * len(diff) and len(track_cols):
        trk_bgr = bar[:, track_cols].astype(np.int16)
        trk_hsv = bar_hsv[:, track_cols]
        bg_bgr = bg.astype(np.int16)
        trk_h = float(np.median(trk_hsv[:, :, 0]))
        trk_v = float(np.median(trk_hsv[:, :, 2]))
        bg_h = float(np.median(bg_hsv[:, :, 0]))
        bg_v = float(np.median(bg_hsv[:, :, 2]))
        dh = min(abs(trk_h - bg_h), 180.0 - abs(trk_h - bg_h))
        trk_rmb = float(np.median(trk_bgr[:, :, 2] - trk_bgr[:, :, 0]))
        bg_rmb = float(np.median(bg_bgr[:, :, 2] - bg_bgr[:, :, 0]))
        wood_track_active = (
            (trk_h <= 22.0 or trk_h >= 170.0)
            and trk_v >= 145.0
            and trk_v >= bg_v - 5.0
            and trk_rmb >= 45.0
            and bg_rmb <= -15.0
            and dh >= 35.0
        )
    # Require positive brightness contrast alongside sat_diff so HUD prize coins at top_slider_y
    # cannot falsely trigger active=True against a darker backdrop (val_diff <= 0).
    active = (
        (white_knob_frac >= 0.025 and knob_x is not None)
        or (sat_diff > 15.0 and val_diff > 20.0)
        or (val_diff > 70.0 and knob_diff_max >= 38.0 and knob_x is not None)
        or (knob_diff_max >= 50.0 and val_diff > 60.0 and knob_x is not None)
        or wood_track_active
    )
    return active, knob_x, (float(y) if knob_x is not None else None), val_diff


def is_board_obscured(board_bgr: np.ndarray) -> bool:
    """Detect dark modal popups ('Foul', 'You Win', etc.) covering the center of the board."""
    bh, bw = board_bgr.shape[:2]
    center_band = board_bgr[int(0.35 * bh) : int(0.65 * bh), int(0.15 * bw) : int(0.85 * bw)]
    if center_band.size == 0:
        return False
    gray = cv2.cvtColor(center_band, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray < 45)) > 0.45


def ort_session_options(max_threads: int = 8):
    """Build capped ONNX Runtime options to avoid slow hybrid-core thread oversubscription."""
    import os
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = min(int(max_threads), os.cpu_count() or 4)
    so.inter_op_num_threads = 1
    return so


class VisionDetector:
    """Runs vision.onnx via onnxruntime (preferred) or OpenCV DNN fallback."""

    def __init__(
        self,
        model_path: str | Path = "vision.onnx",
        conf_thresh: float = 0.30,
        iou_thresh: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Vision model not found: {self.model_path}")
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.imgsz = int(imgsz)
        self._ort_session = None
        self._ort_input_name = "images"
        self._cv_net = None

        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(
                str(self.model_path), ort_session_options(), providers=["CPUExecutionProvider"]
            )
            inp = sess.get_inputs()[0]
            self._ort_session = sess
            self._ort_input_name = inp.name
            if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                self.imgsz = int(inp.shape[2])
            self.backend = "onnxruntime"
        except Exception:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.backend = "opencv_dnn"

    def _infer_raw(self, board_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(board_bgr, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        blob = resized[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        if self._ort_session is not None:
            return np.asarray(self._ort_session.run(None, {self._ort_input_name: blob})[0], dtype=np.float32)
        assert self._cv_net is not None
        self._cv_net.setInput(blob)
        return np.asarray(self._cv_net.forward(), dtype=np.float32)

    def _parse_detections(self, raw_out: np.ndarray, bw: int, bh: int) -> list[tuple[float, float, float, int, float]]:
        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        sx, sy = bw / float(self.imgsz), bh / float(self.imgsz)

        # End-to-end [N, 6] format: [x1, y1, x2, y2, conf, cls]
        if arr.ndim == 2 and arr.shape[1] == 6:
            dets: list[tuple[float, float, float, int, float]] = []
            for x1, y1, x2, y2, conf, cls_id in arr:
                if float(conf) < self.conf_thresh:
                    continue
                cx = 0.5 * (float(x1) + float(x2)) * sx
                cy = 0.5 * (float(y1) + float(y2)) * sy
                r = 0.25 * ((float(x2) - float(x1)) * sx + (float(y2) - float(y1)) * sy)
                dets.append((cx, cy, max(4.0, r), int(round(float(cls_id))), float(conf)))
            return dets

        # Raw YOLO head: [4 + num_classes, anchors] -> transpose to [anchors, 4 + num_classes]
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] <= 16:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[1] < 5:
            return []

        boxes_xywh = arr[:, :4]
        scores = arr[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(arr)), cls_ids]
        keep = np.where(confs >= self.conf_thresh)[0]
        if len(keep) == 0:
            return []

        nms_boxes = [
            [
                float((boxes_xywh[i, 0] - 0.5 * boxes_xywh[i, 2]) * sx),
                float((boxes_xywh[i, 1] - 0.5 * boxes_xywh[i, 3]) * sy),
                float(boxes_xywh[i, 2] * sx),
                float(boxes_xywh[i, 3] * sy),
            ]
            for i in keep
        ]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confs[keep].tolist(), self.conf_thresh, self.iou_thresh)
        if len(idxs) == 0:
            return []

        dets = []
        for idx in np.asarray(idxs).reshape(-1):
            i = int(keep[int(idx)])
            cx = float(boxes_xywh[i, 0] * sx)
            cy = float(boxes_xywh[i, 1] * sy)
            r = 0.25 * float(boxes_xywh[i, 2] * sx + boxes_xywh[i, 3] * sy)
            dets.append((cx, cy, max(4.0, r), int(cls_ids[i]), float(confs[i])))
        return dets

    @staticmethod
    def _is_pocket_or_edge(nx: float, ny: float) -> bool:
        if nx < 0.02 or nx > 0.98 or ny < 0.02 or ny > 0.98:
            return True
        return any(math.hypot(nx - px, ny - py) < pr for px, py, pr in _POCKET_CIRCLES)

    @staticmethod
    def _is_painted_dot(board_bgr: np.ndarray, cx: float, cy: float, r: float, nx: float, ny: float) -> bool:
        if not any(math.hypot(nx - dx, ny - dy) < dr for dx, dy, dr in _BASELINE_DOT_CIRCLES):
            return False
        bh, bw = board_bgr.shape[:2]
        x0, x1 = int(max(0, cx - r * 0.6)), int(min(bw, cx + r * 0.6 + 1))
        y0, y1 = int(max(0, cy - r * 0.6)), int(min(bh, cy + r * 0.6 + 1))
        if x1 <= x0 or y1 <= y0:
            return False
        patch = board_bgr[y0:y1, x0:x1]
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        # Painted red/orange baseline dots are flat (stdL ~3-5) vs 3D queens/pucks (stdL >= 10)
        return float(np.std(lab[:, :, 0])) < 7.5

    def detect_frame(self, frame: np.ndarray, layout: AndroidLayout) -> DetectionResult:
        """Crop board from full phone screenshot and extract canonical piece coordinates."""
        board_bgr = frame[
            layout.board_top : layout.board_top + layout.board_height,
            layout.board_left : layout.board_left + layout.board_width,
        ]
        bot_active, bot_kx, bot_ky, bot_vd = read_slider_state(frame, layout, player=0)
        top_active, top_kx, top_ky, top_vd = read_slider_state(frame, layout, player=1)
        if board_bgr.size == 0:
            return DetectionResult([], None, None, bot_active, bot_kx, bot_ky, [], obscured=True)

        obscured = is_board_obscured(board_bgr)
        bh, bw = board_bgr.shape[:2]
        raw_dets = self._parse_detections(self._infer_raw(board_bgr), bw, bh)

        pucks: list[tuple[float, float]] = []
        best_queen: tuple[float, tuple[float, float]] | None = None
        # Determine active player from the bright vs faded slider bar first
        if bot_active and not top_active:
            slider_player: int | None = 0
        elif top_active and not bot_active:
            slider_player = 1
        elif bot_active and top_active:
            slider_player = 0 if bot_vd >= top_vd else 1
        else:
            slider_player = None

        striker_cands: list[tuple[float, float, float, float, float, float]] = []  # (conf, r, nx, ny, cx, cy)
        kept_boxes: list[tuple[float, float, float, int, float]] = []

        for cx, cy, r, cls_id, conf in raw_dets:
            nx = float(np.clip(cx / max(1, bw), 0.0, 1.0))
            ny = float(np.clip(1.0 - cy / max(1, bh), 0.0, 1.0))
            if self._is_pocket_or_edge(nx, ny):
                continue
            if self._is_painted_dot(board_bgr, cx, cy, r, nx, ny):
                continue

            if cls_id == 1:  # striker
                striker_cands.append((conf, r, nx, ny, cx, cy))
                kept_boxes.append((cx, cy, r, cls_id, conf))
            elif cls_id == 2:  # queen
                if best_queen is None or conf > best_queen[0]:
                    best_queen = (conf, (nx, ny))
                kept_boxes.append((cx, cy, r, cls_id, conf))
            elif cls_id == 0:  # puck
                if r < 0.017 * bw:
                    continue
                # Guard against oversized striker misclassified as puck on baseline
                if r >= 0.0315 * bw and (0.10 <= ny <= 0.23 or 0.77 <= ny <= 0.90):
                    striker_cands.append((conf, r, nx, ny, cx, cy))
                    kept_boxes.append((cx, cy, r, 1, conf))
                    continue
                pucks.append((nx, ny))
                kept_boxes.append((cx, cy, r, cls_id, conf))

        striker_pos: tuple[float, float] | None = None
        chosen_striker: tuple[float, float, float, float, float, float] | None = None
        if striker_cands:
            if slider_player == 0:
                pool = [c for c in striker_cands if 0.10 <= c[3] <= 0.23 and 0.14 <= c[2] <= 0.86]
            elif slider_player == 1:
                pool = [c for c in striker_cands if 0.77 <= c[3] <= 0.90 and 0.14 <= c[2] <= 0.86]
            else:
                pool = [
                    c for c in striker_cands
                    if (0.10 <= c[3] <= 0.23 or 0.77 <= c[3] <= 0.90) and (0.14 <= c[2] <= 0.86)
                ]
            if pool:
                # The active slider knob says where the striker really is: a coin resting on a
                # baseline circle can look like a striker to the detector (seen: black coin at the
                # right baseline end beating the real striker 0.37 vs 0.36 confidence).
                knob_px = bot_kx if slider_player == 0 else (top_kx if slider_player == 1 else None)
                if knob_px is not None:
                    exp_x = BoardConfig().baseline_x_from_pos(layout.pos_from_slider_x(knob_px))
                    near = min(pool, key=lambda c: abs(c[2] - exp_x))
                    if abs(near[2] - exp_x) < 0.08:
                        chosen_striker = near
                if chosen_striker is None:
                    # Prefer candidates with true striker size (>= 0.030 * bw) over coin-sized false positives
                    big_pool = [c for c in pool if c[1] >= 0.029 * bw]
                    chosen_striker = max(big_pool or pool, key=lambda c: c[0])
                striker_pos = (chosen_striker[2], chosen_striker[3])
            elif slider_player is None:
                chosen_striker = max(striker_cands, key=lambda c: c[0])
                striker_pos = (chosen_striker[2], chosen_striker[3])

        # Fall back to the active slider knob position if YOLO missed the glowing striker
        if striker_pos is None and slider_player is not None:
            active_kx = bot_kx if slider_player == 0 else top_kx
            if active_kx is not None:
                cfg_ref = BoardConfig()
                sx_n = cfg_ref.baseline_x_from_pos(layout.pos_from_slider_x(active_kx))
                sy_n = cfg_ref.baseline_y if slider_player == 0 else (1.0 - cfg_ref.baseline_y)
                striker_pos = (sx_n, sy_n)

        if striker_pos is not None:
            # Deduplicate any overlapping puck detection right on top of the striker
            pucks = [p for p in pucks if math.hypot(p[0] - striker_pos[0], p[1] - striker_pos[1]) >= 0.032]
            kept_boxes = [
                b for b in kept_boxes
                if b[3] != 0
                or math.hypot((b[0] / max(1, bw)) - striker_pos[0], (1.0 - b[1] / max(1, bh)) - striker_pos[1]) >= 0.032
            ]

        # Reclaim wrong-baseline / rejected striker false positives (e.g. a Black puck on the inactive baseline) as pucks
        for c in striker_cands:
            if c is chosen_striker:
                continue
            _, r, nx, ny, cx, cy = c
            if striker_pos is not None and math.hypot(nx - striker_pos[0], ny - striker_pos[1]) < 0.032:
                continue
            if any(math.hypot(nx - p[0], ny - p[1]) < 0.028 for p in pucks):
                continue
            pucks.append((nx, ny))
            kept_boxes.append((cx, cy, r, 0, c[0]))

        # Select slider matching active player (slider bar is authoritative when active)
        if slider_player == 1:
            slider_active, knob_x, knob_y = top_active, top_kx, top_ky
        elif slider_player == 0:
            slider_active, knob_x, knob_y = bot_active, bot_kx, bot_ky
        elif striker_pos is not None and 0.77 <= striker_pos[1] <= 0.90:
            slider_active, knob_x, knob_y = top_active, top_kx, top_ky
        else:
            slider_active, knob_x, knob_y = bot_active, bot_kx, bot_ky

        # Classify pucks into Player 0 (left HUD icon) vs Player 1 (right HUD icon) when distinct
        p0_ref, p1_ref, distinct_sides = read_hud_coin_refs(frame)
        p0_pucks: list[tuple[float, float]] = []
        p1_pucks: list[tuple[float, float]] = []
        if distinct_sides:
            for cx, cy, r, cls_id, _ in kept_boxes:
                if cls_id != 0:
                    continue
                nx = float(np.clip(cx / max(1, bw), 0.0, 1.0))
                ny = float(np.clip(1.0 - cy / max(1, bh), 0.0, 1.0))
                col = _piece_lab_signature(board_bgr, cx, cy, min(r, 0.027 * bw))
                if float(np.linalg.norm(col - p0_ref)) <= float(np.linalg.norm(col - p1_ref)):
                    p0_pucks.append((nx, ny))
                else:
                    p1_pucks.append((nx, ny))
        else:
            p0_pucks = list(pucks)
            p1_pucks = list(pucks)

        queen_pos = best_queen[1] if best_queen is not None else None
        diag_coins: list[dict] = []
        for cx, cy, r, cls_id, conf in kept_boxes:
            if cls_id != 0:
                continue
            nx = float(np.clip(cx / max(1, bw), 0.0, 1.0))
            ny = float(np.clip(1.0 - cy / max(1, bh), 0.0, 1.0))
            team = "p0" if (nx, ny) in p0_pucks and (nx, ny) not in p1_pucks else ("p1" if (nx, ny) in p1_pucks and (nx, ny) not in p0_pucks else "both")
            diag_coins.append({
                "screen": [float(layout.board_left + cx), float(layout.board_top + cy)],
                "canon": [nx, ny],
                "conf": float(conf),
                "team": team,
                "accepted": True,
            })
        self.last_diag = {
            "detector": "vision_v1",
            "screen_wh": [int(frame.shape[1]), int(frame.shape[0])],
            "board_bounds_px": [
                float(layout.board_left),
                float(layout.board_top),
                float(layout.board_left + bw),
                float(layout.board_top + bh),
            ],
            "coins": diag_coins,
            "striker": (
                None
                if striker_pos is None
                else {
                    "screen": list(layout.from_canonical(*striker_pos)),
                    "canon": [float(striker_pos[0]), float(striker_pos[1])],
                    "conf": float(chosen_striker[0]) if chosen_striker is not None else 0.0,
                    "slider_fallback": chosen_striker is None,
                }
            ),
            "queen": (
                None
                if best_queen is None
                else {
                    "screen": list(layout.from_canonical(*best_queen[1])),
                    "canon": [float(best_queen[1][0]), float(best_queen[1][1])],
                    "conf": float(best_queen[0]),
                }
            ),
            "slider": {
                "slider_player": slider_player,
                "bot": {"active": bool(bot_active), "kx": bot_kx, "ky": bot_ky, "vd": float(bot_vd)},
                "top": {"active": bool(top_active), "kx": top_kx, "ky": top_ky, "vd": float(top_vd)},
            },
            "obscured": bool(obscured),
            "has_distinct_sides": bool(distinct_sides),
        }
        return DetectionResult(
            pucks=pucks,
            queen=queen_pos,
            striker=striker_pos,
            slider_active=slider_active,
            slider_knob_x=knob_x,
            slider_knob_y=knob_y,
            raw_boxes=kept_boxes,
            obscured=obscured,
            p0_pucks=p0_pucks,
            p1_pucks=p1_pucks,
            has_distinct_sides=distinct_sides,
        )

    def render_overlay(
        self,
        frame: np.ndarray,
        layout: AndroidLayout,
        det: DetectionResult,
        action: tuple[float, float, float] | None = None,
        player: int = 0,
    ) -> np.ndarray:
        """Draw detected pieces, board box, and optional planned shot arrow on a copy of `frame`."""
        vis = frame.copy()
        cv2.rectangle(
            vis,
            (layout.board_left, layout.board_top),
            (layout.board_left + layout.board_width, layout.board_top + layout.board_height),
            (0, 255, 255),
            2,
        )
        colors = {0: (0, 210, 255), 1: (255, 90, 90), 2: (60, 60, 255)}
        for cx, cy, r, cls_id, conf in det.raw_boxes:
            px = int(round(layout.board_left + cx))
            py = int(round(layout.board_top + cy))
            col = colors.get(cls_id, (255, 255, 255))
            cv2.circle(vis, (px, py), int(round(r)), col, 2)
            cv2.putText(
                vis,
                f"{CLASSES[cls_id][0].upper()}{conf:.2f}",
                (px - 18, py - int(round(r)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                col,
                1,
                cv2.LINE_AA,
            )

        if action is not None:
            baseline_pos, angle_rad, power = action
            cfg = BoardConfig()
            sx_norm = cfg.baseline_x_from_pos(baseline_pos)
            sy_norm = cfg.baseline_y if player == 0 else (1.0 - cfg.baseline_y)
            sx_px, sy_px = layout.from_canonical(sx_norm, sy_norm)
            aim_px, aim_py = layout.from_canonical(
                sx_norm + 0.25 * math.cos(angle_rad),
                sy_norm + 0.25 * math.sin(angle_rad),
            )
            cv2.circle(vis, (int(round(sx_px)), int(round(sy_px))), 10, (0, 255, 0), 2)
            cv2.arrowedLine(
                vis,
                (int(round(sx_px)), int(round(sy_px))),
                (int(round(aim_px)), int(round(aim_py))),
                (0, 255, 0),
                3,
                tipLength=0.25,
            )
            cv2.putText(
                vis,
                f"P{player} pos={baseline_pos:.2f} ang={math.degrees(angle_rad):.1f} pwr={power:.2f}",
                (layout.board_left + 12, layout.board_top - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        return vis


def wait_for_turn_ready(
    grab_frame: Callable[[], np.ndarray],
    detector: VisionDetector,
    layout: AndroidLayout,
    settle_gap_s: float = 0.22,
    max_wait_s: float = 12.0,
    both_sides: bool = False,
    status_out: dict | None = None,
    confirm_top_s: float = 0.55,
) -> tuple[np.ndarray, DetectionResult] | None:
    """Wait until two frames >= `settle_gap_s` apart show zero puck motion and striker on baseline."""
    import time

    x1, y1 = layout.board_left, layout.board_top
    x2, y2 = x1 + layout.board_width, y1 + layout.board_height
    deadline = time.monotonic() + max_wait_s
    prev = grab_frame()
    prev_gray = cv2.cvtColor(prev[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    checks = 0
    settled = 0
    last_pdiff: float | None = None
    last_det: DetectionResult | None = None
    last_diag: dict | None = None
    top_confirm_since: float | None = None
    top_anchor: tuple[float, float] | None = None

    while time.monotonic() < deadline:
        t_cap0 = time.monotonic()
        cur = grab_frame()
        cap_dt = time.monotonic() - t_cap0
        if cap_dt < settle_gap_s:
            time.sleep(settle_gap_s - cap_dt)
            cur = grab_frame()
        cur_gray = cv2.cvtColor(cur[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        pixel_diff = float(np.mean(np.abs(cur_gray.astype(np.float32) - prev_gray.astype(np.float32))))
        checks += 1
        last_pdiff = pixel_diff
        if pixel_diff <= 1.4:
            settled += 1
            det = detector.detect_frame(cur, layout)
            last_det = det
            last_diag = getattr(detector, "last_diag", None)
            if not det.obscured:
                if det.slider_active and (det.striker_on_baseline or (both_sides and det.striker_on_any_baseline)):
                    return cur, det
                # Opponent top turn (without top slider): require striker cleanly centred on top
                # baseline [0.21..0.79, 0.815..0.865] and stationary across `confirm_top_s` so
                # a sliding/despawning bottom striker near the top rail is never mistaken for a turn switch.
                if both_sides and det.striker is not None and not det.slider_active:
                    sx, sy = det.striker
                    if 0.21 <= sx <= 0.79 and 0.815 <= sy <= 0.865:
                        now = time.monotonic()
                        if top_anchor is None or math.hypot(sx - top_anchor[0], sy - top_anchor[1]) > 0.025:
                            top_confirm_since = now
                            top_anchor = (sx, sy)
                        elif top_confirm_since is not None and (now - top_confirm_since) >= confirm_top_s:
                            return cur, det
                        prev, prev_gray = cur, cur_gray
                        continue
            top_confirm_since = None
            top_anchor = None
        else:
            top_confirm_since = None
            top_anchor = None
        prev, prev_gray = cur, cur_gray

    if status_out is not None:
        status_out.clear()
        status_out["checks"] = checks
        status_out["settled"] = settled
        status_out["last_pdiff"] = last_pdiff
        if last_det is None:
            summary = f"animating (0/{checks} settled, pdiff={last_pdiff:.2f})" if last_pdiff is not None else "no frames"
        elif last_det.obscured:
            nm = last_diag.get("n_mid") if isinstance(last_diag, dict) else "?"
            summary = f"obscured (n_mid={nm})"
        elif last_det.striker is None:
            summary = f"no striker detected (slider_act={last_det.slider_active})"
        elif last_det.active_player == 1 and not both_sides:
            summary = f"opponent turn (striker top y={last_det.striker[1]:.2f})"
        elif not last_det.striker_on_baseline:
            summary = f"striker off bottom base (x={last_det.striker[0]:.2f}, y={last_det.striker[1]:.2f})"
        elif not last_det.slider_active:
            vd = None
            if isinstance(last_diag, dict) and isinstance(last_diag.get("slider"), dict):
                vd = last_diag["slider"].get("bot", {}).get("vd")
            summary = f"bottom slider inactive (bot_vd={vd})" if vd is not None else "slider inactive"
        else:
            summary = f"unknown ({settled}/{checks} settled)"
        status_out["summary"] = summary

    return None

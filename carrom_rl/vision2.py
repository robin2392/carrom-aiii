"""Vision v2 detector (models/vision_v2.onnx): drop-in replacement for vision.VisionDetector.

- Finds coins / queen / striker / pockets on any skin and board (trained on the game's own art).
- Board geometry comes from the 4 detected pockets every frame (self-calibrating; falls back to
  the phone layout if pockets are hidden).
- Ours vs opponent: each coin is compared with the two HUD coin icons by the network itself
  (left icon = Player 0 = bottom player), so any skin colours work.
"""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np

from carrom_rl import v2_data
from carrom_rl.config import AndroidLayout
from carrom_rl.v2_model import decode
from carrom_rl.vision import (CLASSES, DetectionResult, VisionDetector, is_board_obscured,
                              read_slider_state)

MODEL = Path(__file__).resolve().parent.parent / "models" / "vision_v2.onnx"
GAME_SCALE = 74.0          # game units per canonical board width
POCKET_SPAN = 2 * 33.1     # game units between pocket centres
# HUD coin icon centres as fractions of the screen (measured on a 1080x2400 phone; emulator agrees)
HUD_LEFT = (118.5 / 1080, 361.5 / 2400)
HUD_RIGHT = (959.5 / 1080, 358.5 / 2400)
COIN_R, STRIKER_R = 1.91, 2.55
COIN_THR = 0.80


def available() -> bool:
    return MODEL.exists()


class VisionV2Detector:
    def __init__(self, model_path: str | Path = MODEL, thr: float = 0.35, queen_thr: float = 0.10) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.thr = thr
        # only one queen exists, so a weak queen peak is still trusted (a glowing "pot the red"
        # queen scored 0.2 with the first model)
        self.queen_thr = queen_thr
        self.geom: tuple[float, float, float] | None = None  # (cx, cy, px_per_unit) on screen
        self.last_dets: list[dict] = []
        # per-coin team votes for coins that have not moved: [sx, sy, [p_ours...], last_seen]
        self.tracks: list[list] = []

    # ------------------------------------------------------------------ team memory
    def _vote_teams(self, coins: list[dict], S: float) -> None:
        """The game sweeps a white glint over the active player's coins at turn start and the net
        then calls those (black) coins the opponent's with p=0.0 (2026-12-16 match). A coin that has
        not moved keeps the mean of its recent votes, so a few glint frames cannot flip it."""
        now = time.monotonic()
        tol = 0.4 * COIN_R * S
        self.tracks = [t for t in self.tracks if now - t[3] < 4.0]
        used: set[int] = set()
        for c in coins:
            best, bd = None, tol
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                d = float(np.hypot(c["sx"] - t[0], c["sy"] - t[1]))
                if d < bd:
                    best, bd = i, d
            if best is None:
                self.tracks.append([c["sx"], c["sy"], [c["p_ours"]], now])
                used.add(len(self.tracks) - 1)
                continue
            used.add(best)
            t = self.tracks[best]
            t[0], t[1], t[3] = c["sx"], c["sy"], now
            t[2] = (t[2] + [c["p_ours"]])[-12:]
            c["p_ours_raw"] = c["p_ours"]
            c["p_ours"] = float(np.mean(t[2]))

    @staticmethod
    def _is_red(frame: np.ndarray, x: float, y: float, r: float) -> bool:
        h, w = frame.shape[:2]
        x0, x1 = int(max(0, x - r)), int(min(w, x + r))
        y0, y1 = int(max(0, y - r)), int(min(h, y + r))
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red = ((hh <= 8) | (hh >= 170)) & (ss >= 110) & (vv >= 70)
        return float(red.mean()) >= 0.35

    # ------------------------------------------------------------------ geometry
    def _layout_geom(self, layout: AndroidLayout) -> tuple[float, float, float]:
        return (layout.board_left + layout.board_width / 2.0, layout.board_top + layout.board_height / 2.0,
                layout.board_width / GAME_SCALE)

    def _run(self, frame: np.ndarray, geom, hud_px) -> tuple[list[dict], dict]:
        board, m = v2_data.crop_board(frame, (geom[0], geom[1]), geom[2])
        icons = np.stack([v2_data.crop_icon(frame, *hud_px[0]), v2_data.crop_icon(frame, *hud_px[1])])
        h, o, t = self.sess.run(None, {"board": board.transpose(2, 0, 1)[None].astype(np.float32),
                                       "icons": icons.transpose(0, 3, 1, 2)[None].astype(np.float32)})
        dets = decode(h[0], o[0], t[0], thr=min(self.thr, self.queen_thr))
        dets = [d for d in dets if d["score"] >= (self.queen_thr if d["cls"] == "queen" else self.thr)]
        for d in dets:
            d["sx"], d["sy"] = v2_data.from_crop(m, d["x"], d["y"])
        return dets, m

    @staticmethod
    def _geom_from_pockets(dets: list[dict]) -> tuple[float, float, float] | None:
        pk = sorted([d for d in dets if d["cls"] == "pocket"], key=lambda d: -d["score"])[:4]
        if len(pk) < 4:
            return None
        p = np.array([(d["sx"], d["sy"]) for d in pk])
        cx, cy = p[:, 0].mean(), p[:, 1].mean()
        left, right = p[p[:, 0] < cx], p[p[:, 0] >= cx]
        top, bot = p[p[:, 1] < cy], p[p[:, 1] >= cy]
        if len(left) != 2 or len(top) != 2:
            return None
        span = 0.5 * ((right[:, 0].mean() - left[:, 0].mean()) + (bot[:, 1].mean() - top[:, 1].mean()))
        return float(cx), float(cy), float(span / POCKET_SPAN)

    def to_screen(self, x: float, y: float, layout: AndroidLayout) -> tuple[float, float]:
        """Canonical -> screen pixels in THIS detector's frame (pocket-derived geometry).

        detect_frame() reports canonical coords relative to the pocket-derived board centre, which
        can sit a few px off the saved phone layout; converting back with layout.from_canonical()
        then shifts the swipe start off the real striker and rotates every shot (2026-12-16: 2.5 px
        -> ~1.2 deg clockwise)."""
        cx, cy, S = self.geom or self._layout_geom(layout)
        return float(cx + (x - 0.5) * GAME_SCALE * S), float(cy - (y - 0.5) * GAME_SCALE * S)

    # ------------------------------------------------------------------ main API
    def detect_frame(self, frame: np.ndarray, layout: AndroidLayout) -> DetectionResult:
        H, W = frame.shape[:2]
        hud_px = ((HUD_LEFT[0] * W, HUD_LEFT[1] * H), (HUD_RIGHT[0] * W, HUD_RIGHT[1] * H))
        lay_g = self._layout_geom(layout)
        geom = self.geom or lay_g
        dets, _ = self._run(frame, geom, hud_px)
        g_new = self._geom_from_pockets(dets)
        if g_new is not None and abs(g_new[2] / lay_g[2] - 1) < 0.15:
            if self.geom is None or max(abs(g_new[0] - geom[0]), abs(g_new[1] - geom[1])) > 3 * geom[2]:
                self.geom = g_new
                dets, _ = self._run(frame, g_new, hud_px)  # re-run on the well-centred crop
            else:
                a = 0.3
                self.geom = tuple(a * n + (1 - a) * o for n, o in zip(g_new, self.geom))  # type: ignore[assignment]
        geom = self.geom or lay_g
        self.last_dets = dets
        cx, cy, S = geom

        def canon(d) -> tuple[float, float]:
            x_u, y_u = (d["sx"] - cx) / S, (cy - d["sy"]) / S
            return (float(np.clip(x_u / GAME_SCALE + 0.5, 0.0, 1.0)), float(np.clip(y_u / GAME_SCALE + 0.5, 0.0, 1.0)))

        # sliders (unchanged logic from v1)
        bot_active, bot_kx, bot_ky, bot_vd = read_slider_state(frame, layout, player=0)
        top_active, top_kx, top_ky, top_vd = read_slider_state(frame, layout, player=1)
        if bot_active and not top_active:
            slider_player = 0
        elif top_active and not bot_active:
            slider_player = 1
        elif bot_active and top_active:
            slider_player = 0 if bot_vd >= top_vd else 1
        else:
            slider_player = None

        board_bgr = frame[layout.board_top:layout.board_top + layout.board_height,
                          layout.board_left:layout.board_left + layout.board_width]
        obscured = board_bgr.size == 0 or is_board_obscured(board_bgr)

        # real coins score >= 0.89; banner text ("MULTI SHOT!") scored 0.59-0.74 and became phantom coins
        coins = [d for d in dets if d["cls"] == "coin" and d["score"] >= COIN_THR]
        strikers = sorted([d for d in dets if d["cls"] == "striker"], key=lambda d: -d["score"])
        striker = None
        if strikers:
            if slider_player is not None:
                want_y = 0.5 - 25.35 / GAME_SCALE if slider_player == 0 else 0.5 + 25.35 / GAME_SCALE
                on_line = [d for d in strikers if abs(canon(d)[1] - want_y) < 0.03]
                striker = on_line[0] if on_line else strikers[0]
            else:
                striker = strikers[0]
        # queen: best queen detection that is not just a red-looking coin
        queen = None
        for q in sorted([d for d in dets if d["cls"] == "queen"], key=lambda d: -d["score"]):
            clash = [c for c in coins if np.hypot(c["sx"] - q["sx"], c["sy"] - q["sy"]) < COIN_R * S and c["score"] > q["score"]]
            if not clash:
                queen = q
                break
        # the glowing queen ("pot the red / cover" phase) gets a ring like the active striker and the
        # net calls it a STRIKER (0.66-0.71) with queen score 0.02-0.05: take a red off-baseline
        # "striker" as the queen
        if queen is None:
            for d in strikers:
                if d is striker or d["score"] < 0.3:
                    continue
                if self._is_red(frame, d["sx"], d["sy"], 0.6 * COIN_R * S):
                    queen = d
                    break
        if queen is not None:
            coins = [c for c in coins if np.hypot(c["sx"] - queen["sx"], c["sy"] - queen["sy"]) >= COIN_R * S]
        # banner text over the board ("You start! Pot the...", "MULTI SHOT!") shows up as several
        # mid-score coin blobs (real coins >= 0.89): treat the board as obscured so play waits
        n_mid = sum(1 for d in dets if d["cls"] == "coin" and 0.35 <= d["score"] < COIN_THR)
        if n_mid >= 2:
            obscured = True
        if striker is not None:
            coins = [c for c in coins if np.hypot(c["sx"] - striker["sx"], c["sy"] - striker["sy"]) >= 1.5 * COIN_R * S]

        self._vote_teams(coins, S)
        pucks = [canon(c) for c in coins]
        p0 = [canon(c) for c in coins if c["p_ours"] >= 0.5]   # left HUD icon = Player 0
        p1 = [canon(c) for c in coins if c["p_ours"] < 0.5]
        raw = []
        for d, cid in [(c, 0) for c in coins] + ([(striker, 1)] if striker else []) + ([(queen, 2)] if queen else []):
            r = (STRIKER_R if cid == 1 else COIN_R) * S
            raw.append((d["sx"] - layout.board_left, d["sy"] - layout.board_top, r, cid, d["score"]))

        if slider_player == 1:
            s_act, kx, ky = top_active, top_kx, top_ky
        elif slider_player == 0:
            s_act, kx, ky = bot_active, bot_kx, bot_ky
        elif striker is not None and canon(striker)[1] > 0.5:
            s_act, kx, ky = top_active, top_kx, top_ky
        else:
            s_act, kx, ky = bot_active, bot_kx, bot_ky
        return DetectionResult(
            pucks=pucks, queen=canon(queen) if queen else None, striker=canon(striker) if striker else None,
            slider_active=s_act, slider_knob_x=kx, slider_knob_y=ky, raw_boxes=raw, obscured=obscured,
            p0_pucks=p0, p1_pucks=p1, has_distinct_sides=True,
        )

    def render_overlay(self, frame, layout, det, action=None, player: int = 0):
        vis = VisionDetector.render_overlay(self, frame, layout, det, action=action, player=player)  # type: ignore[arg-type]
        # mark side: green = Player 0 (bottom / left icon), red = Player 1
        cx, cy, S = self.geom or self._layout_geom(layout)
        for lst, col in ((det.p0_pucks or [], (0, 255, 0)), (det.p1_pucks or [], (0, 0, 255))):
            for x, y in lst:
                px = cx + (x - 0.5) * GAME_SCALE * S
                py = cy - (y - 0.5) * GAME_SCALE * S
                cv2.circle(vis, (int(px), int(py)), 6, col, -1)
        return vis


__all__ = ["VisionV2Detector", "available", "CLASSES"]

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
from carrom_rl.config import AndroidLayout, BoardConfig, load_board_config
from carrom_rl.v2_model import decode
from carrom_rl.vision import (CLASSES, DetectionResult, VisionDetector, is_board_obscured,
                              ort_session_options, read_slider_state)

MODEL = Path(__file__).resolve().parent.parent / "models" / "vision_v2.onnx"
GAME_SCALE = 74.0          # game units per canonical board width
POCKET_SPAN = 2 * 33.1     # legacy default (delhi_lounge); active span uses _table_pocket_xy()


def _table_pocket_xy() -> float:
    from carrom_rl.game_physics import TABLES, engine_settings

    return float(TABLES[engine_settings()["game_table"]].pocket_xy)
# HUD coin icon centres as fractions of the screen (measured on a 1080x2400 phone; emulator agrees)
HUD_LEFT = (118.5 / 1080, 361.5 / 2400)
HUD_RIGHT = (959.5 / 1080, 358.5 / 2400)
COIN_R, STRIKER_R = 1.91, 2.55
COIN_THR = 0.80


def resolve_hud_positions(
    frame: np.ndarray | None,
    layout: AndroidLayout,
    geom: tuple[float, float, float] | None = None,
    mode: str = "auto",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Locate the left/right HUD coin icon centers in screen pixels.

    mode="legacy" reproduces the fixed 1080x2400 fractions (`HUD_LEFT`, `HUD_RIGHT`).
    mode="auto" adapts vertically across screen aspect ratios / safe-area insets by
    anchoring below the avatar bar above `board_top` and refining against symmetric
    circular coin edges when `frame` is available (~1.6 ms on CPU).
    """
    H, W = (frame.shape[:2] if frame is not None else (int(layout.screen_h), int(layout.screen_w)))
    lx_nom, rx_nom = HUD_LEFT[0] * W, HUD_RIGHT[0] * W
    if mode == "legacy" or H < 64 or W < 64:
        return (float(lx_nom), float(HUD_LEFT[1] * H)), (float(rx_nom), float(HUD_RIGHT[1] * H))

    board_top = float(geom[1] - 37.0 * geom[2]) if geom is not None else float(layout.board_top)
    aspect = H / max(1.0, float(W))
    # Compact (e.g. 16:9 900x1600) vs tall portrait phones (20:9 / 19.6:9):
    y_top = max(int(round((0.120 if aspect < 1.9 else 0.132) * H)), int(round(board_top - 0.38 * W)))
    y_bot = min(int(round(0.198 * H)), int(round(board_top - 0.05 * W)))
    min_r = max(6, int(round(0.018 * W)))
    max_r = max(min_r + 2, int(round(0.027 * W)))
    if y_bot - y_top < 2 * max_r + 4:
        y_top = max(0, int(round(0.12 * H)))
        y_bot = min(H, max(y_top + 2 * max_r + 4, int(round(0.20 * H))))

    if aspect < 1.9:
        y_fb = 0.1444 * H
    else:
        y_fb = 0.5 * (0.156 * H + (board_top - 0.305 * W))
    y_fb = float(np.clip(y_fb, y_top + max_r, max(y_top + max_r, y_bot - max_r)))

    if frame is None or y_bot <= y_top + 8:
        return (float(lx_nom), y_fb), (float(rx_nom), y_fb)

    hw = max(max_r + 4, int(round(0.028 * W)))
    by_side: dict[str, list[tuple[float, float, float]]] = {"L": [], "R": []}
    for side, xf in (("L", HUD_LEFT[0]), ("R", HUD_RIGHT[0])):
        xc = int(round(xf * W))
        x0, x1 = max(0, xc - hw), min(W, xc + hw)
        if x1 - x0 < 2 * min_r + 4:
            continue
        roi_bgr = frame[y_top:y_bot, x0:x1]
        roi = cv2.GaussianBlur(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.0)
        cs = cv2.HoughCircles(
            roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max_r,
            param1=80, param2=18, minRadius=min_r, maxRadius=max_r,
        )
        if cs is None:
            continue
        yy, xx = np.ogrid[: roi_bgr.shape[0], : roi_bgr.shape[1]]
        for rank, c in enumerate(cs[0][:4]):
            gx, gy, gr = float(c[0] + x0), float(c[1] + y_top), float(c[2])
            dx = abs(gx - xf * W)
            if dx > 0.014 * W:
                continue
            ix, iy, ir = int(round(c[0])), int(round(c[1])), max(4, int(round(gr)))
            dist2 = (xx - ix) ** 2 + (yy - iy) ** 2
            inner = dist2 <= (0.85 * ir) ** 2
            outer = (dist2 >= (1.15 * ir) ** 2) & (dist2 <= (1.55 * ir) ** 2)
            if int(inner.sum()) < 10 or int(outer.sum()) < 10:
                continue
            diff = float(np.linalg.norm(roi_bgr[inner].mean(axis=0) - roi_bgr[outer].mean(axis=0)))
            score = diff - 4.0 * rank - 1.5 * dx
            by_side[side].append((score, gx, gy))

    best_pair = None
    best_pair_score = -1e9
    for sl, lx, ly in by_side["L"]:
        for sr, rx, ry in by_side["R"]:
            if abs(ly - ry) <= 8.0:
                ps = sl + sr - 2.0 * abs(ly - ry)
                if ps > best_pair_score:
                    best_pair_score = ps
                    best_pair = ((float(lx), float(ly)), (float(rx), float(ry)))
    if best_pair is not None:
        return best_pair

    single = [(s, side, gx, gy) for side, lst in by_side.items() for (s, gx, gy) in lst]
    if single:
        single.sort(reverse=True)
        _, side, gx, gy = single[0]
        return (
            (float(gx) if side == "L" else float(lx_nom), float(gy)),
            (float(gx) if side == "R" else float(rx_nom), float(gy)),
        )
    return (float(lx_nom), y_fb), (float(rx_nom), y_fb)


def available() -> bool:
    return MODEL.exists()


class VisionV2Detector:
    def __init__(
        self,
        model_path: str | Path = MODEL,
        thr: float = 0.35,
        queen_thr: float = 0.10,
        hud_mode: str = "auto",
    ) -> None:
        if hud_mode not in ("auto", "legacy"):
            raise ValueError(f"hud_mode must be 'auto' or 'legacy', got {hud_mode!r}")
        import onnxruntime as ort

        self.sess = ort.InferenceSession(
            str(model_path), ort_session_options(), providers=["CPUExecutionProvider"]
        )
        self.thr = thr
        # only one queen exists, so a weak queen peak is still trusted (a glowing "pot the red"
        # queen scored 0.2 with the first model)
        self.queen_thr = queen_thr
        self.hud_mode = hud_mode
        self._cfg = load_board_config()
        self.geom: tuple[float, float, float] | None = None  # (cx, cy, px_per_unit) on screen
        self.last_dets: list[dict] = []
        self._weak_strikers: list[dict] = []
        # per-coin team votes for coins that have not moved: [sx, sy, [p_ours...], last_seen]
        self.tracks: list[list] = []
        # cache recent clean 48x48 HUD icons [left, right] to survive brief chat-emoji popups
        self._hud_cache: list[tuple[np.ndarray, float] | None] = [None, None]
        self._last_hud_cached: list[bool] = [False, False]

    @staticmethod
    def _is_hud_emoji_occluded(ic: np.ndarray) -> bool:
        """Detect bright white chat speech-bubble cards overlapping outer 6 px of a 48x48 HUD crop."""
        border = np.zeros(ic.shape[:2], dtype=bool)
        border[:6, :] = True
        border[-6:, :] = True
        border[:, :6] = True
        border[:, -6:] = True
        return float((ic[border].min(axis=1) >= 215).mean()) >= 0.08

    def _resolve_icons_with_cache(self, frame: np.ndarray, hud_px) -> np.ndarray:
        raw_ics = [v2_data.crop_icon(frame, *hud_px[0]), v2_data.crop_icon(frame, *hud_px[1])]
        occluded = [self._is_hud_emoji_occluded(ic) for ic in raw_ics]
        now = time.monotonic()
        used_cache = [False, False]
        out = [raw_ics[0], raw_ics[1]]
        for k in (0, 1):
            other = 1 - k
            cached_k = self._hud_cache[k]
            cached_o = self._hud_cache[other]
            if (
                occluded[k]
                and cached_k is not None
                and (now - cached_k[1]) < 120.0
                and not occluded[other]
                and cached_o is not None
                and float(np.mean(np.abs(raw_ics[other].astype(np.float32) - cached_o[0].astype(np.float32)))) <= 25.0
            ):
                out[k] = cached_k[0]
                used_cache[k] = True
            elif not occluded[k]:
                self._hud_cache[k] = (raw_ics[k].copy(), now)
        self._last_hud_cached = used_cache
        return np.stack(out)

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
            # Weight slightly toward more recent votes (0.9^age) so an early glint [0.0, 1.0]
            # settles on the clean latest observation instead of rounding to 0.4999 -> wrong team.
            n_v = len(t[2])
            w = 0.90 ** np.arange(n_v - 1, -1, -1, dtype=np.float64)
            c["p_ours"] = float(np.dot(t[2], w) / w.sum())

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
        icons = self._resolve_icons_with_cache(frame, hud_px)
        h, o, t = self.sess.run(None, {"board": board.transpose(2, 0, 1)[None].astype(np.float32),
                                       "icons": icons.transpose(0, 3, 1, 2)[None].astype(np.float32)})
        dets = decode(h[0], o[0], t[0], thr=min(self.thr, self.queen_thr))
        for d in dets:
            d["sx"], d["sy"] = v2_data.from_crop(m, d["x"], d["y"])
        self._weak_strikers = [
            d for d in dets if d["cls"] == "striker" and 0.15 <= d["score"] < self.thr
        ]
        dets = [d for d in dets if d["score"] >= (self.queen_thr if d["cls"] == "queen" else self.thr)]
        return dets, m

    @staticmethod
    def _geom_from_pockets(dets: list[dict], pocket_span: float | None = None) -> tuple[float, float, float] | None:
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
        target_span = float(2.0 * _table_pocket_xy()) if pocket_span is None else float(pocket_span)
        return float(cx), float(cy), float(span / target_span)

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
        lay_g = self._layout_geom(layout)
        geom = self.geom or lay_g
        hud_px = resolve_hud_positions(frame, layout, geom, mode=self.hud_mode)
        dets, _ = self._run(frame, geom, hud_px)
        g_new = self._geom_from_pockets(dets)
        if g_new is not None and abs(g_new[2] / lay_g[2] - 1) < 0.15:
            if self.geom is None or max(abs(g_new[0] - geom[0]), abs(g_new[1] - geom[1])) > 3 * geom[2]:
                self.geom = g_new
                hud_px = resolve_hud_positions(frame, layout, g_new, mode=self.hud_mode)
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
        striker_from_slider = False
        slider_exp_x = None
        slider_want_y = None
        if slider_player is not None:
            slider_want_y = 0.5 - 25.35 / GAME_SCALE if slider_player == 0 else 0.5 + 25.35 / GAME_SCALE
            knob_px = bot_kx if slider_player == 0 else top_kx
            if knob_px is not None:
                slider_exp_x = self._cfg.baseline_x_from_pos(layout.pos_from_slider_x(knob_px))
        if strikers:
            if slider_player is not None and slider_want_y is not None:
                on_line = [d for d in strikers if abs(canon(d)[1] - slider_want_y) < 0.03]
                if on_line and slider_exp_x is not None:
                    near = min(on_line, key=lambda d: abs(canon(d)[0] - slider_exp_x))
                    striker = near if abs(canon(near)[0] - slider_exp_x) < 0.08 else on_line[0]
                elif on_line:
                    striker = on_line[0]
                else:
                    striker = strikers[0]
            else:
                striker = strikers[0]
        # Weak striker candidate [0.15, thr) or slider-knob fallback when active slider points on baseline
        if (striker is None or (slider_want_y is not None and abs(canon(striker)[1] - slider_want_y) >= 0.03)) and slider_player is not None and slider_exp_x is not None and slider_want_y is not None:
            weak_on_line = [
                d for d in getattr(self, "_weak_strikers", [])
                if abs(canon(d)[1] - slider_want_y) < 0.03 and abs(canon(d)[0] - slider_exp_x) < 0.06
            ]
            if weak_on_line:
                striker = max(weak_on_line, key=lambda d: d["score"])
            else:
                active_vd = bot_vd if slider_player == 0 else top_vd
                if active_vd >= 70.0:
                    sx_px = cx + (slider_exp_x - 0.5) * GAME_SCALE * S
                    sy_px = cy - (slider_want_y - 0.5) * GAME_SCALE * S
                    striker = {"cls": "striker", "score": 0.0, "sx": float(sx_px), "sy": float(sy_px)}
                    striker_from_slider = True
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
        want_y_val = (0.5 - 25.35 / GAME_SCALE if slider_player == 0 else 0.5 + 25.35 / GAME_SCALE) if slider_player is not None else None
        half_px = 0.5 * GAME_SCALE * S
        self.last_diag = {
            "detector": "vision_v2",
            "screen_wh": [int(W), int(H)],
            "geom": [float(cx), float(cy), float(S)],
            "board_bounds_px": [float(cx - half_px), float(cy - half_px), float(cx + half_px), float(cy + half_px)],
            "hud_px": [[float(hud_px[0][0]), float(hud_px[0][1])], [float(hud_px[1][0]), float(hud_px[1][1])]],
            "hud_mode": self.hud_mode,
            "hud_cached": list(self._last_hud_cached),
            "pockets": [
                {"screen": [float(d["sx"]), float(d["sy"])], "canon": canon(d), "conf": float(d["score"])}
                for d in sorted([x for x in dets if x["cls"] == "pocket"], key=lambda x: -x["score"])[:4]
            ],
            "coins": [
                {
                    "screen": [float(d["sx"]), float(d["sy"])],
                    "canon": canon(d),
                    "conf": float(d["score"]),
                    "p_ours": float(d.get("p_ours", 0.5)),
                    "p_ours_raw": float(d.get("p_ours_raw", d.get("p_ours", 0.5))),
                    "team": "p0" if d.get("p_ours", 0.5) >= 0.5 else "p1",
                    "accepted": True,
                }
                for d in coins
            ]
            + [
                {
                    "screen": [float(d["sx"]), float(d["sy"])],
                    "canon": canon(d),
                    "conf": float(d["score"]),
                    "p_ours": float(d.get("p_ours", 0.5)),
                    "team": "mid",
                    "accepted": False,
                }
                for d in dets
                if d["cls"] == "coin" and 0.35 <= d["score"] < COIN_THR
            ],
            "striker": (
                None
                if striker is None
                else {
                    "screen": [float(striker["sx"]), float(striker["sy"])],
                    "canon": canon(striker),
                    "conf": float(striker["score"]),
                    "want_y": None if want_y_val is None else float(want_y_val),
                    "candidates_count": len(strikers),
                    "slider_fallback": bool(striker_from_slider),
                }
            ),
            "queen": (
                None
                if queen is None
                else {"screen": [float(queen["sx"]), float(queen["sy"])], "canon": canon(queen), "conf": float(queen["score"])}
            ),
            "slider": {
                "slider_player": slider_player,
                "bot": {"active": bool(bot_active), "kx": bot_kx, "ky": bot_ky, "vd": float(bot_vd)},
                "top": {"active": bool(top_active), "kx": top_kx, "ky": top_ky, "vd": float(top_vd)},
            },
            "obscured": bool(obscured),
            "n_mid": int(n_mid),
        }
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


__all__ = ["VisionV2Detector", "available", "CLASSES", "resolve_hud_positions"]

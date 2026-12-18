"""Vision v2 training samples: synthetic boards (any skin / board) + exact labels.

One sample = what the bot will feed the model on a real phone/emulator frame:
  board  : 512x512 BGR crop centred on the board, covering CROP_UNITS game units
  icons  : 2 x 48x48 BGR crops of the HUD coin icons, icons[0] = OUR coins, icons[1] = opponent
  pieces : [(x512, y512, cls, team)], cls in synth.CLASSES, team 0 = ours / 1 = opponent / -1
  pockets: 4 x (x512, y512)

Everything that differs between real frames is randomised: board, coin and striker skins (plus
hue-shifted "unseen" skins), layout, native resolution, crop placement, blur, compression, colour,
glow ring and aiming lines. Some skins and boards are held out (split="val") to measure
generalisation to skins the model never saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np

from carrom_rl import synth

INPUT = 512
CROP_UNITS = 80.0  # game units covered by the 512 crop (cushions at +-37)
ICON = 48
ICON_SPAN_W = 0.09  # HUD icon crop side, as a fraction of screen width
CUSHION = 37.0
BASELINE_Y = 25.35
BASELINE_HALF = 19.9
POCKET = synth.POCKET_POS
R = {"coin": synth.PUCK_R, "queen": synth.PUCK_R, "striker": synth.STRIKER_R}

VAL_TABLES = ("Riyadh_Centre", "Singapore_Plaza", "Cairo_Gallery")


@dataclass(frozen=True)
class SynthConfig:
    """Configurable augmentation, layout, and scale settings for Vision v2 data."""

    # A. Camera scale range (px per game unit; phones such as 1272x2772 run at ~16.2-16.4)
    scale_range: tuple[float, float] = (8.0, 18.0)

    # B. HUD icon crop realism (48x48 coordinate scale unless noted)
    hud_jitter_px: float = 6.0
    hud_aspect_shift_prob: float = 0.55
    hud_aspect_shift_y: tuple[float, float] = (-7.0, 9.0)
    hud_edge_digit_prob: float = 0.30
    hud_username_prob: float = 0.55
    hud_score_clutter_prob: float = 0.65
    hud_emoji_occlusion_prob: float = 0.25

    # C. Specular coin glare & board wood/lighting variation
    glare_prob: float = 0.45
    glare_piece_frac: tuple[float, float] = (0.15, 0.55)
    glare_band_half_w: tuple[float, float] = (0.16, 0.38)
    glare_opacity: tuple[float, float] = (0.55, 0.92)
    wood_tint_prob: float = 0.55
    wood_hue_mild_prob: float = 0.65
    wood_hue_range: tuple[float, float] = (-40.0, 40.0)
    wood_sat_range: tuple[float, float] = (0.70, 1.30)
    wood_val_prob: float = 0.60
    wood_val_range: tuple[float, float] = (0.82, 1.16)
    wood_warmth_prob: float = 0.50
    wood_warmth_range: tuple[float, float] = (-0.14, 0.14)
    board_vignette_prob: float = 0.35

    # D. Layout mix probabilities (remainder falls through to legacy mixed procedural)
    real_layout_prob: float = 0.40
    rack_layout_prob: float = 0.10
    rail_pinned_prob: float = 0.20
    touching_cluster_prob: float = 0.15


LEGACY_CONFIG = SynthConfig(
    scale_range=(8.0, 15.0),
    hud_jitter_px=4.0,
    hud_aspect_shift_prob=0.0,
    hud_aspect_shift_y=(0.0, 0.0),
    hud_edge_digit_prob=0.30,
    hud_username_prob=0.0,
    hud_score_clutter_prob=0.0,
    hud_emoji_occlusion_prob=0.0,
    glare_prob=0.0,
    glare_piece_frac=(0.0, 0.0),
    wood_tint_prob=0.30,
    wood_hue_mild_prob=0.0,
    wood_val_prob=0.0,
    wood_warmth_prob=0.0,
    board_vignette_prob=0.0,
    real_layout_prob=0.45,
    rack_layout_prob=0.10,
    rail_pinned_prob=0.0,
    touching_cluster_prob=0.0,
)
ENHANCED_CONFIG = SynthConfig()
DEFAULT_CONFIG = ENHANCED_CONFIG
import os

LAYOUTS = Path(os.environ.get("CARROM_LAYOUTS") or
               Path(__file__).resolve().parent.parent / "data" / "vision2" / "layouts.json")

# Practice opening rack (exact, from the emulator probe); queen at (0, 0)
RACK_A = [[2.548, -3.11], [6.514, -2.458], [1.419, 3.761], [-1.129, 6.871], [5.386, 4.413], [1.129, -6.871],
          [-3.967, -0.652], [-6.514, 2.458], [-5.386, -4.413]]
RACK_B = [[5.095, -6.219], [-2.548, 3.11], [-5.095, 6.219], [3.967, 0.652], [7.934, 1.303], [2.838, 7.522],
          [-1.419, -3.761], [-2.838, -7.522], [-7.934, -1.303]]


def _is_val(name: str) -> bool:
    return zlib.crc32(name.encode()) % 10 == 0


@lru_cache(maxsize=None)
def asset_split(split: str) -> dict:
    v = split == "val"
    coins = [n for n in synth.puck_skins() if _is_val(n) == v and n not in ("Puck_White_Base", "Puck_Black_Base")]
    strikers = [n for n in synth.striker_skins() if _is_val(n) == v]
    tables = [t for t in synth.tables() if (t in VAL_TABLES) == v]
    return {"coins": coins, "strikers": strikers, "tables": tables}


@lru_cache(maxsize=1)
def real_layouts() -> list[dict]:
    try:
        return json.loads(LAYOUTS.read_text())
    except Exception:
        return []


# ---------------------------------------------------------------------------------------- layouts
def _free(p, placed, r, min_gap=0.02) -> bool:
    x, y = p
    lim = CUSHION - r
    if abs(x) > lim or abs(y) > lim:
        return False
    for sx in (-1, 1):
        for sy in (-1, 1):
            if math.hypot(x - sx * POCKET, y - sy * POCKET) < 2.6:
                return False
    return all(math.hypot(x - q[0], y - q[1]) >= r + q[2] + min_gap for q in placed)


def _sym(rng: np.random.Generator):
    """Random symmetry of the square board (8 options)."""
    k, f = int(rng.integers(4)), bool(rng.integers(2))

    def t(p):
        x, y = p
        if f:
            x = -x
        for _ in range(k):
            x, y = -y, x
        return [x, y]
    return t


def _place_piece(lay: dict, placed: list[tuple[float, float, float]], kd: str, p) -> bool:
    if not _free(p, placed, synth.PUCK_R, min_gap=0.005):
        return False
    placed.append((float(p[0]), float(p[1]), synth.PUCK_R))
    if kd == "q":
        lay["q"] = [float(p[0]), float(p[1])]
    else:
        lay[kd].append([float(p[0]), float(p[1])])
    return True


def _rail_candidate(rng: np.random.Generator) -> np.ndarray:
    """Sample a coordinate strictly pinned / nearly touching top, left, right, or bottom rail."""
    # Bias toward top (40%), left (25%), right (25%), bottom (10%) cushions
    wall = int(rng.choice([0, 1, 2, 3], p=[0.40, 0.25, 0.25, 0.10]))
    along = float(rng.uniform(-31.2, 31.2))
    off = CUSHION - synth.PUCK_R - float(rng.uniform(0.006, 0.22))
    if wall == 0:    # top (+y)
        return np.array([along, off])
    if wall == 1:    # left (-x)
        return np.array([-off, along])
    if wall == 2:    # right (+x)
        return np.array([off, along])
    return np.array([along, -off])  # bottom (-y)


def _place_rail_pinned_layout(rng: np.random.Generator, kinds: list[str], lay: dict) -> None:
    """Dedicated layout with coins pinned against rails, near pocket mouths, and touching rail neighbors."""
    placed: list[tuple[float, float, float]] = []
    n_rail = min(len(kinds), int(rng.integers(2, 7)))
    n_pocket = min(max(0, len(kinds) - n_rail), int(rng.integers(1, 4)))
    for i, kd in enumerate(kinds):
        for _ in range(70):
            u = rng.random()
            if i < n_rail:
                # Some rail coins paired touching an existing rail coin along or inward from cushion
                if placed and rng.random() < 0.35:
                    q = placed[int(rng.integers(len(placed)))]
                    ang = float(rng.uniform(0, 2 * math.pi))
                    d = 2 * synth.PUCK_R + float(rng.uniform(0.008, 0.14))
                    p = np.array([q[0] + d * math.cos(ang), q[1] + d * math.sin(ang)])
                else:
                    p = _rail_candidate(rng)
            elif i < n_rail + n_pocket:
                sx, sy = int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))
                ang = float(rng.uniform(0, 2 * math.pi))
                d = float(rng.uniform(2.68, 4.9))
                p = np.array([sx * POCKET + d * math.cos(ang), sy * POCKET + d * math.sin(ang)])
            elif u < 0.45 and placed:
                q = placed[int(rng.integers(len(placed)))]
                ang = float(rng.uniform(0, 2 * math.pi))
                d = 2 * synth.PUCK_R + float(rng.uniform(0.008, 0.16))
                p = np.array([q[0] + d * math.cos(ang), q[1] + d * math.sin(ang)])
            else:
                p = rng.uniform(-34.0, 34.0, 2)
            if _place_piece(lay, placed, kd, p):
                break


def _place_touching_cluster_layout(rng: np.random.Generator, kinds: list[str], lay: dict) -> None:
    """Dedicated touching / nearly-touching coin clusters and boundary-hugged pairs."""
    placed: list[tuple[float, float, float]] = []
    anchors = []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.55:
            anchors.append(_rail_candidate(rng))
        else:
            anchors.append(rng.uniform(-28.0, 28.0, 2))
    for i, kd in enumerate(kinds):
        for _ in range(70):
            if i == 0 or rng.random() < 0.20:
                p = anchors[int(rng.integers(len(anchors)))] + rng.normal(0, 1.5, 2)
            elif placed:
                q = placed[int(rng.integers(len(placed)))]
                ang = float(rng.uniform(0, 2 * math.pi))
                d = 2 * synth.PUCK_R + float(rng.uniform(0.006, 0.12))
                p = np.array([q[0] + d * math.cos(ang), q[1] + d * math.sin(ang)])
            else:
                p = rng.uniform(-33.0, 33.0, 2)
            if _place_piece(lay, placed, kd, p):
                break


def random_layout(rng: np.random.Generator, config: SynthConfig | None = None) -> dict:
    """{'a': [...], 'b': [...], 'q': p|None, 's': p|None} in game units."""
    cfg = DEFAULT_CONFIG if config is None else config
    mode = rng.random()
    lay: dict
    p_real = cfg.real_layout_prob
    p_rack = p_real + cfg.rack_layout_prob
    p_rail = p_rack + cfg.rail_pinned_prob
    p_touch = p_rail + cfg.touching_cluster_prob

    if mode < p_real and real_layouts():
        src = real_layouts()[int(rng.integers(len(real_layouts())))]
        t = _sym(rng)
        lay = {"a": [t(p) for p in src["a"]], "b": [t(p) for p in src["b"]],
               "q": t(src["q"]) if src.get("q") else None, "s": src.get("s")}
        if rng.random() < 0.5:
            lay["a"], lay["b"] = lay["b"], lay["a"]
    elif mode < p_rack:
        t = _sym(rng) if rng.random() < 0.3 else (lambda p: list(p))
        j = lambda p: [p[0] + rng.normal(0, 0.03), p[1] + rng.normal(0, 0.03)]  # noqa: E731
        lay = {"a": [j(t(p)) for p in RACK_A], "b": [j(t(p)) for p in RACK_B], "q": [0.0, 0.0], "s": None}
        if rng.random() < 0.5:
            lay["a"], lay["b"] = lay["b"], lay["a"]
    else:
        na, nb = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        if mode < p_touch and na + nb < 4:
            na = max(na, 3)
            nb = max(nb, 2)
        kinds = ["a"] * na + ["b"] * nb + (["q"] if rng.random() < 0.6 else [])
        rng.shuffle(kinds)
        lay = {"a": [], "b": [], "q": None, "s": None}
        if mode < p_rail:
            _place_rail_pinned_layout(rng, kinds, lay)
        elif mode < p_touch:
            _place_touching_cluster_layout(rng, kinds, lay)
        else:
            placed: list[tuple[float, float, float]] = []
            style = rng.random()
            centres = [rng.uniform(-30, 30, 2) for _ in range(int(rng.integers(1, 4)))]
            for kd in kinds:
                for _ in range(60):
                    u = rng.random()
                    if style < 0.35 or u < 0.25:
                        p = rng.uniform(-35, 35, 2)
                    elif style < 0.7:  # clusters: pieces touching / nearly touching
                        if placed and rng.random() < 0.7:
                            q = placed[int(rng.integers(len(placed)))]
                            ang = rng.uniform(0, 2 * math.pi)
                            d = 2 * synth.PUCK_R + rng.uniform(0.02, 0.5)
                            p = np.array([q[0] + d * math.cos(ang), q[1] + d * math.sin(ang)])
                        else:
                            p = centres[int(rng.integers(len(centres)))] + rng.normal(0, 3, 2)
                    else:  # cushions and pocket mouths
                        if rng.random() < 0.5:
                            side = rng.choice([-1, 1])
                            along = rng.uniform(-35, 35)
                            off = CUSHION - synth.PUCK_R - rng.uniform(0.01, 1.5)
                            p = np.array([side * off, along]) if rng.random() < 0.5 else np.array([along, side * off])
                        else:
                            sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
                            ang = rng.uniform(0, 2 * math.pi)
                            d = rng.uniform(2.7, 7.0)
                            p = np.array([sx * POCKET + d * math.cos(ang), sy * POCKET + d * math.sin(ang)])
                    if _free(p, placed, synth.PUCK_R):
                        placed.append((float(p[0]), float(p[1]), synth.PUCK_R))
                        if kd == "q":
                            lay["q"] = [float(p[0]), float(p[1])]
                        else:
                            lay[kd].append([float(p[0]), float(p[1])])
                        break
    # striker
    pieces = [(p[0], p[1], synth.PUCK_R) for p in lay["a"] + lay["b"] + ([lay["q"]] if lay["q"] else [])]
    s = lay.get("s")
    lay["s"], lay["glow"] = None, False
    if rng.random() < 0.8:
        cands = []
        if s is not None:
            cands.append((list(s), True))
        for _ in range(30):
            u = rng.random()
            if u < 0.6:
                cands.append(([rng.uniform(-BASELINE_HALF, BASELINE_HALF), -BASELINE_Y], True))
            elif u < 0.85:
                cands.append(([rng.uniform(-BASELINE_HALF, BASELINE_HALF), BASELINE_Y], True))
            else:
                cands.append((list(rng.uniform(-34, 34, 2)), False))
        for p, on_base in cands:
            if _free(p, pieces, synth.STRIKER_R, 0.0):
                lay["s"] = p
                lay["glow"] = bool(on_base and rng.random() < 0.5)
                break
    return lay


# ---------------------------------------------------------------------------------------- render
def _background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Dark game-like backdrop: radial gradient in a random hue + soft noise."""
    hue = rng.choice([0, 5, 10, 15, 100, 110, 120, 140, 60]) + rng.normal(0, 4)
    c_in = np.array(cv2.cvtColor(np.uint8([[[hue % 180, rng.uniform(80, 230), rng.uniform(70, 200)]]]),
                                 cv2.COLOR_HSV2BGR)[0, 0], np.float32)
    c_out = c_in * rng.uniform(0.15, 0.5)
    m = 48
    yy, xx = np.mgrid[0:m, 0:m].astype(np.float32)
    d = np.hypot((xx - m / 2) / m, (yy - m / 2) / m) * 2
    t = np.clip(d, 0, 1)[..., None]
    small = (c_in * (1 - t) + c_out * t).astype(np.float32)
    small += rng.standard_normal((m, m, 1), dtype=np.float32) * 3
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _aim_overlay(img: np.ndarray, rng: np.random.Generator, start: tuple[float, float], s: float) -> None:
    ang = rng.uniform(0, 2 * math.pi)
    L = rng.uniform(8, 40) * s
    end = (start[0] + L * math.cos(ang), start[1] + L * math.sin(ang))
    col = (255, 255, 255) if rng.random() < 0.6 else (60, 220, 255)
    ov = img.copy()
    th = max(1, int(round(0.25 * s)))
    if rng.random() < 0.5:  # dotted
        n = int(L / (1.2 * s)) + 1
        for i in range(n):
            f = i / max(1, n - 1)
            cv2.circle(ov, (int(start[0] + f * (end[0] - start[0])), int(start[1] + f * (end[1] - start[1]))),
                       th + 1, col, -1, cv2.LINE_AA)
    else:
        cv2.line(ov, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), col, th, cv2.LINE_AA)
    cv2.circle(ov, (int(end[0]), int(end[1])), int(synth.STRIKER_R * s), col, th, cv2.LINE_AA)
    a = rng.uniform(0.3, 0.8)
    img[:] = img * (1 - a) + ov * a


_BANNER_TEXT = ("Pot the Red then cover it with", "another puck", "Foul!", "Your turn", "Opponent's turn",
                "Queen covered", "Due", "Penalty", "Good shot!", "Waiting for opponent")


def _banner(img: np.ndarray, rng: np.random.Generator, s: float) -> None:
    """Semi-transparent in-game message box drawn over part of the board (pieces stay visible)."""
    h, w = img.shape[:2]
    bw, bh = int(w * rng.uniform(0.4, 0.8)), int(s * rng.uniform(4, 9))
    x0, y0 = int(rng.uniform(0, w - bw)), int(rng.uniform(0, h - bh))
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + bw, y0 + bh), (10, 10, 10), -1)
    txt = _BANNER_TEXT[int(rng.integers(len(_BANNER_TEXT)))]
    scale = bh / 60.0
    cv2.putText(ov, txt, (x0 + int(0.04 * bw), y0 + int(0.65 * bh)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), max(1, int(scale * 2)), cv2.LINE_AA)
    a = rng.uniform(0.45, 0.75)
    img[:] = img * (1 - a) + ov * a


def _degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phone-capture artefacts at native resolution (blur, video/JPEG compression)."""
    out = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.7:
        q = int(rng.uniform(30, 95))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def _colour(img: np.ndarray, rng: np.random.Generator, params: dict | None = None) -> tuple[np.ndarray, dict]:
    if params is None:
        params = {"gain": rng.uniform(0.85, 1.15, 3), "bright": rng.uniform(0.75, 1.2),
                  "gamma": rng.uniform(0.8, 1.25), "sat": rng.uniform(0.7, 1.3), "noise": rng.uniform(0, 4)}
    lut = np.stack([np.clip((np.arange(256, dtype=np.float32) / 255.0 * g * params["bright"]), 0, 1)
                    ** params["gamma"] * 255.0 for g in params["gain"]], 1).astype(np.float32)
    f = np.empty(img.shape, np.float32)
    for c in range(3):
        f[:, :, c] = lut[img[:, :, c], c]
    g = f.mean(2, keepdims=True)
    f = g + (f - g) * np.float32(params["sat"])
    f += rng.standard_normal(f.shape, dtype=np.float32) * np.float32(params["noise"])
    return np.clip(f, 0, 255).astype(np.uint8), params


_HUD_NAMES = ("Robin", "sariful", "Kaneshan", "Player1", "Alex", "Rohan", "Bot", "Pro99")


def _draw_outlined_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float, thick: int) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 14), thick + max(3, int(round(scale * 3))),
                cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), thick, cv2.LINE_AA)


def _draw_hud_partial_occlusion(img: np.ndarray, cx: float, cy: float, r_px: float,
                                rng: np.random.Generator) -> None:
    """Partially occlude a HUD coin crop with a chat emoji card or tooltip pill while keeping coin identity visible."""
    h, w = img.shape[:2]
    side = int(rng.integers(4))  # 0=top-right, 1=top-left, 2=right, 3=left/bottom edge
    # Keep nearest occlusion boundary offset >= -0.08*r_px from (cx, cy) so at least ~45-75% of coin stays visible
    edge_off = float(rng.uniform(-0.08, 0.45)) * r_px
    if side == 0:
        x0, y0, x1, y1 = int(cx - 0.15 * r_px), 0, w, int(cy + edge_off)
    elif side == 1:
        x0, y0, x1, y1 = 0, 0, int(cx + 0.15 * r_px), int(cy + edge_off)
    elif side == 2:
        x0, y0, x1, y1 = int(cx + edge_off), int(cy - 0.9 * r_px), w, h
    else:
        x0, y0, x1, y1 = 0, int(cy - 0.9 * r_px), int(cx - edge_off), h
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 16, x1)), min(h, max(y0 + 16, y1))

    if rng.random() < 0.60:  # chat emoji speech bubble card (white card + yellow circular emoji)
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (246, 246, 248), -1)
        ex = int((x0 + x1) * 0.5 + rng.uniform(-0.1, 0.1) * (x1 - x0))
        ey = int((y0 + y1) * 0.5 + rng.uniform(-0.1, 0.1) * (y1 - y0))
        er = max(10, int(min(x1 - x0, y1 - y0) * rng.uniform(0.32, 0.46)))
        col_face = (30, 200, 250) if rng.random() < 0.7 else (60, 120, 245)
        cv2.circle(ov, (ex, ey), er, col_face, -1, cv2.LINE_AA)
        cv2.circle(ov, (ex - er // 3, ey - er // 5), max(2, er // 6), (25, 25, 30), -1, cv2.LINE_AA)
        cv2.circle(ov, (ex + er // 3, ey - er // 5), max(2, er // 6), (25, 25, 30), -1, cv2.LINE_AA)
        a = float(rng.uniform(0.82, 0.98))
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - a) + ov[y0:y1, x0:x1] * a
    else:  # dark UI tooltip pill (e.g. "Pot all your pucks...")
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (12, 12, 16), -1)
        if x1 - x0 > 24 and y1 - y0 > 18:
            cv2.putText(ov, "Pot all", (x0 + 4, y0 + max(14, (y1 - y0) // 2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (240, 240, 240), 2, cv2.LINE_AA)
        a = float(rng.uniform(0.75, 0.94))
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - a) + ov[y0:y1, x0:x1] * a


def _icon(rng: np.random.Generator, skin: str, hue: float, sat: float,
          config: SynthConfig | None = None) -> np.ndarray:
    """48x48 HUD-icon crop: team coin sprite on HUD backdrop with realistic jitter and clutter."""
    cfg = DEFAULT_CONFIG if config is None else config
    up = 4  # render at 4x then shrink (like a real screen crop)
    n = ICON * up
    hue_bg = rng.choice([0, 8, 15, 110, 120, 145]) + rng.normal(0, 4)
    bg = np.array(cv2.cvtColor(np.uint8([[[hue_bg % 180, rng.uniform(60, 220), rng.uniform(30, 120)]]]),
                               cv2.COLOR_HSV2BGR)[0, 0], np.float32)
    img = np.empty((n, n, 3), np.float32)
    img[:] = bg
    img += rng.normal(0, 4, (n, n, 1)).astype(np.float32)

    diam = rng.uniform(20, 34) * up
    r_px = diam / 2.0
    dx, dy = rng.uniform(-cfg.hud_jitter_px, cfg.hud_jitter_px, 2) * up
    if cfg.hud_aspect_shift_prob > 0 and rng.random() < cfg.hud_aspect_shift_prob:
        dy += float(rng.uniform(*cfg.hud_aspect_shift_y)) * up
    margin = max(20.0, 0.45 * r_px)
    cx = float(np.clip(n / 2 + dx, margin, n - margin))
    cy = float(np.clip(n / 2 + dy, margin, n - margin))

    # Background HUD clutter (avatar border, username edge, score numerals) drawn behind coin
    if rng.random() < cfg.hud_username_prob:
        if rng.random() < 0.5:  # ornate/solid avatar frame lower bar at top edge
            bar_h = int(rng.uniform(0.05, 0.16) * n)
            bar_col = rng.choice([(40, 180, 230), (190, 120, 40), (35, 45, 70), (60, 200, 160)])
            cv2.rectangle(img, (int(0.05 * n), 0), (int(0.95 * n), bar_h), tuple(int(c) for c in bar_col), -1)
        name = _HUD_NAMES[int(rng.integers(len(_HUD_NAMES)))]
        ny = int(rng.uniform(0.14, 0.27) * n)
        nx = int(rng.uniform(-0.08, 0.28) * n)
        _draw_outlined_text(img, name, (nx, ny), float(rng.uniform(0.95, 1.35)), 3)

    if cfg.hud_score_clutter_prob > 0:
        if rng.random() < cfg.hud_score_clutter_prob:
            digit = str(int(rng.integers(10)))
            on_left = bool(rng.random() < 0.5)
            dx_pos = int(cx - r_px - rng.uniform(0.15, 0.48) * n) if on_left else int(cx + r_px + rng.uniform(0.02, 0.22) * n)
            dy_pos = int(np.clip(cy + rng.uniform(0.12, 0.35) * r_px, 0.35 * n, 0.96 * n))
            _draw_outlined_text(img, digit, (dx_pos, dy_pos), float(rng.uniform(1.6, 2.3)), 4)
    elif rng.random() < cfg.hud_edge_digit_prob:  # legacy behaviour
        cv2.putText(img, str(int(rng.integers(10))), (int(rng.choice([-60, n - 30])), int(n * 0.7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 10)

    spr = synth.hue_shift(synth.load_sprite(skin), hue, sat)
    synth.place(img, synth.load_sprite("Puck_Shadow"), cx, cy, synth._sprite_scale(spr, diam) * 1.0)
    synth.place(img, spr, cx, cy, synth._sprite_scale(spr, diam))
    synth.place(img, synth.load_sprite("Puck_Shines"), cx, cy, diam / (37 * synth.PIECE_SCALE) * synth.PIECE_SCALE,
                mode="add")

    if cfg.hud_emoji_occlusion_prob > 0 and rng.random() < cfg.hud_emoji_occlusion_prob:
        _draw_hud_partial_occlusion(img, cx, cy, r_px, rng)

    img = _degrade(img, rng)
    return cv2.resize(img, (ICON, ICON), interpolation=cv2.INTER_AREA)


def _apply_coin_glare(img: np.ndarray, labels: list[dict], rng: np.random.Generator, cfg: SynthConfig) -> None:
    """Apply diagonal white specular glare sweeps over selected coins without hiding identity."""
    coins = [l for l in labels if l["cls"] == "coin"]
    if not coins or rng.random() >= cfg.glare_prob:
        return
    # Often highlights one playable team's coins (matching turn-start glint), or mixed coins
    if rng.random() < 0.75:
        team_sel = int(rng.integers(2))
        pool = [c for c in coins if c["team"] == team_sel] or coins
    else:
        pool = coins
    frac = float(rng.uniform(*cfg.glare_piece_frac))
    k = max(1, min(len(pool), int(round(frac * len(pool)))))
    idx = rng.choice(len(pool), k, replace=False)
    h, w = img.shape[:2]
    for i in idx:
        c = pool[int(i)]
        cx, cy, r_px = float(c["cx"]), float(c["cy"]), float(c["r"])
        pad = int(math.ceil(r_px)) + 2
        x0, y0 = max(0, int(math.floor(cx)) - pad), max(0, int(math.floor(cy)) - pad)
        x1, y1 = min(w, int(math.ceil(cx)) + pad + 1), min(h, int(math.ceil(cy)) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        dist = np.hypot(dx, dy)
        disk = np.clip((0.95 * r_px - dist) * 1.2 + 0.5, 0.0, 1.0)
        # Diagonal sweep normal
        if rng.random() < 0.85:
            theta = math.radians(float(rng.uniform(25, 65) + (90.0 if rng.random() < 0.4 else 0.0)))
        else:
            theta = float(rng.uniform(0.0, math.pi))
        nx, ny = math.cos(theta), math.sin(theta)
        off = float(rng.uniform(-0.62, 0.62)) * r_px
        hw = float(rng.uniform(*cfg.glare_band_half_w)) * r_px
        feather = float(rng.uniform(0.8, 3.0))
        d_band = np.abs(dx * nx + dy * ny - off)
        band = np.clip((hw - d_band) / max(0.5, feather) + 0.5, 0.0, 1.0)
        alpha = float(rng.uniform(*cfg.glare_opacity))
        w_glare = (disk * band * alpha)[..., None]
        spec_col = np.array([248.0, 251.0, 255.0], np.float32) * float(rng.uniform(0.92, 1.0))
        sub = img[y0:y1, x0:x1]
        sub[:] = sub * (1.0 - w_glare) + spec_col * w_glare


def _apply_board_vignette(img: np.ndarray, rng: np.random.Generator, cfg: SynthConfig) -> None:
    """Apply subtle ambient lighting falloff across the rendered frame before resize."""
    if rng.random() >= cfg.board_vignette_prob:
        return
    h, w = img.shape[:2]
    m = 32
    yy, xx = np.mgrid[0:m, 0:m].astype(np.float32)
    lx, ly = float(rng.uniform(0.25, 0.75)) * m, float(rng.uniform(0.25, 0.75)) * m
    d = np.hypot((xx - lx) / m, (yy - ly) / m)
    amp = float(rng.uniform(0.05, 0.14))
    bias = float(rng.uniform(0.97, 1.06))
    gain_small = np.clip(bias - amp * d, 0.80, 1.15).astype(np.float32)
    gain = cv2.resize(gain_small, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    img[:] = np.clip(img * gain, 0.0, 255.0)


def make_sample(rng: np.random.Generator, split: str = "train",
                config: SynthConfig | None = None) -> dict:
    cfg = DEFAULT_CONFIG if config is None else config
    A = asset_split(split)
    # --- skins
    if rng.random() < 0.2:
        skins = ["Puck_White_Base", "Puck_Black_Base"]
        rng.shuffle(skins)
    else:
        i, j = rng.choice(len(A["coins"]), 2, replace=False)
        skins = [A["coins"][i], A["coins"][j]]
        if rng.random() < 0.15:
            skins[int(rng.integers(2))] = rng.choice(["Puck_White_Base", "Puck_Black_Base"])
            if skins[0] == skins[1]:
                skins = ["Puck_White_Base", "Puck_Black_Base"]
    hue = [0.0, 0.0]
    sat = [1.0, 1.0]
    for k in range(2):
        if rng.random() < 0.25:
            hue[k], sat[k] = float(rng.uniform(-180, 180)), float(rng.uniform(0.6, 1.4))
    queen = "Puck_Base_Red" if rng.random() < 0.85 else "Puck_Queen_Base"
    striker = A["strikers"][int(rng.integers(len(A["strikers"])))]
    table = A["tables"][int(rng.integers(len(A["tables"])))]
    if rng.random() < cfg.wood_tint_prob:
        if rng.random() < cfg.wood_hue_mild_prob:
            t_hue = float(rng.uniform(-15.0, 15.0))
        else:
            t_hue = float(rng.uniform(*cfg.wood_hue_range))
        t_sat = float(rng.uniform(*cfg.wood_sat_range))
    else:
        t_hue, t_sat = 0.0, 1.0
    t_val = float(rng.uniform(*cfg.wood_val_range)) if rng.random() < cfg.wood_val_prob else 1.0
    t_warmth = float(rng.uniform(*cfg.wood_warmth_range)) if rng.random() < cfg.wood_warmth_prob else 0.0

    lay = random_layout(rng, cfg)
    ours = int(rng.integers(2))  # which layout team ("a"=skin0 / "b"=skin1) is ours
    pieces = []
    for team_key, k in (("a", 0), ("b", 1)):
        for p in lay[team_key]:
            pieces.append(synth.Piece(p[0], p[1], "coin", skins[k], 0 if k == ours else 1, hue=hue[k], sat=sat[k]))
    if lay["q"] is not None:  # "pot the red" phase: the game makes the queen glow
        pieces.append(synth.Piece(lay["q"][0], lay["q"][1], "queen", queen, glow=bool(rng.random() < 0.35)))
    if lay["s"] is not None:
        pieces.append(synth.Piece(lay["s"][0], lay["s"][1], "striker", striker, glow=lay["glow"]))

    # --- native render geometry: px/unit as on some real screen, crop jitter around the board
    S = float(rng.uniform(*cfg.scale_range))
    span = CROP_UNITS * float(rng.uniform(0.93, 1.07))
    shift = rng.uniform(-2.5, 2.5, 2)
    n = int(round(span * S))
    centre = (n / 2 - shift[0] * S, n / 2 + shift[1] * S)
    bg = _background(rng, n, n)
    scene = synth.Scene(table=table, pieces=pieces, background=bg, px_per_unit=S, centre=centre,
                        table_hue=t_hue, table_sat=t_sat, table_val=t_val, table_warmth=t_warmth)
    img, labels = synth.render(scene)
    img = img.astype(np.float32)
    _apply_coin_glare(img, labels, rng, cfg)
    _apply_board_vignette(img, rng, cfg)
    if lay["s"] is not None and rng.random() < 0.25:
        _aim_overlay(img, rng, synth.to_screen(scene, *lay["s"]), S)
    if rng.random() < 0.15:
        _banner(img, rng, S)
    img = _degrade(img, rng)
    k512 = INPUT / n
    img = cv2.resize(img, (INPUT, INPUT), interpolation=cv2.INTER_AREA if k512 < 1 else cv2.INTER_LINEAR)
    img, cparams = _colour(img, rng)
    rs = lambda c: (c + 0.5) * k512 - 0.5  # noqa: E731  (pixel-centre convention of cv2.resize)
    out_pieces = [(rs(l["cx"]), rs(l["cy"]), synth.CLASSES.index(l["cls"]), l["team"]) for l in labels]
    pockets = [tuple(rs(c) for c in synth.to_screen(scene, sx * POCKET, sy * POCKET))
               for sx in (-1, 1) for sy in (-1, 1)]
    # --- HUD icons: [ours, opponent]; same global colour cast as the board, small own jitter
    icons = []
    for k in (ours, 1 - ours):
        ic = _icon(rng, skins[k], hue[k], sat[k], cfg)
        p2 = dict(cparams, gain=cparams["gain"] * rng.uniform(0.95, 1.05, 3))
        icons.append(_colour(ic, rng, p2)[0])
    # --- random 90-degree rotation / flip of the board crop (labels follow)
    if rng.random() < 0.5:
        rot = int(rng.integers(1, 4))
        img = np.ascontiguousarray(np.rot90(img, rot))
        for _ in range(rot):  # np.rot90 is counter-clockwise: (x, y) -> (y, W-1-x)
            out_pieces = [(y, INPUT - 1 - x, c, t) for x, y, c, t in out_pieces]
            pockets = [(y, INPUT - 1 - x) for x, y in pockets]
    return {"board": img, "icons": np.stack(icons), "pieces": out_pieces, "pockets": pockets,
            "meta": {"table": table, "skins": skins, "ours": ours, "striker": striker, "scale": S}}


# ---------------------------------------------------------------------------------------- real frames
def crop_board(frame: np.ndarray, centre: tuple[float, float], px_per_unit: float) -> tuple[np.ndarray, dict]:
    """Screen frame -> 512 board crop (same geometry as the synthetic samples) + the mapping.

    mapping: x512 = (x_screen - x0 + 0.5) * k - 0.5   (and the same for y)
    """
    n = int(round(CROP_UNITS * px_per_unit))
    x0, y0 = int(round(centre[0] - n / 2)), int(round(centre[1] - n / 2))
    h, w = frame.shape[:2]
    pad = max(0, -x0, -y0, x0 + n - w, y0 + n - h)
    src = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else frame
    crop = src[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n]
    k = INPUT / n
    out = cv2.resize(crop, (INPUT, INPUT), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return out, {"x0": x0, "y0": y0, "k": k}


def to_crop(m: dict, x: float, y: float) -> tuple[float, float]:
    return (x - m["x0"] + 0.5) * m["k"] - 0.5, (y - m["y0"] + 0.5) * m["k"] - 0.5


def from_crop(m: dict, x: float, y: float) -> tuple[float, float]:
    return (x + 0.5) / m["k"] - 0.5 + m["x0"], (y + 0.5) / m["k"] - 0.5 + m["y0"]


def crop_icon(frame: np.ndarray, x: float, y: float) -> np.ndarray:
    """HUD coin icon at screen (x, y) -> 48x48 crop spanning ICON_SPAN_W of the screen width."""
    n = max(8, int(round(ICON_SPAN_W * frame.shape[1])))
    x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
    h, w = frame.shape[:2]
    pad = max(0, -x0, -y0, x0 + n - w, y0 + n - h)
    src = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else frame
    return cv2.resize(src[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n], (ICON, ICON), interpolation=cv2.INTER_AREA)


def real_sample(rec: dict, frame: np.ndarray, ours: int) -> dict:
    """Labelled emulator frame (data/vision_real/*.json) -> a sample like make_sample().

    ours: 0 = bottom player (left HUD icon) is "ours", 1 = top player (right icon).
    """
    board, m = crop_board(frame, rec["centre"], rec["px_per_unit"])
    pieces = []
    for p in rec["pieces"]:
        x, y = to_crop(m, p["cx"], p["cy"])
        t = p["team"]
        if t in (0, 1):
            t = 0 if t == ours else 1
        pieces.append((x, y, synth.CLASSES.index(p["cls"]), t))
    S = rec["px_per_unit"]
    pockets = [to_crop(m, rec["centre"][0] + sx * POCKET * S, rec["centre"][1] - sy * POCKET * S)
               for sx in (-1, 1) for sy in (-1, 1)]
    hud = rec["hud"]
    icons = [crop_icon(frame, *hud["left"]), crop_icon(frame, *hud["right"])]
    if ours == 1:
        icons = icons[::-1]
    return {"board": board, "icons": np.stack(icons), "pieces": pieces, "pockets": pockets, "meta": {"real": rec["img"]}}


def gen_encoded(seed: int, n: int, split: str, config: SynthConfig | None = None) -> list[dict]:
    """n samples, JPEG/PNG-encoded for storage (used by the Modal generator processes)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        smp = make_sample(rng, split, config=config)
        ok, b = cv2.imencode(".jpg", smp["board"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        ok2, ic = cv2.imencode(".png", np.concatenate(list(smp["icons"]), axis=1))
        out.append({"board": b.tobytes(), "icons": ic.tobytes(),
                    "pieces": np.array(smp["pieces"], np.float32).reshape(-1, 4),
                    "pockets": np.array(smp["pockets"], np.float32).reshape(-1, 2), "meta": smp.get("meta", {})})
    return out

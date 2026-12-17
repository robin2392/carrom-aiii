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


def random_layout(rng: np.random.Generator) -> dict:
    """{'a': [...], 'b': [...], 'q': p|None, 's': p|None} in game units."""
    mode = rng.random()
    lay: dict
    if mode < 0.45 and real_layouts():
        src = real_layouts()[int(rng.integers(len(real_layouts())))]
        t = _sym(rng)
        lay = {"a": [t(p) for p in src["a"]], "b": [t(p) for p in src["b"]],
               "q": t(src["q"]) if src.get("q") else None, "s": src.get("s")}
        if rng.random() < 0.5:
            lay["a"], lay["b"] = lay["b"], lay["a"]
    elif mode < 0.55:
        t = _sym(rng) if rng.random() < 0.3 else (lambda p: list(p))
        j = lambda p: [p[0] + rng.normal(0, 0.03), p[1] + rng.normal(0, 0.03)]  # noqa: E731
        lay = {"a": [j(t(p)) for p in RACK_A], "b": [j(t(p)) for p in RACK_B], "q": [0.0, 0.0], "s": None}
        if rng.random() < 0.5:
            lay["a"], lay["b"] = lay["b"], lay["a"]
    else:
        na, nb = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        kinds = ["a"] * na + ["b"] * nb + (["q"] if rng.random() < 0.6 else [])
        rng.shuffle(kinds)
        placed: list[tuple[float, float, float]] = []
        lay = {"a": [], "b": [], "q": None, "s": None}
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


def _icon(rng: np.random.Generator, skin: str, hue: float, sat: float) -> np.ndarray:
    """48x48 HUD-icon crop: the team's coin sprite on a HUD-like backdrop, random size/offset."""
    up = 4  # render at 4x then shrink (like a real screen crop)
    n = ICON * up
    hue_bg = rng.choice([0, 8, 15, 110, 120]) + rng.normal(0, 4)
    bg = np.array(cv2.cvtColor(np.uint8([[[hue_bg % 180, rng.uniform(60, 220), rng.uniform(30, 120)]]]),
                               cv2.COLOR_HSV2BGR)[0, 0], np.float32)
    img = np.empty((n, n, 3), np.float32)
    img[:] = bg
    img += rng.normal(0, 4, (n, n, 1)).astype(np.float32)
    if rng.random() < 0.3:  # a digit / avatar edge peeking in
        cv2.putText(img, str(int(rng.integers(10))), (int(rng.choice([-60, n - 30])), int(n * 0.7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 10)
    diam = rng.uniform(20, 34) * up
    spr = synth.hue_shift(synth.load_sprite(skin), hue, sat)
    cx, cy = n / 2 + rng.uniform(-4, 4) * up, n / 2 + rng.uniform(-4, 4) * up
    synth.place(img, synth.load_sprite("Puck_Shadow"), cx, cy, synth._sprite_scale(spr, diam) * 1.0)
    synth.place(img, spr, cx, cy, synth._sprite_scale(spr, diam))
    synth.place(img, synth.load_sprite("Puck_Shines"), cx, cy, diam / (37 * synth.PIECE_SCALE) * synth.PIECE_SCALE,
                mode="add")
    img = _degrade(img, rng)
    return cv2.resize(img, (ICON, ICON), interpolation=cv2.INTER_AREA)


def make_sample(rng: np.random.Generator, split: str = "train") -> dict:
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
    t_hue, t_sat = (float(rng.uniform(-40, 40)), float(rng.uniform(0.7, 1.3))) if rng.random() < 0.3 else (0.0, 1.0)

    lay = random_layout(rng)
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
    S = float(rng.uniform(8.0, 15.0))
    span = CROP_UNITS * float(rng.uniform(0.93, 1.07))
    shift = rng.uniform(-2.5, 2.5, 2)
    n = int(round(span * S))
    centre = (n / 2 - shift[0] * S, n / 2 + shift[1] * S)
    bg = _background(rng, n, n)
    scene = synth.Scene(table=table, pieces=pieces, background=bg, px_per_unit=S, centre=centre,
                        table_hue=t_hue, table_sat=t_sat)
    img, labels = synth.render(scene)
    img = img.astype(np.float32)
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
        ic = _icon(rng, skins[k], hue[k], sat[k])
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
            "meta": {"table": table, "skins": skins, "ours": ours, "striker": striker}}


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


def gen_encoded(seed: int, n: int, split: str) -> list[dict]:
    """n samples, JPEG/PNG-encoded for storage (used by the Modal generator processes)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        smp = make_sample(rng, split)
        ok, b = cv2.imencode(".jpg", smp["board"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        ok2, ic = cv2.imencode(".png", np.concatenate(list(smp["icons"]), axis=1))
        out.append({"board": b.tobytes(), "icons": ic.tobytes(),
                    "pieces": np.array(smp["pieces"], np.float32).reshape(-1, 4),
                    "pockets": np.array(smp["pockets"], np.float32).reshape(-1, 2), "meta": smp.get("meta", {})})
    return out

"""Synthetic carrom board renderer built from the game's own textures.

Textures come from the APK (data/game_assets/apk/assets/unpack, "-mcHD" = high-res) plus
runtime-downloaded skins (data/game_assets/raw/carrom_dump/files/Contents/Caches, "-mcXHD").
Geometry was fitted against a real LDPlayer frame (data/emu_probe_A.png + memory positions):
all sprites are drawn at ~1.25x (= 900/720), board centre (449.5, 783), 11.48 px per game unit.

Each render returns the image plus exact labels, so it can be used directly as training data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import os

ASSET_DIRS = tuple(Path(d) for d in os.environ.get("CARROM_ASSETS", "").split(os.pathsep) if d) + (
    ROOT / "data/vision2/assets",
    ROOT / "data/game_assets/apk/assets/unpack",
    ROOT / "data/game_assets/raw/carrom_dump/files/Contents/Caches",
)

# Fitted on emulator 900x1600 (see module docstring)
SCREEN_W, SCREEN_H = 900, 1600
PX_PER_UNIT = 11.48
BOARD_CENTRE = (449.5, 783.0)
TABLE_SCALE = 1.25  # table sprite opaque width 703 px -> ~880 px on screen
PIECE_SCALE = 1.24
PUCK_R, STRIKER_R = 1.91, 2.55
POCKET_POS = 33.1  # units, square table
POCKET_R_PX = 41.0
# real pocket radial profile (grey level per px from centre), measured on emulator
_POCKET_PROFILE = np.array([49, 49, 49, 49, 49, 49, 48, 47, 44, 43, 42, 42, 42, 41, 41, 41, 40, 37, 35, 34,
                            33, 33, 30, 27, 25, 25, 24, 23, 19, 17, 17, 16, 14, 11, 9, 8, 7, 4, 2, 1, 3], np.float32)

# Square tables only for now (hexagon/round cricket tables have other geometry)
SQUARE_TABLES = (
    "30B_Tournamnet_Table", "Barcelona_Paradise", "Cairo_Gallery", "Colombo_Arena", "Delhi_Lounge",
    "Dhaka_Arena", "Dubai_Skybar", "Goa_Beach_Resort", "House_Of_Champions", "Istanbul_Bazaar",
    "Karachi_Arena", "Lahore_Lounge", "Lobby", "London_Park", "Mumbai_Arena", "NewYork_Square",
    "Paris_Stage", "Riyadh_Centre", "SaoPaulo_Theatre", "Singapore_Plaza", "Tokyo_Palace",
    "Tournament_Table_30A", "Wornboard_Stage",
)
CLASSES = ("coin", "queen", "striker")


def _find(name: str) -> Path | None:
    for d in ASSET_DIRS:
        for suffix in ("-mcHD.png", "-mcXHD.png", ".png"):
            p = d / f"{name}{suffix}"
            if p.exists():
                return p
    return None


@lru_cache(maxsize=1024)
def load_sprite(name: str) -> np.ndarray:
    """BGRA float32 sprite, normalised to mcHD scale (mcXHD files are downscaled by 1/1.5)."""
    p = _find(name)
    if p is None:
        raise FileNotFoundError(name)
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, im.dtype)])
    if p.name.endswith("-mcXHD.png"):
        im = cv2.resize(im, None, fx=1 / 1.5, fy=1 / 1.5, interpolation=cv2.INTER_AREA)
    return im.astype(np.float32)


def _names(pattern: str) -> list[str]:
    rx = re.compile(pattern)
    out = set()
    for d in ASSET_DIRS:
        if not d.exists():
            continue
        for p in d.glob("*.png"):
            n = re.sub(r"(-mcX?HD)?\.png$", "", p.name)
            if rx.fullmatch(n):
                out.add(n)
    return sorted(out)


@lru_cache(maxsize=1)
def puck_skins() -> list[str]:
    """Single-coin sprites usable for the 18 team coins (queen sprites excluded)."""
    return [n for n in _names(r"Puck_.+_Base") if n not in ("Puck_Queen_Base",)]


@lru_cache(maxsize=1)
def queen_skins() -> list[str]:
    return ["Puck_Base_Red", "Puck_Queen_Base"]


@lru_cache(maxsize=1)
def striker_skins() -> list[str]:
    return _names(r"Striker_\d+_Base")


@lru_cache(maxsize=1)
def tables() -> list[str]:
    return [t for t in SQUARE_TABLES if _find(f"Table_{t}") is not None]


def _sprite_scale(spr: np.ndarray, target_diam_px: float) -> float:
    """Scale that makes a sprite's opaque disc `target_diam_px` wide (skins differ in padding)."""
    cols = np.where(spr[:, :, 3].max(0) > 128)[0]
    return target_diam_px / max(1, cols[-1] - cols[0] + 1)


def place(dst: np.ndarray, spr: np.ndarray, cx: float, cy: float, k: float,
          mode: str = "alpha", opacity: float = 1.0) -> None:
    """Draw BGRA sprite centred at (cx, cy) with scale k onto float BGR dst (in place)."""
    h, w = spr.shape[:2]
    out_w, out_h = int(np.ceil(w * k)) + 4, int(np.ceil(h * k)) + 4
    x0, y0 = int(np.floor(cx - out_w / 2)), int(np.floor(cy - out_h / 2))
    M = np.array([[k, 0, cx - k * w / 2 - x0], [0, k, cy - k * h / 2 - y0]], np.float32)
    wr = cv2.warpAffine(spr, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    # clip to dst
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dst.shape[1], x0 + out_w), min(dst.shape[0], y0 + out_h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = wr[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
    d = dst[dy0:dy1, dx0:dx1]
    a = s[:, :, 3:4] / 255.0 * opacity
    if mode == "add":
        d[:] = np.minimum(255.0, d + s[:, :, :3] * a)
    else:
        d[:] = d * (1 - a) + s[:, :, :3] * a


def hue_shift(spr: np.ndarray, deg: float, sat: float = 1.0, val: float = 1.0, warmth: float = 0.0) -> np.ndarray:
    """Rotate hue (degrees) and scale saturation, value, and warm/cool balance of a BGRA float sprite."""
    if deg == 0.0 and sat == 1.0 and val == 1.0 and warmth == 0.0:
        return spr
    hsv = cv2.cvtColor(np.clip(spr[:, :, :3], 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + deg / 2.0) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val, 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if warmth != 0.0:
        bgr[:, :, 0] = np.clip(bgr[:, :, 0] * (1.0 - warmth), 0, 255)
        bgr[:, :, 2] = np.clip(bgr[:, :, 2] * (1.0 + warmth), 0, 255)
    return np.dstack([bgr, spr[:, :, 3]])


def draw_glow(dst: np.ndarray, cx: float, cy: float, r_px: float, strength: float = 1.0) -> None:
    """Orange-yellow ring around the active striker (peak ~1.2 r, fades by ~1.5 r)."""
    R = int(r_px * 1.7) + 2
    x0, y0 = int(cx) - R, int(cy) - R
    yy, xx = np.mgrid[y0:y0 + 2 * R, x0:x0 + 2 * R]
    d = np.hypot(xx - cx, yy - cy) / r_px
    a = (np.exp(-((d - 1.18) / 0.16) ** 2) * 0.9 * strength)[..., None]
    col = np.array([40, 190, 255], np.float32)  # BGR orange-yellow
    ys, xs = slice(max(0, y0), min(dst.shape[0], y0 + 2 * R)), slice(max(0, x0), min(dst.shape[1], x0 + 2 * R))
    sub = (slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0))
    dst[ys, xs] = dst[ys, xs] * (1 - a[sub]) + col * a[sub]


def draw_pocket(dst: np.ndarray, cx: float, cy: float, r_px: float = POCKET_R_PX) -> None:
    R = int(r_px) + 3
    x0, y0 = int(cx) - R, int(cy) - R
    yy, xx = np.mgrid[y0:y0 + 2 * R, x0:x0 + 2 * R]
    r = np.hypot(xx - cx, yy - cy) * (40.0 / r_px)
    val = np.interp(r, np.arange(len(_POCKET_PROFILE)), _POCKET_PROFILE)
    a = np.clip(r_px - np.hypot(xx - cx, yy - cy) + 0.5, 0, 1)[..., None]
    ys, xs = slice(max(0, y0), min(dst.shape[0], y0 + 2 * R)), slice(max(0, x0), min(dst.shape[1], x0 + 2 * R))
    sub = (slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0))
    dst[ys, xs] = dst[ys, xs] * (1 - a[sub]) + val[sub][..., None] * a[sub]


@dataclass
class Piece:
    x: float  # game units, +y = screen up
    y: float
    cls: str  # "coin" | "queen" | "striker"
    skin: str
    team: int = -1  # 0 = ours, 1 = opponent, -1 = n/a (queen/striker)
    glow: bool = False  # active-striker glow ring
    hue: float = 0.0  # hue rotation in degrees (0 = original art), for unseen-skin variety
    sat: float = 1.0


@dataclass
class Scene:
    table: str = "Paris_Stage"
    table_hue: float = 0.0
    table_sat: float = 1.0
    table_val: float = 1.0
    table_warmth: float = 0.0
    pieces: list[Piece] = field(default_factory=list)
    background: np.ndarray | None = None  # BGR float32 SCREEN_H x SCREEN_W, drawn behind the table
    px_per_unit: float = PX_PER_UNIT
    centre: tuple[float, float] = BOARD_CENTRE
    pocket_r_px: float = POCKET_R_PX


def to_screen(scene: Scene, x: float, y: float) -> tuple[float, float]:
    return scene.centre[0] + scene.px_per_unit * x, scene.centre[1] - scene.px_per_unit * y


def render(scene: Scene) -> tuple[np.ndarray, list[dict]]:
    """Return (BGR uint8 image, labels). Labels: cx, cy, r (px), cls, team, skin."""
    s = scene.px_per_unit / PX_PER_UNIT
    img = (scene.background.astype(np.float32).copy() if scene.background is not None
           else np.full((SCREEN_H, SCREEN_W, 3), (30, 30, 110), np.float32))
    tab = hue_shift(load_sprite(f"Table_{scene.table}"), scene.table_hue, scene.table_sat,
                    scene.table_val, scene.table_warmth)
    place(img, tab, *scene.centre, TABLE_SCALE * s)
    for sx in (-1, 1):
        for sy in (-1, 1):
            draw_pocket(img, *to_screen(scene, sx * POCKET_POS, sy * POCKET_POS), scene.pocket_r_px * s)
    shadow, shine = load_sprite("Puck_Shadow"), load_sprite("Puck_Shines")
    # reference opaque width of the stock coin at PIECE_SCALE
    ref_w = 37 * PIECE_SCALE
    labels = []
    for p in sorted(scene.pieces, key=lambda q: q.cls == "striker"):  # striker on top
        u, v = to_screen(scene, p.x, p.y)
        r_units = STRIKER_R if p.cls == "striker" else PUCK_R
        diam = ref_w * s * r_units / PUCK_R
        spr = hue_shift(load_sprite(p.skin), p.hue, p.sat)
        k = _sprite_scale(spr, diam)
        if p.glow:
            draw_glow(img, u, v, r_units * scene.px_per_unit)
        place(img, shadow, u, v, PIECE_SCALE * s * r_units / PUCK_R)
        place(img, spr, u, v, k)
        if p.cls != "striker":
            place(img, shine, u, v, PIECE_SCALE * s, mode="add")
        labels.append({"cx": u, "cy": v, "r": r_units * scene.px_per_unit, "cls": p.cls,
                       "team": p.team, "skin": p.skin})
    return np.clip(img, 0, 255).astype(np.uint8), labels

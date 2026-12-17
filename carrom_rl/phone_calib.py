"""Automatic phone screen calibration (board rectangle + slider positions).

When a new phone connects, the bot reads the screen size, looks at one screenshot and finds the
Carrom board (the tan wooden square) and the striker slider (the golden bar). The result is stored
per device (ADB serial + screen size) in configs/phone_calibration.json and reused next time.
The old configs/android_calibration.json stays valid for the phone it was measured on (1080x2400).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np

from carrom_rl.config import AndroidLayout, BoardConfig, load_android_layout

PHONE_CONFIG = Path("configs/phone_calibration.json")


def phone_device_key(serial: str, w: int, h: int) -> str:
    return f"{str(serial).replace(':', '_')}_{int(w)}x{int(h)}"


def _read_file() -> dict:
    try:
        return json.loads(PHONE_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_phone_layout(serial: str, layout: AndroidLayout, key: str | None = None) -> None:
    key = key or phone_device_key(serial, layout.screen_w, layout.screen_h)
    raw = _read_file()
    devs = raw.get("devices", {}) if isinstance(raw, dict) else {}
    devs[key] = layout.to_dict()
    PHONE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    PHONE_CONFIG.write_text(json.dumps({"devices": devs}, indent=2), encoding="utf-8")


def load_saved_layout(serial: str, w: int, h: int) -> AndroidLayout | None:
    key = phone_device_key(serial, w, h)
    raw = _read_file()
    devs = raw.get("devices", {}) if isinstance(raw, dict) else {}
    if key in devs:
        d = dict(devs[key])
        d["screen_w"], d["screen_h"] = w, h
        return AndroidLayout.from_dict(d)
    return None


def get_screen_size(adb) -> tuple[int, int]:
    """Portrait (w, h) of the phone screen from `wm size` (falls back to a screenshot)."""
    import subprocess

    w = h = None
    try:
        out = subprocess.run(adb._base_cmd() + ["shell", "wm", "size"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in reversed(out.splitlines()):
            if "x" in line and line.strip().split()[-1].replace("x", "").isdigit():
                w, h = (int(v) for v in line.strip().split()[-1].split("x"))
                break
    except Exception:
        pass
    if not w or not h:
        img = adb.screencap()
        h, w = img.shape[:2]
    return min(w, h), max(w, h)


def _detect_board(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """(left, top, width, height) of the tan board in a game screenshot."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # tan wood: yellow-brown hue, moderate saturation, not dark (the red backdrop is redder and
    # more saturated, so it does not match)
    wood = ((hh >= 10) & (hh <= 32) & (ss >= 60) & (ss <= 200) & (vv >= 120)).astype(np.uint8) * 255
    k = max(5, int(round(0.02 * min(w, h))))
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cnts, _ = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 0.40 * w or bh < 0.25 * h:
            continue
        if not (0.75 <= bw / max(1.0, bh) <= 1.35):
            continue
        if abs((x + bw / 2.0) - w / 2.0) > 0.20 * w:
            continue
        area = bw * bh
        if best is None or area > best[0]:
            best = (area, x, y, bw, bh)
    if best is None:
        return None
    _, x, y, bw, bh = best
    # drop the corner brackets / shadow that stick out of the square: keep rows and columns that
    # are mostly wood across the candidate box
    sub = wood[y: y + bh, x: x + bw] > 0
    cols = np.where(sub.mean(axis=0) > 0.55)[0]
    rows = np.where(sub.mean(axis=1) > 0.55)[0]
    if len(cols) >= 10 and len(rows) >= 10:
        x0, x1 = x + int(cols.min()), x + int(cols.max())
        y0, y1 = y + int(rows.min()), y + int(rows.max())
        nw, nh = x1 - x0 + 1, y1 - y0 + 1
        if nw >= 0.40 * w and nh >= 0.25 * h and 0.75 <= nw / max(1.0, nh) <= 1.35:
            x, y, bw, bh = x0, y0, nw, nh
    return int(x), int(y), int(bw), int(bh)


def _find_slider(img: np.ndarray, y0: int, y1: int) -> dict | None:
    """Find the golden slider bar in rows [y0, y1): its y, x range and knob position (if visible)."""
    h, w = img.shape[:2]
    y0, y1 = max(0, int(y0)), min(h, int(y1))
    if y1 - y0 < 10:
        return None
    hsv = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gold = (hh >= 6) & (hh <= 32) & (ss >= 80) & (vv >= 90)
    gold[:, : int(0.08 * w)] = False
    gold[:, int(0.92 * w):] = False
    cnt = gold.sum(axis=1)
    rows = cnt > 0.25 * w
    bands: list[tuple[int, int]] = []
    start, gap = None, 0
    for i, r in enumerate(rows):
        if r:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > 6:
                bands.append((start, i - gap))
                start, gap = None, 0
    if start is not None:
        bands.append((start, len(rows) - 1 - gap))
    best = None
    for a, b in bands:
        if b - a + 1 < max(8, int(0.006 * h)):
            continue
        sub = gold[a: b + 1]
        rows_x = [np.where(r)[0] for r in sub]
        xs0 = [r.min() for r in rows_x if len(r)]
        xs1 = [r.max() for r in rows_x if len(r)]
        if not xs0:
            continue
        xa, xb = int(np.median(xs0)), int(np.median(xs1))
        width = xb - xa
        if not (0.30 * w <= width <= 0.90 * w):
            continue
        if abs((xa + xb) / 2.0 - w / 2.0) > 0.15 * w:
            continue
        if best is None or width > best["width"]:
            # knob: bright, low-saturation pixels in the bar
            bar = hsv[a: b + 1, xa: xb + 1]
            knob = (bar[:, :, 2] >= 185) & (bar[:, :, 1] <= 90)
            ky = kx = None
            if knob.sum() >= 30:
                ys, xs = np.where(knob)
                ky = float(y0 + a + np.median(ys))
                kx = float(xa + np.median(xs))
            cy = float(y0 + (a + b) / 2.0)
            best = {"width": width, "y": ky if ky is not None else cy,
                    "bar_y": cy, "knob_x": kx, "x0": xa, "x1": xb}
    return best


def detect_layout(frame: np.ndarray, cfg: BoardConfig | None = None) -> AndroidLayout | None:
    """Read board rectangle and slider positions from a game screenshot. None if not found."""
    cfg = cfg or BoardConfig()
    h, w = frame.shape[:2]
    board = _detect_board(frame)
    if board is None:
        return None
    bx, by, bw, bh = board
    bottom = _find_slider(frame, by + bh + 2, h * 0.97)
    # keep the top search well above the board so its wooden frame is not taken for the slider
    top = _find_slider(frame, 2, by - int(0.15 * bw))
    if bottom is None:
        return None
    slider_y = int(round(bottom["y"]))
    if top is not None:
        top_slider_y = int(round(top["y"]))
    else:
        # hidden while it is the bottom player's turn: estimate from the board (the old 1080x2400
        # phone had board_top 709, top_slider_y 342, board_width 1013 -> 0.362 x board_width above)
        top_slider_y = int(round(by - 0.362 * bw))
        if top_slider_y < 0:
            top_slider_y = int(round(0.1425 * h))
    # slider track follows the game's baseline range on the detected board
    bx0 = bx + cfg.baseline_x_min * bw
    bx1 = bx + cfg.baseline_x_max * bw
    span = (bx1 - bx0) / 0.94
    sx_min = int(round(bx0 - 0.03 * span))
    sx_max = int(round(bx1 + 0.03 * span))
    return AndroidLayout(screen_w=int(w), screen_h=int(h), board_left=bx, board_top=by,
                         board_width=bw, board_height=bh, slider_x_min=sx_min, slider_x_max=sx_max,
                         slider_y=slider_y, top_slider_y=top_slider_y)


def _scaled_legacy(w: int, h: int) -> AndroidLayout:
    base = load_android_layout()
    kx, ky = w / float(base.screen_w), h / float(base.screen_h)
    return AndroidLayout(screen_w=w, screen_h=h,
                         board_left=int(round(base.board_left * kx)),
                         board_top=int(round(base.board_top * ky)),
                         board_width=int(round(base.board_width * kx)),
                         board_height=int(round(base.board_height * ky)),
                         slider_x_min=int(round(base.slider_x_min * kx)),
                         slider_x_max=int(round(base.slider_x_max * kx)),
                         slider_y=int(round(base.slider_y * ky)),
                         top_slider_y=int(round(base.top_slider_y * ky)))


def load_phone_layout(adb, cfg: BoardConfig | None = None, wait_s: float = 15.0) -> AndroidLayout:
    """Layout for the connected phone: saved one, else the legacy 1080x2400 one, else auto-detect."""
    w, h = get_screen_size(adb)
    saved = load_saved_layout(adb.serial, w, h)
    if saved is not None:
        print(f"  layout: saved for {adb.serial} ({w}x{h})")
        return saved
    legacy = load_android_layout()
    if (legacy.screen_w, legacy.screen_h) == (w, h):
        print(f"  layout: configs/android_calibration.json ({w}x{h})")
        return legacy
    print(f"  layout: new phone {adb.serial} ({w}x{h}), finding the board on screen...", flush=True)
    t_end = time.time() + wait_s
    while True:
        try:
            frame = adb.screencap()
            lay = detect_layout(frame, cfg)
        except Exception as exc:
            lay = None
            print(f"  [calib] screenshot failed: {exc}", flush=True)
        if lay is not None:
            save_phone_layout(adb.serial, lay)
            print(f"  [calib] board ({lay.board_left},{lay.board_top}) {lay.board_width}x{lay.board_height}, "
                  f"sliders y={lay.slider_y}/{lay.top_slider_y}, x={lay.slider_x_min}..{lay.slider_x_max} -> saved",
                  flush=True)
            return lay
        if time.time() >= t_end:
            break
        time.sleep(1.0)
    lay = _scaled_legacy(w, h)
    print("  [calib] could not find the board (open a practice match for automatic setup). "
          "Using an approximate layout from the old phone.", flush=True)
    return lay

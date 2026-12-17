"""Emulator play mode (LDPlayer, practice / training match, both players = the bot).

Started by play.py when data/settings.json has "device_mode": "emulator" (or with --emulator).

Differences from phone mode:
  - board, whose turn, "everything stopped", shot results: read EXACTLY from game memory (Frida, read-only)
  - puck colours: one screenshot per turn, sampled at the exact memory positions
  - every shot is captured at every physics frame (real launch speed + angle, full trajectories)
    -> data/emu_captures/<id>.json, and the swipe-pull -> power mapping is learned from those
  - no scrcpy, no vision model, no clip recording
Use practice mode only: reading game memory in matches against real people is cheating.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from carrom_rl.android_bridge import AdbBridge, AdbTimeout
from carrom_rl.config import BoardConfig, RewardConfig, load_board_config
from carrom_rl.game_physics import TABLES, GamePhysicsWorld, engine_label
from carrom_rl.learner import DATA, MODELS, SHOTS, STATUS, VERSION, load_settings
from carrom_rl.memory_bridge import (EMU_CONFIG, LEGACY_DEVICE, GameMemory, emu_device_key, on_board,
                                     emulator_serial, ensure_frida_server, load_emu_config,
                                     save_emu_config)
from carrom_rl.planner import Board, ShotPlanner, lookahead_kwargs
from carrom_rl.physics import PieceType
from carrom_rl.state_encoder import compute_vision_reward, decode_action

CAPTURES = DATA / "emu_captures"
LAUNCHES = DATA / "emu_launches.jsonl"
GS = 74.0                    # game units per board width
BASELINE_Y = 25.35           # game units
BASELINE_HALF = 19.9            # slider reach measured on LDPlayer: -19.95 .. +20.2 (game allows 20.25)
FRAME_DT = 0.0112            # game seconds per physics frame
SLIDE_PER_FRAME = 196.0 * FRAME_DT
COIN_R = 1.91                # coin radius in game units

# screen layout measured on LDPlayer 900x1600 (scaled for other sizes with the same aspect)
REF = {"w": 900, "h": 1600, "scale": 760.0 / 66.2, "cx": 450.0, "cy": 783.0,
       "bottom_slider_y": 1380.0, "top_slider_y": 215.0, "hud_left": (100.0, 231.0), "hud_right": (800.0, 231.0)}


def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def emu_board_config(cfg: BoardConfig, table: str) -> BoardConfig:
    """Planner geometry = the game's exact geometry (canonical units)."""
    t = TABLES[table]
    return replace(cfg,
                   coin_radius=1.91 / GS, striker_radius=2.55 / GS,
                   pocket_inset=0.5 - t.pocket_xy / GS, pocket_radius=t.logical_radius / GS,
                   baseline_x_min=0.5 - BASELINE_HALF / GS, baseline_x_max=0.5 + BASELINE_HALF / GS,
                   baseline_y=0.5 - BASELINE_Y / GS, angle_bias_rad=0.0,
                   # emulator execution is far tighter than the phone's (36 shots: aim ~0.1 deg rms after the
                   # touch-offset fix, power ~0.012 rms); ~2x margin so plans stay robust
                   exec_noise_pos=0.004, exec_noise_angle=0.004, exec_noise_power=0.02)


class Screen:
    """game units <-> LDPlayer pixels."""

    def __init__(self, w: int, h: int, x_sign: float) -> None:
        k = w / REF["w"]
        if abs(h / w - REF["h"] / REF["w"]) > 0.02:
            print(f"  [warn] screen {w}x{h} has a different shape than the measured 900x1600 layout")
        self.k = k
        self.S = REF["scale"] * k
        self.cx, self.cy = REF["cx"] * k, REF["cy"] * k
        self.slider_y = {0: REF["bottom_slider_y"] * k, 1: REF["top_slider_y"] * k}
        self.hud = {"left": (REF["hud_left"][0] * k, REF["hud_left"][1] * k),
                    "right": (REF["hud_right"][0] * k, REF["hud_right"][1] * k)}
        self.x_sign = x_sign
        self.w, self.h = w, h

    def px(self, x: float, y: float) -> tuple[float, float]:
        return self.cx + self.x_sign * self.S * x, self.cy - self.S * y


def classify_color(img: np.ndarray, px: float, py: float, r: int = 5) -> str:
    """Old brightness rule (red / white / black). Used only as a fallback when the HUD icons are unreadable."""
    h, w = img.shape[:2]
    x0, x1 = max(0, int(px) - r), min(w, int(px) + r + 1)
    y0, y1 = max(0, int(py) - r), min(h, int(py) + r + 1)
    b, g, rr = img[y0:y1, x0:x1].reshape(-1, 3).astype(float).mean(0)
    if rr > 150 and g < 100 and b < 100:
        return "red"
    return "white" if (b + g + rr) / 3.0 > 140 else "black"


def lab_color(img: np.ndarray, px: float, py: float, r: float = 10.0) -> np.ndarray | None:
    """Median CIE-Lab colour of the pixels inside radius r around (px, py). None if off screen."""
    h, w = img.shape[:2]
    x0, x1 = max(0, int(px - r)), min(w, int(px + r) + 1)
    y0, y1 = max(0, int(py - r)), min(h, int(py + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - px) ** 2 + (yy - py) ** 2 <= r * r
    px_ = img[y0:y1, x0:x1][inside]
    if len(px_) == 0:
        return None
    lab = cv2.cvtColor(px_.astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float64)
    return np.median(lab, axis=0)

class EmuBot:
    def __init__(self, args) -> None:
        self.args = args
        self.settings = load_settings()
        self.bot_side = int(self.settings.get("bot_side", 0))
        self.both_sides = bool(self.settings.get("both_sides", True)) and not getattr(args, "single_side", False)
        self.rotate_board = bool(self.settings.get("rotate_board", False))
        serial = args.device or emulator_serial()
        if serial is None:
            raise SystemExit("No emulator in 'adb devices'. Start LDPlayer (ADB debugging on) and open Carrom Pool.")
        self.adb = AdbBridge(serial=serial)
        print(f"  emulator: {serial}")
        print(f"  {ensure_frida_server(serial, self.adb.adb_path)}")
        self.gm = GameMemory(device_id=serial)
        self.gm.flip = self.rotate_board
        print(f"  memory: attached to the game (pid {self.gm.pid})")
        size = subprocess.run(self.adb._base_cmd() + ["shell", "wm", "size"], capture_output=True, text=True).stdout
        w, h = (int(v) for v in size.strip().split()[-1].split("x"))
        w, h = min(w, h), max(w, h)          # the game runs in portrait
        self.device_key = emu_device_key(serial, w, h)
        self.ecfg = load_emu_config(self.device_key)
        self.gm.x_sign = -1.0 if float(self.ecfg.get("x_sign", 1.0)) < 0 else 1.0
        self.screen = Screen(w, h, float(self.ecfg.get("x_sign", 0.0)) or 1.0)
        self.calibrated = "x_sign" in self.ecfg and "knob_k" in self.ecfg
        self.table = self.ecfg.get("table", "delhi_lounge")
        os.environ["CARROM_GAME_TABLE"] = self.table       # planner workers inherit this
        self.reward_cfg = RewardConfig()
        self.cfg = emu_board_config(load_board_config(), self.table)
        self.net = None
        self.version = None
        self.mtime = None
        self._reload(first=True)
        self.planner = ShotPlanner(self.cfg, workers=4, net=self.net, **lookahead_kwargs(self.settings))
        print(f"  physics: {engine_label()}")
        print(f"  models: {'ShotNet' if self.net is not None else 'no ShotNet'} (v{self.version})")

    # ------------------------------------------------------------------ models
    def _reload(self, first: bool = False) -> bool:
        m = VERSION.stat().st_mtime if VERSION.exists() else 0.0
        if not first and m == self.mtime:
            return False
        self.mtime = m
        self.cfg = emu_board_config(load_board_config(), self.table)
        net_path = MODELS / "shotnet.npz"
        if net_path.exists():
            from carrom_rl.shotnet import NumpyShotNet
            self.net = NumpyShotNet(net_path, self.cfg)
        v = json.loads(VERSION.read_text(encoding="utf-8")) if VERSION.exists() else {}
        self.version = v.get("version", 0)
        if not first:
            self.planner.set_models(self.cfg, self.net)
            print(f"  [Models] Loaded v{self.version}", flush=True)
        return True

    # ------------------------------------------------------------------ turn state
    @staticmethod
    def active_side(s: dict) -> tuple[int | None, object]:
        """(0 = bottom / 1 = top, active striker) when a striker sits still on a baseline."""
        for d in s["strikers"]:
            if abs(abs(d.y) - BASELINE_Y) < 0.05 and not d.moving:
                return (0 if d.y < 0 else 1), d
        return None, None

    def wait_turn(self, timeout_s: float = 30.0):
        t_end = time.time() + timeout_s
        stable_since, last_key = None, None
        last_rescan = time.time()
        while time.time() < t_end:
            if time.time() - last_rescan > 4.0 and stable_since is None:
                # no turn for a while: maybe we're reading a finished match's table -> rescan for the live one
                self.select_live_tl()
                last_rescan = time.time()
            s = self.gm.state()
            if s is None:
                time.sleep(0.3)
                continue
            side, st = self.active_side(s)
            if side is not None and self.gm.is_settled(s):
                key = (side, round(st.x, 3), tuple(sorted((d.id, round(d.x, 2), round(d.y, 2)) for d in s["pucks"])))
                if key != last_key:
                    stable_since, last_key = time.time(), key
                elif time.time() - stable_since > 0.5:
                    return s, side, st
            else:
                stable_since, last_key = None, None
            time.sleep(0.05)
        return None

    # ------------------------------------------------------------------ colours
    def read_colors(self, s: dict) -> tuple[dict, dict]:
        """Class of each puck: 'side0' / 'side1' (same colour as the left / right HUD coin icon) or 'red' (queen).

        Skin-agnostic: every puck's colour is compared with the two HUD coin icons (practice HUD:
        left icon = bottom player, right icon = top player), so any coin colours work.
        """
        img = self.adb.screencap()
        self._last_color_img = img
        k = self.screen.k
        ref = {0: lab_color(img, *self.screen.hud["left"], r=7.0 * k),
               1: lab_color(img, *self.screen.hud["right"], r=7.0 * k)}
        if ref[0] is not None and ref[1] is not None:
            ref_dist = float(np.linalg.norm(ref[0] - ref[1]))
        else:
            ref_dist = 0.0
        clustered = self._cluster_colors(img, s, ref if ref_dist >= 20.0 else None)
        if clustered is not None:
            return clustered
        if ref_dist >= 20.0:
            side_color = {0: "side0", 1: "side1"}
            r_puck = 0.6 * COIN_R * self.screen.S
            max_d = max(45.0, 0.30 * ref_dist)      # farther than this from both icons = queen
            cols = {}
            for d in s["pucks"]:
                col = lab_color(img, *self.screen.px(d.x, d.y), r=r_puck)
                if col is None:
                    cols[d.id] = "side0"
                    continue
                d0 = float(np.linalg.norm(col - ref[0]))
                d1 = float(np.linalg.norm(col - ref[1]))
                if min(d0, d1) > max_d:
                    cols[d.id] = "red"
                else:
                    cols[d.id] = "side0" if d0 <= d1 else "side1"
            return cols, side_color
        # HUD icons unreadable or same colour: old red / white / black rule
        cols = {d.id: classify_color(img, *self.screen.px(d.x, d.y)) for d in s["pucks"]}
        hud = {k: classify_color(img, *v, r=7) for k, v in self.screen.hud.items()}
        side_color = {0: hud["left"], 1: hud["right"]}
        if side_color[0] == side_color[1] or "red" in side_color.values():
            side_color = {0: "black", 1: "white"}
        return cols, side_color

    def _save_vision_sample(self, s: dict, cols: dict, side: int) -> None:
        """Save the turn-start screenshot + exact memory labels (data/vision_real/) for vision v2 testing.

        Labels are screen pixels; team 'side0' = bottom player = left HUD icon. Never raises.
        """
        try:
            img = getattr(self, "_last_color_img", None)
            if img is None or sum(1 for c in cols.values() if c == "red") > 1:
                return
            out = DATA / "vision_real"
            out.mkdir(parents=True, exist_ok=True)
            if len(list(out.glob("*.jpg"))) >= 400:
                return
            pieces = []
            for d in s["pucks"]:
                c = cols.get(d.id, "side0")
                u, v = self.screen.px(d.x, d.y)
                pieces.append({"cx": u, "cy": v, "r": COIN_R * self.screen.S,
                               "cls": "queen" if c == "red" else "coin",
                               "team": -1 if c == "red" else (0 if c == "side0" else 1)})
            for d in s["strikers"]:
                if abs(d.y) < 40 and on_board(d.x, d.y):
                    u, v = self.screen.px(d.x, d.y)
                    pieces.append({"cx": u, "cy": v, "r": 2.55 * self.screen.S, "cls": "striker", "team": -1})
            name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            cv2.imwrite(str(out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            rec = {"img": f"{name}.jpg", "side": side, "screen": [self.screen.w, self.screen.h],
                   "px_per_unit": self.screen.S, "centre": [self.screen.cx, self.screen.cy],
                   "x_sign": self.screen.x_sign, "flip": bool(getattr(self.gm, "flip", False)),
                   "hud": self.screen.hud, "pieces": pieces}
            (out / f"{name}.json").write_text(json.dumps(rec))
        except Exception as e:  # never disturb play
            print(f"  [vision sample not saved: {e}]", flush=True)

    def _cluster_colors(self, img: np.ndarray, s: dict, ref: dict | None) -> tuple[dict, dict] | None:
        """Skin-agnostic colours: queen = the clearly reddest puck, the rest split into two colour groups
        (2-means in Lab); the HUD icons only decide which group belongs to which side (fallback: darker
        group = bottom). Patterned coins (e.g. dotted whites) no longer read as 'red'. None if unsure."""
        r_puck = 0.6 * COIN_R * self.screen.S
        labs = {}
        for d in s["pucks"]:
            c = lab_color(img, *self.screen.px(d.x, d.y), r=r_puck)
            if c is not None:
                labs[d.id] = c
        if len(labs) < 2:
            return None
        cols: dict = {}
        # queen: OpenCV Lab a* is offset by 128; a red queen sits far above every black/white/blue coin
        by_a = sorted(labs, key=lambda i: labs[i][1], reverse=True)
        a_top = labs[by_a[0]][1]
        a_next = labs[by_a[1]][1] if len(by_a) > 1 else 128.0
        if a_top - 128.0 > 25.0 and a_top - a_next > 15.0:
            cols[by_a[0]] = "red"
        rest = [i for i in labs if i not in cols]
        if not rest:
            return cols, {0: "side0", 1: "side1"}
        X = np.array([labs[i] for i in rest])
        c0, c1 = X[np.argmin(X[:, 0])].copy(), X[np.argmax(X[:, 0])].copy()   # darkest / lightest seeds
        if np.linalg.norm(c1 - c0) < 25.0:
            lab_of = np.zeros(len(rest), dtype=int)       # one colour left on the board
        else:
            for _ in range(10):
                lab_of = (np.linalg.norm(X - c1, axis=1) < np.linalg.norm(X - c0, axis=1)).astype(int)
                if lab_of.min() == lab_of.max():
                    break
                c0, c1 = X[lab_of == 0].mean(0), X[lab_of == 1].mean(0)
        if (lab_of == 0).sum() > 9 or (lab_of == 1).sum() > 9:
            return None                                   # more than 9 of one colour: something's off
        centres = {0: c0, 1: c1}
        if ref is not None:
            same = np.linalg.norm(c0 - ref[0]) + np.linalg.norm(c1 - ref[1])
            swap = np.linalg.norm(c0 - ref[1]) + np.linalg.norm(c1 - ref[0])
            grp_side = {0: 0, 1: 1} if same <= swap else {0: 1, 1: 0}
            if lab_of.min() == lab_of.max():              # single group: nearest icon decides
                g = int(lab_of[0])
                d0, d1 = np.linalg.norm(centres[g] - ref[0]), np.linalg.norm(centres[g] - ref[1])
                grp_side = {g: 0 if d0 <= d1 else 1}
        else:
            grp_side = {0: 0, 1: 1}                       # darker group = bottom (black), as before
        for i, g in zip(rest, lab_of):
            cols[i] = f"side{grp_side.get(int(g), 0)}"
        for d in s["pucks"]:                              # off-screen samples
            cols.setdefault(d.id, "side0")
        return cols, {0: "side0", 1: "side1"}

    # ------------------------------------------------------------------ coordinates (player frame)
    def to_player(self, side: int, x: float, y: float) -> tuple[float, float]:
        cx, cy = self.screen.x_sign * x / GS + 0.5, y / GS + 0.5
        return (cx, cy) if side == 0 else (1.0 - cx, 1.0 - cy)

    def from_player_dir(self, side: int, angle: float) -> tuple[float, float]:
        """player-frame angle -> unit direction in game units."""
        cx, cy = math.cos(angle), math.sin(angle)
        if side == 1:
            cx, cy = -cx, -cy
        return self.screen.x_sign * cx, cy

    # ------------------------------------------------------------------ slider
    def knob_px(self, side: int, x_game: float) -> tuple[float, float]:
        k = float(self.ecfg.get("knob_k", self.screen.x_sign * 12.3 * self.screen.k))
        return self.screen.cx + k * x_game, self.screen.slider_y[side]

    def calibrate_slider(self, side: int, st) -> None:
        """Move the knob right by 120 px and see where the striker goes (memory): gives x_sign and px/unit."""
        x0 = st.x
        kx, ky = self.knob_px(side, x0) if "knob_k" in self.ecfg else (self.screen.cx, self.screen.slider_y[side])
        dx = 120.0 * self.screen.k
        self.adb.swipe(kx, ky, kx + dx, ky, duration_ms=160, hold_ms=60)
        time.sleep(0.4)
        s = self.gm.state()
        _, st1 = self.active_side(s) if s else (None, None)
        if st1 is None or abs(st1.x - x0) < 0.5:
            print("  [calib] the slider did not move the striker; check the screen layout", flush=True)
            return
        k = dx / (st1.x - x0)
        # slider scale = the board's own screen scale (the knob sits under the striker)
        self.ecfg.update({"x_sign": 1.0 if k > 0 else -1.0, "knob_k": k, "table": self.table,
                          "slider_px_per_unit": float(self.screen.S), "device": self.device_key})
        save_emu_config(self.ecfg, self.device_key)
        self.gm.x_sign = self.ecfg["x_sign"]
        self.screen.x_sign = self.ecfg["x_sign"]
        self.calibrated = True
        print(f"  [calib] slider: {k:+.2f} px per game unit -> game +x points {'right' if k > 0 else 'left'} on screen", flush=True)

    def move_striker(self, side: int, target_x: float, tries: int = 4, tol: float = 0.06) -> float | None:
        """Closed-loop slider move using the striker x read from memory.

        Measured live (2026-12-15): the striker moves exactly 1.25x the old knob_k mapping, i.e. 11.48 px
        per game unit = the board's own screen scale (the knob sits under the striker); drags under ~10 px
        are ignored entirely; nothing is lost on longer drags. Positions snap to a 0.087-unit grid (the game
        reads touches at 720x1280). Small corrections therefore go 20 px away first and come back in the
        same touch. Drag steps are kept <= 20 px each (fewer, longer steps made swipes land short)."""
        target_x = float(np.clip(target_x, -BASELINE_HALF, BASELINE_HALF))
        ppu = float(self.ecfg.get("slider_px_per_unit", self.screen.S)) * self.screen.x_sign
        y1 = self.screen.slider_y[side]
        st = None
        stuck = 0
        for _ in range(tries):
            s = self.gm.state()
            _, st = self.active_side(s) if s else (None, None)
            if st is None:
                return None
            if abs(st.x - target_x) < tol:
                break
            x1 = self.screen.cx + ppu * st.x
            d = (target_x - st.x) * ppu
            if abs(d) >= 14.0:
                legs = [x1 + d]
            else:                                          # too short to register: out 20 px and back
                away = x1 - math.copysign(20.0, d)
                legs = [away, x1 + d]
            pts, cur = [(x1, y1)], x1
            for tgt in legs:
                n = max(3, int(math.ceil(abs(tgt - cur) / 20.0)))
                pts += [(cur + (tgt - cur) * (i / n), y1) for i in range(1, n + 1)]
                cur = tgt
            self.adb.drag_path(pts, step_s=0.02, hold_ms=150)
            st2, last, same = None, None, 0
            for _ in range(40):                            # wait until the striker stops sliding
                time.sleep(0.04)
                s2 = self.gm.state()
                _, st2 = self.active_side(s2) if s2 else (None, None)
                if st2 is None:
                    continue
                same = same + 1 if last is not None and abs(st2.x - last) < 1e-4 else 0
                last = st2.x
                if same >= 3:
                    break
            if st2 is None:
                return None
            stuck = stuck + 1 if abs(st2.x - st.x) < 0.02 else 0
            st = st2
            if stuck >= 2:                                 # at the slider's end stop
                break
        if st is not None and abs(st.x - target_x) >= tol:
            print(f"  [Slider] striker {st.x - target_x:+.2f} units off target", flush=True)
        return None if st is None else st.x

    # ------------------------------------------------------------------ power
    def pull_for_power(self, p: float) -> float:
        """Swipe pull (px) for game power p in [0, 1]; learned from measured launches (linear fit)."""
        fit = self.ecfg.get("pull_fit")
        bw = GS * self.screen.S
        if fit:
            a, b = fit
            return float(np.clip((p - a) / b, 0.03 * bw, 0.40 * bw))
        return (0.085 + 0.155 * p) * bw      # first guess (phone mapping, p ~ power)

    def refit_pull(self) -> None:
        if not LAUNCHES.exists():
            return
        rows = [json.loads(l) for l in LAUNCHES.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("launch_ok", True) and 0.02 < r["p"] < 0.98
                and r.get("device", LEGACY_DEVICE) == self.device_key]
        if len(rows) < 5:
            return
        X = np.array([r["pull_px"] for r in rows])
        P = np.array([r["p"] for r in rows])
        if X.std() < 10:
            return
        b, a = np.polyfit(X, P, 1)
        if b <= 0:
            return
        resid = P - (a + b * X)
        self.ecfg["pull_fit"] = [float(a), float(b)]
        self.ecfg["pull_fit_rms"] = float(np.sqrt(np.mean(resid ** 2)))
        self.ecfg["pull_fit_n"] = len(rows)
        save_emu_config(self.ecfg, self.device_key)

    def refit_aim(self) -> None:
        """Fit a constant screen-space touch offset o (px): the game launches along (S - E) - o, where S/E
        are the swipe start/end we sent. A plain angle bias can't model this (its sign flips between the
        bottom and top player and with the shot direction); the offset fit cut aim error 0.75 -> 0.1 deg rms.
        Uses only the perpendicular component (the along-shot part is absorbed by the pull->power fit)."""
        rows = [json.loads(l) for l in LAUNCHES.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if "swipe_vec" in r and "meas_dir" in r and r.get("launch_ok", True)
                and r.get("device", LEGACY_DEVICE) == self.device_key][-40:]
        if len(rows) < 6:
            return
        A, y = [], []
        for r in rows:
            (vx, vy), (mx, my) = r["swipe_vec"], r["meas_dir"]
            A.append([my, -mx])
            y.append(my * vx - mx * vy)
        A, y = np.asarray(A), np.asarray(y)
        if np.linalg.matrix_rank(A) < 2:
            return
        o, *_ = np.linalg.lstsq(A, y, rcond=None)
        if not np.all(np.abs(o) < 15.0):               # nonsense fit -> keep the old one
            return
        self.ecfg["touch_offset"] = [float(o[0]), float(o[1])]
        self.ecfg["touch_offset_n"] = len(rows)
        self.ecfg.pop("aim_bias", None)
        save_emu_config(self.ecfg, self.device_key)

    # ------------------------------------------------------------------ one shot
    def shoot(self, side: int, act) -> dict | None:
        b_pos, angle, power = act
        target_x_canon = self.cfg.baseline_x_from_pos(b_pos)          # player frame
        cx = target_x_canon if side == 0 else 1.0 - target_x_canon
        target_x = self.screen.x_sign * (cx - 0.5) * GS
        actual_x = self.move_striker(side, target_x)
        if actual_x is None:
            return None
        if abs(actual_x - target_x) > 0.5:
            print(f"  [Skip] striker off target ({actual_x - target_x:+.2f}); resyncing table", flush=True)
            self.select_live_tl()
            return None
        s = self.gm.state()
        now_side, st = self.active_side(s) if s else (None, None)
        if st is None or now_side != side:
            print(f"  [Skip] the turn changed before the swipe (turn timer?) -> re-planning", flush=True)
            return None
        ox, oy = self.ecfg.get("touch_offset", [0.0, 0.0])           # learned touch offset (see refit_aim)
        gx, gy = self.from_player_dir(side, angle)
        p_target = float(np.clip(power * 0.954 - 0.011, 0.0, 0.98))   # planner power -> game power
        pull = self.pull_for_power(p_target)
        sx, sy = self.screen.px(st.x, st.y)
        dx, dy = self.screen.x_sign * gx, -gy                       # screen direction of the shot
        ex, ey = sx - dx * pull, sy - dy * pull
        if not (5 <= ex <= self.screen.w - 5 and 5 <= ey <= self.screen.h - 5):
            sc = 1.0
            if ex < 5: sc = min(sc, (sx - 5) / (sx - ex))
            if ex > self.screen.w - 5: sc = min(sc, (self.screen.w - 5 - sx) / (ex - sx))
            if ey < 5: sc = min(sc, (sy - 5) / (sy - ey))
            if ey > self.screen.h - 5: sc = min(sc, (self.screen.h - 5 - sy) / (ey - sy))
            pull *= sc
            ex, ey = sx - dx * pull, sy - dy * pull
        ex, ey = ex - ox, ey - oy                                   # so that (S - E) - o points along the shot
        self.gm.start_capture(max_ms=15000)
        try:
            self.adb.swipe(sx, sy, ex, ey, duration_ms=220, hold_ms=65)
        except AdbTimeout as exc:
            print(f"  [Exec] {exc}", flush=True)
        cap = self.gm.wait_capture(timeout_s=16.0)
        return {"striker_x_game": st.x, "striker_target": target_x, "pull_px": pull, "p_target": p_target, "capture": cap,
                "aim_bias_used": 0.0, "touch_offset": [float(ox), float(oy)],
                "swipe": [sx, sy, ex, ey]}

    def should_play_side(self, side: int) -> bool:
        return self.both_sides or side == self.bot_side

    # ------------------------------------------------------------------ board orientation (per match)
    def _slider_lit(self, img: np.ndarray) -> float:
        """Brightness of the bottom slider bar minus the top one (the active player's bar is lit, ~+40)."""
        h, w = img.shape[:2]
        x0, x1 = int(w * 0.33), int(w * 0.67)
        b = {}
        for i, sy in self.screen.slider_y.items():
            y0, y1 = max(0, int(sy) - 10), min(h, int(sy) + 11)
            b[i] = float(img[y0:y1, x0:x1].mean())
        return b[0] - b[1]

    def _score_tl_on_screen(self, cand: dict, img: np.ndarray) -> float:
        """Score how well a candidate TableLogic matches the live screenshot."""
        h, w = img.shape[:2]
        score = 0.0
        for d in cand.get("pucks", []):
            px, py = self.screen.px(d.x, d.y)
            x0, x1 = max(0, int(px) - 4), min(w, int(px) + 5)
            y0, y1 = max(0, int(py) - 4), min(h, int(py) + 5)
            if x1 <= x0 or y1 <= y0:
                continue
            b, g, r = img[y0:y1, x0:x1].reshape(-1, 3).astype(float).mean(0)
            # empty tan board wood has (r - b) ~ 104 and g ~ 186; any puck has (r - b < 65) or (g < 120)
            score += 1.0 if ((r - b < 65.0) or (g < 120.0)) else -1.0
        side, _ = self.active_side(cand)
        if side is not None:
            diff = self._slider_lit(img) * (1.0 if side == 0 else -1.0)
            if diff > 15.0:
                score += 5.0
            elif diff < -15.0:
                score -= 5.0
        score += 0.25 * float(cand.get("score", 0))
        return score

    def select_live_tl(self, img: np.ndarray | None = None) -> bool:
        """When multiple TableLogics exist in memory, pick the one matching the live screen."""
        try:
            cands = self.gm.candidates()
        except Exception:
            try:
                self.gm.init()
            except Exception:
                pass
            return False
        if not cands:
            return False
        if len(cands) == 1:
            return bool(self.gm.use_tl(cands[0]["tl"]))
        if img is None:
            try:
                img = self.adb.screencap()
            except Exception:
                best = max(cands, key=lambda c: c.get("score", 0))
                return bool(self.gm.use_tl(best["tl"]))
        best = max(cands, key=lambda c: self._score_tl_on_screen(c, img))
        return bool(self.gm.use_tl(best["tl"]))

    def _wait_while_side(self, side: int, poll_s: float = 0.25) -> None:
        """Wait quietly while the human's striker stays on their baseline."""
        last_rescan = time.time()
        while True:
            if time.time() - last_rescan > 4.0:
                self.select_live_tl()
                last_rescan = time.time()
            s = self.gm.state()
            if s is None:
                return
            cur_side, _ = self.active_side(s)
            if cur_side != side:
                return
            time.sleep(poll_s)

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        must_cover = {0: False, 1: False}
        shot_num = 0
        recent: list[dict] = []
        waiting_human = False
        if self.both_sides:
            mode_desc = "both sides"
        elif self.bot_side == 0:
            mode_desc = "bottom side only — top is human"
        else:
            mode_desc = "top side only — bottom is human"
        print(f"=== Playing on the emulator ({mode_desc}, rotate_board={self.rotate_board}). Ctrl+C to stop. ===")
        self.select_live_tl()
        while True:
            self._reload()
            got = self.wait_turn()
            if got is None:
                waiting_human = False
                print("[Waiting] no turn ready (is a practice match running?)", flush=True)
                continue
            s, side, st = got
            if not self.should_play_side(side):
                must_cover[self.bot_side] = False
                if not waiting_human:
                    human_side = "top" if side == 1 else "bottom"
                    print(f"[Human turn] waiting for {human_side} player to shoot...", flush=True)
                    waiting_human = True
                self._wait_while_side(side)
                continue
            waiting_human = False
            if not self.calibrated:
                self.calibrate_slider(side, st)
                got = self.wait_turn()
                if got is None:
                    continue
                s, side, st = got
            cols, side_color = self.read_colors(s)
            self._save_vision_sample(s, cols, side)
            if sum(1 for c in cols.values() if c == "red") > 1:
                print("[Waiting] board obscured by overlay/popup -> waiting...", flush=True)
                time.sleep(0.8)
                continue
            own_c = side_color[side]
            pre = {d.id: (self.to_player(side, d.x, d.y), cols[d.id]) for d in s["pucks"]}
            own = [p for p, c in pre.values() if c == own_c]
            opp = [p for p, c in pre.values() if c not in (own_c, "red")]
            queen = next((p for p, c in pre.values() if c == "red"), None)
            board = Board(own=own, opp=opp, queen=queen, must_cover=must_cover[side])
            if not board.own and board.queen is None:
                print(f"[Waiting] no own coins left for side {side}", flush=True)
                time.sleep(1.0)
                self.select_live_tl()
                continue
            plan = self.planner.plan(board)
            act = decode_action(plan.action, self.cfg)
            shot_num += 1
            print(f"[Shot {shot_num} | {'bottom' if side == 0 else 'top'}] own={len(own)} opp={len(opp)} "
                  f"queen={queen is not None}{' cover!' if board.must_cover else ''} -> {plan.shot_type} "
                  f"(expects {plan.expected_pocketed:.2f} pots, {plan.seconds:.1f}s)", flush=True)
            ex = self.shoot(side, act)
            if ex is None:
                print("  [Skip] striker not ready", flush=True)
                continue
            cap = ex["capture"]
            if not cap or not cap.get("started") or not cap.get("launch"):
                print("  [Skip] the swipe did not fire a shot; retrying", flush=True)
                continue
            L = cap["launch"]
            v1 = math.hypot(L["vx"], L["vy"])
            y_start = -BASELINE_Y if side == 0 else BASELINE_Y
            d_run = math.hypot(L["x"] - ex["striker_x_game"], L["y"] - y_start)
            # the first frame we saw may be 1-3 frames after the launch: each game frame the striker moves
            # v*dt and then loses 2.195 (slide). Pick the frame count k that explains the distance run.
            best = None
            for k in range(0, 6):                      # k = 0: we caught the launch frame itself
                v0k = v1 + SLIDE_PER_FRAME * k
                d_k = FRAME_DT * (k * v0k - SLIDE_PER_FRAME * k * (k - 1) / 2.0)
                if best is None or abs(d_k - d_run) < best[0]:
                    best = (abs(d_k - d_run), v0k)
            v0 = best[1]
            # If the striker hit a coin before our first captured frame, L is the bounce, not the launch:
            # the distance run no longer fits a free slide, or the run direction disagrees with the velocity.
            # Such shots must not feed the power/aim fits (two of them dragged the touch offset to (4,-7) px).
            run_ang = math.atan2(L["y"] - y_start, L["x"] - ex["striker_x_game"])
            dang = abs(((run_ang - math.atan2(L["vy"], L["vx"]) + math.pi) % (2 * math.pi)) - math.pi)
            launch_ok = bool(d_run < 0.3 or (best[0] < 0.25 and dang < math.radians(3.0)))
            p_meas = (v0 - 20.0) / 215.0
            ang_game = math.atan2(L["vy"], L["vx"])
            pdx, pdy = self.screen.x_sign * math.cos(ang_game), math.sin(ang_game)
            if side == 1:
                pdx, pdy = -pdx, -pdy
            launch_angle_player = math.atan2(pdy, pdx)
            aim_err = ((launch_angle_player - act[1] + math.pi) % (2 * math.pi)) - math.pi
            _append_jsonl(LAUNCHES, {"t": time.time(), "device": self.device_key,
                                     "pull_px": ex["pull_px"], "p_target": ex["p_target"],
                                     "p": p_meas, "v0": v0, "k": self.screen.k,
                                     "aim_err": aim_err, "side": side, "launch_ok": launch_ok,
                                     "swipe_vec": [ex["swipe"][0] - ex["swipe"][2], ex["swipe"][1] - ex["swipe"][3]],
                                     "meas_dir": [self.screen.x_sign * math.cos(ang_game), -math.sin(ang_game)]})
            if launch_ok:
                self.refit_pull()
                self.refit_aim()
            else:
                print("  [Launch] striker hit a coin before the first captured frame -> not used for calibration",
                      flush=True)

            post = self.gm.wait_settled(timeout_s=15.0)
            got2 = self.wait_turn(timeout_s=12.0)
            if got2 is not None:
                post, side2, _ = got2
            else:
                side2 = None
            if post is None:
                print("  [warn] could not read the board after the shot", flush=True)
                continue
            post_ids = {d.id for d in post["pucks"]}
            new_ids = [d for d in post["pucks"] if d.id not in pre]
            post_cols = dict(cols)
            if new_ids:
                pc, _ = self.read_colors(post)
                post_cols.update(pc)
            post_own = [self.to_player(side, d.x, d.y) for d in post["pucks"] if post_cols.get(d.id) == own_c]
            post_q = next((self.to_player(side, d.x, d.y) for d in post["pucks"] if post_cols.get(d.id) == "red"), None)
            foul = self._striker_pocketed(cap)
            turn_switched = side2 is not None and side2 != side
            reward, info = compute_vision_reward(self.cfg, pre_pucks=board.own, post_pucks=post_own,
                                                 pre_queen=board.queen, post_queen=post_q,
                                                 must_cover_before=board.must_cover, striker_foul=foul,
                                                 reward_cfg=self.reward_cfg)
            must_cover[side] = bool(info["next_must_cover"]) and not turn_switched
            if turn_switched:
                must_cover = {0: False, 1: False}
            real_pots = int(info["pucks_pocketed"]) + int(bool(info["queen_covered"]))
            real_total = len(s["pucks"]) - len(post["pucks"])     # all pieces that went in (any colour)
            sim_pk = self._sim_check(s, ex["striker_x_game"], L, v0)
            sx_canon = self.to_player(side, ex["striker_x_game"], -BASELINE_Y if side == 0 else BASELINE_Y)[0]
            cap_id = time.strftime("%Y%m%d-%H%M%S")
            CAPTURES.mkdir(parents=True, exist_ok=True)
            (CAPTURES / f"{cap_id}.json").write_text(json.dumps({
                "side": side, "x_sign": self.screen.x_sign, "launch": L, "v0": v0,
                "pre": {d.id: [d.x, d.y, cols[d.id]] for d in s["pucks"]},
                "frames": [{"t": f["t"], "s": [[x[1], x[2]] for x in f["s"]],
                            "p": [[x[0], round(x[1], 4), round(x[2], 4)] for x in f["p"]]} for f in cap["frames"]],
            }), encoding="utf-8")
            pts = lambda ps: [[round(float(x), 5), round(float(y), 5)] for x, y in ps]  # noqa: E731
            record = {
                "t": round(time.time(), 2), "device": "emulator", "player": side,
                "pre_pucks": pts([p for p, c in pre.values() if c != "red"]),
                "pre_queen": None if queen is None else pts([queen])[0],
                "pre_own": pts(board.own), "pre_opp": pts(board.opp), "must_cover": board.must_cover,
                "action": [round(float(act[0]), 5), round(float(act[1]), 6), round(float(act[2]), 5)],
                "striker_x": round(sx_canon, 5), "angle_bias_used": 0.0,
                "post_pucks": pts([self.to_player(side, d.x, d.y) for d in post["pucks"] if post_cols.get(d.id) != "red"]),
                "post_queen": None if post_q is None else pts([post_q])[0],
                "post_own": pts(post_own),
                "foul": bool(foul), "obscured": False, "settled": True,
                "pocketed": int(info["pucks_pocketed"]), "queen_covered": bool(info["queen_covered"]),
                "sim_match": bool((not foul) and ((plan.expected_pocketed >= 0.5) == (real_pots > 0))),
                "reward": round(float(reward), 3), "traj_id": None, "models_version": self.version,
                "break_test": False, "touch": "adb-emulator",
                "plan": {"shot": plan.shot_type, "src": plan.source, "exp_pots": round(plan.expected_pocketed, 3),
                         "exp_score": round(plan.expected_score, 3), "keeps_turn": bool(plan.keeps_turn),
                         "my_next": round(plan.my_next_value, 2), "opp_next": round(plan.opp_next_value, 2)},
                "emu": {"capture": cap_id, "launch_ok": launch_ok, "v0": round(v0, 3), "p_meas": round(p_meas, 4), "p_target": round(ex["p_target"], 4),
                        "launch_angle": round(launch_angle_player, 6), "pull_px": round(ex["pull_px"], 1),
                        "striker_err": round(ex["striker_x_game"] - ex["striker_target"], 3),
                        "sim_pots_from_real_launch": sim_pk, "real_pots_total": real_total},
            }
            _append_jsonl(SHOTS, record)
            recent.append(record)
            aim_err = math.degrees(aim_err)
            print(f"  -> pocketed {info['pucks_pocketed']}{' + queen covered' if info['queen_covered'] else ''}"
                  f"{'  FOUL' if foul else ''} | power wanted {ex['p_target']:.2f} got {p_meas:.2f}, aim err {aim_err:+.2f} deg"
                  f" | game-sim from the real launch pots {sim_pk} piece(s), real {real_total}", flush=True)
            if shot_num % 10 == 0:
                self._status(recent)

    def _striker_pocketed(self, cap: dict) -> bool:
        pockets = TABLES[self.table].pockets
        r2 = TABLES[self.table].logical_radius ** 2
        for f in cap.get("frames", []):
            for x, y in [(st[1], st[2]) for st in f["s"]]:
                if abs(abs(y) - 57.0) < 0.01:
                    continue
                if any((x - qx) ** 2 + (y - qy) ** 2 <= r2 for qx, qy in pockets):
                    return True
        return False

    def _sim_check(self, s: dict, striker_x: float, L: dict, v0: float) -> int | None:
        """How many pieces the game-exact sim pots when given the REAL measured launch."""
        try:
            pos = [[d.x / GS + 0.5, d.y / GS + 0.5] for d in s["pucks"]]
            types = [int(PieceType.PUCK)] * len(pos)
            w = GamePhysicsWorld(load_board_config(), table=self.table)
            w.reset(np.asarray(pos, dtype=np.float64).reshape(-1, 2), np.asarray(types, dtype=np.int32))
            ang = math.atan2(L["vy"], L["vx"])
            sy = -BASELINE_Y if L["y"] < 0 else BASELINE_Y
            v = v0 * 0.7 / GS
            w.launch_from((striker_x / GS + 0.5, sy / GS + 0.5), (v * math.cos(ang), v * math.sin(ang)))
            return int(sum(1 for i in range(1, w.num_pieces) if not w.active[i]))
        except Exception:
            return None

    def _status(self, recent: list[dict]) -> None:
        w = recent[-20:]
        pot = 100.0 * np.mean([r["pocketed"] > 0 or r["queen_covered"] for r in w])
        foul = 100.0 * np.mean([r["foul"] for r in w])
        pe = [abs(r["emu"]["p_meas"] - r["emu"]["p_target"]) for r in w]
        st = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
        print(f"[Status] last {len(w)}: pot {pot:.0f}% fouls {foul:.0f}% | power error {np.mean(pe):.3f} | "
              f"models v{self.version} | learner {st.get('state', 'off')}", flush=True)

    def close(self) -> None:
        self.planner.close()
        self.gm.close()


def main(args) -> int:
    print("=== Carrom bot: EMULATOR mode (memory reading, practice only) ===")
    bot = EmuBot(args)
    learner_proc = None
    if not args.no_learn and not bot.settings.get("play_only"):
        learner_proc = subprocess.Popen([sys.executable, "-m", "carrom_rl.learner", str(os.getpid())],
                                        stdout=(DATA / "learner_console.log").open("w", encoding="utf-8"),
                                        stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        print("  learner: started (log: data/learner.log)")
    try:
        bot.run()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        bot.close()
        if learner_proc is not None:
            print("Learner finishes its current cycle (if any) in the background and then exits.")
    return 0

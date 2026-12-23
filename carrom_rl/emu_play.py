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

from dataclasses import is_dataclass, replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

from carrom_rl.android_bridge import AdbBridge, AdbTimeout
from carrom_rl.config import BoardConfig, RewardConfig, load_board_config
from carrom_rl.game_physics import (
    FULL_POWER_THRESHOLD,
    STRIKER_BASE_SPAN,
    STRIKER_MIN_SPEED,
    TABLES,
    GamePhysicsWorld,
    engine_label,
    table_for_memory,
)
from carrom_rl.learner import DATA, MODELS, SHOTS, STATUS, VERSION, load_settings
from carrom_rl.memory_bridge import (EMU_CONFIG, LEGACY_DEVICE, GameMemory, emu_device_key, on_board,
                                     emulator_serial, ensure_frida_server, load_emu_config,
                                     save_emu_config)
from carrom_rl.planner import Board, ShotPlanner, lookahead_kwargs, reaim_from_striker
from carrom_rl.physics import PieceType
from carrom_rl.state_encoder import compute_vision_reward, decode_action, encode_action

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


def lab_color(img: np.ndarray, px: float, py: float, r: float = 10.0, strip_glint: bool = False) -> np.ndarray | None:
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
    if strip_glint:
        # Turn-start glints paint a bright neutral white streak (L*>=240) across coins.
        glint = (lab[:, 0] >= 240.0) & (np.abs(lab[:, 1] - 128.0) < 12.0) & (np.abs(lab[:, 2] - 128.0) < 12.0)
        keep = lab[~glint]
        if len(keep) >= max(8, int(0.18 * len(lab))):
            lab = keep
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
        # Warm evdev touch capability once at startup so Shot 1's slider move has zero probe overhead.
        if self.adb.touch is None:
            self.adb._evdev_probe()
            self.adb._motionevent_available()
        self.calibrated = "x_sign" in self.ecfg and "knob_k" in self.ecfg
        self.table = self.ecfg.get("table", "delhi_lounge")
        self.striker_v_max = float(self.ecfg.get("striker_v_max", STRIKER_MIN_SPEED + STRIKER_BASE_SPAN))
        self._full_ring_v0s: list[float] = []
        self._sync_physics_env()
        self.reward_cfg = RewardConfig()
        self.cfg = emu_board_config(load_board_config(), self.table)
        self.net = None
        self.potnet = None
        self.version = None
        self.mtime = None
        self._reload(first=True)
        self.planner = ShotPlanner(self.cfg, workers=4, net=self.net, potnet=self.potnet,
                                   potnet_weight=float(self.settings.get("potnet_weight", 0.5)),
                                   potnet_min_next_pots=float(self.settings.get("potnet_min_next_pots", 0.2)),
                                   potnet_opp_risk=float(self.settings.get("potnet_opp_risk", 0.4)),
                                   **lookahead_kwargs(self.settings))
        self.planner.warmup()
        self._match_cols: dict[str, dict[str, str]] = {}
        print(f"  physics: {engine_label()} (v_max={self.striker_v_max:.1f})")
        print(f"  models: {'ShotNet' if self.net is not None else 'no ShotNet'} (v{self.version})")

    def _sync_physics_env(self) -> None:
        os.environ["CARROM_GAME_TABLE"] = self.table       # planner workers inherit these dynamically
        os.environ["CARROM_STRIKER_MAX_SPEED"] = f"{self.striker_v_max:.3f}"
        os.environ["CARROM_POWER_OFFSET"] = "-0.011"
        os.environ["CARROM_POWER_SCALE"] = "0.954"

    def _sync_table(self, s: dict | None) -> None:
        """Switch arena table physics dynamically when TableLogic reports a different arena tier."""
        if not s:
            return
        detected = table_for_memory(s.get("strikerGate"), s.get("tableFriction"))
        if detected is None or detected == self.table:
            return
        self.table = detected
        self._sync_physics_env()
        self.cfg = emu_board_config(load_board_config(), detected)
        if getattr(self, "planner", None) is not None:
            self.planner.close()
            self.planner = ShotPlanner(self.cfg, workers=4, net=self.net, potnet=self.potnet,
                                       potnet_weight=float(self.settings.get("potnet_weight", 0.5)),
                                       potnet_min_next_pots=float(self.settings.get("potnet_min_next_pots", 0.2)),
                                   potnet_opp_risk=float(self.settings.get("potnet_opp_risk", 0.4)),
                                       **lookahead_kwargs(self.settings))
            self.planner.warmup()
        print(f"  [Arena] detected table '{detected}' ({engine_label()})", flush=True)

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
        pot_path = MODELS / "potnet.npz"
        if pot_path.exists():
            from carrom_rl.potnet import NumpyPotNet
            self.potnet = NumpyPotNet(pot_path, self.cfg)
        v = json.loads(VERSION.read_text(encoding="utf-8")) if VERSION.exists() else {}
        self.version = v.get("version", 0)
        if not first:
            self.planner.set_models(self.cfg, self.net, self.potnet)
            print(f"  [Models] Loaded v{self.version}", flush=True)
        return True

    # ------------------------------------------------------------------ turn state
    @staticmethod
    def active_side(s: dict) -> tuple[int | None, object]:
        """(0 = bottom / 1 = top, active striker) when exactly one striker sits still on a baseline."""
        on_base = [d for d in s["strikers"] if abs(abs(d.y) - BASELINE_Y) < 0.05]
        if len(on_base) != 1 or on_base[0].moving:
            return None, None
        d = on_base[0]
        return (0 if d.y < 0 else 1), d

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
    @staticmethod
    def _coin_lab_feat(img: np.ndarray, px: float, py: float, r: float, strip_glint: bool = False) -> np.ndarray | None:
        """6D CIE-Lab descriptor [med_L, med_a, med_b, hi_a, hi_b, 0.8*p85_L] separating body, emblems, and achromatic textures."""
        h, w = img.shape[:2]
        if not (r <= px <= w - r and r <= py <= h - r):
            return None
        x0, x1 = max(0, int(px - r)), min(w, int(px + r) + 1)
        y0, y1 = max(0, int(py - r)), min(h, int(py + r) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - px) ** 2 + (yy - py) ** 2 <= r ** 2
        if not np.any(mask):
            return None
        lab = cv2.cvtColor(img[y0:y1, x0:x1][mask].reshape(1, -1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        if strip_glint:
            # Strip neutral specular Turn-1 glints without dropping warm white/cream coin bodies (L=215..235).
            ch0 = np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0)
            ng = lab[(lab[:, 0] < 240.0) | (ch0 >= 12.0)]
            if len(ng) >= max(5, len(lab) // 10):
                lab = ng
        med = np.median(lab, axis=0)
        ch = np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0)
        top = np.argsort(ch)[max(0, int(len(ch) * 0.75)):]
        hi_ab = np.mean(lab[top, 1:], axis=0)
        p85_l = float(np.percentile(lab[:, 0], 85))
        return np.array([med[0], med[1], med[2], hi_ab[0], hi_ab[1], 0.8 * p85_l], dtype=np.float32)

    def read_colors(self, s: dict, img: np.ndarray | None = None) -> tuple[dict, dict]:
        """Class of each puck: 'side0' / 'side1' (same colour as the left / right HUD coin icon) or 'red' (queen).

        Skin-agnostic: every puck's colour is compared with the two HUD coin icons (left icon = bottom
        player, right icon = top player), with glint removal so turn-start highlights don't flip sides.
        """
        if img is None:
            img = self.adb.screencap()
        self._last_color_img = img
        k = self.screen.k
        ref = {0: self._coin_lab_feat(img, *self.screen.hud["left"], r=7.0 * k),
               1: self._coin_lab_feat(img, *self.screen.hud["right"], r=7.0 * k)}
        if ref[0] is not None and ref[1] is not None:
            ref_dist = float(np.linalg.norm(ref[0] - ref[1]))
        else:
            ref_dist = 0.0
        # Skins with dark centres and coloured outer rings need a slightly wider HUD sample.
        if ref_dist < 25.0:
            wide = {0: self._coin_lab_feat(img, *self.screen.hud["left"], r=14.5 * k),
                    1: self._coin_lab_feat(img, *self.screen.hud["right"], r=14.5 * k)}
            if wide[0] is not None and wide[1] is not None:
                wide_dist = float(np.linalg.norm(wide[0] - wide[1]))
                if wide_dist > ref_dist + 5.0:
                    ref, ref_dist = wide, wide_dist
        tl = s.get("tl")
        match_cols = getattr(self, "_match_cols", None)
        cached = match_cols.get(tl) if (tl and match_cols is not None) else None
        clustered = self._cluster_colors(img, s, ref if ref_dist >= 20.0 else None, ref_dist=ref_dist, cached=cached)
        if clustered is not None:
            cols, side_color = clustered
            cur_teams = {v for v in cols.values() if v in ("side0", "side1")}
            # Never let a single-group collapse overwrite a validated two-team TableLogic cache.
            if (len(cur_teams) == 1 and cached
                    and all(d.id in cached for d in s["pucks"])
                    and len({cached[d.id] for d in s["pucks"]} & {"side0", "side1"}) == 2):
                out = {d.id: ("red" if cols.get(d.id) == "red" else cached[d.id]) for d in s["pucks"]}
                return out, {0: "side0", 1: "side1"}
            if tl and match_cols is not None:
                if not self._has_turn_banner(img) and len(cur_teams) == 2:
                    merged = dict(cached) if cached else {}
                    merged.update(cols)
                    match_cols[tl] = merged
                    if len(match_cols) > 8:
                        match_cols.pop(next(iter(match_cols)))
            return cols, side_color
        # If clustering failed (e.g. heavy transient banner), prefer clean per-match cached IDs if available.
        if cached and all(d.id in cached for d in s["pucks"]):
            return {d.id: cached[d.id] for d in s["pucks"]}, {0: "side0", 1: "side1"}
        if ref_dist >= 20.0:
            side_color = {0: "side0", 1: "side1"}
            r_puck = 0.72 * COIN_R * self.screen.S
            cols = {}
            for d in s["pucks"]:
                col = self._coin_lab_feat(img, *self.screen.px(d.x, d.y), r=r_puck, strip_glint=True)
                if col is None:
                    cols[d.id] = "side0"
                    continue
                d0 = float(np.linalg.norm(col - ref[0]))
                d1 = float(np.linalg.norm(col - ref[1]))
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

    def _cluster_colors(self, img: np.ndarray, s: dict, ref: dict | None, ref_dist: float = 0.0,
                        cached: dict | None = None) -> tuple[dict, dict] | None:
        """Skin-agnostic colours: queen = reddest puck (or unique chromatic HUD outlier), the rest split into
        two colour groups via chroma-aware CIE-Lab 2-means after stripping turn-start white glints. None if unsure."""
        r_puck = 0.72 * COIN_R * self.screen.S
        labs = {}
        for d in s["pucks"]:
            c = self._coin_lab_feat(img, *self.screen.px(d.x, d.y), r=r_puck, strip_glint=True)
            if c is not None:
                labs[d.id] = c
        if len(labs) < 2:
            return None
        cols: dict = {}
        # Queen: OpenCV Lab a* is offset by 128; verify the reddest puck isn't actually a player's reddish coin!
        by_a = sorted(labs, key=lambda i: labs[i][1], reverse=True)
        top_id = by_a[0]
        a_top = labs[top_id][1]
        a_next = labs[by_a[1]][1] if len(by_a) > 1 else 128.0
        ref3_dist = float(np.linalg.norm(ref[0][:3] - ref[1][:3])) if ref is not None else 0.0
        red_is_hud_team = False
        if ref is not None:
            d0 = float(np.linalg.norm(labs[top_id] - ref[0]))
            d1 = float(np.linalg.norm(labs[top_id] - ref[1]))
            best_side = 0 if d0 <= d1 else 1
            d_hud, d_other = min(d0, d1), max(d0, d1)
            other_match = min((float(np.linalg.norm(labs[j] - ref[best_side])) for j in by_a[1:]), default=999.0)
            if d_hud < 35.0 and (d_other - d_hud > 15.0 or other_match > d_hud + 15.0):
                red_is_hud_team = True
        if cached and cached.get(top_id) in ("side0", "side1") and "red" not in cached.values():
            red_is_hud_team = True
        if a_top - 128.0 > 25.0 and a_top - a_next > 15.0 and not red_is_hud_team:
            cols[top_id] = "red"
        elif ref is not None and ref3_dist >= 80.0 and len(labs) >= 3:
            # Handle non-red queen colours (e.g. synthetic green queen) when uniquely far from both HUD icons.
            d_min = {i: min(float(np.linalg.norm(v[:3] - ref[0][:3])), float(np.linalg.norm(v[:3] - ref[1][:3])))
                     for i, v in labs.items()}
            ranked = sorted(d_min, key=d_min.get, reverse=True)
            top_d, nxt_d = d_min[ranked[0]], d_min[ranked[1]]
            not_cached_team = not (cached and cached.get(ranked[0]) in ("side0", "side1") and "red" not in cached.values())
            if top_d > max(55.0, 0.35 * ref3_dist) and nxt_d < 0.7 * top_d and not_cached_team:
                cols[ranked[0]] = "red"
        rest = [i for i in labs if i not in cols]
        if not rest:
            return cols, {0: "side0", 1: "side1"}
        X = np.array([labs[i] for i in rest])
        # Seed 2-means with the farthest pair in 6D Lab+emblem+highlight space (separates patterned dark skins).
        if len(X) >= 2:
            D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
            i0, i1 = np.unravel_index(int(np.argmax(D)), D.shape)
            c0, c1 = X[i0].copy(), X[i1].copy()
            max_dist = float(D[i0, i1])
        else:
            c0 = c1 = X[0].copy()
            max_dist = 0.0
        if max_dist < 25.0:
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
            grp_side = {0: 0, 1: 1} if c0[0] <= c1[0] else {0: 1, 1: 0}   # darker group = bottom (black)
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

    def move_striker(self, side: int, target_x: float, tries: int = 4, tol: float = 0.10) -> float | None:
        """Closed-loop slider move using the striker x read from memory.

        Measured live (2026-12-15): the striker moves 11.48 px per game unit = the board's own screen
        scale (the knob sits under the striker); drags under ~10 px are ignored; positions snap to a
        0.087-unit grid (the game reads touches at 720x1280). Small corrections therefore go 22 px away
        first (clamped inside the track) and come back in the same touch.
        """
        target_x = float(np.clip(target_x, -BASELINE_HALF, BASELINE_HALF))
        ppu = float(self.ecfg.get("slider_px_per_unit", self.screen.S)) * self.screen.x_sign
        x_lo = self.screen.cx - BASELINE_HALF * abs(ppu)
        x_hi = self.screen.cx + BASELINE_HALF * abs(ppu)
        y1 = self.screen.slider_y[side]
        st = None
        stuck = 0
        moved_any = False
        for it in range(tries):
            s = self.gm.state()
            _, st = self.active_side(s) if s else (None, None)
            if st is None:
                return None
            # Stop immediately once inside grid tol (0.10 > 0.087 snap) or safe retry tol (0.22).
            if abs(st.x - target_x) < (tol if it == 0 else max(tol, 0.22)):
                break
            x1 = float(np.clip(self.screen.cx + ppu * st.x, x_lo, x_hi))
            d = (target_x - st.x) * ppu
            x_end = float(np.clip(x1 + d, x_lo, x_hi))
            if abs(d) >= 14.0:
                legs = [x_end]
            else:                                          # too short to register: jog 22 px inside slider track and back
                away = x1 - math.copysign(22.0, d)
                if away < x_lo or away > x_hi:
                    away = float(np.clip(x1 + math.copysign(22.0, d), x_lo, x_hi))
                legs = [away, x_end]
            pts, cur = [(x1, y1)], x1
            for tgt in legs:
                n = max(3, int(math.ceil(abs(tgt - cur) / 20.0)))
                pts += [(cur + (tgt - cur) * (i / n), y1) for i in range(1, n + 1)]
                cur = tgt
            self.adb.drag_path(pts, step_s=0.02, hold_ms=95)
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
            moved = abs(st2.x - st.x)
            if moved >= 0.02:
                moved_any = True
            stuck = stuck + 1 if moved < 0.02 else 0
            st = st2
            if stuck >= 2 or (moved < 0.02 and moved_any): # blocked by coin or slider end-stop
                break
            if moved < 0.02 and it == 0:                   # turn-start animation/lock may still be releasing
                time.sleep(0.35)
        if st is not None and abs(st.x - target_x) >= max(tol, 0.25):
            print(f"  [Slider] striker {st.x - target_x:+.2f} units off target", flush=True)
        return None if st is None else st.x

    # ------------------------------------------------------------------ power
    def pull_for_power(self, p: float, full_ring: bool = False) -> float:
        """Swipe pull (px) for game power p in [0, 1]; full_ring pulls past the max-force circle."""
        fit = self.ecfg.get("pull_fit")
        bw = GS * self.screen.S
        if full_ring:
            base_px = 210.0 * self.screen.k
            if fit and len(fit) == 2 and fit[1] > 0:
                base_px = max(base_px, (1.09 - float(fit[0])) / float(fit[1]))
            return float(np.clip(base_px, 0.03 * bw, 0.32 * bw))
        if fit:
            a, b = fit
            return float(np.clip((p - a) / b, 0.03 * bw, 0.40 * bw))
        return (0.085 + 0.155 * p) * bw      # first guess (phone mapping, p ~ power)

    def _update_striker_v_max(self, v0: float, full_ring: bool, launch_ok: bool) -> None:
        """Learn the equipped striker's true max launch speed straight from memory captures."""
        if not launch_ok or v0 < 40.0 or v0 > 450.0:
            return
        cur = float(getattr(self, "striker_v_max", STRIKER_MIN_SPEED + STRIKER_BASE_SPAN))
        new_vmax = None
        if v0 > cur + 2.0:
            new_vmax = round(float(v0), 2)
        elif full_ring:
            buf = getattr(self, "_full_ring_v0s", None)
            if buf is None:
                buf = []
                self._full_ring_v0s = buf
            buf.append(float(v0))
            if len(buf) > 3:
                buf.pop(0)
            if len(buf) >= 2 and max(buf) - min(buf) < 4.0 and abs(float(np.median(buf)) - cur) > 4.0:
                new_vmax = round(float(np.median(buf)), 2)
        if new_vmax is not None:
            self.striker_v_max = new_vmax
            self.ecfg["striker_v_max"] = new_vmax
            save_emu_config(self.ecfg, self.device_key)
            self._sync_physics_env()
            if getattr(self, "planner", None) is not None:
                self.planner.close()
                self.planner = ShotPlanner(self.cfg, workers=4, net=self.net, potnet=self.potnet,
                                           potnet_weight=float(self.settings.get("potnet_weight", 0.5)),
                                           potnet_min_next_pots=float(self.settings.get("potnet_min_next_pots", 0.2)),
                                           potnet_opp_risk=float(self.settings.get("potnet_opp_risk", 0.4)),
                                           **lookahead_kwargs(self.settings))
                self.planner.warmup()
            print(f"  [Striker] calibrated max speed v0={new_vmax:.1f} from memory", flush=True)

    def refit_pull(self) -> None:
        if not LAUNCHES.exists():
            return
        rows = [json.loads(l) for l in LAUNCHES.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("launch_ok", True) and not r.get("full_ring")
                and 0.02 < r["p"] < 0.97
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
                and abs(float(r.get("aim_err", 0.0))) < math.radians(8.0)
                and 0.02 < float(r.get("p", 0.0)) < 2.2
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
        # Reject perpendicular outliers (> 6 px) and refit so single bounce/opponent rows can't hijack aim.
        res = np.abs(A @ o - y)
        keep = res <= 6.0
        if int(keep.sum()) >= 6 and int(keep.sum()) < len(rows) and np.linalg.matrix_rank(A[keep]) >= 2:
            A, y = A[keep], y[keep]
            o, *_ = np.linalg.lstsq(A, y, rcond=None)
        if not np.all(np.abs(o) < 15.0):               # nonsense fit -> keep the old one
            return
        self.ecfg["touch_offset"] = [float(o[0]), float(o[1])]
        self.ecfg["touch_offset_n"] = int(len(y))
        self.ecfg.pop("aim_bias", None)
        save_emu_config(self.ecfg, self.device_key)

    # ------------------------------------------------------------------ one shot
    def shoot(self, side: int, act, board: Board | None = None) -> dict | None:
        b_pos, angle, power = act
        act_exec = (float(b_pos), float(angle), float(power))
        target_x_canon = self.cfg.baseline_x_from_pos(b_pos)          # player frame
        cx = target_x_canon if side == 0 else 1.0 - target_x_canon
        target_x = self.screen.x_sign * (cx - 0.5) * GS
        actual_x = self.move_striker(side, target_x)
        if actual_x is None:
            return None
        s = self.gm.state()
        now_side, st = self.active_side(s) if s else (None, None)
        if st is None or now_side != side:
            print("  [Skip] the turn changed before the swipe (turn timer?) -> re-planning", flush=True)
            return None
        if abs(actual_x - target_x) > 0.5:
            reaimed = None
            if board is not None and abs(actual_x - target_x) <= 6.0:
                cx_act = self.screen.x_sign * actual_x / GS + 0.5
                b_canon = cx_act if side == 0 else 1.0 - cx_act
                b_actual = float(np.clip(self.cfg.pos_from_baseline_x(b_canon), 0.0, 1.0))
                res = reaim_from_striker(
                    self.cfg, board, b_actual,
                    orig_act=encode_action(float(b_pos), float(angle), float(power)),
                    reward_cfg=self.reward_cfg,
                )
                if res is not None:
                    ra_act, r_sc, r_pots, r_foul = res
                    if r_foul <= 0.18 and (r_sc > 0.0 or abs(actual_x - target_x) <= 3.0):
                        act_exec = tuple(float(v) for v in decode_action(ra_act, self.cfg))
                        b_pos, angle, power = act_exec
                        reaimed = (r_sc, r_pots)
            if reaimed is None:
                print(f"  [Skip] striker off target ({actual_x - target_x:+.2f}); resyncing table", flush=True)
                self.select_live_tl()
                return None
            print(f"  [Slider] striker {actual_x - target_x:+.2f} -> re-aimed from {actual_x:+.2f} "
                  f"(expects {reaimed[1]:.2f} pots, score {reaimed[0]:+.1f})", flush=True)
        else:
            time.sleep(0.05)                                         # let UI finish slider release before aiming
            s = self.gm.state()
            now_side, st = self.active_side(s) if s else (None, None)
            if st is None or now_side != side:
                print(f"  [Skip] the turn changed before the swipe (turn timer?) -> re-planning", flush=True)
                return None
        ox, oy = self.ecfg.get("touch_offset", [0.0, 0.0])           # learned touch offset (see refit_aim)
        gx, gy = self.from_player_dir(side, angle)
        full_ring = float(power) >= FULL_POWER_THRESHOLD
        if full_ring:
            vmax = float(getattr(self, "striker_v_max", STRIKER_MIN_SPEED + STRIKER_BASE_SPAN))
            p_target = (vmax - STRIKER_MIN_SPEED) / STRIKER_BASE_SPAN
            pull = self.pull_for_power(p_target, full_ring=True)
        else:
            p_target = float(np.clip(power * 0.954 - 0.011, 0.0, 0.975))   # planner power -> game power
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
            if full_ring and sc < 0.94:
                full_ring = False
                fit = self.ecfg.get("pull_fit")
                if fit and len(fit) == 2:
                    p_target = float(np.clip(fit[0] + fit[1] * pull, 0.0, 0.98))
        ex, ey = ex - ox, ey - oy                                   # so that (S - E) - o points along the shot
        self.gm.start_capture(max_ms=15000)
        try:
            self.adb.swipe(sx, sy, ex, ey, duration_ms=220, hold_ms=65)
        except AdbTimeout as exc:
            print(f"  [Exec] {exc}", flush=True)
        try:
            cap = self.gm.wait_capture(timeout_s=16.0, start_timeout_s=1.8)
        except TypeError:
            cap = self.gm.wait_capture(timeout_s=16.0)
        return {"striker_x_game": st.x, "striker_target": target_x, "pull_px": pull, "p_target": p_target,
                "full_ring": full_ring, "capture": cap, "aim_bias_used": 0.0,
                "touch_offset": [float(ox), float(oy)], "swipe": [sx, sy, ex, ey],
                "act_executed": act_exec}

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

    def _wood_bgr(self, img: np.ndarray) -> np.ndarray:
        """Median BGR colour of board lane wood sampled at empty outer-lane locations."""
        h, w = img.shape[:2]
        r_w = max(2, int(round(4 * self.screen.k)))
        samples = []
        for gx in (-24.5, 24.5, -15.0, 15.0):
            for gy in (-19.0, 0.0, 19.0):
                px, py = self.screen.px(gx, gy)
                patch = img[max(0, int(py) - r_w):min(h, int(py) + r_w + 1),
                            max(0, int(px) - r_w):min(w, int(px) + r_w + 1)]
                if patch.size:
                    samples.append(patch.reshape(-1, 3).astype(float).mean(0))
        if not samples:
            return np.array([142.0, 186.0, 246.0])
        return np.median(samples, axis=0)

    def _board_visible(self, img: np.ndarray) -> bool:
        """True when an active Carrom board (4 dark pockets + brighter wood) is visible, not a menu/VS/modal."""
        h, w = img.shape[:2]
        r_pk = max(4, int(round(10 * self.screen.k)))
        pks = []
        for qx, qy in [(-33.2, -33.2), (33.2, -33.2), (-33.2, 33.2), (33.2, 33.2)]:
            px, py = self.screen.px(qx, qy)
            patch = img[max(0, int(py) - r_pk):min(h, int(py) + r_pk + 1),
                        max(0, int(px) - r_pk):min(w, int(px) + r_pk + 1)]
            if patch.size:
                pks.append(float(patch.mean()))
        if len(pks) < 4:
            return False
        wood_lum = float(self._wood_bgr(img).mean())
        pk_max = max(pks)
        return pk_max < 70.0 and wood_lum > 85.0 and (wood_lum - pk_max) > 50.0

    def _has_turn_banner(self, img: np.ndarray) -> bool:
        """True when the turn-1 'Pot all your pucks' tooltip covers a HUD coin icon or dark banner is up."""
        k = self.screen.k
        lref = lab_color(img, *self.screen.hud["left"], r=7.0 * k)
        rref = lab_color(img, *self.screen.hud["right"], r=7.0 * k)
        if (lref is not None and lref[0] < 15.0) or (rref is not None and rref[0] < 15.0):
            return True
        h, w = img.shape[:2]
        r_w = max(2, int(round(4 * k)))
        y0_samples = []
        y15_samples = []
        for gx in (-15.0, 15.0):
            px, py0 = self.screen.px(gx, 0.0)
            p0 = img[max(0, int(py0) - r_w):min(h, int(py0) + r_w + 1),
                     max(0, int(px) - r_w):min(w, int(px) + r_w + 1)]
            if p0.size:
                y0_samples.append(float(p0.mean()))
            for gy in (-15.0, 15.0):
                px2, py2 = self.screen.px(gx, gy)
                p2 = img[max(0, int(py2) - r_w):min(h, int(py2) + r_w + 1),
                         max(0, int(px2) - r_w):min(w, int(px2) + r_w + 1)]
                if p2.size:
                    y15_samples.append(float(p2.mean()))
        if y0_samples and y15_samples:
            return float(np.mean(y15_samples)) - float(np.mean(y0_samples)) > 45.0
        return False

    def _striker_grad(self, img: np.ndarray, gx: float, gy: float) -> float:
        """Mean Sobel gradient around (gx, gy): >100 on a real striker, <55 on empty baseline."""
        px, py = self.screen.px(gx, gy)
        h, w = img.shape[:2]
        r = max(4, int(round(25 * self.screen.k)))
        x0, x1 = max(0, int(px) - r), min(w, int(px) + r + 1)
        y0, y1 = max(0, int(py) - r), min(h, int(py) + r + 1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return 0.0
        gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
        sx_ = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy_ = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.mean(np.hypot(sx_, sy_)))

    def _puck_screen_hits(self, cand: dict, img: np.ndarray) -> float:
        """Fraction of candidate pucks resting on real coin pixels (distinct from board wood) in `img`."""
        h, w = img.shape[:2]
        pucks = cand.get("pucks", [])
        if not pucks:
            return 1.0
        wood_bgr = self._wood_bgr(img)
        r_p = max(3, int(round(0.65 * COIN_R * self.screen.S)))
        hits = total = 0
        for d in pucks:
            px, py = self.screen.px(d.x, d.y)
            x0, x1 = max(0, int(px) - r_p), min(w, int(px) + r_p + 1)
            y0, y1 = max(0, int(py) - r_p), min(h, int(py) + r_p + 1)
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            total += 1
            patch = img[y0:y1, x0:x1]
            bgr = patch.reshape(-1, 3).astype(float).mean(0)
            diff = float(np.linalg.norm(bgr - wood_bgr))
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float64)
            grad = float(np.mean(np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3),
                                          cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))))
            if diff > 35.0 or grad > 40.0:
                hits += 1
        return hits / total if total else 1.0

    @staticmethod
    def _flip_cand(cand: dict) -> dict:
        """Return a 180-degree rotated shallow copy of a TableLogic candidate state."""
        def neg(d):
            if is_dataclass(d):
                return replace(d, x=-d.x, y=-d.y, vx=-d.vx, vy=-d.vy)
            return SimpleNamespace(
                id=getattr(d, "id", None), x=-d.x, y=-d.y,
                vx=-getattr(d, "vx", 0.0), vy=-getattr(d, "vy", 0.0),
                moving=getattr(d, "moving", False),
            )

        out = dict(cand)
        out["strikers"] = [neg(d) for d in cand.get("strikers", [])]
        out["pucks"] = [neg(d) for d in cand.get("pucks", [])]
        return out

    def _score_tl_on_screen(self, cand: dict, img: np.ndarray) -> float:
        """Score how well a candidate TableLogic matches the live screenshot in its current orientation."""
        pucks = cand.get("pucks", [])
        frac = self._puck_screen_hits(cand, img)
        score = (2.0 * frac - 1.0) * len(pucks)
        side, st = self.active_side(cand)
        if side is not None and st is not None:
            sg_cur = self._striker_grad(img, st.x, st.y)
            sg_opp = self._striker_grad(img, -st.x, -st.y)
            if sg_cur > 75.0 and sg_opp < 65.0:
                score += 10.0
            elif sg_opp > 75.0 and sg_cur < 65.0:
                score -= 10.0
            diff = self._slider_lit(img) * (1.0 if side == 0 else -1.0)
            if diff > 15.0:
                score += 5.0
            elif diff < -15.0:
                score -= 5.0
        score += 0.25 * float(cand.get("score", 0))
        return score

    def select_live_tl(self, img: np.ndarray | None = None) -> bool:
        """Pick the live TableLogic and 180-deg board orientation matching the live screen."""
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
        if img is None:
            try:
                img = self.adb.screencap()
            except Exception:
                best = max(cands, key=lambda c: c.get("score", 0))
                return bool(self.gm.use_tl(best["tl"]))
        cur_flip = bool(getattr(self.gm, "flip", False))
        # Evaluate every TableLogic in both normal and 180-rotated orientations (online Player 2 flips the board).
        choices: list[tuple[float, dict, bool]] = []
        for c in cands:
            choices.append((self._score_tl_on_screen(c, img), c, cur_flip))
            if hasattr(self.gm, "flip"):
                cf = self._flip_cand(c)
                choices.append((self._score_tl_on_screen(cf, img), c, not cur_flip))
        best_score, best_cand, best_flip = max(choices, key=lambda item: item[0])
        if hasattr(self.gm, "flip") and best_flip != cur_flip and self._board_visible(img):
            cur_tl = getattr(self, "_last_tl", None)
            cand_side, cand_st = self.active_side(best_cand)
            same_tl = best_cand.get("tl") == cur_tl
            cur_same = next((sc for sc, cd, fl in choices if cd.get("tl") == best_cand.get("tl") and fl == cur_flip), -1e9)
            decisive_flip = (not same_tl) or (best_score >= cur_same + 6.0 and cand_st is not None and self._striker_grad(img, cand_st.x, cand_st.y) > 70.0)
            if (cand_side is not None or not same_tl) and decisive_flip:
                self.gm.flip = best_flip
                print(f"  [Orient] board is {'rotated 180 deg' if best_flip else 'normal'} on screen", flush=True)
        self._last_tl = best_cand.get("tl")
        return bool(self.gm.use_tl(best_cand["tl"]))

    def _wait_while_side(self, side: int, poll_s: float = 0.25) -> None:
        """Wait quietly while the human's striker stays on their baseline."""
        last_rescan = time.time()
        while True:
            if time.time() - last_rescan > 20.0:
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
        waiting_screen = False
        while True:
            self._reload()
            got = self.wait_turn()
            if got is None:
                waiting_human = False
                waiting_screen = False
                print("[Waiting] no turn ready (is a match running?)", flush=True)
                continue
            s, side, st = got
            self._sync_table(s)
            img = self.adb.screencap()
            if not self._board_visible(img):
                waiting_human = False
                if not waiting_screen:
                    print("[Waiting] board not on screen (menu/VS/popup)...", flush=True)
                    waiting_screen = True
                time.sleep(0.6)
                continue
            waiting_screen = False
            # Verify (TableLogic, 180-deg flip) matches the live screen BEFORE deciding whose turn it is.
            sg_cur = self._striker_grad(img, st.x, st.y)
            sg_opp = self._striker_grad(img, -st.x, -st.y)
            puck_hits = self._puck_screen_hits(s, img)
            if (len(s["pucks"]) >= 2 and puck_hits < 0.60) or (sg_opp > 75.0 and sg_cur < 60.0):
                if self.select_live_tl(img=img):
                    s2 = self.gm.state()
                    if s2 is not None:
                        side2, st2 = self.active_side(s2)
                        if side2 is not None and st2 is not None:
                            s, side, st = s2, side2, st2
                            self._sync_table(s)
                            sg_cur = self._striker_grad(img, st.x, st.y)
            if sg_cur < 35.0:
                time.sleep(0.45)
                continue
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
                img = self.adb.screencap()
            for _ in range(2):
                if not self._has_turn_banner(img):
                    break
                time.sleep(0.6)
                s_chk = self.gm.state()
                if s_chk is None:
                    break
                side_chk, st_chk = self.active_side(s_chk)
                if side_chk != side or st_chk is None:
                    s = s_chk
                    side, st = side_chk, st_chk
                    break
                s, side, st = s_chk, side_chk, st_chk
                img = self.adb.screencap()
            if side is None or st is None or not self._board_visible(img):
                continue
            cols, side_color = self.read_colors(s, img=img)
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
            if str(self.settings.get("shot_mode", "planner")).lower() == "shotnet":
                plan = self.planner.plan_net(board)
            else:
                plan = self.planner.plan(board)
            act = decode_action(plan.action, self.cfg)
            shot_num += 1
            print(f"[Shot {shot_num} | {'bottom' if side == 0 else 'top'}] own={len(own)} opp={len(opp)} "
                  f"queen={queen is not None}{' cover!' if board.must_cover else ''} -> {plan.shot_type} "
                  f"(expects {plan.expected_pocketed:.2f} pots, {plan.seconds:.1f}s)", flush=True)
            ex = self.shoot(side, act, board=board)
            if ex is None:
                print("  [Skip] striker not ready", flush=True)
                continue
            act = ex.get("act_executed", act)
            cap = ex["capture"]
            if not cap or not cap.get("started") or not cap.get("launch"):
                print("  [Skip] the swipe did not fire a shot; retrying", flush=True)
                continue
            L = cap["launch"]
            v1 = math.hypot(L["vx"], L["vy"])
            y_start = -BASELINE_Y if side == 0 else BASELINE_Y
            d_run = math.hypot(L["x"] - ex["striker_x_game"], L["y"] - y_start)
            if d_run > 12.0:
                print("  [Skip] captured launch was not our striker (turn switched?); retrying", flush=True)
                self.select_live_tl()
                continue
            # the first frame we saw may be 1-3 frames after the launch: each game frame the striker moves
            # v*dt and then loses 2.195 (slide). Pick the frame count k that explains the distance run.
            best = None
            for k in range(0, 6):                      # k = 0: we caught the launch frame itself
                v0k = v1 + SLIDE_PER_FRAME * k
                d_k = FRAME_DT * (k * v0k - SLIDE_PER_FRAME * k * (k - 1) / 2.0)
                if best is None or abs(d_k - d_run) < best[0]:
                    best = (abs(d_k - d_run), v0k)
            v0 = best[1]
            # If the striker hit a coin before our first captured frame (or another striker fired), reject
            # from calibration: distance/direction must fit free slide, aim error < 8 deg, power in range.
            run_ang = math.atan2(L["y"] - y_start, L["x"] - ex["striker_x_game"])
            dang = abs(((run_ang - math.atan2(L["vy"], L["vx"]) + math.pi) % (2 * math.pi)) - math.pi)
            p_meas = (v0 - 20.0) / 215.0
            ang_game = math.atan2(L["vy"], L["vx"])
            pdx, pdy = self.screen.x_sign * math.cos(ang_game), math.sin(ang_game)
            if side == 1:
                pdx, pdy = -pdx, -pdy
            launch_angle_player = math.atan2(pdy, pdx)
            aim_err = ((launch_angle_player - act[1] + math.pi) % (2 * math.pi)) - math.pi
            slide_ok = (d_run < 0.05) or (d_run < 0.3 and dang < math.radians(8.0)) or (best[0] < 0.25 and dang < math.radians(3.0))
            launch_ok = bool(slide_ok and abs(aim_err) < math.radians(8.0) and 0.02 < p_meas < 2.2)
            _append_jsonl(LAUNCHES, {"t": time.time(), "device": self.device_key,
                                     "pull_px": ex["pull_px"], "p_target": ex["p_target"],
                                     "full_ring": bool(ex.get("full_ring")),
                                     "p": p_meas, "v0": v0, "k": self.screen.k,
                                     "aim_err": aim_err, "side": side, "launch_ok": launch_ok,
                                     "swipe_vec": [ex["swipe"][0] - ex["swipe"][2], ex["swipe"][1] - ex["swipe"][3]],
                                     "meas_dir": [self.screen.x_sign * math.cos(ang_game), -math.sin(ang_game)]})
            self._update_striker_v_max(v0, full_ring=bool(ex.get("full_ring")), launch_ok=launch_ok)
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
            if post.get("tl") != s.get("tl") or real_total < -2:
                print(f"  [warn] board changed mid-shot ({len(s['pucks'])} -> {len(post['pucks'])} pucks); resyncing", flush=True)
                self.select_live_tl()
                continue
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

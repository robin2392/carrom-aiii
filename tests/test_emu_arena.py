"""Regression tests for emulator multi-arena table detection, 180-deg auto-flip, glint/skin colors, and launch guards.

Run:  python tests/test_emu_arena.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carrom_rl import emu_play
from carrom_rl.config import BoardConfig
from carrom_rl.emu_play import BASELINE_Y, COIN_R, EmuBot, Screen
from carrom_rl.game_physics import TABLES, engine_settings, table_for_memory


def _make_board_img(sc: Screen, wood_bgr=(142, 186, 246), pocket_bgr=(25, 25, 25)) -> np.ndarray:
    img = np.full((1600, 900, 3), wood_bgr, dtype=np.uint8)
    for qx, qy in [(-33.1, -33.1), (33.1, -33.1), (-33.1, 33.1), (33.1, 33.1)]:
        px, py = sc.px(qx, qy)
        cv2.circle(img, (int(round(px)), int(round(py))), int(round(3.8 * sc.S)), pocket_bgr, -1)
    return img


def _draw_striker(img: np.ndarray, sc: Screen, gx: float, gy: float) -> None:
    px, py = sc.px(gx, gy)
    c = (int(round(px)), int(round(py)))
    cv2.circle(img, c, int(round(2.55 * sc.S)), (40, 180, 240), -1)
    cv2.circle(img, c, int(round(1.6 * sc.S)), (240, 240, 240), 2)
    cv2.circle(img, c, int(round(0.8 * sc.S)), (40, 40, 200), 2)


def test_table_for_memory_and_dynamic_env():
    assert table_for_memory(88.1, 0.7) == "delhi_lounge"
    assert table_for_memory(85.5, 0.7) == "standard"
    assert table_for_memory(85.5, 0.35) == "house_of_champions"
    assert "house_of_champions" in TABLES and TABLES["house_of_champions"].table_friction == 0.35

    prev = os.environ.get("CARROM_GAME_TABLE")
    try:
        os.environ["CARROM_GAME_TABLE"] = "standard"
        assert engine_settings()["game_table"] == "standard"
        os.environ["CARROM_GAME_TABLE"] = "delhi_lounge"
        assert engine_settings()["game_table"] == "delhi_lounge"
        os.environ["CARROM_GAME_TABLE"] = "house_of_champions"
        assert engine_settings()["game_table"] == "house_of_champions"
    finally:
        if prev is None:
            os.environ.pop("CARROM_GAME_TABLE", None)
        else:
            os.environ["CARROM_GAME_TABLE"] = prev


def test_board_visible_and_auto_flip():
    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc

    # Non-board red menu / VS screen is rejected
    menu = np.full((1600, 900, 3), [35, 35, 110], dtype=np.uint8)
    assert bot._board_visible(menu) is False

    # Real board is visible and auto-detects 180-deg flip when striker & pucks on screen are rotated
    img = _make_board_img(sc)
    _draw_striker(img, sc, 8.0, BASELINE_Y)      # striker visually at TOP (+8, +25.35)
    for gx, gy in [(-14.0, 9.0), (11.0, -7.0), (4.0, 13.0)]:
        px, py = sc.px(gx, gy)
        cv2.circle(img, (int(round(px)), int(round(py))), int(round(COIN_R * sc.S)), (45, 45, 45), -1)
    assert bot._board_visible(img) is True

    # Unflipped memory reports striker at (-8, -25.35) and pucks negated -> select_live_tl sets flip=True
    cand_unflipped = {
        "tl": "0x1234",
        "score": 2,
        "strikers": [SimpleNamespace(id="s0", x=-8.0, y=-BASELINE_Y, vx=0.0, vy=0.0, moving=False)],
        "pucks": [
            SimpleNamespace(id="p0", x=14.0, y=-9.0, vx=0.0, vy=0.0, moving=False),
            SimpleNamespace(id="p1", x=-11.0, y=7.0, vx=0.0, vy=0.0, moving=False),
            SimpleNamespace(id="p2", x=-4.0, y=-13.0, vx=0.0, vy=0.0, moving=False),
        ],
    }
    chosen = []
    bot.gm = SimpleNamespace(flip=False, candidates=lambda: [cand_unflipped], use_tl=lambda a: chosen.append(a) or True)
    assert bot.select_live_tl(img=img) is True
    assert chosen == ["0x1234"]
    assert bot.gm.flip is True


def test_glint_and_low_lightness_contrast_colors():
    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc
    img = _make_board_img(sc)

    # HUD: left = black, right = cream white
    cv2.circle(img, (100, 231), 11, (58, 58, 58), -1)
    cv2.circle(img, (800, 231), 11, (205, 215, 230), -1)
    r_px = int(round(COIN_R * sc.S))
    pucks = []
    # 9 black coins, 3 covered 65% by a bright white glint streak, plus 9 cream-white coins
    for i in range(9):
        gx, gy = -24.0 + i * 6.0, -8.0
        pucks.append(SimpleNamespace(id=f"b{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img, (int(px), int(py)), r_px, (58, 58, 58), -1)
        if i < 3:
            cv2.line(img, (int(px) - r_px, int(py) - 4), (int(px) + r_px, int(py) + 4), (255, 255, 255), 14)
    for i in range(9):
        gx, gy = -24.0 + i * 6.0, 8.0
        pucks.append(SimpleNamespace(id=f"w{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img, (int(px), int(py)), r_px, (205, 215, 230), -1)

    bot.adb = SimpleNamespace(screencap=lambda: img)
    cols, side_color = bot.read_colors({"tl": "0x1", "pucks": pucks})
    assert side_color == {0: "side0", 1: "side1"}
    assert all(cols[f"b{i}"] == "side0" for i in range(9)), cols
    assert all(cols[f"w{i}"] == "side1" for i in range(9)), cols
    assert not any(v == "red" for v in cols.values()), cols

    # Low-lightness-contrast skin: black vs neon-blue (similar L*, differs in a*, b*)
    img2 = _make_board_img(sc)
    cv2.circle(img2, (100, 231), 11, (58, 58, 58), -1)
    cv2.circle(img2, (800, 231), 11, (190, 50, 110), -1)
    pucks2 = []
    for i in range(5):
        gx, gy = -18.0 + i * 8.0, -6.0
        pucks2.append(SimpleNamespace(id=f"bk{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img2, (int(px), int(py)), r_px, (58, 58, 58), -1)
    for i in range(5):
        gx, gy = -18.0 + i * 8.0, 6.0
        pucks2.append(SimpleNamespace(id=f"bl{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img2, (int(px), int(py)), r_px, (190, 50, 110), -1)
    bot.adb = SimpleNamespace(screencap=lambda: img2)
    cols2, _ = bot.read_colors({"tl": "0x2", "pucks": pucks2})
    assert all(cols2[f"bk{i}"] == "side0" for i in range(5)), cols2
    assert all(cols2[f"bl{i}"] == "side1" for i in range(5)), cols2


def test_refit_aim_rejects_outliers():
    tmp = Path(tempfile.mkdtemp())
    launches_path = tmp / "emu_launches.jsonl"
    cfg_path = tmp / "emulator.json"
    orig_launches, orig_cfg = emu_play.LAUNCHES, emu_play.EMU_CONFIG
    try:
        emu_play.LAUNCHES = launches_path
        import carrom_rl.memory_bridge as mb
        mb.EMU_CONFIG = cfg_path

        true_ox, true_oy = 2.5, -0.5
        rows = []
        for k in range(12):
            ang = 0.4 + k * 0.2
            mx, my = math.cos(ang), -math.sin(ang)
            pull = 150.0
            vx, vy = pull * mx + true_ox, pull * my + true_oy
            rows.append({
                "device": "dev_test", "launch_ok": True, "p": 0.7, "aim_err": 0.005,
                "swipe_vec": [vx, vy], "meas_dir": [mx, my],
            })
        # Inject an extreme poisoned row (mimicking old aim_err=55 deg bug)
        rows.append({
            "device": "dev_test", "launch_ok": True, "p": 0.72, "aim_err": 0.96,
            "swipe_vec": [107.0, -111.0], "meas_dir": [-0.2, -0.98],
        })
        launches_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        bot = EmuBot.__new__(EmuBot)
        bot.device_key = "dev_test"
        bot.ecfg = {}
        bot.refit_aim()
        ox, oy = bot.ecfg["touch_offset"]
        assert abs(ox - true_ox) < 0.05 and abs(oy - true_oy) < 0.05, bot.ecfg
    finally:
        emu_play.LAUNCHES = orig_launches
        import carrom_rl.memory_bridge as mb
        mb.EMU_CONFIG = orig_cfg


def test_patterned_dark_skins_and_match_cache_guard():
    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc
    r_px = int(round(COIN_R * sc.S))
    lx, ly = int(round(sc.hud["left"][0])), int(round(sc.hud["left"][1]))
    rx, ry = int(round(sc.hud["right"][0])), int(round(sc.hud["right"][1]))

    # Part A: 1 plain black vs 8 dark patterned coins (total 9 on board, Shot-82 pattern).
    img = _make_board_img(sc)
    cv2.circle(img, (lx, ly), 13, (58, 58, 58), -1)
    cv2.circle(img, (rx, ry), 13, (45, 45, 45), -1)
    cv2.circle(img, (rx, ry), 5, (20, 140, 255), -1)
    pucks = [SimpleNamespace(id="own0", x=-12.0, y=-6.0)]
    px0, py0 = sc.px(-12.0, -6.0)
    cv2.circle(img, (int(px0), int(py0)), r_px, (58, 58, 58), -1)
    for i in range(8):
        gx, gy = -21.0 + i * 6.0, 6.0
        pucks.append(SimpleNamespace(id=f"opp{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img, (int(px), int(py)), r_px, (45, 45, 45), -1)
        cv2.circle(img, (int(px), int(py)), max(3, int(round(0.4 * r_px))), (20, 140, 255), -1)

    bot.adb = SimpleNamespace(screencap=lambda: img)
    cols, _ = bot.read_colors({"tl": "0xpk", "pucks": pucks})
    assert cols["own0"] == "side0", cols
    assert all(cols[f"opp{i}"] == "side1" for i in range(8)), cols

    # Part B: HUD icon with dark centre and coloured outer ring (wider sample recovers ring).
    img_ring = _make_board_img(sc)
    cv2.circle(img_ring, (lx, ly), 15, (58, 58, 58), -1)
    cv2.circle(img_ring, (rx, ry), 15, (40, 200, 80), -1)
    cv2.circle(img_ring, (rx, ry), 8, (50, 50, 50), -1)
    pucks_ring = []
    for i in range(2):
        gx, gy = -10.0 + i * 8.0, -6.0
        pucks_ring.append(SimpleNamespace(id=f"r0_{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img_ring, (int(px), int(py)), r_px, (58, 58, 58), -1)
    for i in range(6):
        gx, gy = -18.0 + i * 7.0, 6.0
        pucks_ring.append(SimpleNamespace(id=f"r1_{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img_ring, (int(px), int(py)), r_px, (50, 50, 50), -1)
        cv2.circle(img_ring, (int(px), int(py)), max(3, int(round(0.45 * r_px))), (40, 200, 80), -1)
    bot.adb = SimpleNamespace(screencap=lambda: img_ring)
    cols_ring, _ = bot.read_colors({"tl": "0xring", "pucks": pucks_ring})
    assert all(cols_ring[f"r0_{i}"] == "side0" for i in range(2)), cols_ring
    assert all(cols_ring[f"r1_{i}"] == "side1" for i in range(6)), cols_ring

    # Part C: _match_cols cache blocks single-team collapse from overwriting validated 2-team IDs.
    bot._match_cols = {}
    bot._has_turn_banner = lambda im: False
    img_bw = _make_board_img(sc)
    cv2.circle(img_bw, (lx, ly), 12, (40, 40, 40), -1)
    cv2.circle(img_bw, (rx, ry), 12, (235, 235, 235), -1)
    pucks_c = []
    for i in range(3):
        gx, gy = -12.0 + i * 8.0, -6.0
        pucks_c.append(SimpleNamespace(id=f"c0_{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img_bw, (int(px), int(py)), r_px, (40, 40, 40), -1)
    for i in range(3):
        gx, gy = -12.0 + i * 8.0, 6.0
        pucks_c.append(SimpleNamespace(id=f"c1_{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img_bw, (int(px), int(py)), r_px, (235, 235, 235), -1)
    cols_init, _ = bot.read_colors({"tl": "0xdead", "pucks": pucks_c}, img=img_bw)
    assert all(cols_init[f"c0_{i}"] == "side0" for i in range(3)), cols_init
    assert all(cols_init[f"c1_{i}"] == "side1" for i in range(3)), cols_init

    # Forced collapse image where all 6 coins have identical colour.
    img_flat = _make_board_img(sc)
    cv2.circle(img_flat, (lx, ly), 12, (40, 40, 40), -1)
    cv2.circle(img_flat, (rx, ry), 12, (235, 235, 235), -1)
    for p in pucks_c:
        px, py = sc.px(p.x, p.y)
        cv2.circle(img_flat, (int(px), int(py)), r_px, (55, 55, 55), -1)
    cols_guard, _ = bot.read_colors({"tl": "0xdead", "pucks": pucks_c}, img=img_flat)
    assert all(cols_guard[f"c0_{i}"] == "side0" for i in range(3)), cols_guard
    assert all(cols_guard[f"c1_{i}"] == "side1" for i in range(3)), cols_guard
    assert len(set(bot._match_cols["0xdead"].values())) == 2

    # Genuine 1-team endgame still reports only that remaining team.
    opp_only = [p for p in pucks_c if p.id.startswith("c1_")]
    img_end = _make_board_img(sc)
    cv2.circle(img_end, (lx, ly), 12, (40, 40, 40), -1)
    cv2.circle(img_end, (rx, ry), 12, (235, 235, 235), -1)
    for p in opp_only:
        px, py = sc.px(p.x, p.y)
        cv2.circle(img_end, (int(px), int(py)), r_px, (235, 235, 235), -1)
    cols_end, _ = bot.read_colors({"tl": "0xdead", "pucks": opp_only}, img=img_end)
    assert all(cols_end[p.id] == "side1" for p in opp_only), cols_end


if __name__ == "__main__":
    import inspect

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")

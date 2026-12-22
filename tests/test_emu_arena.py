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


def test_striker_vmax_physics_and_emu_calibration():
    from carrom_rl.config import load_board_config
    from carrom_rl.game_physics import GamePhysicsWorld, make_world

    tmp = Path(tempfile.mkdtemp())
    launches_path = tmp / "emu_launches.jsonl"
    cfg_path = tmp / "emulator.json"
    orig_launches, orig_cfg = emu_play.LAUNCHES, emu_play.EMU_CONFIG
    env_keys = ("CARROM_STRIKER_MAX_SPEED", "CARROM_POWER_OFFSET", "CARROM_POWER_SCALE", "CARROM_GAME_TABLE")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        w_def = GamePhysicsWorld(load_board_config(), table="delhi_lounge")
        assert abs(w_def.launch_speed(1.0) - (20.0 + 215.0 * 0.925)) < 1e-4

        os.environ["CARROM_STRIKER_MAX_SPEED"] = "264.0"
        os.environ["CARROM_POWER_OFFSET"] = "-0.011"
        os.environ["CARROM_POWER_SCALE"] = "0.954"
        os.environ["CARROM_GAME_TABLE"] = "delhi_lounge"
        w_emu = make_world(load_board_config())
        assert isinstance(w_emu, GamePhysicsWorld)
        assert abs(w_emu.launch_speed(0.975) - 264.0) < 1e-4
        assert abs(w_emu.launch_speed(0.75) - (20.0 + 215.0 * (-0.011 + 0.954 * 0.75))) < 1e-4

        emu_play.LAUNCHES = launches_path
        import carrom_rl.memory_bridge as mb
        mb.EMU_CONFIG = cfg_path

        bot = EmuBot.__new__(EmuBot)
        bot.device_key = "dev_vmax"
        bot.table = "delhi_lounge"
        bot.screen = Screen(900, 1600, 1.0)
        bot.ecfg = {"pull_fit": [-0.425, 0.00722]}
        bot.striker_v_max = 235.0
        bot._full_ring_v0s = []
        bot.planner = None

        assert bot.pull_for_power(1.0, full_ring=True) >= 209.0
        bot._update_striker_v_max(264.0, full_ring=True, launch_ok=True)
        assert abs(bot.striker_v_max - 264.0) < 1e-3
        assert abs(float(os.environ["CARROM_STRIKER_MAX_SPEED"]) - 264.0) < 1e-3

        # refit_pull must ignore full_ring overdrive rows while refit_aim uses them
        rows = [
            {"device": "dev_vmax", "launch_ok": True, "full_ring": False, "pull_px": px, "p": -0.425 + 0.00722 * px}
            for px in (140.0, 155.0, 165.0, 175.0, 185.0, 190.0)
        ] + [
            {"device": "dev_vmax", "launch_ok": True, "full_ring": True, "pull_px": 215.0, "p": (264.0 - 20.0) / 215.0},
        ]
        launches_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        bot.refit_pull()
        a_fit, b_fit = bot.ecfg["pull_fit"]
        assert abs(a_fit - (-0.425)) < 1e-3 and abs(b_fit - 0.00722) < 1e-5, bot.ecfg
    finally:
        emu_play.LAUNCHES = orig_launches
        import carrom_rl.memory_bridge as mb
        mb.EMU_CONFIG = orig_cfg
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_planner_prefers_high_power_pot_and_split_over_passive_pot():
    from carrom_rl.config import RewardConfig, load_board_config
    from carrom_rl.emu_play import emu_board_config
    from carrom_rl.planner import Board, ShotPlanner, _board_openness, simulate_full
    from carrom_rl.state_encoder import decode_action

    env_keys = ("CARROM_STRIKER_MAX_SPEED", "CARROM_POWER_OFFSET", "CARROM_POWER_SCALE", "CARROM_GAME_TABLE")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["CARROM_GAME_TABLE"] = "delhi_lounge"
        os.environ["CARROM_STRIKER_MAX_SPEED"] = "264.0"
        os.environ["CARROM_POWER_OFFSET"] = "-0.011"
        os.environ["CARROM_POWER_SCALE"] = "0.954"

        cfg = emu_board_config(load_board_config(), "delhi_lounge")
        bd = Board(
            own=[(0.74, 0.72), (0.49, 0.52), (0.45, 0.48), (0.53, 0.47)],
            opp=[(0.57, 0.55), (0.54, 0.59), (0.43, 0.54), (0.22, 0.65)],
            queen=None,
            must_cover=False,
        )
        pl = ShotPlanner(cfg, workers=1, seed=42, lookahead_k=10, lookahead_samples=64, strategy="v2")
        try:
            res = pl.plan(bd)
        finally:
            pl.close()
        b_pos, ang, pwr = decode_action(res.action, cfg)
        assert res.expected_pocketed >= 0.90 and res.foul_prob == 0.0, res
        assert pwr >= 0.94, f"expected high-power rebound split, got pwr={pwr:.3f} ({res.source})"
        _, k, foul, after, cont = simulate_full(cfg, bd, b_pos, ang, pwr, RewardConfig(), 6.0)
        n_open, n_cl, op_sc = _board_openness(cfg, after)
        assert k == 1 and not foul and cont and n_open >= 2 and n_cl <= 1 and op_sc > 0.25, (k, foul, n_open, n_cl, op_sc)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_red_opponent_last_coin_not_queen_and_accurate_when_unblocked():
    from carrom_rl.config import RewardConfig, load_board_config
    from carrom_rl.emu_play import emu_board_config
    from carrom_rl.planner import Board, ShotPlanner, simulate_full
    from carrom_rl.state_encoder import decode_action

    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc
    r_px = int(round(COIN_R * sc.S))
    lx, ly = int(round(sc.hud["left"][0])), int(round(sc.hud["left"][1]))
    rx, ry = int(round(sc.hud["right"][0])), int(round(sc.hud["right"][1]))

    # 1. 2 black (side0) + 1 reddish-orange opponent coin (side1) matching right HUD must NOT become 'red' Queen.
    img = _make_board_img(sc)
    cv2.circle(img, (lx, ly), 13, (58, 58, 58), -1)
    cv2.circle(img, (rx, ry), 13, (35, 65, 225), -1)
    pucks = [
        SimpleNamespace(id="b0", x=-10.0, y=-5.0),
        SimpleNamespace(id="b1", x=10.0, y=5.0),
        SimpleNamespace(id="r0", x=0.0, y=8.0),
    ]
    for p, col in zip(pucks, [(58, 58, 58), (58, 58, 58), (35, 65, 225)]):
        px, py = sc.px(p.x, p.y)
        cv2.circle(img, (int(px), int(py)), r_px, col, -1)
    bot.adb = SimpleNamespace(screencap=lambda: img)
    cols, _ = bot.read_colors({"tl": "0xredopp", "pucks": pucks})
    assert cols == {"b0": "side0", "b1": "side0", "r0": "side1"}, cols

    # With _match_cols history from Disc Pool, cached team coin stays side1 even if HUD fades.
    bot._match_cols = {"0xredopp": {"b0": "side0", "b1": "side0", "r0": "side1"}}
    bot._has_turn_banner = lambda im: False
    cols_c, _ = bot.read_colors({"tl": "0xredopp", "pucks": pucks}, img=img)
    assert cols_c == {"b0": "side0", "b1": "side0", "r0": "side1"}, cols_c

    # 2. Clear unblocked board (no clusters) picks accurate crisp speed (<0.90) instead of blasting.
    env_keys = ("CARROM_STRIKER_MAX_SPEED", "CARROM_POWER_OFFSET", "CARROM_POWER_SCALE", "CARROM_GAME_TABLE")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["CARROM_GAME_TABLE"] = "delhi_lounge"
        os.environ["CARROM_STRIKER_MAX_SPEED"] = "275.0"
        os.environ["CARROM_POWER_OFFSET"] = "-0.011"
        os.environ["CARROM_POWER_SCALE"] = "0.954"
        cfg = emu_board_config(load_board_config(), "delhi_lounge")
        bd_clear = Board(own=[(0.82, 0.78), (0.20, 0.76)], opp=[(0.25, 0.30)], queen=None, must_cover=False)
        pl = ShotPlanner(cfg, workers=1, seed=42, lookahead_k=10, lookahead_samples=64, strategy="v2")
        try:
            assert pl._needs_split(bd_clear) is False
            res = pl.plan(bd_clear)
        finally:
            pl.close()
        _, _, pwr = decode_action(res.action, cfg)
        assert res.expected_pocketed >= 0.90 and pwr < 0.90, (pwr, res)

        # Sinking opponent's final coin while own coins remain incurs match-loss penalty (< -10).
        bd_last_opp = Board(own=[(0.20, 0.76)], opp=[(0.85, 0.85)], queen=None, must_cover=False)
        sx = cfg.baseline_x_from_pos(0.50)
        ang = math.atan2(0.85 - cfg.baseline_y, 0.85 - sx)
        sc_lose, _, _, _, _ = simulate_full(cfg, bd_last_opp, 0.50, ang, 0.95, RewardConfig(), 6.0)
        assert sc_lose < -10.0, sc_lose
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_achromatic_textured_coins_and_white_emblem_glint_safety():
    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc
    bot._match_cols = {}
    bot._has_turn_banner = lambda im: False
    r_px = int(round(COIN_R * sc.S))
    lx, ly = int(round(sc.hud["left"][0])), int(round(sc.hud["left"][1]))
    rx, ry = int(round(sc.hud["right"][0])), int(round(sc.hud["right"][1]))

    # 1. Neutral solid-black vs neutral dark-with-light-brick coins (close med_L, different 85th percentile L).
    img_br = _make_board_img(sc)
    cv2.circle(img_br, (lx, ly), 15, (52, 52, 52), -1)
    cv2.circle(img_br, (rx, ry), 15, (72, 72, 72), -1)
    for dy in (-6, 0, 6):
        cv2.line(img_br, (rx - 10, ry + dy), (rx + 10, ry + dy), (195, 195, 195), 2)
    pucks_br = []
    for i in range(9):
        gx, gy = -24.0 + i * 6.0, -7.0
        pucks_br.append(SimpleNamespace(id=f"bk{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cv2.circle(img_br, (int(px), int(py)), r_px, (52, 52, 52), -1)
    for i in range(6):
        gx, gy = -18.0 + i * 7.0, 7.0
        pucks_br.append(SimpleNamespace(id=f"br{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cx, cy = int(px), int(py)
        cv2.circle(img_br, (cx, cy), r_px, (72, 72, 72), -1)
        for dy in (-8, -2, 4, 10):
            cv2.line(img_br, (cx - r_px + 4, cy + dy), (cx + r_px - 4, cy + dy), (185, 185, 185), 2)
    bot.adb = SimpleNamespace(screencap=lambda: img_br)
    cols_br, _ = bot.read_colors({"tl": "0xbrick", "pucks": pucks_br})
    assert all(cols_br[f"bk{i}"] == "side0" for i in range(9)), cols_br
    assert all(cols_br[f"br{i}"] == "side1" for i in range(6)), cols_br

    # 2. Warm cream/white patterned coin with dark emblem holes stays side1 while glinted black stays side0.
    img_wh = _make_board_img(sc)
    cv2.circle(img_wh, (lx, ly), 13, (48, 48, 48), -1)
    cv2.circle(img_wh, (rx, ry), 13, (195, 222, 232), -1)
    pucks_wh = []
    for i in range(2):
        gx, gy = -8.0 + i * 10.0, -7.0
        pucks_wh.append(SimpleNamespace(id=f"d{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cx, cy = int(px), int(py)
        cv2.circle(img_wh, (cx, cy), r_px, (48, 48, 48), -1)
        if i == 0:
            cv2.ellipse(img_wh, (cx + 4, cy), (r_px - 5, r_px - 4), 0, -65, 65, (255, 255, 255), 4)
    for i in range(2):
        gx, gy = -8.0 + i * 10.0, 7.0
        pucks_wh.append(SimpleNamespace(id=f"w{i}", x=gx, y=gy))
        px, py = sc.px(gx, gy)
        cx, cy = int(px), int(py)
        cv2.circle(img_wh, (cx, cy), r_px, (195, 222, 232), -1)
        cv2.circle(img_wh, (cx, cy), max(4, int(round(0.55 * r_px))), (45, 45, 45), -1)
    cols_wh, _ = bot.read_colors({"tl": "0xwhgl", "pucks": pucks_wh}, img=img_wh)
    assert all(cols_wh[f"d{i}"] == "side0" for i in range(2)), cols_wh
    assert all(cols_wh[f"w{i}"] == "side1" for i in range(2)), cols_wh

    # 3. Single-team collapse on an uncached tl must not poison _match_cols.
    img_one = _make_board_img(sc)
    cv2.circle(img_one, (lx, ly), 13, (48, 48, 48), -1)
    cv2.circle(img_one, (rx, ry), 13, (235, 235, 235), -1)
    pucks_one = [SimpleNamespace(id=f"o{i}", x=-6.0 + i * 6.0, y=-5.0) for i in range(3)]
    for p in pucks_one:
        px, py = sc.px(p.x, p.y)
        cv2.circle(img_one, (int(px), int(py)), r_px, (48, 48, 48), -1)
    cols_one, _ = bot.read_colors({"tl": "0xsingle", "pucks": pucks_one}, img=img_one)
    assert all(v == "side0" for v in cols_one.values()), cols_one
    assert "0xsingle" not in bot._match_cols


def test_evdev_drag_start_hold_warmup_and_nonboard_no_flip():
    import subprocess
    from unittest.mock import patch
    from carrom_rl import android_bridge
    from carrom_rl.config import load_board_config
    from carrom_rl.emu_play import BASELINE_HALF, BASELINE_Y, emu_board_config
    from carrom_rl.planner import ShotPlanner

    # 1. drag_path holds initial DOWN touch (0.045s) on evdev so LDPlayer registers slider drags cleanly.
    ok = subprocess.CompletedProcess([], 0, b"", b"")
    ab = android_bridge.AdbBridge.__new__(android_bridge.AdbBridge)
    ab.adb_path = "adb"
    ab.serial = "emulator-5554"
    ab._supports_motionevent = False
    ab._evdev = {
        "path": "/dev/input/event2", "raw_x_min": 0, "raw_x_max": 1599,
        "raw_y_min": 0, "raw_y_max": 899, "orientation": 3, "dev_w": 900, "dev_h": 1600,
        "fmt": "<qqHHi", "use_su": False,
    }
    ab._evdev_checked = True
    ab._evdev_tid = 1
    ab.touch = None
    sent_scripts = []
    with patch.object(android_bridge, "_run_adb", side_effect=lambda _cmd, _t, check=False, input_data=None: sent_scripts.append(input_data.decode()) or ok):
        ab.drag_path([(450.0, 1380.0), (350.0, 1380.0)], step_s=0.02, hold_ms=150)
    assert "sleep 0.045" in sent_scripts[0], sent_scripts[0]

    # 2. select_live_tl must never flip gm.flip while a non-board screen (menu / VS popup) is visible.
    sc = Screen(900, 1600, 1.0)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = sc
    menu_img = np.full((1600, 900, 3), [35, 35, 110], dtype=np.uint8)
    cand = {
        "tl": "0xvs",
        "score": 2,
        "strikers": [SimpleNamespace(id="s0", x=0.0, y=BASELINE_Y, vx=0.0, vy=0.0, moving=False)],
        "pucks": [SimpleNamespace(id="p0", x=0.0, y=0.0, vx=0.0, vy=0.0, moving=False)],
    }
    bot.gm = SimpleNamespace(
        flip=False,
        candidates=lambda: [cand],
        use_tl=lambda addr: True,
    )
    bot._flip_cand = EmuBot._flip_cand
    bot.select_live_tl(img=menu_img)
    assert bot.gm.flip is False

    # 3. move_striker clamps reverse jogs inside slider track and exits once within retry tolerance (0.22).
    bot.ecfg = {"slider_px_per_unit": sc.S}
    xs = iter([-19.2, -19.35, -19.35, -19.35, -19.35])
    drags = []
    bot.adb = SimpleNamespace(drag_path=lambda pts, **kw: drags.append(pts))
    bot.gm = SimpleNamespace(
        state=lambda: {"strikers": [SimpleNamespace(x=next(xs, -19.35), y=-BASELINE_Y, moving=False)]},
    )
    bot.active_side = EmuBot.active_side
    x_res = bot.move_striker(0, -19.5)
    assert x_res is not None and abs(x_res - (-19.35)) < 1e-6 and len(drags) == 1
    x_lo = sc.cx - BASELINE_HALF * sc.S
    x_hi = sc.cx + BASELINE_HALF * sc.S
    assert all(x_lo - 1e-6 <= p[0] <= x_hi + 1e-6 for p in drags[0]), drags[0]

    # 4. ShotPlanner.warmup() works cleanly in single- and multi-worker modes.
    cfg = emu_board_config(load_board_config(), "standard")
    pl1 = ShotPlanner(cfg, workers=1)
    try:
        pl1.warmup()
    finally:
        pl1.close()
    pl2 = ShotPlanner(cfg, workers=2)
    try:
        pl2.warmup()
        assert pl2._pool is not None
    finally:
        pl2.close()


if __name__ == "__main__":
    import inspect

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")

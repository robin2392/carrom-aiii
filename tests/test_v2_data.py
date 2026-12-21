"""Unit and validation tests for Vision v2 synthetic data, layouts, and HUD crop alignment.

Run:  .venv\\Scripts\\python.exe tests/test_v2_data.py
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carrom_rl import synth, v2_data, v2_model, vision2
from carrom_rl.config import AndroidLayout


@contextmanager
def _ephemeral_sprite_fixture():
    """Temporary unit-test sprite fixture used ONLY because real APK assets are absent locally."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)

        def save(name: str, rgba: np.ndarray) -> None:
            cv2.imwrite(str(d / f"{name}-mcHD.png"), rgba)

        # Shadow & shine (square BGRA sprites)
        sz = 96
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        rr = np.hypot(xx - sz / 2, yy - sz / 2)
        shad = np.zeros((sz, sz, 4), np.uint8)
        shad[:, :, 3] = np.clip((44 - rr) * 5, 0, 120).astype(np.uint8)
        save("Puck_Shadow", shad)

        shine = np.zeros((sz, sz, 4), np.uint8)
        shine[:, :, :3] = 255
        shine[:, :, 3] = np.clip((34 - rr) * 3, 0, 45).astype(np.uint8)
        save("Puck_Shines", shine)

        def make_coin(name: str, bgr_in: tuple[int, int, int], bgr_rim: tuple[int, int, int]) -> None:
            sp = np.zeros((sz, sz, 4), np.uint8)
            in_disk = rr <= 36
            in_core = rr <= 24
            sp[in_disk, :3] = bgr_rim
            sp[in_core, :3] = bgr_in
            sp[in_disk, 3] = 255
            save(name, sp)

        make_coin("Puck_White_Base", (235, 225, 200), (195, 185, 160))
        make_coin("Puck_Black_Base", (40, 40, 45), (25, 25, 28))
        make_coin("Puck_Blue_Base", (210, 90, 35), (150, 50, 15))
        make_coin("Puck_Gold_Base", (35, 195, 240), (20, 130, 190))
        make_coin("Puck_Green_Base", (50, 190, 60), (25, 120, 35))
        make_coin("Puck_Base_Red", (45, 45, 225), (30, 30, 165))
        make_coin("Puck_Queen_Base", (70, 50, 235), (40, 25, 175))
        make_coin("Striker_1_Base", (245, 245, 245), (40, 170, 230))
        make_coin("Striker_2_Base", (60, 220, 240), (20, 120, 190))

        # Board tables (train + val)
        for tname, col in (("Paris_Stage", (130, 175, 210)), ("London_Arena", (110, 160, 195)),
                           ("Riyadh_Centre", (140, 185, 215)), ("Mumbai_Bazaar", (120, 165, 200))):
            tab = np.full((512, 512, 4), (*col, 255), np.uint8)
            cv2.rectangle(tab, (24, 24), (488, 488), (60, 85, 120, 255), 8)
            save(f"Table_{tname}", tab)

        old_dirs = synth.ASSET_DIRS
        synth.ASSET_DIRS = (d,)
        synth.load_sprite.cache_clear()
        v2_data.asset_split.cache_clear()
        try:
            yield d
        finally:
            synth.ASSET_DIRS = old_dirs
            synth.load_sprite.cache_clear()
            v2_data.asset_split.cache_clear()


def _verify_layout_geometry(lay: dict) -> None:
    placed: list[tuple[float, float, float]] = []
    for key in ("a", "b"):
        for x, y in lay[key]:
            assert abs(x) <= v2_data.CUSHION - synth.PUCK_R + 1e-6
            assert abs(y) <= v2_data.CUSHION - synth.PUCK_R + 1e-6
            for sx in (-1, 1):
                for sy in (-1, 1):
                    assert math.hypot(x - sx * v2_data.POCKET, y - sy * v2_data.POCKET) >= 2.6 - 1e-6
            for qx, qy, qr in placed:
                assert math.hypot(x - qx, y - qy) >= synth.PUCK_R + qr - 1e-6
            placed.append((x, y, synth.PUCK_R))
    if lay.get("q") is not None:
        qx, qy = lay["q"]
        assert abs(qx) <= v2_data.CUSHION - synth.PUCK_R + 1e-6
        assert abs(qy) <= v2_data.CUSHION - synth.PUCK_R + 1e-6
        for ox, oy, orad in placed:
            assert math.hypot(qx - ox, qy - oy) >= synth.PUCK_R + orad - 1e-6
        placed.append((qx, qy, synth.PUCK_R))
    if lay.get("s") is not None:
        sx0, sy0 = lay["s"]
        assert abs(sx0) <= v2_data.CUSHION - synth.STRIKER_R + 1e-6
        assert abs(sy0) <= v2_data.CUSHION - synth.STRIKER_R + 1e-6
        for ox, oy, orad in placed:
            assert math.hypot(sx0 - ox, sy0 - oy) >= synth.STRIKER_R + orad - 1e-6


def test_hud_aspect_ratio_and_real_frames():
    cal_path = ROOT / "configs" / "phone_calibration.json"
    if not cal_path.exists():
        return
    cfg = json.loads(cal_path.read_text())["devices"]["ZA223GP8SK_1272x2772"]
    lay = AndroidLayout.from_dict(cfg)

    # Multi-aspect blank-frame fallbacks stay inside safe top HUD band
    lay_emu = AndroidLayout(screen_w=900, screen_h=1600, board_left=25, board_top=358, board_width=850, board_height=850)
    l_e, r_e = vision2.resolve_hud_positions(None, lay_emu, (450.0, 783.0, 11.48), mode="auto")
    assert 200 <= l_e[1] <= 260 and abs(l_e[1] - r_e[1]) < 1.0

    l_p, r_p = vision2.resolve_hud_positions(None, lay, (636.5, 1429.5, 16.3), mode="auto")
    assert 415 <= l_p[1] <= 475

    # Real 1272x2772 frames (clean, tooltip-occluded, emoji-occluded) align symmetrically on actual coin icons (~461 px)
    frames = [
        ROOT / "data" / "runs" / "20261218-044434" / "shot_0001_pre.png",
        ROOT / "data" / "phone_frames" / "shots" / "20261218-001446.jpg",
        ROOT / "data" / "phone_frames" / "shots" / "20261218-001554.jpg",
        ROOT / "data" / "last_shot.png",
    ]
    for fp in frames:
        if not fp.exists():
            continue
        im = cv2.imread(str(fp))
        l_leg, _ = vision2.resolve_hud_positions(im, lay, mode="legacy")
        l_auto, r_auto = vision2.resolve_hud_positions(im, lay, mode="auto")
        assert abs(l_leg[1] - 417.5) < 1.0
        assert 454.0 <= l_auto[1] <= 468.0 and 454.0 <= r_auto[1] <= 468.0, (fp.name, l_auto, r_auto)

    # Check team certainty sharpness & classification on ONNX detector when model exists
    if vision2.available() and (ROOT / "data" / "phone_frames" / "shots" / "20261218-001446.jpg").exists():
        im = cv2.imread(str(ROOT / "data" / "phone_frames" / "shots" / "20261218-001446.jpg"))
        d_leg = vision2.VisionV2Detector(hud_mode="legacy")
        d_auto = vision2.VisionV2Detector(hud_mode="auto")
        d_leg.detect_frame(im, lay)
        r_auto = d_auto.detect_frame(im, lay)
        conf_leg = float(np.mean([abs(c["p_ours"] - 0.5) for c in d_leg.last_diag["coins"]]))
        conf_auto = float(np.mean([abs(c["p_ours"] - 0.5) for c in d_auto.last_diag["coins"]]))
        assert conf_auto >= 0.48 and conf_auto >= conf_leg, (conf_leg, conf_auto)
        assert len(r_auto.p0_pucks or []) == 5 and len(r_auto.p1_pucks or []) == 6


def test_rail_pinned_and_touching_layouts_vs_legacy():
    import dataclasses

    rng_leg = np.random.default_rng(123)
    rng_enh = np.random.default_rng(123)
    cfg_leg = dataclasses.replace(v2_data.LEGACY_CONFIG, real_layout_prob=0.0, rack_layout_prob=0.0)
    cfg_enh = dataclasses.replace(v2_data.ENHANCED_CONFIG, real_layout_prob=0.0, rack_layout_prob=0.0)
    rail_thresh = v2_data.CUSHION - synth.PUCK_R - 0.25  # within 0.25 game units of cushion
    leg_rail = enh_rail = 0
    leg_touch = enh_touch = 0
    sides_hit = {"top": 0, "left": 0, "right": 0}
    n_trials = 300
    for _ in range(n_trials):
        ll = v2_data.random_layout(rng_leg, config=cfg_leg)
        le = v2_data.random_layout(rng_enh, config=cfg_enh)
        _verify_layout_geometry(ll)
        _verify_layout_geometry(le)

        for is_enh, lay in ((False, ll), (True, le)):
            pts = lay["a"] + lay["b"] + ([lay["q"]] if lay["q"] else [])
            r_cnt = sum(1 for x, y in pts if abs(x) >= rail_thresh or abs(y) >= rail_thresh)
            t_cnt = 0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) <= 2 * synth.PUCK_R + 0.16:
                        t_cnt += 1
            if is_enh:
                enh_rail += r_cnt
                enh_touch += t_cnt
                for x, y in pts:
                    if y >= rail_thresh:
                        sides_hit["top"] += 1
                    if x <= -rail_thresh:
                        sides_hit["left"] += 1
                    if x >= rail_thresh:
                        sides_hit["right"] += 1
            else:
                leg_rail += r_cnt
                leg_touch += t_cnt

    assert enh_rail > leg_rail * 2, (leg_rail, enh_rail)
    assert enh_touch > leg_touch * 1.3, (leg_touch, enh_touch)
    assert all(sides_hit[s] > 10 for s in ("top", "left", "right")), sides_hit


def test_coin_glare_is_localized_and_bounded():
    rng = np.random.default_rng(7)
    img = np.full((256, 256, 3), 40.0, np.float32)
    labels = [
        {"cx": 80.0, "cy": 80.0, "r": 30.0, "cls": "coin", "team": 0},
        {"cx": 180.0, "cy": 160.0, "r": 30.0, "cls": "coin", "team": 1},
    ]
    cfg = v2_data.SynthConfig(glare_prob=1.0, glare_piece_frac=(1.0, 1.0))
    v2_data._apply_coin_glare(img, labels, rng, cfg)
    yy, xx = np.mgrid[0:256, 0:256]
    outside = (np.hypot(xx - 80.0, yy - 80.0) > 32.0) & (np.hypot(xx - 180.0, yy - 160.0) > 32.0)
    assert np.allclose(img[outside], 40.0), "glare leaked outside coin masks"
    inside_diff = np.abs(img[~outside] - 40.0).max()
    assert inside_diff > 80.0, "glare failed to add specular highlight"
    # Identity guard: not all pixels of each coin disk are whited out
    for c in labels:
        in_c = np.hypot(xx - c["cx"], yy - c["cy"]) <= 0.9 * c["r"]
        unbright = (img[in_c].mean(axis=1) < 120.0).mean()
        assert unbright > 0.30, unbright


def test_pipeline_scales_hud_and_model_compatibility():
    with _ephemeral_sprite_fixture():
        # Verify LEGACY_CONFIG preserves [8.0, 15.0] scale range
        rng_l = np.random.default_rng(42)
        scales_leg = [v2_data.make_sample(rng_l, "train", config=v2_data.LEGACY_CONFIG)["meta"]["scale"] for _ in range(40)]
        assert 8.0 <= min(scales_leg) and max(scales_leg) <= 15.0

        # Verify ENHANCED_CONFIG generates valid [8.0, 18.0] samples, >15.5 phone scales, and VisionV2 tensor parity
        enc = v2_data.gen_encoded(99, 60, "train", config=v2_data.ENHANCED_CONFIG)
        assert len(enc) == 60
        scales_enh = [s["meta"]["scale"] for s in enc]
        assert min(scales_enh) >= 8.0 and max(scales_enh) <= 18.0
        assert any(15.8 <= s <= 17.5 for s in scales_enh), scales_enh

        # Round-trip decode -> VisionV2 target construction, forward pass, and loss computation
        net = v2_model.VisionV2(pretrained=False).eval()
        boards, icons_list = [], []
        tg_list = []
        for s in enc[:4]:
            b = cv2.imdecode(np.frombuffer(s["board"], np.uint8), cv2.IMREAD_COLOR)
            ic = cv2.imdecode(np.frombuffer(s["icons"], np.uint8), cv2.IMREAD_COLOR)
            assert b.shape == (512, 512, 3) and ic.shape == (48, 96, 3)
            tg = v2_model.build_targets(s["pieces"].tolist(), s["pockets"].tolist())
            assert tg["heat"].shape == (4, 128, 128)
            assert tg["off"].ndim == 2 and tg["off"].shape[1] == 2
            assert len(tg["ind"]) == len(tg["team"]) == len(tg["team_m"]) == len(tg["off"])
            assert np.isfinite(tg["heat"]).all() and np.isfinite(tg["off"]).all()
            tg_list.append(tg)
            boards.append(b.transpose(2, 0, 1).astype(np.float32))
            icons_list.append(np.stack([ic[:, :48], ic[:, 48:]]).transpose(0, 3, 1, 2).astype(np.float32))
        with torch.no_grad():
            out = net(torch.from_numpy(np.stack(boards)), torch.from_numpy(np.stack(icons_list)))
            hp, op, tp = out
            assert hp.shape == (4, 4, 128, 128) and op.shape == (4, 2, 128, 128) and tp.shape == (4, 1, 128, 128)
            batch_tg = {
                "heat": torch.from_numpy(np.stack([t["heat"] for t in tg_list])),
                "ind": [torch.from_numpy(t["ind"]) for t in tg_list],
                "off": [torch.from_numpy(t["off"]) for t in tg_list],
                "team": [torch.from_numpy(t["team"]) for t in tg_list],
                "team_m": [torch.from_numpy(t["team_m"]) for t in tg_list],
            }
            loss, _ = v2_model.loss_fn(out, batch_tg)
            assert torch.isfinite(loss) and float(loss) > 0.0


def test_synth_hue_shift_val_and_warmth():
    base = np.full((32, 32, 4), (100, 150, 200, 255), np.float32)
    assert synth.hue_shift(base, 0.0, 1.0, 1.0, 0.0) is base
    warmer = synth.hue_shift(base, 0.0, 1.0, 0.9, 0.12)
    assert warmer[:, :, 2].mean() > warmer[:, :, 0].mean()
    assert warmer[:, :, 3].mean() == 255.0


def test_slider_false_positive_guard_wait_status_and_v2_fallback():
    from types import SimpleNamespace
    from carrom_rl import vision

    # 1. HUD prize-coin false positive at top_slider_y (saturated yellow spike on dark background -> val_diff <= 0)
    lay = AndroidLayout(
        screen_w=1272, screen_h=2772,
        board_left=22, board_top=816, board_width=1229, board_height=1227,
        slider_x_min=285, slider_x_max=988, slider_y=2459, top_slider_y=328,
    )
    frame = np.full((2772, 1272, 3), (20, 20, 80), np.uint8)
    # Paint bright yellow cluster inside top_slider_y strip WITHOUT brightening full background (val_diff <= 0)
    frame[305:350, 610:670] = (40, 220, 240)
    t_act, _, _, t_vd = vision.read_slider_state(frame, lay, player=1)
    assert not t_act and t_vd <= 20.0, (t_act, t_vd)

    # Active bottom slider track + bright knob still registers cleanly
    frame[2435:2485, 285:988] = (75, 115, 155)
    frame[2435:2485, 610:665] = (230, 230, 230)
    b_act, b_kx, _, b_vd = vision.read_slider_state(frame, lay, player=0)
    assert b_act and b_vd >= 70.0 and b_kx is not None, (b_act, b_kx, b_vd)

    # Bright-green 250k tablecloth where background V > track V (vd <= 0) must still detect active bright knob
    green_act = np.full((2772, 1272, 3), (105, 150, 20), np.uint8)
    green_act[2435:2485, 285:988] = (50, 80, 130)
    green_act[2435:2485, 610:665] = (240, 240, 240)
    g_act, g_kx, _, g_vd = vision.read_slider_state(green_act, lay, player=0)
    assert g_act and g_vd < 0 and g_kx is not None, (g_act, g_kx, g_vd)

    # Dimmed/inactive knob on the same bright-green tablecloth must stay inactive
    green_ina = green_act.copy()
    green_ina[2435:2485, 610:665] = (140, 150, 160)
    gi_act, _, _, _ = vision.read_slider_state(green_ina, lay, player=0)
    assert not gi_act

    # 250k bright-green tablecloth with active opaque wood bar (trk_V ~ 155, vd ~ 6) + dark/colored Lion striker
    # (low white_knob_frac, val_diff <= 10) must detect active=True, while green translucent inactive bar stays False.
    green_lion = np.full((2772, 1272, 3), (106, 147, 2), np.uint8)
    green_lion[2435:2485, 285:988] = (85, 118, 160)
    green_lion[2435:2485, 610:665] = (40, 85, 165)
    gl_act, gl_kx, _, gl_vd = vision.read_slider_state(green_lion, lay, player=0)
    assert gl_act and gl_vd < 20.0 and gl_kx is not None, (gl_act, gl_kx, gl_vd)
    green_lion_ina = green_lion.copy()
    green_lion_ina[2435:2485, 285:988] = (100, 137, 63)
    green_lion_ina[2435:2485, 610:665] = (90, 125, 100)
    gli_act, _, _, _ = vision.read_slider_state(green_lion_ina, lay, player=0)
    assert not gli_act

    # Vignette-shaded wood track (dark ends [35,75,120] -> bright center [85,130,180]) with Lion knob
    # must track true knob_x near 637 without being pulled 250+ px toward the shaded left endcap.
    vig = np.full((2772, 1272, 3), (106, 147, 2), np.uint8)
    xs = np.linspace(-1.0, 1.0, 988 - 285, dtype=np.float32)
    shade = np.clip(1.0 - 0.55 * (xs ** 2), 0.35, 1.0)
    trk_rgb = (shade[:, None] * np.array([85.0, 130.0, 180.0], np.float32))[None, :, :].astype(np.uint8)
    vig[2435:2485, 285:988] = trk_rgb
    vig[2435:2485, 608:666] = (40, 85, 165)
    v_act, v_kx, _, _ = vision.read_slider_state(vig, lay, player=0)
    assert v_act and v_kx is not None and abs(v_kx - 637.0) <= 10.0, (v_act, v_kx)

    # 2. wait_for_turn_ready populates diagnostic summary on timeout
    frames = iter([frame, frame, frame, frame])
    fake_det = SimpleNamespace(
        detect_frame=lambda _f, _l: vision.DetectionResult(
            pucks=[(0.5, 0.5)], queen=None, striker=(0.45, 0.84),
            slider_active=False, slider_knob_x=None, slider_knob_y=None,
            raw_boxes=[], obscured=False,
        ),
        last_diag={"n_mid": 0},
    )
    status = {}
    out = vision.wait_for_turn_ready(
        lambda: next(frames, frame), fake_det, lay, settle_gap_s=0.01, max_wait_s=0.04, status_out=status
    )
    assert out is None and "opponent turn" in status.get("summary", ""), status

    # 3. VisionV2Detector falls back to active slider knob when striker is masked out on a real phone frame
    real_shot = ROOT / "data" / "runs" / "20261218-044434" / "shot_0001_pre.png"
    if vision2.available() and real_shot.exists():
        img = cv2.imread(str(real_shot))
        det = vision2.VisionV2Detector()
        base_r = det.detect_frame(img, lay)
        assert base_r.striker is not None
        # Erase detected striker region with nearby wood color to force slider fallback
        sx_px, sy_px = det.to_screen(*base_r.striker, lay)
        masked = img.copy()
        x0, y0 = int(sx_px) - 55, int(sy_px) - 55
        masked[y0:y0 + 110, x0:x0 + 110] = masked[y0 - 20, x0 - 20]
        det.geom = None
        fb_r = det.detect_frame(masked, lay)
        assert fb_r.striker_on_baseline and fb_r.slider_active
        assert abs(fb_r.striker[0] - base_r.striker[0]) < 0.03
        assert det.last_diag["striker"]["slider_fallback"] is True


def test_v1_packed_break_selects_high_power():
    from carrom_rl.config import RewardConfig, load_board_config
    from carrom_rl.planner import Board, ShotPlanner
    from carrom_rl.state_encoder import decode_action

    cfg = load_board_config("models/physics.json")
    # 12-coin opening rack (matching Freestyle/6-coin break layout)
    angles = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    pts = [(0.5 + 0.055 * math.cos(a), 0.5 + 0.055 * math.sin(a)) for a in angles]
    board = Board(own=pts[:6], opp=pts[6:], queen=None, must_cover=False)
    assert ShotPlanner._is_packed_rack(board) is True
    pl = ShotPlanner(cfg, workers=1, seed=0, strategy="v1", lookahead_k=10, lookahead_samples=60)
    try:
        res = pl.plan(board)
        b_pos, ang, pwr = decode_action(res.action, cfg)
        assert pwr >= 0.80, (b_pos, math.degrees(ang), pwr, res.source, res.shot_type)
    finally:
        pl.close()


def test_post_shot_top_despawn_guard_and_hud_emoji_cache():
    from types import SimpleNamespace
    from carrom_rl import vision

    lay = AndroidLayout(
        screen_w=1272, screen_h=2772,
        board_left=22, board_top=816, board_width=1229, board_height=1227,
        slider_x_min=285, slider_x_max=988, slider_y=2459, top_slider_y=328,
    )
    blank = np.zeros((2772, 1272, 3), np.uint8)

    # 1. Brief top despawn (y=0.885 or y=0.85 followed within 0.05s by real bottom turn) must return bottom turn, not top!
    seq = iter([
        vision.DetectionResult(pucks=[(0.5, 0.5)], queen=None, striker=(0.196, 0.885), slider_active=False, slider_knob_x=None, slider_knob_y=None, raw_boxes=[]),
        vision.DetectionResult(pucks=[(0.5, 0.5)], queen=None, striker=(0.562, 0.850), slider_active=False, slider_knob_x=None, slider_knob_y=None, raw_boxes=[]),
        vision.DetectionResult(pucks=[(0.5, 0.5)], queen=None, striker=(0.500, 0.158), slider_active=True, slider_knob_x=635.0, slider_knob_y=2459.0, raw_boxes=[]),
    ])
    fake_det = SimpleNamespace(detect_frame=lambda _f, _l: next(seq), last_diag={})
    res = vision.wait_for_turn_ready(
        lambda: blank, fake_det, lay, settle_gap_s=0.01, max_wait_s=1.0, both_sides=True, confirm_top_s=0.15
    )
    assert res is not None and res[1].active_player == 0 and res[1].slider_active, res

    # Real steady opponent turn on tight top baseline [0.815..0.865] across confirm_top_s returns active_player == 1
    steady_top = vision.DetectionResult(
        pucks=[(0.5, 0.5)], queen=None, striker=(0.50, 0.842), slider_active=False,
        slider_knob_x=None, slider_knob_y=None, raw_boxes=[],
    )
    res_opp = vision.wait_for_turn_ready(
        lambda: blank, SimpleNamespace(detect_frame=lambda _f, _l: steady_top, last_diag={}),
        lay, settle_gap_s=0.01, max_wait_s=0.5, both_sides=True, confirm_top_s=0.04,
    )
    assert res_opp is not None and res_opp[1].active_player == 1

    # 2. HUD chat-emoji occlusion cache preserves team split across real shot_0008_pre -> shot_0008_post and 001446 -> 001554
    p8_pre = ROOT / "data" / "runs" / "20261218-230254" / "shot_0008_pre.png"
    p8_post = ROOT / "data" / "runs" / "20261218-230254" / "shot_0008_post.png"
    if vision2.available() and p8_pre.exists() and p8_post.exists():
        det = vision2.VisionV2Detector()
        r_pre = det.detect_frame(cv2.imread(str(p8_pre)), lay)
        assert len(r_pre.p0_pucks or []) == 3 and len(r_pre.p1_pucks or []) == 4
        r_post = det.detect_frame(cv2.imread(str(p8_post)), lay)
        assert det.last_diag["hud_cached"] == [False, True], det.last_diag["hud_cached"]
        # Previously flipped to p0=6, p1=0 (fake foul); with cached HUD1 should recover exact 2 vs 4
        assert len(r_post.p0_pucks or []) == 2 and len(r_post.p1_pucks or []) == 4, (
            len(r_post.p0_pucks or []), len(r_post.p1_pucks or [])
        )

    # 3. _vote_teams handles early/multi-frame turn-start glint without rounding 0.5 -> wrong team
    if vision2.available():
        d_vote = vision2.VisionV2Detector()
        S = 16.3
        for seq in (
            (0.0, 1.0),
            (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 0.0, 0.0),
        ):
            d_vote.tracks.clear()
            for p_raw in seq:
                coins = [{"sx": 500.0, "sy": 500.0, "p_ours": p_raw}]
                d_vote._vote_teams(coins, S)
            assert coins[0]["p_ours"] > 0.5, (seq, coins[0])

    # 4. Scored pot with striker briefly paused near top baseline (Shot 19 pattern) recovers bottom turn cleanly
    import play as play_mod
    from carrom_rl.planner import Board

    board = Board(own=[(0.07, 0.84), (0.60, 0.52)], opp=[(0.43, 0.20)], queen=None, must_cover=False)
    pre_respawn = vision.DetectionResult(
        pucks=[(0.60, 0.52), (0.43, 0.20)], queen=None, striker=(0.257, 0.860),
        slider_active=False, slider_knob_x=None, slider_knob_y=None, raw_boxes=[],
        p0_pucks=[(0.60, 0.52)], p1_pucks=[(0.43, 0.20)], has_distinct_sides=True,
    )
    respawned_bot = vision.DetectionResult(
        pucks=[(0.60, 0.52), (0.43, 0.20)], queen=None, striker=(0.50, 0.16),
        slider_active=True, slider_knob_x=635.0, slider_knob_y=2459.0, raw_boxes=[],
        p0_pucks=[(0.60, 0.52)], p1_pucks=[(0.43, 0.20)], has_distinct_sides=True,
    )
    recheck_seq = iter([pre_respawn, respawned_bot, respawned_bot])
    recheck_det = SimpleNamespace(detect_frame=lambda _f, _l: next(recheck_seq, respawned_bot), last_diag={})
    _, _, out_det, cached, post_own, _, _, bg, ts, sc, fl = play_mod._resolve_post_shot_state(
        lambda: blank, recheck_det, lay, (blank, pre_respawn), blank, pre_respawn,
        player=0, board=board, both_sides=False, recheck_wait_s=0.3, confirm_top_s=0.2, settle_gap_s=0.01,
    )
    assert out_det.active_player == 0 and cached is not None
    assert len(post_own) == 1 and sc and not ts and not fl and not bg

    # Genuine foul staying on top baseline still flags foul=True and does not cache opponent turn
    top_steady = SimpleNamespace(detect_frame=lambda _f, _l: pre_respawn, last_diag={})
    _, _, out_foul, cached_foul, _, _, _, bg_f, ts_f, sc_f, fl_f = play_mod._resolve_post_shot_state(
        lambda: blank, top_steady, lay, (blank, pre_respawn), blank, pre_respawn,
        player=0, board=board, both_sides=False, recheck_wait_s=0.15, confirm_top_s=0.04, settle_gap_s=0.01,
    )
    assert out_foul.active_player == 1 and cached_foul is None and sc_f and ts_f and fl_f and not bg_f

    # Match exit (lobby screen after winning pot) triggers board_gone=True, foul=False
    lobby_det = vision.DetectionResult(
        pucks=[], queen=None, striker=None, slider_active=False, slider_knob_x=None, slider_knob_y=None,
        raw_boxes=[], obscured=True, p0_pucks=[], p1_pucks=[], has_distinct_sides=True,
    )
    win_det = SimpleNamespace(last_diag={"pockets": []}, detect_frame=lambda _f, _l: lobby_det)
    _, _, _, cached_w, _, _, _, bg_w, ts_w, sc_w, fl_w = play_mod._resolve_post_shot_state(
        lambda: blank, win_det, lay, (blank, pre_respawn), blank, pre_respawn,
        player=0, board=board, both_sides=False, recheck_wait_s=0.03, confirm_top_s=0.2, settle_gap_s=0.01,
    )
    assert bg_w and not fl_w and not ts_w and sc_w and cached_w is None

    # YOU WIN / Coin Rewards overlay with all 4 pockets visible (Shot 10 & 21 pattern) must NOT log foul when post_own==0
    last_coin_board = Board(own=[(0.60, 0.52)], opp=[(0.43, 0.20)], queen=None, must_cover=False)
    you_win_det = vision.DetectionResult(
        pucks=[(0.43, 0.20)], queen=None, striker=(0.56, 0.875),
        slider_active=True, slider_knob_x=641.0, slider_knob_y=328.0, raw_boxes=[],
        obscured=False, p0_pucks=[], p1_pucks=[(0.43, 0.20)], has_distinct_sides=True,
    )
    yw_mock = SimpleNamespace(last_diag={"pockets": [1, 2, 3, 4]}, detect_frame=lambda _f, _l: you_win_det)
    _, _, _, cached_yw, _, _, _, bg_yw, ts_yw, sc_yw, fl_yw = play_mod._resolve_post_shot_state(
        lambda: blank, yw_mock, lay, (blank, you_win_det), blank, you_win_det,
        player=0, board=last_coin_board, both_sides=False, recheck_wait_s=0.05, confirm_top_s=0.02, settle_gap_s=0.01,
    )
    assert bg_yw and not fl_yw and not ts_yw and sc_yw and cached_yw is None

    # Genuine foul on last coin (brief "Foul!" popup then penalty coin returns to board) still reports foul=True
    foul_modal = vision.DetectionResult(
        pucks=[(0.43, 0.20)], queen=None, striker=None,
        slider_active=False, slider_knob_x=None, slider_knob_y=None, raw_boxes=[],
        obscured=True, p0_pucks=[], p1_pucks=[(0.43, 0.20)], has_distinct_sides=True,
    )
    returned_coin = vision.DetectionResult(
        pucks=[(0.50, 0.50), (0.43, 0.20)], queen=None, striker=(0.50, 0.84),
        slider_active=False, slider_knob_x=None, slider_knob_y=None, raw_boxes=[],
        obscured=False, p0_pucks=[(0.50, 0.50)], p1_pucks=[(0.43, 0.20)], has_distinct_sides=True,
    )
    foul_last_seq = iter([foul_modal, returned_coin, returned_coin])
    foul_last_mock = SimpleNamespace(last_diag={"pockets": [1, 2, 3, 4]}, detect_frame=lambda _f, _l: next(foul_last_seq, returned_coin))
    _, _, _, cached_fl, po_fl, _, _, bg_fl, ts_fl, _, fl_fl = play_mod._resolve_post_shot_state(
        lambda: blank, foul_last_mock, lay, None, blank, foul_modal,
        player=0, board=last_coin_board, both_sides=False, recheck_wait_s=0.3, confirm_top_s=0.04, settle_gap_s=0.01,
    )
    assert not bg_fl and len(po_fl) == 1 and ts_fl and fl_fl and cached_fl is None


def test_table_pocket_projection_power_band_and_lookahead():
    from dataclasses import replace
    from carrom_rl import game_physics as gp
    from carrom_rl.config import RewardConfig, load_board_config
    from carrom_rl.planner import Board, ShotPlanner, _after_chunk, _power_penalty

    cfg = load_board_config("models/physics.json")
    assert abs(cfg.baseline_y - (0.5 - 25.35 / 74.0)) < 1e-4
    assert abs(cfg.pocket_inset - (0.5 - 33.48 / 74.0)) < 1e-4
    assert abs(gp.POWER_OFFSET - (-0.045)) < 1e-6 and abs(gp.POWER_SCALE - 0.970) < 1e-6

    # Vision v2 resolves active standard table pocket span (33.48 -> striker game_y ~ 25.35)
    assert abs(vision2._table_pocket_xy() - 33.48) < 1e-4 or vision2._table_pocket_xy() in (33.1, 33.48)
    s01 = ROOT / "data" / "runs" / "20261220-165455" / "shot_0001_pre.png"
    b01 = ROOT / "data" / "runs" / "20261220-165455" / "shot_0001_board.json"
    if vision2.available() and s01.exists() and b01.exists():
        import json
        lay = AndroidLayout.from_dict(json.loads(b01.read_text(encoding="utf-8"))["layout"])
        det = vision2.VisionV2Detector()
        res = det.detect_frame(cv2.imread(str(s01)), lay)
        assert res.striker is not None and abs((0.5 - res.striker[1]) * 74.0 - 25.35) < 0.25, res.striker

    # Power band favors crisp [0.68, 0.85] shots over lip-stalling soft pulls
    assert _power_penalty(0.75) == 0.0 and _power_penalty(0.55) > _power_penalty(0.75)

    # _after_chunk respects coin_noise on noisy rollouts while leaving noiseless undisturbed
    bd = Board(own=[(0.62, 0.62)], opp=[(0.40, 0.50)], queen=None, must_cover=False)
    act = np.array([0.0, 0.45, 0.5], dtype=np.float32)
    out_zero = _after_chunk((replace(cfg, coin_noise=0.0), bd, [(act, (0.01, 0.02, 0.02))], RewardConfig(), 6.0))
    out_noisy = _after_chunk((replace(cfg, coin_noise=0.03), bd, [(act, (0.01, 0.02, 0.02))], RewardConfig(), 6.0))
    assert len(out_zero) == 1 and len(out_noisy) == 1 and out_zero[0][4] != out_noisy[0][4]

    # Physics lookahead batch works cleanly in strategy='v2'
    pl = ShotPlanner(cfg, workers=1, seed=0, n_wide=40, refine_rounds=1, n_final=4, n_rollouts=3,
                     lookahead_k=4, lookahead_samples=24, strategy="v2")
    try:
        r = pl.plan(bd)
        assert r.action.shape == (3,) and r.my_next_value >= 0.0 and r.opp_next_value >= 0.0
    finally:
        pl.close()


def test_emu_memory_evdev_and_active_side_guards():
    import subprocess
    from types import SimpleNamespace
    from unittest.mock import patch
    from carrom_rl import android_bridge, memory_bridge
    from carrom_rl.emu_play import BASELINE_Y, EmuBot, Screen

    # 1. GameMemory._parse_state & wait_capture guards
    gm = memory_bridge.GameMemory.__new__(memory_bridge.GameMemory)
    gm.flip = False
    parsed = gm._parse_state({
        "ok": True,
        "strikers": [
            {"id": "s_bad", "x": None, "y": -BASELINE_Y, "vx": 0.0, "vy": 0.0, "r": 2.55, "m": 8.2},
            {"id": "s_ok", "x": 1.5, "y": -BASELINE_Y, "vx": None, "vy": 0.0, "r": 2.55, "m": 8.2},
        ],
        "pucks": [
            {"id": "p_nan", "x": None, "y": None, "vx": 0.0, "vy": 0.0, "r": 1.91, "m": 5.0},
            {"id": "p_ok", "x": 3.0, "y": -4.0, "vx": 0.0, "vy": 0.0, "r": 1.91, "m": 5.0},
        ],
    })
    assert len(parsed["strikers"]) == 1 and parsed["strikers"][0].x == 1.5
    assert len(parsed["pucks"]) == 1 and parsed["pucks"][0].id == "p_ok"

    stopped = []
    gm.api = SimpleNamespace(
        get_capture=lambda: {"done": False, "started": False, "launch": None, "frames": []},
        stop_capture=lambda: stopped.append(True) or True,
    )
    cap = gm.wait_capture(timeout_s=5.0, start_timeout_s=0.05)
    assert cap is not None and not cap["started"] and stopped == [True]

    # 2. GameMemory.__init__ retries transient frida.TransportError
    import frida
    calls = []

    class FakeSession:
        def create_script(self, _src):
            return SimpleNamespace(load=lambda: None, exports_sync=object())
        def detach(self):
            pass

    def fake_attach(_pid):
        calls.append(1)
        if len(calls) < 2:
            raise frida.TransportError("agent connection closed unexpectedly")
        return FakeSession()

    fake_dev = SimpleNamespace(
        enumerate_applications=lambda: [SimpleNamespace(identifier=memory_bridge.PACKAGE, pid=3943)],
        attach=fake_attach,
    )
    with patch.object(frida, "get_device", return_value=fake_dev):
        gm2 = memory_bridge.GameMemory(device_id="emulator-5554")
    assert gm2.pid == 3943 and len(calls) == 2

    # 3. Android 9 silent motionevent failure & evdev touch mapping (orientation=3, 900x1600)
    bad = subprocess.CompletedProcess([], 0, b"", b"Error: Unknown command: motionevent\n")
    ok = subprocess.CompletedProcess([], 0, b"", b"")
    assert not android_bridge.AdbBridge._motionevent_ok(bad)
    assert android_bridge.AdbBridge._motionevent_ok(ok)

    dumpsys_sample = """Event Hub State:
  Devices:
    3: input
      Path: /dev/input/event2
Input Reader State:
  Device 3: input
    Touch Input Mapper (mode - direct):
      Raw Touch Axes:
        X: min=0, max=1599, flat=0, fuzz=0, resolution=0
        Y: min=0, max=899, flat=0, fuzz=0, resolution=0
      Viewport: displayId=0, orientation=3, logicalFrame=[0, 0, 900, 1600], physicalFrame=[0, 0, 900, 1600], deviceSize=[900, 1600]
"""
    ev = android_bridge.AdbBridge._parse_evdev_touch(dumpsys_sample)
    assert ev is not None and ev["path"] == "/dev/input/event2" and ev["orientation"] == 3
    assert android_bridge.AdbBridge._map_to_evdev(0, 0, ev) == (0, 899)
    assert android_bridge.AdbBridge._map_to_evdev(899, 1599, ev) == (1599, 0)

    ab = android_bridge.AdbBridge.__new__(android_bridge.AdbBridge)
    ab.adb_path = "adb"
    ab.serial = "emulator-5554"
    ab._supports_motionevent = False
    ab._evdev = {**ev, "fmt": "<qqHHi", "use_su": False}
    ab._evdev_checked = True
    ab._evdev_tid = 1
    ab.touch = None
    ab.last_touch_backend = "adb"
    sent_scripts = []
    with patch.object(android_bridge, "_run_adb", side_effect=lambda _cmd, _t, check=False, input_data=None: sent_scripts.append(input_data.decode()) or ok):
        ab.swipe(450, 1074, 450, 1220, duration_ms=150, hold_ms=65)
    assert "sleep 0.045" in sent_scripts[0]

    # 4. EmuBot.active_side rejects dual-baseline VS loading screens & _puck_screen_hits detects stale TL
    s_vs = {"strikers": [SimpleNamespace(x=0.0, y=-BASELINE_Y, moving=False), SimpleNamespace(x=0.0, y=BASELINE_Y, moving=False)]}
    assert EmuBot.active_side(s_vs) == (None, None)
    s_ok = {"strikers": [SimpleNamespace(x=0.0, y=-57.0, moving=False), SimpleNamespace(x=2.0, y=BASELINE_Y, moving=False)]}
    assert EmuBot.active_side(s_ok)[0] == 1

    bot = EmuBot.__new__(EmuBot)
    bot.screen = Screen(900, 1600, 1.0)
    wood = np.full((1600, 900, 3), [142, 186, 246], dtype=np.uint8)
    px, py = bot.screen.px(0.0, 0.0)
    wood[int(py) - 8 : int(py) + 8, int(px) - 8 : int(px) + 8] = [50, 50, 50]
    assert bot._puck_screen_hits({"pucks": [SimpleNamespace(x=0.0, y=0.0)]}, wood) == 1.0
    assert bot._puck_screen_hits({"pucks": [SimpleNamespace(x=10.0, y=10.0)]}, wood) == 0.0


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")

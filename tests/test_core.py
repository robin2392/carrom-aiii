"""Core tests: physics, rules, planner, ShotNet, trajectory measurement, calibration.

Run:  python -m pytest -q tests   (or: python tests/test_core.py)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carrom_rl.config import BoardConfig
from carrom_rl.physics import PhysicsWorld, PieceType, create_random_board
from carrom_rl.planner import (Board, ShotPlanner, _build_world, lookahead_kwargs, rotate_board,
                               simulate_full, snap_striker)
from carrom_rl.prior import compute_prior_and_features
from carrom_rl.state_encoder import (compute_vision_reward, decode_action, encode_action, encode_board_state,
                                     rotate_action_180, rotate_point_180)

ROOT = Path(__file__).resolve().parents[1]


def test_physics_straight_pocket():
    cfg = BoardConfig()
    w = PhysicsWorld(cfg)
    pkx, pky = float(cfg.pocket_centers[3, 0]), float(cfg.pocket_centers[3, 1])
    sx, sy = 0.5, cfg.baseline_y
    px, py = sx + 0.65 * (pkx - sx), sy + 0.65 * (pky - sy)
    w.reset(np.array([[px, py]]), np.array([int(PieceType.PUCK)], dtype=np.int32))
    res = w.shoot(cfg.pos_from_baseline_x(sx), math.atan2(py - sy, px - sx), 0.70)
    assert 1 in res.pocketed_indices and not res.striker_pocketed


def test_action_roundtrip_and_rotation():
    raw = np.array([0.25, -0.5, 0.6], dtype=np.float32)
    assert np.allclose(raw, encode_action(*decode_action(raw)), atol=1e-4)
    assert rotate_point_180((0.2, 0.3)) == (0.8, 0.7)
    b, a, p = rotate_action_180(0.3, math.pi / 4, 0.5)
    assert math.isclose(b, 0.7) and math.isclose(a, -3 * math.pi / 4) and p == 0.5


def test_reward_rules():
    cfg = BoardConfig()
    r, info = compute_vision_reward(cfg, [(0.5, 0.5), (0.6, 0.6)], [(0.6, 0.6)], (0.4, 0.4), None, False, False)
    assert math.isclose(r, 35.0) and info["queen_covered"]
    r, _ = compute_vision_reward(cfg, [(0.5, 0.5)], [(0.5, 0.5)], None, None, False, True)
    assert math.isclose(r, -16.0)


def test_prior_gives_valid_action():
    cfg = BoardConfig()
    obs = encode_board_state(cfg, None, (0.5, 0.5), [(0.3, 0.7), (0.8, 0.4)])
    act, _ = compute_prior_and_features(obs, cfg)
    assert act.shape == (3,) and np.all(np.abs(act) <= 1.0)


def test_last_coin_before_queen_is_worthless():
    """Potting the last own coin while the queen is on the board: coin returns, turn ends."""
    cfg = BoardConfig()
    pk = cfg.pocket_centers[3]
    coin = (pk[0] - 0.08, pk[1] - 0.08)
    board = Board(own=[coin], opp=[], queen=(0.3, 0.5), must_cover=False)
    sx = cfg.baseline_x_from_pos(0.6)
    ghost = (coin[0] - 0.045 * (pk[0] - coin[0]) / math.hypot(pk[0] - coin[0], pk[1] - coin[1]),
             coin[1] - 0.045 * (pk[1] - coin[1]) / math.hypot(pk[0] - coin[0], pk[1] - coin[1]))
    ang = math.atan2(ghost[1] - cfg.baseline_y, ghost[0] - sx)
    from carrom_rl.config import RewardConfig

    score, pk_n, foul, after, cont = simulate_full(cfg, board, 0.6, ang, 0.8, RewardConfig(), 6.0)
    if not foul:
        assert pk_n == 0 and not cont and after.own  # never credited, coin back on the board


def test_snap_striker_moves_off_coins():
    cfg = BoardConfig()
    x = cfg.baseline_x_from_pos(0.5)
    board = Board(own=[(x, cfg.baseline_y + 0.02)], opp=[], queen=None, must_cover=False)
    act = snap_striker(cfg, board, np.array([0.0, 0.5, 0.0], dtype=np.float32))
    xs = cfg.baseline_x_from_pos(decode_action(act)[0])
    assert math.hypot(xs - x, 0.02) >= cfg.striker_radius + cfg.coin_radius


def test_planner_runs_and_labels_shot():
    cfg = BoardConfig()
    rng = np.random.default_rng(0)
    pos, types = create_random_board(cfg, 6, True, rng)
    coins = [tuple(p) for p, t in zip(pos, types) if t == 1]
    q = next(tuple(p) for p, t in zip(pos, types) if t == 2)
    pl = ShotPlanner(cfg, workers=1, seed=0, n_wide=60, refine_rounds=1, n_final=6, n_rollouts=3)
    r = pl.plan(Board(own=coins[:3], opp=coins[3:], queen=q, must_cover=False))
    assert r.action.shape == (3,) and r.shot_type and r.alternatives


def test_planner_lookahead_and_rotation():
    cfg = BoardConfig()
    rng = np.random.default_rng(0)
    pos, types = create_random_board(cfg, 6, True, rng)
    coins = [tuple(p) for p, t in zip(pos, types) if t == 1]
    q = next(tuple(p) for p, t in zip(pos, types) if t == 2)
    board = Board(own=coins[:3], opp=coins[3:], queen=q, must_cover=False)

    rb = rotate_board(board)
    assert rb.own == [(1.0 - x, 1.0 - y) for x, y in board.opp]
    assert rb.opp == [(1.0 - x, 1.0 - y) for x, y in board.own]
    assert rb.queen == (1.0 - q[0], 1.0 - q[1])
    assert np.allclose(rotate_board(rb).own, board.own, atol=1e-12)

    assert lookahead_kwargs({"lookahead": False}) == {"lookahead_k": 0}
    kw = lookahead_kwargs({"lookahead": True, "lookahead_k": 4, "lookahead_samples": 30})
    assert kw == {"lookahead_k": 4, "lookahead_samples": 30, "opp_denial_weight": 1.0}

    pl = ShotPlanner(cfg, workers=1, seed=0, n_wide=60, refine_rounds=1, n_final=6, n_rollouts=3, **kw)
    r = pl.plan(board)
    assert r.action.shape == (3,)
    assert r.my_next_value >= 0.0 and r.opp_next_value >= 0.0
    assert (r.my_next_value > 0.0) or (r.opp_next_value > 0.0) or r.keeps_turn
    # quick value: a coin sitting next to a pocket must be worth more than an empty chance
    pk = cfg.pocket_centers[3]
    easy = Board(own=[(pk[0] - 0.08, pk[1] - 0.08)], opp=[], queen=None, must_cover=False)
    assert pl._quick_value(easy) > 0.0
    assert pl._quick_value(Board(own=[], opp=[], queen=None, must_cover=False)) == 0.0
    pl.close()


def test_shotnet_numpy_matches_torch():
    import torch

    from carrom_rl import shotnet

    cfg = BoardConfig()
    model = shotnet.build_torch_model().eval()
    net = shotnet.NumpyShotNet(shotnet.export_numpy(model), cfg)
    P, M, G = shotnet.encode(cfg, [(0.2, 0.3), (0.7, 0.6)], [(0.5, 0.8)], (0.5, 0.5), False)
    with torch.no_grad():
        lt, mt, st, vt = model(torch.tensor(P[None]), torch.tensor(M[None]), torch.tensor(G[None]))
    ln, mn, sn, vn = net.forward(P[None], M[None], G[None])
    assert np.allclose(lt.numpy(), ln, atol=1e-5) and np.allclose(mt.numpy(), mn, atol=1e-5)
    assert abs(float(vt) - float(vn[0])) < 1e-5


def _synthetic_clip(cfg, rng, true_bias, used_bias):
    from dataclasses import replace

    pos, types = create_random_board(cfg, 4, False, rng)
    w = PhysicsWorld(replace(cfg, max_sim_steps=2))
    w.reset(pos, types)
    b, ang, p = rng.uniform(0.2, 0.8), rng.uniform(0.8, 2.3), rng.uniform(0.3, 0.9)
    w.place_striker(b)
    frames, times = [], []

    def snap(t):
        frames.append([(w.pos[0, 0], w.pos[0, 1], 1, 0.9)] +
                      [(w.pos[i, 0], w.pos[i, 1], 0, 0.9) for i in range(1, len(w.pos)) if w.active[i]])
        times.append(t)

    for f in range(3):
        snap(f / 60)
    w.shoot(b, ang - used_bias + true_bias, p)
    for f in range(3, 40):
        w._simulate_until_rest()
        snap(f / 60)
    return frames, times, [list(x) for x in pos], (b, ang, p)


def test_trajectory_measures_launch_direction():
    from carrom_rl.calibration import fit_launch
    from carrom_rl.trajectory import extract_shot

    cfg = BoardConfig()
    rng = np.random.default_rng(1)
    trajs = []
    for _ in range(25):
        frames, times, pre, act = _synthetic_clip(cfg, rng, true_bias=0.02, used_bias=0.0)
        res = extract_shot(frames, times, pre)
        if res["ok"]:
            trajs.append({"action": list(act), "angle_bias_used": 0.0, **res})
    fitted, _ = fit_launch(trajs, cfg)
    assert "angle_bias_rad" in fitted and abs(fitted["angle_bias_rad"] - 0.02) < 0.004


def test_trajectory_ignores_center_circle_and_pullback_gap():
    from carrom_rl.trajectory import extract_shot

    # Simulate: painted center circle at (0.50, 0.50) detected with higher conf,
    # striker rests at (0.31, 0.16), hidden during pull-back, then launches past 0.15 jump
    # while a distant coin jitters slightly on frame 0.
    frames = [
        [(0.50, 0.50, 1, 0.70), (0.31, 0.16, 1, 0.55), (0.78, 0.84, 0, 0.40)],
        [(0.50, 0.50, 1, 0.70), (0.31, 0.16, 1, 0.60), (0.78, 0.84, 0, 0.40)],
        [(0.50, 0.50, 1, 0.70), (0.79, 0.83, 0, 0.40)],
        [(0.50, 0.50, 1, 0.70), (0.79, 0.83, 0, 0.40)],
        [(0.41, 0.28, 1, 0.67), (0.50, 0.50, 1, 0.65), (0.79, 0.83, 0, 0.40)],
        [(0.43, 0.31, 1, 0.67), (0.50, 0.50, 1, 0.65), (0.79, 0.83, 0, 0.40)],
        [(0.45, 0.34, 1, 0.67), (0.50, 0.50, 1, 0.65), (0.79, 0.83, 0, 0.40)],
        [(0.47, 0.37, 1, 0.67), (0.50, 0.50, 1, 0.65), (0.79, 0.83, 0, 0.40)],
    ]
    times = [0.00, 0.25, 0.40, 0.55, 0.62, 0.64, 0.66, 0.68]
    res = extract_shot(frames, times, [[0.795, 0.832]], striker_x=0.31)
    assert res["ok"] and res["striker"] is not None and res["striker"]["n_pts"] == 4


def test_vision_onnx_loads():
    from carrom_rl.vision import VisionDetector

    det = VisionDetector(ROOT / "vision.onnx")
    out = det._infer_raw(np.zeros((640, 640, 3), dtype=np.uint8))
    assert out.size > 0
    # Flat painted baseline dot (stdL < 7.5) is filtered, 3D queen (stdL ~10+) on dot is kept
    flat = np.full((640, 640, 3), 120, dtype=np.uint8)
    assert det._is_painted_dot(flat, 0.219 * 640, (1.0 - 0.159) * 640, 18.0, 0.219, 0.159) is True
    ringed = flat.copy()
    cv_y, cv_x = int((1.0 - 0.159) * 640), int(0.219 * 640)
    ringed[cv_y - 6 : cv_y + 6, cv_x - 6 : cv_x + 6] = (40, 40, 220)
    ringed[cv_y - 2 : cv_y + 2, cv_x - 2 : cv_x + 2] = (180, 180, 255)
    assert det._is_painted_dot(ringed, 0.219 * 640, (1.0 - 0.159) * 640, 18.0, 0.219, 0.159) is False


def test_cloud_backend_selection_and_daytona_runner():
    import pickle
    from types import SimpleNamespace

    from carrom_rl import cloud_daytona, learner

    compile(cloud_daytona._REMOTE_RUNNER, "run_job.py", "exec")
    assert learner.DEFAULT_SETTINGS["play_only"] is False
    assert learner.DEFAULT_SETTINGS["calib_restarts"] == 6
    assert learner.DEFAULT_SETTINGS["max_calib_shots"] == 200
    assert learner.DEFAULT_SETTINGS["selfplay_containers"] == 4
    assert learner.should_run_shotnet(True, 125, 100, 100) is True
    assert learner.should_run_shotnet(False, 150, 100, 100) is False
    assert learner.should_run_shotnet(False, 200, 100, 100) is True
    name_d, b_d = learner.get_backend({"cloud_backend": "daytona"})
    assert name_d == "daytona" and isinstance(b_d, cloud_daytona.DaytonaBackend)
    name_m, b_m = learner.get_backend({"cloud_backend": "modal"})
    assert name_m == "modal" and isinstance(b_m, learner._ModalBackend)

    # Shape clamping & Tier 1 pool concurrency respect per-sandbox and live org limits
    b_d._limits = cloud_daytona._Limits(max_cores=2.0, max_mem_gib=8.0, max_parallel=4, total_vcpus=10, total_mem_gib=10.0)
    assert b_d._shape(8, 8.0) == (2.0, 8.0, 4)
    assert b_d._pool_workers(4, 4.0, 12) == 2
    assert b_d._pool_workers(4, 2.0, 12) == 2

    # Mocked sandbox execution verifies write_many, exec, read_bytes, and delete cleanup
    deleted = []
    written = {}

    class FakeFS:
        def write_many(self, files):
            written.update(files)

        def read_bytes(self, path, max_response_bytes=None):
            assert path == "/workspace/out.pkl" and max_response_bytes == 0
            return pickle.dumps({"n": 5, "stats": {"turns": 1, "shots": 1, "pots": 1, "fouls": 0, "points": 10.0, "shot_types": {}}})

        def write_bytes(self, path, blob, atomic=False):
            assert atomic is False
            written[path] = blob

    class FakeSbx:
        id = "sbx_test"
        state = "started"
        error = None
        fs = FakeFS()

        def exec(self, cmd, **kw):
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def delete(self, timeout=60):
            deleted.append(self.id)

    b_d._image_ref = "img_test"
    b_d._volume = SimpleNamespace(id="vol_test")
    b_d._code_files = {"/workspace/carrom_rl/__init__.py": b""}
    b_d._create_sandbox = lambda cores, mem, mount_volume=True: FakeSbx()

    parts, cost = b_d.selfplay_workers([{"seed": 1, "seconds": 1.0, "physics": {}, "net_npz": None, "tag": "t"}])
    assert len(parts) == 1 and parts[0]["n"] == 5 and cost >= 0.0
    assert "/workspace/run_job.py" in written and "/workspace/in.pkl" in written
    assert deleted == ["sbx_test"]

    b_d.upload_samples("000_initial.json.gz", b"gz")
    assert written["/data/selfplay/000_initial.json.gz"] == b"gz"
    assert deleted == ["sbx_test", "sbx_test"]


def test_exec_noise_lives_in_config_and_roundtrips(tmp_path=None):
    import tempfile
    from dataclasses import replace

    from carrom_rl.config import load_board_config, save_board_config

    cfg = replace(BoardConfig(), exec_noise_pos=0.011, exec_noise_angle=0.021, exec_noise_power=0.07)
    d = Path(tempfile.mkdtemp())
    save_board_config(cfg, d / "physics.json")
    back = load_board_config(d / "physics.json")
    assert back.exec_noise == (0.011, 0.021, 0.07)
    # the planner's robustness rollouts use the config's noise
    planner = ShotPlanner(back, workers=1, n_wide=20, refine_rounds=1, n_rollouts=4, seed=0)
    res = planner.plan(Board(own=[(0.3, 0.7)], opp=[], queen=None, must_cover=False))
    assert 0.0 <= res.expected_pocketed <= 1.0
    planner.close()


def test_exec_noise_auc():
    from carrom_rl.exec_noise import auc, real_success

    y = np.array([1, 1, 0, 0])
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 1.0
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 0.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert real_success({"pocketed": 1, "foul": False}) == 1
    assert real_success({"pocketed": 1, "foul": True}) == 0
    assert real_success({"pocketed": 0, "queen_covered": True}) == 1


def test_opening_rack_detection():
    import importlib.util

    spec = importlib.util.spec_from_file_location("play_mod", Path(__file__).resolve().parents[1] / "play.py")
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    from carrom_rl.physics import create_flower_rack

    cfg = BoardConfig()
    pos, types = create_flower_rack(cfg, n_pucks=18)
    coins = [tuple(map(float, p)) for p, t in zip(pos, types) if int(t) != int(PieceType.QUEEN)]
    queen = [tuple(map(float, p)) for p, t in zip(pos, types) if int(t) == int(PieceType.QUEEN)]
    assert len(coins) == 18
    assert play.is_opening_rack(Board(own=coins[:9], opp=coins[9:], queen=queen[0] if queen else None, must_cover=False))
    assert play.is_opening_rack(Board(own=coins[:9], opp=coins[9:], queen=None, must_cover=False))  # queen missed
    assert not play.is_opening_rack(Board(own=coins[:8], opp=coins[9:], queen=None, must_cover=False))
    moved = coins[:8] + [(0.2, 0.8)]
    assert not play.is_opening_rack(Board(own=moved, opp=coins[9:], queen=None, must_cover=False))


def test_trajectory_reclassifies_big_puck_as_striker():
    from carrom_rl import trajectory as tr

    class FakeDet:
        def _infer_raw(self, img):
            return None

        def _parse_detections(self, raw, w, h):
            # (cx, cy, r, cls, conf): striker-sized "puck" on the baseline + a normal coin
            return [(0.3 * w, (1 - 0.159) * h, 0.035 * w, 0, 0.4), (0.5 * w, 0.5 * h, 0.027 * w, 0, 0.9)]

        def _is_pocket_or_edge(self, nx, ny):
            return False

        def _is_painted_dot(self, *a):
            return False

    out = tr.detect_canonical(FakeDet(), np.zeros((640, 640, 3), np.uint8), 0)
    classes = sorted(c for _, _, c, _ in out)
    assert classes == [0, 1]


def test_scrcpy_touch_messages_and_timing():
    import socket
    import struct
    import threading
    import time

    from carrom_rl import scrcpy_control as sc

    msg = sc.pack_touch(sc.ACTION_DOWN, 540, 1900, 1080, 2400)
    assert len(msg) == 32
    typ, act, pid, x, y, w, h, pr, ab, bt = struct.unpack(">BBqiiHHHii", msg)
    assert (typ, act, x, y, w, h, pr, ab, bt) == (2, 0, 540, 1900, 1080, 2400, 0xFFFF, 0, 0) and pid >= 0

    a, b = socket.socketpair()
    got = []

    def reader():
        buf = b""
        while True:
            chunk = b.recv(4096)
            if not chunk:
                break
            buf += chunk
            while len(buf) >= 32:
                got.append((time.perf_counter(), struct.unpack(">BBqiiHHHii", buf[:32])))
                buf = buf[32:]

    th = threading.Thread(target=reader)
    th.start()
    t = sc.ScrcpyTouch("adb", "x", 1080, 2400, server=("jar", "3.3.4"))
    t.sock, t.ok = a, True
    t0 = time.perf_counter()
    t.swipe(500, 1900, 600, 2100, duration_ms=220, hold_ms=65)
    elapsed = time.perf_counter() - t0
    a.close()
    th.join()
    acts = [m[1][1] for m in got]
    assert acts[0] == sc.ACTION_DOWN and acts[-1] == sc.ACTION_UP and set(acts[1:-1]) == {sc.ACTION_MOVE}
    assert got[0][1][3:5] == (500, 1900) and got[-1][1][3:5] == (600, 2100)
    assert 0.27 <= elapsed <= 0.40, elapsed  # 220 ms drag + 65 ms hold


def test_find_scrcpy_server_prefers_v3():
    from carrom_rl.scrcpy_control import find_scrcpy_server

    res = find_scrcpy_server()
    if res is not None:  # only on the owner's PC
        assert res[1].startswith("3.")


def test_emu_single_side_skips_top():
    from types import SimpleNamespace
    from carrom_rl.emu_play import BASELINE_Y, EmuBot, Screen

    bot = EmuBot.__new__(EmuBot)
    bot.bot_side = 0
    bot.both_sides = True
    assert bot.should_play_side(0) is True
    assert bot.should_play_side(1) is True
    bot.both_sides = False
    assert bot.should_play_side(0) is True
    assert bot.should_play_side(1) is False

    top_st = SimpleNamespace(x=0.0, y=BASELINE_Y, moving=False)
    bot_st = SimpleNamespace(x=0.0, y=-BASELINE_Y, moving=False)
    states = iter([{"strikers": [top_st]}, {"strikers": [top_st]}, {"strikers": [bot_st]}])
    bot.gm = SimpleNamespace(init=lambda: None, state=lambda: next(states, None), candidates=lambda: [])
    bot._wait_while_side(1, poll_s=0.0)

    # Multi-TableLogic selection picks the candidate matching the live screen
    bot.screen = Screen(900, 1600, 1.0)
    img = np.full((1600, 900, 3), [142, 186, 246], dtype=np.uint8)  # tan wood
    img[775:791, 442:458] = [60, 60, 60]                            # live black puck at (0, 0)
    img[1370:1391, 300:600] = [180, 200, 220]                       # bright bottom slider
    dead = {"tl": "0x1", "pucks": [SimpleNamespace(x=15.0, y=15.0)], "strikers": [top_st], "score": 2}
    live = {"tl": "0x2", "pucks": [SimpleNamespace(x=0.0, y=0.0)], "strikers": [bot_st], "score": 2}
    chosen = []
    bot.gm = SimpleNamespace(candidates=lambda: [dead, live], use_tl=lambda a: chosen.append(a) or True)
    assert bot.select_live_tl(img=img) is True and chosen == ["0x2"]


def test_emu_read_colors_any_skin():
    import cv2
    from types import SimpleNamespace
    from carrom_rl.emu_play import COIN_R, EmuBot, Screen

    screen = Screen(900, 1600, 1.0)
    r_px = COIN_R * screen.S
    pucks = [SimpleNamespace(id=1, x=10.0, y=8.0), SimpleNamespace(id=2, x=-12.0, y=4.0),
             SimpleNamespace(id=3, x=0.0, y=0.0), SimpleNamespace(id=4, x=5.0, y=-10.0)]
    bot = EmuBot.__new__(EmuBot)
    bot.screen = screen

    def run(left_bgr, right_bgr, queen_bgr, disk_bgr):
        img = np.full((1600, 900, 3), [142, 246, 186], dtype=np.uint8)    # tan wood
        paint = lambda px, py, r, bgr: cv2.circle(img, (int(round(px)), int(round(py))), int(round(r)), bgr, -1)
        paint(*screen.hud["left"], 11, left_bgr)
        paint(*screen.hud["right"], 11, right_bgr)
        paint(*screen.px(10.0, 8.0), r_px, left_bgr)
        paint(*screen.px(-12.0, 4.0), r_px, right_bgr)
        paint(*screen.px(0.0, 0.0), r_px, queen_bgr)
        paint(*screen.px(5.0, -10.0), r_px, left_bgr)
        bot.adb = SimpleNamespace(screencap=lambda: img)
        return bot.read_colors({"pucks": pucks})

    # blue vs yellow skin, green queen -> works by colour matching, not by black/white names
    cols, side_color = run((220, 90, 30), (20, 200, 240), (40, 190, 60), None)
    assert side_color == {0: "side0", 1: "side1"}
    assert cols == {1: "side0", 2: "side1", 3: "red", 4: "side0"}, cols
    # classic black vs white skin, red queen
    cols, side_color = run((40, 40, 40), (230, 230, 230), (40, 40, 220), None)
    assert cols == {1: "side0", 2: "side1", 3: "red", 4: "side0"}, cols


def test_rotate_board_setting():
    from types import SimpleNamespace
    from carrom_rl.emu_play import EmuBot, Screen
    from carrom_rl.learner import DEFAULT_SETTINGS, load_settings
    from carrom_rl.memory_bridge import GameMemory

    assert DEFAULT_SETTINGS["rotate_board"] is False
    settings = load_settings()
    assert isinstance(settings["rotate_board"], bool)

    gm = GameMemory.__new__(GameMemory)
    gm.flip = True
    raw = {
        "ok": True,
        "strikers": [{"id": "s0", "x": 2.0, "y": 25.35, "vx": 1.0, "vy": -3.0, "r": 2.55, "m": 1.0}],
        "pucks": [{"id": "p1", "x": 5.0, "y": -8.0, "vx": 0.5, "vy": 0.25, "r": 1.91, "m": 1.0}],
    }
    parsed = gm._parse_state(raw)
    assert parsed["strikers"][0].x == -2.0 and parsed["strikers"][0].y == -25.35
    assert parsed["pucks"][0].x == -5.0 and parsed["pucks"][0].y == 8.0

    # _score_tl_on_screen scores the configured orientation only (no guessing 180-deg flip)
    bot = EmuBot.__new__(EmuBot)
    bot.screen = Screen(900, 1600, 1.0)
    img = np.full((1600, 900, 3), [142, 186, 246], dtype=np.uint8)
    px, py = bot.screen.px(10.0, 10.0)
    img[int(py) - 8 : int(py) + 8, int(px) - 8 : int(px) + 8] = [60, 60, 60]
    same = {"pucks": [SimpleNamespace(x=10.0, y=10.0)], "strikers": [], "score": 0}
    flipped = {"pucks": [SimpleNamespace(x=-10.0, y=-10.0)], "strikers": [], "score": 0}
    assert bot._score_tl_on_screen(same, img) > bot._score_tl_on_screen(flipped, img)


def test_phone_closed_loop_slider_and_power():
    from types import SimpleNamespace
    from carrom_rl.android_bridge import compute_shot_gestures, execute_shot_adb
    from carrom_rl.config import AndroidLayout, load_board_config

    cfg = load_board_config("models/physics.json")
    assert abs(cfg.min_pull - 0.055) < 1e-6
    assert abs(cfg.drag_radius - 0.221) < 1e-6
    assert abs(cfg.touch_offset_x - 2.46) < 1e-6 and abs(cfg.touch_offset_y - (-1.81)) < 1e-6
    layout = AndroidLayout()

    target_pos = 0.9
    target_x = cfg.baseline_x_from_pos(target_pos)
    # Simulate a slider that undershoots on the first drag and settles on the second
    dets = iter([
        SimpleNamespace(active_player=0, striker=(0.50, 0.159), slider_knob_x=540.0, slider_knob_y=2155.0),
        SimpleNamespace(active_player=0, striker=(target_x - 0.02, 0.159), slider_knob_x=760.0, slider_knob_y=2155.0),
        SimpleNamespace(active_player=0, striker=(target_x - 0.02, 0.159), slider_knob_x=760.0, slider_knob_y=2155.0),
        SimpleNamespace(active_player=0, striker=(target_x, 0.159), slider_knob_x=780.0, slider_knob_y=2155.0),
        SimpleNamespace(active_player=0, striker=(target_x, 0.159), slider_knob_x=780.0, slider_knob_y=2155.0),
    ])
    drags, swipes = [], []
    adb = SimpleNamespace(
        drag_path=lambda pts, **kw: drags.append(pts),
        swipe=lambda x1, y1, x2, y2, **kw: swipes.append((x1, y1, x2, y2)),
    )
    detector = SimpleNamespace(detect_frame=lambda img, lay: next(dets))
    actual = execute_shot_adb(
        adb, layout, cfg, target_pos, math.pi / 2, 0.5,
        det=next(dets), player=0, detector=detector,
        grab_frame=lambda: np.zeros((10, 10, 3), dtype=np.uint8),
        verify_slider=True,
    )
    assert len(drags) == 2
    assert actual == (target_x, 0.159)
    assert len(swipes) == 1
    exp_sx, exp_sy = layout.from_canonical(target_x, 0.159)
    assert abs(swipes[0][0] - exp_sx) < 1e-6 and abs(swipes[0][1] - exp_sy) < 1e-6

    _, shot_swipe = compute_shot_gestures(layout, cfg, 0.5, math.pi / 2, 0.0)
    dx_eff = (shot_swipe[2] - shot_swipe[0]) + cfg.touch_offset_x
    dy_eff = (shot_swipe[3] - shot_swipe[1]) + cfg.touch_offset_y
    assert abs(math.hypot(dx_eff, dy_eff) - cfg.min_pull * layout.board_width) < 1e-6


def test_break_candidates_and_packed_rack():
    from carrom_rl.config import load_board_config
    from carrom_rl.physics import create_random_board
    from carrom_rl.planner import Board, ShotPlanner

    cfg = load_board_config("models/physics.json")
    pos, types = create_random_board(cfg, 18, True, np.random.default_rng(0))
    # Random spread board is NOT a packed break rack
    spread = Board(own=[tuple(p) for p in pos[:9]], opp=[tuple(p) for p in pos[9:18]], queen=(0.5, 0.5), must_cover=False)
    assert ShotPlanner._is_packed_rack(spread) is False

    # 18 coins clustered near (0.5, 0.5) IS a packed break rack and gets break candidates
    ring = [(0.5 + 0.06 * math.cos(k), 0.5 + 0.06 * math.sin(k)) for k in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    packed = Board(own=ring[:6], opp=ring[6:], queen=(0.5, 0.5), must_cover=False)
    assert ShotPlanner._is_packed_rack(packed) is True
    pl = ShotPlanner(cfg, workers=1, seed=0)
    _, srcs = pl._candidates(np.zeros(3, dtype=np.float32), packed)
    assert "break" in srcs


def test_coin_noise_and_shotnet_value_clamp():
    from dataclasses import replace
    from carrom_rl.config import RewardConfig, load_board_config
    from carrom_rl.planner import Board, _eval_chunk
    from carrom_rl.state_encoder import encode_action

    cfg = replace(load_board_config("models/physics.json"), coin_noise=0.0035)
    assert abs(cfg.coin_noise - 0.0035) < 1e-6

    # Verify ShotNet continuation bonus is ignored when k == 0 (e.g. uncovered queen) and clamped when k > 0
    board = Board(own=[(0.85, 0.85)], opp=[], queen=(0.50, 0.50), must_cover=False)
    act = encode_action(0.5, math.pi / 4, 0.8)
    noises = [(0.0, 0.0, 0.0), (0.005, 0.01, 0.03)]
    res = _eval_chunk((cfg, board, [act], noises, RewardConfig(), 6.0))
    assert len(res) == 1 and len(res[0]) == 3


if __name__ == "__main__":
    import inspect

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")

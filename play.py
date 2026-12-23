"""Carrom Pool bot: plays on your phone and learns from every shot. The only script you run.

  python play.py            (or double-click play.bat)

What it does:
  - starts scrcpy (fast screen capture), finds the board, plays every shot with the sim planner
    (+ ShotNet suggestions), records every shot to data/shots.jsonl
  - records a short high-rate clip of every shot and measures the striker's real motion
    (background thread) -> data/trajectories.jsonl
  - starts the background learner, which improves physics + ShotNet in the cloud (Daytona by
    default, or Modal) every few dozen shots and publishes new models; they are hot-loaded here without restarting
Settings: data/settings.json (created on first run).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from carrom_rl.android_bridge import AdbBridge, AdbTimeout, capture_scrcpy_window, execute_shot_adb, find_scrcpy_exe
from carrom_rl.config import RewardConfig, load_board_config
from carrom_rl.diagnostics import RunDiagnostics
from carrom_rl.phone_calib import load_phone_layout
from carrom_rl.learner import DATA, MODELS, SHOTS, STATUS, TRAJS, VERSION, load_settings
from carrom_rl.planner import Board, ShotPlanner, lookahead_kwargs
from carrom_rl.state_encoder import compute_vision_reward, decode_action, rotate_action_180, rotate_point_180
from carrom_rl.trajectory import ShotRecorder, process_recording
from carrom_rl.vision import DetectionResult, VisionDetector, wait_for_turn_ready

RECORDINGS = DATA / "recordings"
FAILED_RECORDINGS = DATA / "failed_recordings"
TRAJ_SECONDS = 1.5


# ----------------------------------------------------------------------------- helpers
def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _short_path(path: str) -> str:
    """Windows 8.3 short path (no spaces). scrcpy can't start adb from a path with spaces."""
    if os.name != "nt":
        return path
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 1024)
        return buf.value if 0 < n < 1024 else path
    except Exception:
        return path


def _pts(points) -> list[list[float]]:
    return [[round(float(x), 5), round(float(y), 5)] for x, y in points]


def _split_sides(det: DetectionResult, player: int) -> tuple[list, list]:
    """(own, opponent) coins in screen coordinates; all coins are 'own' if colors can't be told apart."""
    if not det.has_distinct_sides or det.p0_pucks is None or det.p1_pucks is None:
        return list(det.pucks), []
    return (list(det.p0_pucks), list(det.p1_pucks)) if player == 0 else (list(det.p1_pucks), list(det.p0_pucks))


def _to_player(player: int, pts):
    return list(pts) if player == 0 else [rotate_point_180(p) for p in pts]


def _q_to_player(player: int, q):
    return q if (q is None or player == 0) else rotate_point_180(q)


def _eval_post_state(
    post_det: DetectionResult,
    detector,
    player: int,
    board: Board,
    both_sides: bool,
    *,
    win_confirmed: bool = False,
    returned_after_popup: bool = False,
) -> tuple[list, list, object, bool, bool, bool, bool]:
    post_own_s, post_opp_s = _split_sides(post_det, player)
    post_own = _to_player(player, post_own_s)
    post_opp = _to_player(player, post_opp_s)
    post_q = _q_to_player(player, post_det.queen)
    post_diag = getattr(detector, "last_diag", None)
    cleared_all = (len(board.own) > 0) and (len(post_own) == 0) and (post_q is None)
    board_gone = bool(
        (post_det.obscured and isinstance(post_diag, dict) and "pockets" in post_diag and len(post_diag.get("pockets", [])) < 3)
        or (win_confirmed and cleared_all and (post_det.obscured or (post_det.active_player is not None and post_det.active_player != player) or not post_det.slider_active))
    )
    turn_switched = (not board_gone) and post_det.active_player is not None and post_det.active_player != player
    scored = (len(board.own) > len(post_own)) or (board.queen is not None and post_q is None)
    foul = (not board_gone) and (
        (len(post_own) > len(board.own))
        or post_det.obscured
        or (returned_after_popup and len(post_own) > 0)
        or (scored and turn_switched)
        or (not both_sides and not post_det.striker_on_any_baseline and len(post_own) > 0)
    )
    return post_own, post_opp, post_q, board_gone, turn_switched, scored, foul


def _resolve_post_shot_state(
    grab_frame,
    detector,
    layout,
    post_ready,
    post_frame,
    post_det: DetectionResult,
    player: int,
    board: Board,
    both_sides: bool,
    *,
    recheck_wait_s: float = 1.8,
    confirm_top_s: float = 1.1,
    settle_gap_s: float = 0.18,
):
    """Re-verify when a scoring shot pauses near the top baseline or clears all coins (YOU WIN / Coin Rewards)."""
    post_own, post_opp, post_q, board_gone, turn_switched, scored, foul = _eval_post_state(
        post_det, detector, player, board, both_sides
    )
    cleared_suspect = (len(board.own) > 0) and (len(post_own) == 0) and (post_q is None) and (turn_switched or post_det.obscured)
    if (scored and turn_switched and not post_det.slider_active and not post_det.obscured) or (cleared_suspect and not board_gone):
        orig_diag = getattr(detector, "last_diag", None)
        saw_popup = bool(post_det.obscured)
        recheck = wait_for_turn_ready(
            grab_frame, detector, layout, settle_gap_s=settle_gap_s,
            max_wait_s=recheck_wait_s, both_sides=True, confirm_top_s=confirm_top_s,
        )
        if recheck is not None:
            post_ready = recheck
            post_frame, post_det = post_ready
        else:
            f_end = grab_frame()
            d_end = detector.detect_frame(f_end, layout)
            if d_end.obscured or (d_end.slider_active and d_end.striker_on_baseline) or (
                cleared_suspect and len(_split_sides(d_end, player)[0]) > 0
            ):
                post_frame, post_det = f_end, d_end
                post_ready = (post_frame, post_det) if not d_end.obscured else None
            elif orig_diag is not None:
                detector.last_diag = orig_diag
        post_own, post_opp, post_q, board_gone, turn_switched, scored, foul = _eval_post_state(
            post_det, detector, player, board, both_sides,
            win_confirmed=True, returned_after_popup=(cleared_suspect and saw_popup),
        )
    cached_ready = None
    if (
        post_ready is not None
        and not board_gone
        and not post_det.obscured
        and (post_det.pucks or post_det.queen is not None)
        and ((both_sides and post_det.striker_on_any_baseline) or post_det.striker_on_baseline)
    ):
        cached_ready = (post_frame, post_det)
    return post_ready, post_frame, post_det, cached_ready, post_own, post_opp, post_q, board_gone, turn_switched, scored, foul


BREAK_FILE = DATA / "break_shot.json"


def is_opening_rack(board: Board) -> bool:
    """Full rack in the middle (every game starts from the same board -> repeatability test)."""
    pts = list(board.own) + list(board.opp)
    # the queen in the packed center is often not detected, so only the 18 coins are required
    return (len(pts) == 18 and all(math.hypot(x - 0.5, y - 0.5) < 0.14 for x, y in pts)
            and (board.queen is None or math.hypot(board.queen[0] - 0.5, board.queen[1] - 0.5) < 0.05))


def break_tests_done() -> int:
    if not SHOTS.exists():
        return 0
    return sum(1 for ln in SHOTS.read_text(encoding="utf-8").splitlines() if '"break_test": true' in ln)


class Models:
    """Physics + ShotNet, reloaded whenever the learner publishes a new version."""

    def __init__(self) -> None:
        self.cfg = load_board_config()
        self.net = None
        self.potnet = None
        self.version = None
        self.mtime = None
        self.reload(first=True)

    def reload(self, first: bool = False) -> bool:
        m = VERSION.stat().st_mtime if VERSION.exists() else 0.0
        if not first and m == self.mtime:
            return False
        self.mtime = m
        self.cfg = load_board_config()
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
            print(f"  [Models] Loaded v{self.version}: {v.get('note', '')}", flush=True)
        return True


def start_scrcpy(adb: AdbBridge, layout, titles) -> subprocess.Popen | None:
    if capture_scrcpy_window(layout.screen_w, layout.screen_h, titles) is not None:
        print("  scrcpy: already running")
        return None
    exe = find_scrcpy_exe(None)
    if exe is None:
        print("  scrcpy: NOT FOUND (put the scrcpy folder in Downloads). Falling back to slow ADB capture.")
        return None
    env = {**os.environ, "ADB": _short_path(adb.adb_path)}
    log_fh = (DATA / "scrcpy.log").open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([exe, "--serial", adb.serial, "--window-title", "CarromScrcpy", "--no-audio",
                             "--max-size", "1080"], env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    for _ in range(50):
        if proc.poll() is not None or capture_scrcpy_window(layout.screen_w, layout.screen_h, titles) is not None:
            break
        time.sleep(0.2)
    if proc.poll() is not None:
        log_fh.flush()
        tail = (DATA / "scrcpy.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]
        print("  scrcpy: FAILED to start -> slow ADB capture, no shot recording. scrcpy said:")
        for line in tail:
            print(f"      {line}")
        return None
    print("  scrcpy: window is up (keep it visible, not minimized)")
    return proc


def trajectory_worker(jobs: "queue.Queue[Path | None]", vision_path: Path) -> None:
    """Measure striker/coin motion from each recorded clip, then delete the frames."""
    detector = VisionDetector(vision_path)
    while True:
        d = jobs.get()
        if d is None:
            return
        try:
            _append_jsonl(TRAJS, process_recording(detector, d, keep_failed_dir=FAILED_RECORDINGS))
        except Exception as exc:  # never let measurement problems disturb play
            print(f"  [Traj] could not process {d.name}: {exc}", flush=True)


def status_line(recent: list[dict], models: Models) -> str:
    w = recent[-20:]
    pot = 100.0 * np.mean([r["pocketed"] > 0 or r["queen_covered"] for r in w]) if w else 0.0
    foul = 100.0 * np.mean([r["foul"] for r in w]) if w else 0.0
    st = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    learner = f"learner {st.get('state', 'off')}" + (f" ({st['detail']})" if st.get("detail") else "")
    cloud_name = str(st.get("backend", "cloud")).capitalize()
    money = f" | {cloud_name} ~${st.get('spent', 0):.2f}/${st.get('budget', 0):.2f}" if st else ""
    live_agree = 100.0 * np.mean([r["sim_match"] for r in w if "sim_match" in r]) if any("sim_match" in r for r in w) else None
    agree_val = st.get("sim_agree") if st.get("sim_agree") is not None else live_agree
    agree = f" | sim matches phone {agree_val:.0f}%" if agree_val is not None else ""
    return f"[Status] last {len(w)} shots: pot {pot:.0f}% fouls {foul:.0f}% | models v{models.version} | {learner}{money}{agree}"


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Play Carrom Pool on the phone and learn from every shot.")
    ap.add_argument("--single-side", action="store_true", help="Only play the bottom side (1v1 vs a human/online).")
    ap.add_argument("--no-learn", action="store_true", help="Don't start the background learner (no cloud use).")
    ap.add_argument("--check", action="store_true", help="Check phone, scrcpy and vision, plan one shot, don't swipe.")
    ap.add_argument("--device", default=None, help="ADB device serial (if several are connected).")
    ap.add_argument("--emulator", action="store_true", help="Play on LDPlayer using game memory (practice only).")
    ap.add_argument("--phone", action="store_true", help="Force phone mode even if settings say emulator.")
    args = ap.parse_args()
    if args.emulator or (not args.phone and str(load_settings().get("device_mode", "phone")).lower() == "emulator"):
        from carrom_rl.emu_play import main as emu_main
        return emu_main(args)

    DATA.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    settings = load_settings()
    both_sides = bool(settings["both_sides"]) and not args.single_side
    print("=== Carrom bot: setup ===")

    adb = AdbBridge(serial=args.device)
    print(f"  phone: {adb.serial}")
    layout = load_phone_layout(adb, load_board_config())
    model_name = subprocess.run(adb._base_cmd() + ["shell", "getprop", "ro.product.model"],
                                capture_output=True, text=True).stdout.strip()
    titles = [adb.serial, model_name]
    scrcpy_proc = start_scrcpy(adb, layout, titles)
    if str(settings.get("touch_backend", "adb")).lower() == "scrcpy":
        print(f"  touch: {adb.enable_scrcpy_touch(layout.screen_w, layout.screen_h)}")
    else:
        print("  touch: ADB swipes")

    from carrom_rl import vision2
    if str(settings.get("vision", "v2")).lower() == "v2" and vision2.available():
        detector = vision2.VisionV2Detector()
        print("  vision: v2 (models/vision_v2.onnx, any skin, sides from HUD icons)")
    else:
        detector = VisionDetector(Path("vision.onnx"))
        print("  vision: v1 (vision.onnx)")
    models = Models()
    print(f"  models: physics + {'ShotNet' if models.net is not None else 'no ShotNet yet'}"
          f" + {'PotNet' if models.potnet is not None else 'no PotNet yet'} (v{models.version})")
    planner = ShotPlanner(models.cfg, workers=4, net=models.net, potnet=models.potnet,
                          potnet_weight=float(settings.get("potnet_weight", 0.5)),
                          potnet_min_next_pots=float(settings.get("potnet_min_next_pots", 0.2)),
                          potnet_opp_risk=float(settings.get("potnet_opp_risk", 0.4)),
                          **lookahead_kwargs(settings))
    from carrom_rl.game_physics import engine_label
    print(f"  physics: {engine_label()}")
    break_state = {"active": False, "games": int(settings.get("break_test_games", 12)), "done": break_tests_done()}
    if break_state["games"] > 0 and break_state["done"] < break_state["games"]:
        print(f"  break test: same opening break every game ({break_state['done']}/{break_state['games']} done)")
    reward_cfg = RewardConfig()

    def grab_frame() -> np.ndarray:
        win = capture_scrcpy_window(layout.screen_w, layout.screen_h, titles)
        if win is not None:
            return win
        for attempt in range(3):
            try:
                return adb.screencap()
            except AdbTimeout as exc:
                print(f"  [Capture] {exc} (attempt {attempt + 1}/3)", flush=True)
                time.sleep(1.0)
        raise SystemExit("ADB screen capture keeps timing out. Replug USB and restart.")

    def decide(det: DetectionResult, must_cover: dict[int, bool]):
        player = det.active_player if (both_sides and det.active_player is not None) else 0
        own_s, opp_s = _split_sides(det, player)
        board = Board(own=_to_player(player, own_s), opp=_to_player(player, opp_s),
                      queen=_q_to_player(player, det.queen), must_cover=must_cover[player])
        if not board.own and board.queen is None:
            return player, board, None, None, None
        if str(settings.get("shot_mode", "planner")).lower() == "shotnet":
            plan = planner.plan_net(board)
        else:
            plan = planner.plan(board)
        b, a, p = decode_action(plan.action, models.cfg)
        break_state["active"] = False
        if break_state["games"] > 0 and is_opening_rack(board) and break_state["done"] < break_state["games"]:
            # repeatability test: the same break shot every game (first one chosen by the planner)
            if BREAK_FILE.exists():
                b, a, p = json.loads(BREAK_FILE.read_text(encoding="utf-8"))["action"]
            else:
                BREAK_FILE.write_text(json.dumps({"action": [float(b), float(a), float(p)],
                                                  "note": "fixed break for the repeatability test"}), encoding="utf-8")
            break_state["active"] = True
        screen = (b, a, p) if player == 0 else rotate_action_180(b, a, p)
        return player, board, plan, (b, a, p), screen

    if args.check:
        frame = grab_frame()
        det = detector.detect_frame(frame, layout)
        player, board, plan, _, screen = decide(det, {0: False, 1: False})
        if plan is not None:
            cv2.imwrite(str(DATA / "last_shot.png"), detector.render_overlay(frame, layout, det, action=screen, player=player))
            print(f"  check: P{player} own={len(board.own)} opp={len(board.opp)} queen={board.queen is not None} -> "
                  f"{plan.shot_type}, expected pots {plan.expected_pocketed:.2f} ({plan.seconds:.1f}s) -> data/last_shot.png")
        else:
            print(f"  check: no target coins detected for P{player}")
        planner.close()
        return 0

    learner_proc = None
    if not args.no_learn and not settings.get("play_only"):
        learner_proc = subprocess.Popen([sys.executable, "-m", "carrom_rl.learner", str(os.getpid())],
                                        stdout=(DATA / "learner_console.log").open("w", encoding="utf-8"),
                                        stderr=subprocess.STDOUT,
                                        # own process group: Ctrl+C here doesn't kill a learning cycle midway
                                        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        cloud_name = str(settings.get("cloud_backend", "daytona")).capitalize()
        print(f"  learner: started on {cloud_name} (learns every {settings['learn_every_shots']} shots, "
              f"{cloud_name} budget ${settings['budget_usd_per_session']:.2f}/session; log: data/learner.log)")
    else:
        reason = "play_only in data/settings.json" if settings.get("play_only") else "--no-learn"
        print(f"  learner: off ({reason})")

    recorder = ShotRecorder(lambda: capture_scrcpy_window(layout.screen_w, layout.screen_h, titles), layout,
                            RECORDINGS, max_seconds=TRAJ_SECONDS + 2.0)
    jobs: "queue.Queue[Path | None]" = queue.Queue()
    traj_thread = threading.Thread(target=trajectory_worker, args=(jobs, Path("vision.onnx")), daemon=True)
    traj_thread.start()
    if RECORDINGS.exists():
        for d in sorted(RECORDINGS.iterdir()):  # leftovers from a previous session
            if (d / "meta.json").exists():
                jobs.put(d)

    must_cover = {0: False, 1: False}
    recent: list[dict] = []
    cached_ready = None
    shot_num = 0
    run_diag = RunDiagnostics(
        DATA / "runs",
        metadata={
            "device_mode": "phone",
            "serial": adb.serial,
            "model": model_name,
            "vision": type(detector).__name__,
            "physics": engine_label(),
            "models_version": models.version,
            "settings": settings,
            "both_sides": both_sides,
        },
    )
    print(f"  diagnostics: {run_diag.run_dir}")
    print(f"=== Playing ({'both sides' if both_sides else 'bottom side only'}). Press Ctrl+C to stop. ===")
    try:
        while True:
            if models.reload():
                planner.set_models(models.cfg, models.net, models.potnet)
            wait_status: dict = {}
            had_cached = cached_ready is not None
            ready = cached_ready or wait_for_turn_ready(grab_frame, detector, layout, settle_gap_s=0.14,
                                                       max_wait_s=15.0, both_sides=both_sides, status_out=wait_status)
            cached_ready = None
            if ready is None:
                reason = wait_status.get("summary")
                detail = f" ({reason})" if reason else ""
                print(f"[Waiting] board not settled / striker not on a baseline{detail}...")
                time.sleep(0.35)
                continue
            pre_frame, pre_det = ready
            if hasattr(detector, "_vote_teams"):
                # Turn-start glint sweeps briefly over own coins: grab 1-2 quick extra frames to confirm votes.
                n_glint = 1 if had_cached else 2
                for _ in range(n_glint):
                    time.sleep(0.08 if had_cached else 0.10)
                    f2 = grab_frame()
                    d2 = detector.detect_frame(f2, layout)
                    if not d2.obscured and d2.striker is not None and len(d2.pucks) == len(pre_det.pucks):
                        pre_frame, pre_det = f2, d2
            player, board, plan, canon, screen = decide(pre_det, must_cover)
            if plan is None:
                print(f"[Waiting] no target coins detected for P{player}")
                time.sleep(0.6)
                continue

            shot_num += 1
            overlay_vis = detector.render_overlay(pre_frame, layout, pre_det, action=screen, player=player)
            run_diag.submit_io(cv2.imwrite, str(DATA / "last_shot.png"), overlay_vis)
            try:
                run_diag.record_pre_shot(
                    shot_num=shot_num,
                    pre_frame=pre_frame,
                    pre_det=pre_det,
                    detector=detector,
                    layout=layout,
                    cfg=models.cfg,
                    player=player,
                    board=board,
                    plan=plan,
                    canon_action=canon,
                    screen_action=screen,
                    opp_penalty=planner.opp_penalty,
                )
            except Exception as exc:
                print(f"  [Diag] pre-shot log error: {exc}", flush=True)
            try:  # raw pre-shot frame + what vision saw, for diagnosing vision mistakes later
                fdir = DATA / "phone_frames" / "shots"
                fdir.mkdir(parents=True, exist_ok=True)
                if len(list(fdir.glob("*.jpg"))) < 300:
                    stem = time.strftime("%Y%m%d-%H%M%S")
                    pf_copy = pre_frame.copy()
                    meta_txt = json.dumps({
                        "shot": shot_num, "player": player, "own": len(board.own), "opp": len(board.opp),
                        "queen": pre_det.queen, "striker": pre_det.striker, "p0": pre_det.p0_pucks,
                        "p1": pre_det.p1_pucks, "plan": plan.shot_type, "exp": plan.expected_pocketed})
                    run_diag.submit_io(cv2.imwrite, str(fdir / f"{stem}.jpg"), pf_copy, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    run_diag.submit_io((fdir / f"{stem}.json").write_text, meta_txt, "utf-8")
            except Exception:
                pass
            print(f"[Shot {shot_num} | P{player}] own={len(board.own)} opp={len(board.opp)} queen={board.queen is not None}"
                  f"{' cover!' if board.must_cover else ''} -> {plan.shot_type} (expects {plan.expected_pocketed:.2f} pots, "
                  f"{plan.seconds:.1f}s){'  [fixed break ' + str(break_state['done'] + 1) + '/' + str(break_state['games']) + ']' if break_state['active'] else ''}")

            pre_all = _to_player(player, pre_det.pucks)
            pre_q = _q_to_player(player, pre_det.queen)
            fast = capture_scrcpy_window(layout.screen_w, layout.screen_h, titles) is not None
            exec_log: dict = {}
            actual = execute_shot_adb(adb, layout, models.cfg, *screen, det=pre_det, player=player, detector=detector,
                                      grab_frame=grab_frame, verify_slider=True,
                                      on_before_shot=recorder.start if fast else None,
                                      exec_log=exec_log)
            striker_x = None if actual is None else (float(actual[0]) if player == 0 else 1.0 - float(actual[0]))

            # Overlap trajectory recording with settle polling instead of a blind 1.5s sleep.
            time.sleep(0.45 if (fast and recorder.is_recording) else 0.55)
            post_ready = wait_for_turn_ready(grab_frame, detector, layout, settle_gap_s=0.14, max_wait_s=12.0,
                                             both_sides=True)
            traj_id = None
            if fast and recorder.is_recording:
                traj_id, _ = recorder.stop_and_save({
                    "player": player, "action": [float(x) for x in canon], "angle_bias_used": models.cfg.angle_bias_rad,
                    "touch": adb.last_touch_backend,
                    "striker_x": striker_x, "pre_pucks": _pts(pre_all), "pre_queen": None if pre_q is None else _pts([pre_q])[0],
                }, on_written=lambda tid: jobs.put(RECORDINGS / tid))
            if post_ready is None:
                post_frame = grab_frame()
                post_det = detector.detect_frame(post_frame, layout)
            else:
                post_frame, post_det = post_ready
            (
                post_ready, post_frame, post_det, cached_ready,
                post_own, post_opp, post_q, board_gone, turn_switched, scored, foul,
            ) = _resolve_post_shot_state(
                grab_frame, detector, layout, post_ready, post_frame, post_det, player, board, both_sides
            )
            if board_gone:
                cached_ready = None
                print("  [Match] board exited after shot (match finished -> ignoring lobby overlay as foul)", flush=True)

            # did the shot actually fire?
            moved = (len(pre_det.pucks) != len(post_det.pucks)) or ((pre_det.queen is None) != (post_det.queen is None))
            if not moved and pre_det.pucks and post_det.pucks:
                moved = max(math.hypot(a[0] - b[0], a[1] - b[1])
                            for a, b in zip(sorted(pre_det.pucks), sorted(post_det.pucks))) > 0.008
            if not turn_switched and not scored and not moved and not post_det.obscured:
                try:
                    run_diag.record_post_shot(
                        shot_num=shot_num, exec_log=exec_log, striker_x=striker_x,
                        angle_bias_used=models.cfg.angle_bias_rad, traj_id=traj_id,
                        post_frame=post_frame, post_det=post_det, detector=detector,
                        post_own=post_own, post_opp=post_opp, post_q=post_q,
                        turn_switched=turn_switched, scored=scored, foul=False, moved=False,
                        settled=post_ready is not None, reward=0.0,
                        reward_info={"pucks_pocketed": 0, "queen_gone": False, "queen_covered": False},
                        sim_match=False, skipped=True,
                    )
                except Exception as exc:
                    print(f"  [Diag] post-shot skip log error: {exc}", flush=True)
                print(f"  [Skip] the swipe did not fire a shot (striker at {striker_x}); retrying with a fresh look")
                continue

            reward, info = compute_vision_reward(models.cfg, pre_pucks=board.own, post_pucks=post_own,
                                                 pre_queen=board.queen, post_queen=post_q,
                                                 must_cover_before=board.must_cover, striker_foul=foul,
                                                 reward_cfg=reward_cfg)
            must_cover[player] = bool(info["next_must_cover"]) and not turn_switched
            if turn_switched:
                must_cover = {0: False, 1: False}

            real_pots = int(info["pucks_pocketed"]) + int(bool(info["queen_covered"]))
            sim_match = (not foul) and ((plan.expected_pocketed >= 0.5) == (real_pots > 0))
            try:
                run_diag.record_post_shot(
                    shot_num=shot_num, exec_log=exec_log, striker_x=striker_x,
                    angle_bias_used=models.cfg.angle_bias_rad, traj_id=traj_id,
                    post_frame=post_frame, post_det=post_det, detector=detector,
                    post_own=post_own, post_opp=post_opp, post_q=post_q,
                    turn_switched=turn_switched, scored=scored, foul=bool(foul), moved=bool(moved),
                    settled=post_ready is not None, reward=float(reward), reward_info=info,
                    sim_match=bool(sim_match), skipped=False,
                )
            except Exception as exc:
                print(f"  [Diag] post-shot log error: {exc}", flush=True)
            record = {
                "t": round(time.time(), 2), "player": player,
                "pre_pucks": _pts(pre_all), "pre_queen": None if pre_q is None else _pts([pre_q])[0],
                "pre_own": _pts(board.own), "pre_opp": _pts(board.opp), "must_cover": board.must_cover,
                "action": [round(float(canon[0]), 5), round(float(canon[1]), 6), round(float(canon[2]), 5)],
                "striker_x": None if striker_x is None else round(striker_x, 5),
                "angle_bias_used": models.cfg.angle_bias_rad,
                "post_pucks": _pts(_to_player(player, post_det.pucks)),
                "post_queen": None if post_q is None else _pts([post_q])[0],
                "post_own": _pts(post_own),
                "foul": bool(foul), "obscured": bool(post_det.obscured), "settled": post_ready is not None,
                "pocketed": int(info["pucks_pocketed"]), "queen_covered": bool(info["queen_covered"]),
                "sim_match": bool(sim_match),
                "reward": round(float(reward), 3), "traj_id": traj_id, "models_version": models.version,
                "break_test": bool(break_state["active"]),
                "touch": adb.last_touch_backend,
                "plan": {"shot": plan.shot_type, "src": plan.source, "exp_pots": round(plan.expected_pocketed, 3),
                         "exp_score": round(plan.expected_score, 3)},
            }
            _append_jsonl(SHOTS, record)
            if break_state["active"]:
                break_state["done"] += 1
            recent.append(record)
            print(f"  -> pocketed {info['pucks_pocketed']}{' + queen covered' if info['queen_covered'] else ''}"
                  f"{'  FOUL' if foul else ''}  (reward {reward:+.1f} | sim={'OK' if sim_match else 'MISS'})")
            if shot_num % 10 == 0:
                print(status_line(recent, models), flush=True)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        planner.close()
        adb.close_touch()
        recorder.flush()
        run_diag.close()
        jobs.put(None)
        if scrcpy_proc is not None and scrcpy_proc.poll() is None:
            scrcpy_proc.terminate()
        if learner_proc is not None:
            print("Learner finishes its current cycle (if any) in the background and then exits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

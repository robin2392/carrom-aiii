"""Read-only diagnostic: where does the bot lose accuracy?  (optional, never needed for play)

  python diagnose.py

Reads data/shots.jsonl + data/trajectories.jsonl + models/physics.json, changes nothing,
prints a report (also saved to data/diagnosis.txt). Sections:
  1. data health        - how many shots are usable, vision miscounts, swipes that didn't fire
  2. vision noise floor - how much coins that were NOT hit "move" between frames (pure detection jitter)
  3. plan vs reality    - what the planner expected vs what happened, per shot type / source
  4. sim replay         - re-simulate every real shot with current physics: does the sim agree?
  5. error split        - per shot, which aim/power offset would make the sim match reality?
                          big offsets that fix it -> execution/aim problem; still wrong -> physics/vision
  6. striker clips      - measured launch angle spread (= real "shaky hands") and speed vs power
  7. break test         - the same opening break fired every game: does the phone repeat itself?
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

from carrom_rl.calibration import CAP, load_shots
from carrom_rl.config import load_board_config
from carrom_rl.planner import board_distance, predict_post_board

DATA = Path("data")
SHOTS = DATA / "shots.jsonl"
TRAJS = DATA / "trajectories.jsonl"
COIN_R = 0.027  # board units (board = 1.0)

ANG_OFFS = np.radians(np.arange(-3.0, 3.01, 0.25))
PWR_OFFS = np.arange(-0.20, 0.201, 0.05)

_out = io.StringIO()


def say(s: str = "") -> None:
    print(s)
    _out.write(s + "\n")


def pct(a, b) -> str:
    return f"{100.0 * a / b:5.1f}%" if b else "   n/a"


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def n_pots(r: dict) -> int:
    pre = len(r["pre_pucks"]) + (1 if r.get("pre_queen") else 0)
    post = len(r["post_pucks"]) + (1 if r.get("post_queen") else 0)
    return max(0, pre - post)


def sim_board(cfg, r: dict, da: float = 0.0, dp: float = 0.0):
    """Same replay as calibration.shot_error (angle bias correction included)."""
    pre = [tuple(p) for p in r["pre_pucks"]]
    pre_q = tuple(r["pre_queen"]) if r.get("pre_queen") else None
    b_pos, ang_cmd, pwr = r["action"]
    ang = ang_cmd - float(r.get("angle_bias_used", 0.0)) + cfg.angle_bias_rad
    return predict_post_board(cfg, pre, pre_q, r.get("striker_x"), b_pos, ang + da, float(np.clip(pwr + dp, 0.05, 1.0)))


def board_err(r: dict, sim, sim_q) -> float:
    real = [tuple(p) for p in r["post_pucks"]]
    real_q = tuple(r["post_queen"]) if r.get("post_queen") else None
    e = board_distance(sim, real, CAP)
    if (sim_q is None) != (real_q is None):
        e += CAP
    elif sim_q is not None:
        e += min(CAP, float(np.hypot(sim_q[0] - real_q[0], sim_q[1] - real_q[1])))
    return e


def _fit_one(r: dict):
    """Grid-search the aim/power offset that best explains this shot."""
    cfg = load_board_config()
    sim, sim_q, _ = sim_board(cfg, r)
    e0 = board_err(r, sim, sim_q)
    sim_pk0 = len(r["pre_pucks"]) - len(sim) + (1 if (r.get("pre_queen") and not sim_q) else 0)
    best = (e0, 0.0, 0.0)
    for da in ANG_OFFS:
        for dp in PWR_OFFS:
            s, sq, _ = sim_board(cfg, r, float(da), float(dp))
            e = board_err(r, s, sq)
            if e < best[0] - 1e-9 or (abs(e - best[0]) < 1e-9 and abs(da) + abs(dp) < abs(best[1]) + abs(best[2])):
                best = (e, float(da), float(dp))
    return e0, best[0], best[1], best[2], sim_pk0


def match_still_coins(pre, post, still=0.004):
    """Displacement of coins that basically didn't move (detection jitter)."""
    if not pre or not post:
        return []
    from scipy.optimize import linear_sum_assignment
    A, B = np.asarray(pre), np.asarray(post)
    D = np.linalg.norm(A[:, None] - B[None], axis=-1)
    ri, ci = linear_sum_assignment(D)
    return [float(D[i, j]) for i, j in zip(ri, ci) if D[i, j] < still]


def table(rows, header):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    say("  " + "  ".join(str(h).ljust(n) for h, n in zip(header, w)))
    for row in rows:
        say("  " + "  ".join(str(x).ljust(n) for x, n in zip(row, w)))


def main() -> int:
    cfg = load_board_config()
    EXEC_NOISE = cfg.exec_noise
    allr = read_jsonl(SHOTS)
    trajs = read_jsonl(TRAJS)
    if not allr:
        say("No shots in data/shots.jsonl yet.")
        return 1
    usable, skipped = load_shots(SHOTS, TRAJS)

    # ------------------------------------------------------------------ 1
    say("=" * 78)
    say(f"1. DATA HEALTH   ({len(allr)} shots recorded)")
    say("=" * 78)
    say(f"  usable for physics : {len(usable)} ({pct(len(usable), len(allr))})")
    for k, v in skipped.items():
        note = {"coin_returned": "  <- more coins AFTER than before = vision miscount or penalty return",
                "no_motion": "  <- nothing moved: swipe may not have fired",
                "obscured": "  <- board hidden (popup/animation) at capture"}.get(k, "")
        say(f"  skipped {k:14s}: {v}{note}")
    big_jump = sum(1 for r in allr if abs(len(r["post_pucks"]) - len(r["pre_pucks"])) >= 3)
    say(f"  count jumps >=3 coins in one shot: {big_jump}  (very unlikely in real play -> vision errors)")

    # ------------------------------------------------------------------ 2
    say("")
    say("=" * 78)
    say("2. VISION NOISE FLOOR  (coins not touched by the shot, pre vs post)")
    say("=" * 78)
    jit = []
    for r in usable:
        jit += match_still_coins(r["pre_pucks"], r["post_pucks"])
    if jit:
        j = np.array(jit)
        say(f"  {len(j)} still coins: median jitter {np.median(j):.4f}, p90 {np.percentile(j, 90):.4f} board units"
            f"  (= {100 * np.median(j) / COIN_R:.0f}% / {100 * np.percentile(j, 90) / COIN_R:.0f}% of a coin radius)")
        say("  -> a coin position is known to about this precision; sim error can't go below this.")

    # ------------------------------------------------------------------ 3
    say("")
    say("=" * 78)
    say("3. PLAN vs REALITY  (what the planner expected vs what happened)")
    say("=" * 78)
    planned = [r for r in allr if r.get("plan") and r.get("pocketed") is not None]
    if planned:
        for key, title in (("shot", "by shot type"), ("src", "by candidate source")):
            g = defaultdict(list)
            for r in planned:
                k = r["plan"].get(key) or "?"
                if key == "src":
                    k = k.split("#")[0].split("+")[0] + ("+refine" if "refine" in k else "")
                g[k].append(r)
            rows = []
            for k, rs in sorted(g.items(), key=lambda kv: -len(kv[1])):
                exp = np.mean([x["plan"].get("exp_pots", 0) for x in rs])
                real = np.mean([x["pocketed"] for x in rs])
                hit = sum(1 for x in rs if x["pocketed"] > 0)
                fl = sum(1 for x in rs if x.get("foul"))
                rows.append((k, len(rs), f"{exp:.2f}", f"{real:.2f}", pct(hit, len(rs)), pct(fl, len(rs))))
            say(f"  {title}:")
            table(rows, ("type", "n", "expected pots", "real pots", "pot rate", "fouls"))
            say("")
        # confidence calibration
        say("  confidence check (planner expected pots -> real):")
        rows = []
        for lo, hi in ((0, 0.3), (0.3, 0.7), (0.7, 0.95), (0.95, 1.5), (1.5, 9)):
            rs = [r for r in planned if lo <= r["plan"].get("exp_pots", 0) < hi]
            if rs:
                rows.append((f"{lo}-{hi}", len(rs), f"{np.mean([x['pocketed'] for x in rs]):.2f}",
                             pct(sum(1 for x in rs if x["pocketed"] > 0), len(rs))))
        table(rows, ("expected", "n", "real pots", "pot rate"))
        net = sum(1 for r in planned if str(r["plan"].get("src", "")).startswith("net"))
        say(f"\n  ShotNet's own idea was chosen in {net}/{len(planned)} shots ({pct(net, len(planned)).strip()})")
    else:
        say("  (no shots with plan info yet)")

    # ------------------------------------------------------------------ 4 + 5
    say("")
    say("=" * 78)
    say(f"4. SIM REPLAY with current physics  ({len(usable)} usable shots)")
    say("=" * 78)
    say("  fitting aim/power offsets per shot (this takes a minute)...")
    with ProcessPoolExecutor() as pool:
        fits = list(pool.map(_fit_one, usable, chunksize=4))
    shot_type = [(r.get("plan") or {}).get("shot", "?") for r in usable]
    g = defaultdict(list)
    for r, f, st in zip(usable, fits, shot_type):
        g[st].append((r, f))
    rows = []
    tot = {"agree": 0, "opt": 0, "pess": 0}
    for st, items in sorted(g.items(), key=lambda kv: -len(kv[1])):
        agree = opt = pess = 0
        for r, (e0, eb, da, dp, spk) in items:
            rpk = n_pots(r)
            agree += spk == rpk
            opt += spk > rpk
            pess += spk < rpk
        tot["agree"] += agree; tot["opt"] += opt; tot["pess"] += pess
        e0s = [f[0] for _, f in items]
        rows.append((st, len(items), pct(agree, len(items)), pct(opt, len(items)), pct(pess, len(items)),
                     f"{np.mean(e0s):.3f}"))
    table(rows, ("shot type", "n", "pots agree", "sim too optimistic", "sim too pessimistic", "board err"))
    n = len(usable)
    say(f"  ALL: pots agree {pct(tot['agree'], n)}, sim optimistic {pct(tot['opt'], n)}, pessimistic {pct(tot['pess'], n)}")
    say("  (optimistic = sim said it pots, reality missed -> the planner trusts shots that fail)")

    say("")
    say("=" * 78)
    say("5. ERROR SPLIT  (which aim/power offset makes the sim match each real shot?)")
    say("=" * 78)
    E0 = np.array([f[0] for f in fits]); EB = np.array([f[1] for f in fits])
    DA = np.degrees([f[2] for f in fits]); DP = np.array([f[3] for f in fits])
    informative = (E0 - EB) > 0.02  # offset clearly matters for this shot
    say(f"  board error  as aimed: {E0.mean():.3f}   with best offset: {EB.mean():.3f}"
        f"   -> offsets explain {100 * (1 - EB.mean() / max(E0.mean(), 1e-9)):.0f}% of the error")
    if jit:
        floor = float(np.median(jit)) * np.mean([len(r["post_pucks"]) for r in usable])
        say(f"  vision noise floor for a whole board: ~{floor:.3f}")
    if informative.sum() >= 5:
        da, dp = DA[informative], DP[informative]
        say(f"  on {informative.sum()} shots where the offset clearly matters:")
        say(f"    aim offset   : mean {da.mean():+.2f} deg (bias), median |off| {np.median(np.abs(da)):.2f} deg,"
            f" p80 |off| {np.percentile(np.abs(da), 80):.2f} deg")
        say(f"    power offset : mean {dp.mean():+.3f} (bias), median |off| {np.median(np.abs(dp)):.3f},"
            f" p80 |off| {np.percentile(np.abs(dp), 80):.3f}")
        say(f"    planner assumes noise: aim {math.degrees(EXEC_NOISE[1]):.2f} deg, power {EXEC_NOISE[2]:.3f} (1 sigma)")
        at_edge = np.mean((np.abs(da) >= 2.9) | (np.abs(dp) >= 0.19))
        say(f"    offsets at the search edge (>=3 deg or >=0.2 power): {100 * at_edge:.0f}%  (high = not an aim problem)")
    say(f"  residual error AFTER best offset: mean {EB.mean():.3f}, p80 {np.percentile(EB, 80):.3f}"
        "  -> what aim can't explain = physics model / vision")
    worst = np.argsort(EB)[::-1][:5]
    say("  worst-explained shots (check these in data/recordings):")
    for i in worst:
        r = usable[i]
        say(f"    {r.get('traj_id')}  type={shot_type[i]:8s} err {E0[i]:.3f}->{EB[i]:.3f}"
            f"  coins {len(r['pre_pucks'])}->{len(r['post_pucks'])}")

    # ------------------------------------------------------------------ 6
    say("")
    say("=" * 78)
    say(f"6. STRIKER CLIPS  ({len(trajs)} recorded)")
    say("=" * 78)
    ok = [t for t in trajs if t.get("ok")]
    meas = [t for t in ok if t.get("striker")]
    say(f"  ok {len(ok)}, with a measured striker launch {len(meas)} ({pct(len(meas), len(trajs)).strip()})")
    reasons = defaultdict(int)
    for t in trajs:
        if not t.get("ok"):
            reasons[t.get("reason", "unknown")] += 1
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        say(f"    failed: {k:28s} {v}")
    fps = np.array([t.get("fps", 0) for t in trajs if t.get("fps")])
    if len(fps):
        say(f"  clip fps: median {np.median(fps):.0f}, p10 {np.percentile(fps, 10):.0f}, p90 {np.percentile(fps, 90):.0f}"
            "  (striker crosses the board in ~0.3-0.5 s -> low fps = few points = noisy speed)")
    if len(meas) >= 5:
        dev = np.array([(t["striker"]["dir_rad"] - (t["action"][1] - t["angle_bias_used"]) + math.pi) % (2 * math.pi) - math.pi
                        for t in meas])
        med = np.median(dev)
        sig = 1.4826 * np.median(np.abs(dev - med))
        say(f"  launch angle vs commanded: bias {math.degrees(med):+.2f} deg, spread (1 sigma) {math.degrees(sig):.2f} deg"
            f"  [planner assumes {math.degrees(EXEC_NOISE[1]):.2f}]")
        say("    (includes measurement noise, so the true hand-shake is <= this)")
        for backend in ("adb", "scrcpy"):
            sub = [t for t in meas if t.get("touch", "adb") == backend and t["striker"].get("v_first")]
            if len(sub) < 5:
                if sub or backend == "scrcpy":
                    say(f"  [{backend} touches] {len(sub)} measured launches (need 5 for stats)")
                continue
            P = np.array([t["action"][2] for t in sub]); V = np.array([t["striker"]["v_first"] for t in sub])
            dv = np.array([(t["striker"]["dir_rad"] - (t["action"][1] - t["angle_bias_used"]) + math.pi) % (2 * math.pi) - math.pi
                           for t in sub])
            say(f"  [{backend} touches] n={len(sub)}: speed vs power correlation {np.corrcoef(P, V)[0, 1]:.2f} (should be ~0.95+),"
                f" angle spread {math.degrees(1.4826 * np.median(np.abs(dv - np.median(dv)))):.2f} deg")
            rows = []
            for lo in np.arange(0, 1.0, 0.2):
                m = (P >= lo) & (P < lo + 0.2)
                if m.sum():
                    rows.append((f"{lo:.1f}-{lo + 0.2:.1f}", int(m.sum()), f"{np.median(V[m]):.2f}",
                                 f"{(np.percentile(V[m], 75) - np.percentile(V[m], 25)):.2f}"))
            table(rows, ("power", "n", "median speed", "spread (IQR)"))

    # ------------------------------------------------------------------ 7
    say("")
    say("=" * 78)
    brk = [r for r in allr if r.get("break_test")]
    say(f"7. BREAK REPEATABILITY TEST  ({len(brk)} fixed breaks so far)")
    say("=" * 78)
    tj = {t["traj_id"]: t for t in trajs}
    for backend in ("adb", "scrcpy"):
        grp = [r for r in brk if r.get("touch", "adb") == backend]
        if not grp:
            continue
        say(f"  [{backend} touches] {len(grp)} breaks")
        if len(grp) < 2:
            say("    need >= 2 breaks with this touch method to compare")
            continue
        sx = [r["striker_x"] for r in grp if r.get("striker_x") is not None]
        if len(sx) >= 2:
            say(f"    striker placement spread: {np.std(sx):.4f} board units (slider precision)")
        launches = [tj[r["traj_id"]]["striker"] for r in grp if r.get("traj_id") in tj and tj[r["traj_id"]].get("striker")]
        if len(launches) >= 2:
            dirs = np.degrees([l["dir_rad"] for l in launches]); vs = np.array([l["v_first"] for l in launches])
            say(f"    measured launch ({len(launches)}): direction spread {np.std(dirs):.2f} deg, "
                f"speed {vs.mean():.2f} +/- {vs.std():.2f} ({100 * vs.std() / max(vs.mean(), 1e-9):.0f}%)")
        say(f"    coins potted per break: {[n_pots(r) for r in grp]}")
        posts = [[tuple(p) for p in r["post_pucks"]] for r in grp if r.get("settled", True)]
        d = [board_distance(posts[i], posts[j], CAP) / max(1, len(posts[i]))
             for i in range(len(posts)) for j in range(i + 1, len(posts))]
        if d:
            say(f"    final boards differ by {np.median(d):.4f} per coin (median over pairs; vision floor ~0.0005)")
    if brk:
        say("  same command every time -> launch spread = the phone's own wobble (+ measurement noise).")
        say("  Compare adb vs scrcpy: a much smaller scrcpy spread means the ADB timing caused the wobble.")
        say("  (a break scatters 18 coins, so final boards differ even for tiny launch differences)")
    else:
        say("  no fixed breaks yet (one per game, automatic).")

    (DATA / "diagnosis.txt").write_text(_out.getvalue(), encoding="utf-8")
    print("\n(saved to data/diagnosis.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

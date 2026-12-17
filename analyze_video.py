"""Optional: learn the game's physics from a phone screen recording (60 fps, phone timestamps).

  python analyze_video.py <video.mp4>          (use the Python310 from play.bat; local CPU, ~30 min)
  python analyze_video.py <video.mp4> --modal  (detection on 40 parallel Modal containers, ~1 min, ~$0.1)
  python analyze_video.py <video.mp4> --fit-physics [--smoke]
      replay every shot in the sim from its real start state and search the table physics that best
      reproduces the full motion (12 parallel Modal searches, 2-fold cross-check). Saves
      data/video/video_physics.json; does NOT change the bot's physics.

Step 1 (slow, cached): run vision.onnx on every frame -> data/video/<name>.dets.npz
  per frame: timestamp + every detection (x, y in canonical board coords y-up, radius, class, conf).
Step 2 (fast): follow the striker and coins through each shot and measure, from real motion only:
  - how pieces slow down on the board (constant friction vs speed-proportional damping)
  - how much speed survives a wall bounce (wall restitution)
  - how smooth the tracks are (= measurement noise; compare with the bot's own noisy clips)
Nothing here changes the bot; it prints a report (also saved to data/video/<name>.report.txt).
Coordinates are the raw screen frame (bottom player at the bottom), board width = 1.0.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from carrom_rl.config import load_android_layout
from carrom_rl.vision import VisionDetector

OUT = Path("data/video")
STRIKER_MIN_R = 0.031  # detections at least this big (board widths) are the striker

_out = io.StringIO()


def say(s: str = "") -> None:
    print(s, flush=True)
    _out.write(s + "\n")


# ----------------------------------------------------------------------------- step 1: detections
def extract(video: Path, cache: Path, use_modal: bool = False) -> dict:
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    if use_modal:
        from dataclasses import asdict

        from carrom_rl.cloud_video import run_parallel

        cap = cv2.VideoCapture(str(video))
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1e-6, cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        data, _ = run_parallel(video, asdict(load_android_layout()), duration)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **data)
        return data
    det = VisionDetector(Path("vision.onnx"))
    L = load_android_layout()
    cap = cv2.VideoCapture(str(video))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts, rows = [], []
    t0 = time.time()
    k = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        board = fr[L.board_top: L.board_top + L.board_height, L.board_left: L.board_left + L.board_width]
        h, w = board.shape[:2]
        for cx, cy, r, cls, conf in det._parse_detections(det._infer_raw(board), w, h):
            nx, ny, nr = cx / w, 1.0 - cy / h, r / w
            if cls == 0 and nr >= STRIKER_MIN_R:
                cls = 1
            if cls != 1 and det._is_pocket_or_edge(nx, ny):
                continue
            rows.append((k, nx, ny, nr, cls, conf))
        k += 1
        if k % 500 == 0:
            el = time.time() - t0
            print(f"  frames {k}/{n_total}  ({k / el:.0f} fps, ~{(n_total - k) / max(1e-6, k / el) / 60:.1f} min left)", flush=True)
    data = {"t": np.array(ts), "dets": np.array(rows, dtype=np.float64).reshape(-1, 6)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    return data


def frames_of(data: dict) -> list[np.ndarray]:
    n = len(data["t"])
    d = data["dets"]
    idx = d[:, 0].astype(int)
    order = np.argsort(idx, kind="stable")
    d, idx = d[order], idx[order]
    splits = np.searchsorted(idx, np.arange(n + 1))
    return [d[splits[i]: splits[i + 1], 1:] for i in range(n)]  # per frame: [x, y, r, cls, conf]


# ----------------------------------------------------------------------------- step 2: tracks
def striker_track(frames: list[np.ndarray]) -> np.ndarray:
    """Best striker detection per frame (nan if none), gated for continuity."""
    n = len(frames)
    out = np.full((n, 2), np.nan)
    prev = None
    miss = 0
    for i, f in enumerate(frames):
        s = f[f[:, 3] == 1] if len(f) else f
        if len(s):
            if prev is not None and miss < 6:
                dist = np.hypot(s[:, 0] - prev[0], s[:, 1] - prev[1])
                j = int(np.argmin(dist))
                if dist[j] > 0.12 * (miss + 1):  # jump too big for one frame at 60 fps
                    j = int(np.argmax(s[:, 4]))
            else:
                j = int(np.argmax(s[:, 4]))
            out[i] = s[j, :2]
            prev, miss = out[i], 0
        else:
            miss += 1
    return out


def free_roll_segments(t: np.ndarray, pos: np.ndarray, min_pts: int = 10) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stretches where the striker moves in a straight line away from walls (no collisions)."""
    segs = []
    n = len(t)
    i = 0
    while i < n - 2:
        if np.isnan(pos[i, 0]):
            i += 1
            continue
        seg = [i]
        j = i + 1
        while j < n:
            if np.isnan(pos[j, 0]):
                if j - seg[-1] > 2:
                    break
                j += 1
                continue
            p, q = pos[seg[-1]], pos[j]
            step = math.hypot(*(q - p))
            if step < 0.0015 or step > 0.12:  # stopped, or a bad jump
                break
            if not (0.06 < q[0] < 0.94 and 0.06 < q[1] < 0.94):
                break
            if len(seg) >= 3:  # direction change -> a collision happened
                d1 = pos[seg[-1]] - pos[seg[-3]]
                d2 = q - pos[seg[-1]]
                c = float(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12)
                if c < 0.995:
                    break
            seg.append(j)
            j += 1
        if len(seg) >= min_pts:
            segs.append((t[seg] - t[seg[0]], pos[seg]))
        i = seg[-1] + 1 if len(seg) > 1 else i + 1
    return segs


def along(seg_pos: np.ndarray) -> np.ndarray:
    d = seg_pos - seg_pos[0]
    _, _, vt = np.linalg.svd(d - d.mean(0))
    u = vt[0] if float(vt[0] @ d[-1]) > 0 else -vt[0]
    return d @ u


def s_model(t, v0, f, c):
    if c < 1e-6:
        return v0 * t - 0.5 * f * t * t
    return (v0 + f / c) * (1 - np.exp(-c * t)) / c - f * t / c


def fit_friction(segs) -> None:
    from scipy.optimize import least_squares

    data = [(tt, along(pp)) for tt, pp in segs]
    for name, use_f, use_c in (("constant friction", True, False), ("speed-proportional damping", False, True),
                               ("both", True, True)):
        def res(x):
            f, c = (x[0] if use_f else 0.0), (x[1] if use_c else 0.0)
            return np.concatenate([x[2 + 2 * k] + s_model(tt, x[3 + 2 * k], f, c) - ss
                                   for k, (tt, ss) in enumerate(data)])
        x0 = [1.0, 0.5]
        lo, hi = [0.0, 0.0], [10.0, 10.0]
        for tt, ss in data:
            x0 += [0.0, max(0.05, (ss[-1] - ss[0]) / max(tt[-1], 1e-3))]
            lo += [-0.05, 0.0]
            hi += [0.05, 8.0]
        r = least_squares(res, x0, bounds=(lo, hi))
        rms = math.sqrt(float(np.mean(r.fun ** 2)))
        say(f"    {name:28s}: friction {r.x[0] if use_f else 0:.3f}, damping {r.x[1] if use_c else 0:.3f}"
            f"  -> fit error {rms * 1000:.2f} (x1e-3 board)")


def fit_physics(t, frames, striker, smoke: bool = False) -> None:
    import json

    from carrom_rl.calibration import physics_dict
    from carrom_rl.cloud_video import run_physics_fit
    from carrom_rl.config import load_board_config
    from carrom_rl.video_physics import PARAMS, extract_shots, phys_to_unit, total_loss

    shots = extract_shots(t, frames, striker)
    say("")
    say(f"FULL-MOTION PHYSICS FIT  ({len(shots)} clean shots: real start board + measured launch, 2 s of motion each)")
    if len(shots) < 8:
        say("  too few clean shots")
        return
    base = physics_dict(load_board_config())
    A, B = shots[0::2], shots[1::2]
    groups = {"A": A, "B": B, "all": shots}
    starts = [phys_to_unit(base), phys_to_unit(dict(base, friction_decel=0.5, viscous_damping=0.0))]
    rng = np.random.default_rng(0)
    starts += [np.clip(starts[1] + rng.normal(0, 0.2, len(PARAMS)), 0, 1) for _ in range(2)]
    if smoke:
        groups, starts = {"A": A[:4]}, starts[:1]
    jobs = [{"shots": g, "base_phys": base, "u_start": u.tolist(), "seed": 100 * k + m,
             "max_evals": 5 if smoke else 300, "group": name}
            for k, (name, g) in enumerate(groups.items()) for m, u in enumerate(starts)]
    say(f"  running {len(jobs)} parallel searches on Modal...")
    results, cost = run_physics_fit(jobs)
    say(f"  done, cost estimate ~${cost:.2f}")
    if smoke:
        say(f"  smoke ok: {results[0]['evals']} evals, train loss {results[0]['train_loss'] * 1000:.1f}" if results else "  smoke FAILED")
        return
    best = {g: min((r for r in results if r["group"] == g), key=lambda r: r["train_loss"]) for g in groups
            if any(r["group"] == g for r in results)}

    def score(phys, sh):
        e, a = total_loss(phys, sh)
        return f"error {e * 1000:5.1f}, pockets agree {a:3.0f}%"

    say("  cross-check (fit on one half, scored on the OTHER half it never saw):")
    for fit_on, test_on, test in (("A", "B", B), ("B", "A", A)):
        if fit_on in best:
            say(f"    half {test_on}: bot's current physics -> {score(base, test)}")
            say(f"            physics fitted on {fit_on}  -> {score(best[fit_on]['phys'], test)}")
    still = [dict(x, v0=[0.0, 0.0]) for x in shots]
    say(f"    (reference, nothing moves: error {total_loss(base, still)[0] * 1000:.1f})")
    if "all" in best:
        ph = best["all"]["phys"]
        say("  fitted on all shots (vs bot's current):")
        for name, _, _ in PARAMS:
            say(f"    {name:18s} {ph[name]:8.4f}   (bot: {base[name]:.4f})")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "video_physics.json").write_text(json.dumps({
            "params": {name: ph[name] for name, _, _ in PARAMS},
            "n_shots": len(shots), "train_loss": best["all"]["train_loss"],
            "folds": {g: {"train_loss": r["train_loss"], "params": {n: r["phys"][n] for n, _, _ in PARAMS}}
                      for g, r in best.items()},
        }, indent=2), encoding="utf-8")
        say(f"  saved {OUT / 'video_physics.json'} (not applied to the bot)")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_modal = "--modal" in sys.argv
    video = Path(args[0]) if args else None
    if video is None or not video.exists():
        print(__doc__)
        return 1
    cache = OUT / (video.stem + ".dets.npz")
    say(f"Video: {video.name}")
    data = extract(video, cache, use_modal=use_modal or "--fit-physics" in sys.argv)
    t = data["t"]
    frames = frames_of(data)
    dt = np.diff(t)
    say(f"  {len(t)} frames, {t[-1]:.0f} s, frame gap median {1000 * np.median(dt):.2f} ms (p95 {1000 * np.percentile(dt, 95):.2f})")

    s = striker_track(frames)
    say(f"  striker found in {100 * np.mean(~np.isnan(s[:, 0])):.0f}% of frames")
    segs = free_roll_segments(t, s)
    say(f"  clean straight striker runs (>= 10 frames, no collision, away from walls): {len(segs)}")
    if not segs:
        return 0

    # measurement noise: residual of a smooth (quadratic) fit along each run
    noise = []
    for tt, pp in segs:
        ss = along(pp)
        q = np.polyfit(tt, ss, 2)
        noise.append(np.std(ss - np.polyval(q, tt)))
        perp = (pp - pp[0]) @ np.array([[0, -1], [1, 0]]) @ (np.linalg.svd(pp - pp.mean(0))[2][0])
        noise[-1] = (noise[-1], float(np.std(perp)))
    nz = np.array(noise)
    say("")
    say("MEASUREMENT QUALITY")
    say(f"  position noise along the path: median {1000 * np.median(nz[:, 0]):.2f}, across: {1000 * np.median(nz[:, 1]):.2f} (x1e-3 board)")
    say("  (coin radius = 27 x1e-3; tiny numbers = the video measures motion very precisely)")
    speeds = []
    for tt, pp in segs:
        ss = along(pp)
        n0 = min(6, len(tt))
        v = np.polyfit(tt[:n0], ss[:n0], 1)[0]
        speeds.append(v)
    say(f"  launch-ish speeds measured: {np.percentile(speeds, 10):.2f} .. {np.percentile(speeds, 90):.2f} board/s")

    say("")
    say("HOW THE STRIKER SLOWS DOWN (fit over all clean runs together)")
    fit_friction(segs)
    say("  (the lowest fit error tells which slowdown model the game uses; the sim currently uses 'both')")

    if "--fit-physics" in sys.argv:
        fit_physics(t, frames, s, smoke="--smoke" in sys.argv)

    (OUT / (video.stem + ".report.txt")).write_text(_out.getvalue(), encoding="utf-8")
    print(f"\n(saved to {OUT / (video.stem + '.report.txt')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

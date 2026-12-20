"""High-rate shot recording (scrcpy) + trajectory extraction for physics calibration.

Recording (live, cheap): a background thread grabs scrcpy frames during the shot, crops the
board, downsizes to 640x640 and JPEG-encodes it in memory. After the shot the frames are
written to models/trajectories/<id>/ by a writer thread so the live loop is not delayed.

Extraction (background thread in play.py, process_recording): runs vision.onnx on each frame and measures
  - striker launch: direction, speed at release, deceleration (free roll before first impact)
  - coins: direction + speed right after each coin first starts moving
All coordinates are canonical [0,1]^2, y-up, in the shooting player's frame.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from typing import Callable

import cv2
import numpy as np

from carrom_rl.config import AndroidLayout

FRAME_SIZE = 640
STRIKER_MIN_R = 0.031  # detections at least this big (fraction of board width) are the striker


class ShotRecorder:
    """Background frame grabber for one shot at a time."""

    def __init__(
        self,
        grab_fn: Callable[[], np.ndarray | None],
        layout: AndroidLayout,
        out_root: Path,
        jpeg_quality: int = 85,
        max_seconds: float = 4.0,
    ) -> None:
        self.grab_fn = grab_fn
        self.layout = layout
        self.out_root = Path(out_root)
        self.jpeg_quality = int(jpeg_quality)
        self.max_seconds = float(max_seconds)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frames: list[tuple[float, bytes]] = []
        self._writers: list[threading.Thread] = []

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        L = self.layout
        board = frame[L.board_top : L.board_top + L.board_height, L.board_left : L.board_left + L.board_width]
        return cv2.resize(board, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_LINEAR)

    def _loop(self) -> None:
        t_end = time.monotonic() + self.max_seconds
        prev_small: np.ndarray | None = None
        while not self._stop.is_set() and time.monotonic() < t_end:
            frame = self.grab_fn()
            t = time.perf_counter()
            if frame is None:
                time.sleep(0.003)
                continue
            crop = self._crop(frame)
            # scrcpy may hand back the same picture twice; duplicates would fake zero velocity
            small = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_AREA)
            if prev_small is not None and float(np.mean(cv2.absdiff(small, prev_small))) < 0.15:
                continue
            prev_small = small
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                self._frames.append((t, buf.tobytes()))

    def start(self) -> None:
        self._stop.clear()
        self._frames = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_and_save(
        self, meta: dict, on_written: Callable[[str], None] | None = None
    ) -> tuple[str, float]:
        """Stop recording and write frames + meta in the background. Returns (traj_id, fps)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        frames, self._frames = self._frames, []
        self._thread = None
        if len(frames) < 6:
            return "", 0.0
        traj_id = time.strftime("%Y%m%d-%H%M%S") + f"-{int((time.time() % 1) * 1000):03d}"
        fps = (len(frames) - 1) / max(1e-3, frames[-1][0] - frames[0][0]) if len(frames) > 1 else 0.0
        meta = {**meta, "traj_id": traj_id, "frame_size": FRAME_SIZE, "fps": round(fps, 1)}

        def _write() -> None:
            d = self.out_root / traj_id
            d.mkdir(parents=True, exist_ok=True)
            for k, (_, data) in enumerate(frames):
                (d / f"{k:03d}.jpg").write_bytes(data)
            meta["t"] = [round(t - frames[0][0], 4) for t, _ in frames] if frames else []
            (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            if on_written is not None:
                on_written(traj_id)

        w = threading.Thread(target=_write, daemon=False)
        w.start()
        self._writers = [x for x in self._writers if x.is_alive()] + [w]
        return traj_id, fps

    def flush(self) -> None:
        for w in self._writers:
            w.join(timeout=10.0)


# ----------------------------------------------------------------------------- extraction
def detect_canonical(detector, img_bgr: np.ndarray, player: int) -> list[tuple[float, float, int, float]]:
    """Run vision.onnx on a 640x640 board crop. Returns [(x, y, cls, conf)] in the player's frame.

    cls: 0 = puck, 1 = striker, 2 = queen (vision.CLASSES order).
    """
    h, w = img_bgr.shape[:2]
    out: list[tuple[float, float, int, float]] = []
    for cx, cy, r, cls_id, conf in detector._parse_detections(detector._infer_raw(img_bgr), w, h):
        nx, ny = cx / w, 1.0 - cy / h
        # The glowing / moving striker is often labelled "puck"; it is clearly bigger than a coin
        # (radius ~0.035 vs 0.027 of the board), same rule as the live detector uses.
        if cls_id == 0 and r / w >= STRIKER_MIN_R:
            cls_id = 1
        if cls_id != 1:
            if detector._is_pocket_or_edge(nx, ny) or detector._is_painted_dot(img_bgr, cx, cy, r, nx, ny):
                continue
        if player == 1:
            nx, ny = 1.0 - nx, 1.0 - ny
        out.append((nx, ny, int(cls_id), float(conf)))
    return out


def _fit_line(ts: np.ndarray, ps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares p(t) = p0 + v t. Returns (p0, v)."""
    A = np.stack([np.ones_like(ts), ts], axis=1)
    coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
    return coef[0], coef[1]


def extract_shot(
    frames_dets: list[list[tuple[float, float, int, float]]],
    times: list[float],
    pre_coins: list[list[float]],
    striker_x: float | None = None,
) -> dict:
    """Measure striker launch and coins' first-motion velocities from per-frame detections.

    Always returns a dict with "ok" and, when not ok, a "reason".
    """
    T = np.asarray(times, dtype=np.float64)
    n = len(frames_dets)
    if n < 6:
        return {"ok": False, "reason": "too_few_frames"}

    # ---- seed striker on the shooter's baseline (avoids center-circle false positives at (0.5, 0.5))
    base_cands: list[tuple[int, np.ndarray, float]] = []
    for k in range(min(n, 10)):
        for x, y, c, conf in frames_dets[k]:
            if c == 1 and 0.10 <= y <= 0.23 and 0.14 <= x <= 0.86:
                base_cands.append((k, np.array([x, y]), conf))
    if not base_cands:
        return {"ok": False, "reason": "striker_not_on_baseline"}

    first_k = base_cands[0][0]
    near_first = [p for k, p, _ in base_cands if k <= first_k + 3]
    if striker_x is not None:
        seed_rest = min(near_first, key=lambda p: abs(float(p[0]) - float(striker_x)))
    else:
        seed_rest = np.median(np.stack(near_first), axis=0)

    # Reject static painted center-circle false positives near (0.5, 0.5) seen while striker rests on baseline
    center_hits = sum(
        1 for k in range(min(n, 8))
        if any(c == 1 and math.hypot(x - 0.5, y - 0.5) < 0.035 for x, y, c, _ in frames_dets[k])
    )
    ignore_center = center_hits >= 2 and math.hypot(float(seed_rest[0]) - 0.5, float(seed_rest[1]) - 0.5) > 0.05

    # ---- striker track (gated by elapsed time so pull-back occlusion gaps don't drop launch frames)
    s_pos: list[np.ndarray | None] = []
    prev = None
    prev_i = -1
    for i, dets in enumerate(frames_dets):
        cands = [
            np.array([x, y]) for x, y, c, _ in sorted(dets, key=lambda d: -d[3])
            if c == 1 and not (ignore_center and math.hypot(x - 0.5, y - 0.5) < 0.035)
        ]
        if prev is None:
            cands = [c for c in cands if np.linalg.norm(c - seed_rest) < 0.05]
        else:
            dt = max(0.016, float(T[i] - T[prev_i]))
            near_rest = np.linalg.norm(prev - seed_rest) < 0.02
            max_jump = min(0.65, max(0.15, (0.12 if near_rest else 0.08) + 2.8 * dt))
            cands = [c for c in cands if np.linalg.norm(c - prev) < max_jump]
        p = cands[0] if cands else None
        s_pos.append(p)
        if p is not None:
            prev = p
            prev_i = i

    valid = [i for i, p in enumerate(s_pos) if p is not None]
    if len(valid) < 3:
        return {"ok": False, "reason": "striker_not_detected"}
    pre_move = [i for i in valid if np.linalg.norm(s_pos[i] - seed_rest) <= 0.015]
    rest = np.median(np.stack([s_pos[i] for i in (pre_move[:3] or valid[:3])]), axis=0)
    if rest[1] > 0.30:  # striker must start on the shooter's baseline
        return {"ok": False, "reason": "striker_not_on_baseline"}
    moving = [i for i in valid if np.linalg.norm(s_pos[i] - rest) > 0.015]
    if not moving:
        return {"ok": False, "reason": "striker_never_moved"}
    i_rel = moving[0]

    # ---- coin tracks (identity from the pre-shot board, Hungarian matching frame to frame)
    from scipy.optimize import linear_sum_assignment

    C = np.asarray(pre_coins, dtype=np.float64).reshape(-1, 2)
    tracks = np.full((n, len(C), 2), np.nan)
    cur = C.copy()
    alive = np.ones(len(C), dtype=bool)
    for k, dets in enumerate(frames_dets):
        D_pts = np.array([[x, y] for x, y, c, _ in dets if c != 1]).reshape(-1, 2)
        idx = np.where(alive)[0]
        if len(D_pts) and len(idx):
            cost = np.linalg.norm(cur[idx][:, None] - D_pts[None], axis=-1)
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] < 0.10:
                    tracks[k, idx[a]] = D_pts[b]
                    cur[idx[a]] = D_pts[b]

    # first frame (at or after striker release) where each coin has moved > 0.01 from its pre position
    onset: dict[int, int] = {}
    for j in range(len(C)):
        for k in range(i_rel, n):
            p = tracks[k, j]
            if not np.isnan(p[0]) and np.linalg.norm(p - C[j]) > 0.010:
                # require it to keep moving away next valid frame (reject single-frame jitter)
                nxt = [q for q in tracks[k + 1 : k + 3, j] if not np.isnan(q[0])]
                if nxt and np.linalg.norm(nxt[0] - C[j]) > np.linalg.norm(p - C[j]):
                    onset[j] = k
                break
    first_coin_frame = min(onset.values()) if onset else n

    # ---- striker free-roll segment: from release, straight line, no coin moved yet,
    #      away from walls, no detection gaps, at most 0.3 s
    seg: list[int] = []
    for i in valid:
        if i < i_rel:
            continue
        if i >= first_coin_frame or (seg and i - seg[-1] > 2) or T[i] - T[i_rel] > 0.30:
            break
        x, y = s_pos[i]
        if not (0.05 < x < 0.95 and 0.05 < y < 0.95):
            break
        seg.append(i)
    striker: dict | None = None
    if len(seg) >= 2:  # fast shots reach a coin within a few frames; 2 points + the rest spot still give direction
        ts, ps = T[seg], np.stack([s_pos[i] for i in seg])
        _, v = _fit_line(ts, ps)
        # direction: the striker leaves from its rest spot, so fit the line through rest + points
        d_all = np.vstack([rest, ps]) - rest
        _, _, vt = np.linalg.svd(d_all - d_all.mean(0))
        u = vt[0] if float(vt[0] @ (ps[-1] - rest)) > 0 else -vt[0]
        s_along = (ps - rest) @ u  # distance from rest along the launch direction
        tt = ts - ts[0]
        decel = None
        if len(seg) >= 8:  # only long segments give a usable per-shot deceleration
            q = np.polyfit(tt, s_along, 2)
            decel = float(-2.0 * q[0])
            v_first = float(q[1])
        else:
            v_first = float(np.linalg.norm(v))
        striker = {
            "rest": rest.round(5).tolist(),
            "dir_rad": float(math.atan2(u[1], u[0])),
            "v_first": round(v_first, 4),
            "decel": None if decel is None else round(decel, 4),
            "n_pts": len(seg),
            # raw points so the calibrator can refit speed with a shared friction estimate
            "seg_t": [round(float(x), 4) for x in tt],
            "seg_s": [round(float(x), 5) for x in s_along],
        }

    coins = []
    for j, k0 in sorted(onset.items(), key=lambda kv: kv[1]):
        pts = [(T[k], tracks[k, j]) for k in range(k0, min(n, k0 + 5)) if not np.isnan(tracks[k, j][0])]
        if len(pts) < 3:
            continue
        ts = np.array([p[0] for p in pts])
        ps = np.stack([p[1] for p in pts])
        _, v = _fit_line(ts, ps)
        sp = float(np.linalg.norm(v))
        if sp < 0.05:
            continue
        coins.append({
            "idx": int(j),
            "pre": C[j].round(5).tolist(),
            "onset_t": round(float(T[k0] - T[i_rel]), 4),
            "dir_rad": float(math.atan2(v[1], v[0])),
            "speed": round(sp, 4),
            "n_pts": len(pts),
        })
    return {"ok": True, "striker": striker, "coins": coins, "n_frames": n, "release_frame": int(i_rel)}


def process_recording(detector, rec_dir: Path, keep_failed_dir: Path | None = None) -> dict:
    """Run detection + extraction on one saved recording; delete its frames afterwards.

    Failed recordings are moved to `keep_failed_dir` (last few kept) for inspection.
    """
    import shutil

    meta = json.loads((rec_dir / "meta.json").read_text(encoding="utf-8"))
    frames = sorted(rec_dir.glob("*.jpg"))
    dets = []
    for f in frames:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        dets.append(detect_canonical(detector, img, int(meta["player"])) if img is not None else [])
    pre = list(meta["pre_pucks"]) + ([meta["pre_queen"]] if meta.get("pre_queen") else [])
    res = extract_shot(dets, meta["t"][: len(dets)], pre, striker_x=meta.get("striker_x"))
    rec = {
        "traj_id": meta["traj_id"],
        "player": meta["player"],
        "action": meta["action"],
        "angle_bias_used": meta["angle_bias_used"],
        "striker_x": meta.get("striker_x"),
        "fps": meta.get("fps"),
        "touch": meta.get("touch", "adb"),
        **res,
    }
    if not res["ok"] and keep_failed_dir is not None:
        keep_failed_dir.mkdir(parents=True, exist_ok=True)
        old = sorted(keep_failed_dir.iterdir())
        for d in old[: max(0, len(old) - 19)]:
            shutil.rmtree(d, ignore_errors=True)
        shutil.move(str(rec_dir), str(keep_failed_dir / f"{rec_dir.name}_{res['reason']}"))
    else:
        shutil.rmtree(rec_dir, ignore_errors=True)
    return rec

"""Modal: run vision.onnx over a long screen recording in parallel (used by analyze_video.py --modal).

The video is uploaded once to the Modal Volume "carrom-video". It is split into time slices; each
container seeks to its slice, detects pieces in every frame and returns the rows. Output format
matches analyze_video.extract(): per frame timestamp + (x, y, radius, class, conf) in canonical
board coordinates (y-up, board width 1.0).
"""

from __future__ import annotations

import modal

SLICE_CPUS = 4
MAX_CONTAINERS = 40
CORE_HOUR = 0.047  # same estimate as learner.py
STRIKER_MIN_R = 0.031

app = modal.App("carrom-video")
video_vol = modal.Volume.from_name("carrom-video", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("numpy<2.3", "opencv-python-headless", "onnxruntime", "scipy")
    .add_local_file("vision.onnx", "/root/vision.onnx")
    .add_local_python_source("carrom_rl")
)


@app.function(image=image, cpu=SLICE_CPUS, memory=4096, volumes={"/vid": video_vol}, timeout=1800,
              max_containers=MAX_CONTAINERS)
def detect_slice(video_name: str, t0: float, t1: float, layout: dict) -> dict:
    """Detections for every frame with timestamp in [t0, t1). Returns {"t": [...], "rows": [...]}."""
    from pathlib import Path

    import cv2

    from carrom_rl.vision import VisionDetector

    det = VisionDetector(Path("/root/vision.onnx"))
    top, left = int(layout["board_top"]), int(layout["board_left"])
    bh, bw = int(layout["board_height"]), int(layout["board_width"])

    def open_at(sec: float):
        cap = cv2.VideoCapture(f"/vid/{video_name}")
        if sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
        return cap

    cap = open_at(max(0.0, t0 - 1.0))  # seek a little early, then skip to t0
    ok, fr = cap.read()
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if not ok or t > t0 + 0.02:  # seek overshot: decode from the start instead (slow but exact)
        cap = open_at(0.0)
        ok, fr = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    ts: list[float] = []
    rows: list[tuple] = []
    while ok and t < t1:
        if t >= t0:
            board = fr[top: top + bh, left: left + bw]
            h, w = board.shape[:2]
            for cx, cy, r, cls, conf in det._parse_detections(det._infer_raw(board), w, h):
                nx, ny, nr = cx / w, 1.0 - cy / h, r / w
                if cls == 0 and nr >= STRIKER_MIN_R:
                    cls = 1
                if cls != 1 and det._is_pocket_or_edge(nx, ny):
                    continue
                rows.append((round(t, 5), nx, ny, nr, int(cls), float(conf)))
            ts.append(round(t, 5))
        ok, fr = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    return {"t": ts, "rows": rows}


def run_parallel(video_path, layout: dict, duration_s: float, n_slices: int = MAX_CONTAINERS) -> tuple[dict, float]:
    """Upload (once), detect in parallel, merge. Returns ({"t", "dets"} like analyze_video.extract, cost estimate)."""
    import re
    import time
    from pathlib import Path

    import numpy as np

    video_path = Path(video_path)
    remote = re.sub(r"[^A-Za-z0-9_.-]", "_", video_path.name)
    with app.run():
        existing = {e.path.strip("/") for e in video_vol.listdir("/")}
        if remote not in existing:
            print(f"  uploading {video_path.name} ({video_path.stat().st_size / 1e6:.0f} MB) to Modal volume 'carrom-video'...",
                  flush=True)
            with video_vol.batch_upload() as b:
                b.put_file(str(video_path), f"/{remote}")
        edges = np.linspace(0.0, duration_s + 1.0, n_slices + 1)
        args = [(remote, float(edges[i]), float(edges[i + 1]), layout) for i in range(n_slices)]
        print(f"  detecting on {n_slices} Modal containers ({SLICE_CPUS} CPUs each)...", flush=True)
        t_start = time.monotonic()
        parts = list(detect_slice.starmap(args))
        minutes = (time.monotonic() - t_start) / 60.0

    ts = np.array(sorted({t for p in parts for t in p["t"]}))
    rows = [r for p in parts for r in p["rows"]]
    dets = np.array(rows, dtype=np.float64).reshape(-1, 6)
    if len(dets):
        dets[:, 0] = np.searchsorted(ts, dets[:, 0])  # timestamp -> frame index
    cost = n_slices * SLICE_CPUS * CORE_HOUR * minutes / 60.0
    print(f"  done in {minutes * 60:.0f} s wall time, {len(ts)} frames, cost estimate ~${cost:.2f}", flush=True)
    return {"t": ts, "dets": dets}, cost


FIT_CPUS = 8


@app.function(image=image, cpu=FIT_CPUS, memory=4096, timeout=1800, max_containers=MAX_CONTAINERS)
def fit_physics_restart(shots: list, base_phys: dict, u_start: list, seed: int, max_evals: int) -> dict:
    from carrom_rl.video_physics import fit_restart

    return fit_restart(shots, base_phys, u_start, seed, max_evals=max_evals, workers=FIT_CPUS)


def run_physics_fit(jobs: list[dict]) -> tuple[list[dict], float]:
    """jobs: [{shots, base_phys, u_start, seed, max_evals, group}] -> results (same order) + cost estimate."""
    import time

    with app.run():
        t0 = time.monotonic()
        res = list(fit_physics_restart.starmap(
            [(j["shots"], j["base_phys"], j["u_start"], j["seed"], j["max_evals"]) for j in jobs],
            return_exceptions=True, wrap_returned_exceptions=False))
        minutes = (time.monotonic() - t0) / 60.0
    out = []
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            print(f"  restart {j['seed']} failed: {r}", flush=True)
            continue
        out.append({**r, "group": j["group"]})
    return out, len(jobs) * FIT_CPUS * CORE_HOUR * minutes / 60.0

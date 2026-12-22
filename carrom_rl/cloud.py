"""Modal functions used by the background learner (carrom_rl/learner.py).

Nothing here is run by hand: play.py starts the learner, the learner calls these.
Self-play samples live on a Modal Volume (never downloaded); only the trained ShotNet
weights and fitted physics come back to the PC.
"""

from __future__ import annotations

import modal

SELFPLAY_CPUS = 4      # self-play processes per container
CALIB_CPUS = 4
TRAIN_CPUS = 8
MAX_CONTAINERS = 40    # hard cap per function (well under 100)

app = modal.App("carrom-learner")
data_vol = modal.Volume.from_name("carrom-learner-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy<2.3", "scipy")
    .add_local_python_source("carrom_rl")
)


def _cfg(physics: dict):
    from dataclasses import fields, replace
    import os

    from carrom_rl.config import BoardConfig

    for key in ("CARROM_GAME_TABLE", "CARROM_STRIKER_MAX_SPEED", "CARROM_POWER_OFFSET", "CARROM_POWER_SCALE"):
        if key in physics and physics[key] is not None:
            os.environ[key] = str(physics[key])
    valid = {f.name for f in fields(BoardConfig)}
    return replace(BoardConfig(), **{k: float(v) for k, v in physics.items() if k in valid})


def _npz_to_dict(data: bytes | None):
    import io

    import numpy as np

    if data is None:
        return None
    with np.load(io.BytesIO(data)) as d:
        return {k: d[k] for k in d.files}


@app.function(image=image, cpu=CALIB_CPUS, memory=2048, timeout=1200, max_containers=MAX_CONTAINERS)
def calib_restart(records: list[dict], physics: dict, train_idx: list[int], u_start: list[float], seed: int,
                  random_samples: int, max_evals: int, fixed: dict) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from carrom_rl import calibration as cal

    base = _cfg(physics)
    lo, hi = cal.bounds_with_fixed(fixed)
    with ProcessPoolExecutor(CALIB_CPUS, initializer=cal.init_worker, initargs=(records, base)) as pool:
        obj = cal.Objective(pool, train_idx, CALIB_CPUS, lo, hi)
        u, err = cal.fit_from_start(obj, np.asarray(u_start), np.random.default_rng(seed), random_samples, max_evals)
    return {"v_fit": (lo + u * (hi - lo)).tolist(), "train_err": err}


@app.function(image=image, cpu=SELFPLAY_CPUS, memory=4096, timeout=1800, max_containers=MAX_CONTAINERS,
              volumes={"/data": data_vol})
def selfplay_worker(seed: int, seconds: float, physics: dict, net_npz: bytes | None, tag: str) -> dict:
    import gzip
    import json
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    from carrom_rl.selfplay import merge_stats, run_selfplay_process

    cfg = _cfg(physics)
    weights = _npz_to_dict(net_npz)
    with ProcessPoolExecutor(SELFPLAY_CPUS) as ex:
        futs = [ex.submit(run_selfplay_process, cfg, seed * 100 + k, seconds, weights) for k in range(SELFPLAY_CPUS)]
        parts = [f.result() for f in futs]
    samples = [x for smp, _ in parts for x in smp]
    out = Path("/data/selfplay")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_{seed}.json.gz").write_bytes(gzip.compress(json.dumps(samples).encode("utf-8")))
    data_vol.commit()
    return {"n": len(samples), "stats": merge_stats([st for _, st in parts])}


@app.function(image=image, cpu=TRAIN_CPUS, memory=8192, timeout=1800, volumes={"/data": data_vol})
def train_shotnet(physics: dict, init_state: bytes | None, real_samples: list[dict], epochs: int,
                  max_samples: int) -> dict:
    """Train ShotNet on the newest self-play samples on the volume (+ real shots)."""
    import gzip
    import io
    import json
    from pathlib import Path

    import numpy as np
    import torch

    from carrom_rl import shotnet

    torch.set_num_threads(TRAIN_CPUS)
    data_vol.reload()
    files = sorted(Path("/data/selfplay").glob("*.json.gz"), reverse=True)  # newest first (tag = timestamp)
    samples: list[dict] = []
    used = 0
    for f in files:
        if len(samples) >= max_samples:
            break
        samples.extend(json.loads(gzip.decompress(f.read_bytes())))
        used += 1
    for f in files[used * 2 + 2:]:  # keep a window of recent files, drop the rest
        f.unlink(missing_ok=True)
    data_vol.commit()
    samples = samples[:max_samples]
    state = torch.load(io.BytesIO(init_state), map_location="cpu") if init_state else None
    model, metrics = shotnet.train(samples + real_samples, _cfg(physics), init_state=state, epochs=epochs,
                                   log=lambda m: None)
    buf, npz = io.BytesIO(), io.BytesIO()
    torch.save(model.state_dict(), buf)
    np.savez(npz, **shotnet.export_numpy(model))
    return {"state": buf.getvalue(), "npz": npz.getvalue(), "metrics": metrics, "n_samples": len(samples)}


@app.function(image=image, timeout=600, volumes={"/data": data_vol})
def upload_samples(name: str, blob: bytes) -> int:
    from pathlib import Path

    out = Path("/data/selfplay")
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_bytes(blob)
    data_vol.commit()
    return len(blob)


@app.function(image=image, timeout=600, volumes={"/data": data_vol})
def archive_selfplay(dest: str) -> int:
    """Move every current self-play file to /data/<dest>/ (kept, but no longer used for training)."""
    from pathlib import Path

    src = Path("/data/selfplay")
    if not src.exists():
        return 0
    out = Path("/data") / dest
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.glob("*.json.gz"):
        f.rename(out / f.name)
        n += 1
    data_vol.commit()
    return n

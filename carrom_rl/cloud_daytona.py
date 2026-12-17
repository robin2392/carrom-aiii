"""Daytona sandbox backend for the background learner (carrom_rl/learner.py).

Drop-in alternative to Modal (carrom_rl/cloud.py). Runs the same 4 operations
(upload_samples, calib_restart, selfplay_worker, train_shotnet) inside
ephemeral Daytona v2 Linux sandboxes sharing a persistent Daytona Volume (/data).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import time
from typing import Any

IMAGE_NAME = "carrom-learner-py310-v1"
VOLUME_NAME = "carrom-learner-data"

# Daytona vCPU-hour and GiB-hour estimates (USD)
VCPU_HOUR_USD = 0.0504
GIB_HOUR_USD = 0.0162

# Requested sandbox shapes (1 core = 2 vCPUs in Daytona)
CALIB_VCPUS = 4
CALIB_MEM_GIB = 2.0
SELFPLAY_VCPUS = 4
SELFPLAY_MEM_GIB = 4.0
TRAIN_VCPUS = 8
TRAIN_MEM_GIB = 8.0

_LIFECYCLE = {"timeout_seconds": 2700, "on_timeout": "delete", "idle_expiry_seconds": 600, "on_idle_timeout": "delete"}

_REMOTE_RUNNER = r'''"""Remote job entrypoint executed inside a Daytona sandbox."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
import gzip
import io
import json
from pathlib import Path
import pickle
import sys


def _cfg(physics: dict):
    from carrom_rl.config import BoardConfig

    valid = {f.name for f in fields(BoardConfig)}
    return replace(BoardConfig(), **{k: float(v) for k, v in physics.items() if k in valid})


def _npz_to_dict(data: bytes | None):
    import numpy as np

    if data is None:
        return None
    with np.load(io.BytesIO(data)) as d:
        return {k: d[k] for k in d.files}


def run_calib(p: dict) -> dict:
    import numpy as np
    from carrom_rl import calibration as cal

    base = _cfg(p["physics"])
    lo, hi = cal.bounds_with_fixed(p["fixed"])
    cpus = int(p["cpus"])
    with ProcessPoolExecutor(cpus, initializer=cal.init_worker, initargs=(p["records"], base)) as pool:
        obj = cal.Objective(pool, p["train_idx"], cpus, lo, hi)
        u, err = cal.fit_from_start(
            obj, np.asarray(p["u_start"]), np.random.default_rng(int(p["seed"])),
            int(p["random_samples"]), int(p["max_evals"]),
        )
    return {"v_fit": (lo + u * (hi - lo)).tolist(), "train_err": err}


def run_selfplay(p: dict) -> dict:
    from carrom_rl.selfplay import merge_stats, run_selfplay_process

    cfg = _cfg(p["physics"])
    weights = _npz_to_dict(p["net_npz"])
    cpus = int(p["cpus"])
    seed = int(p["seed"])
    seconds = float(p["seconds"])
    with ProcessPoolExecutor(cpus) as ex:
        futs = [ex.submit(run_selfplay_process, cfg, seed * 100 + k, seconds, weights) for k in range(cpus)]
        parts = [f.result() for f in futs]
    samples = [x for smp, _ in parts for x in smp]
    out = Path("/data/selfplay")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{p['tag']}_{seed}.json.gz").write_bytes(gzip.compress(json.dumps(samples).encode("utf-8")))
    return {"n": len(samples), "stats": merge_stats([st for _, st in parts])}


def run_train(p: dict) -> dict:
    import numpy as np
    import torch
    from carrom_rl import shotnet

    torch.set_num_threads(int(p["cpus"]))
    sp_dir = Path("/data/selfplay")
    sp_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(sp_dir.glob("*.json.gz"), reverse=True)
    samples: list[dict] = []
    used = 0
    max_samples = int(p["max_samples"])
    for f in files:
        if len(samples) >= max_samples:
            break
        samples.extend(json.loads(gzip.decompress(f.read_bytes())))
        used += 1
    for f in files[used * 2 + 2:]:
        f.unlink(missing_ok=True)
    samples = samples[:max_samples]
    init_state = p["init_state"]
    state = torch.load(io.BytesIO(init_state), map_location="cpu") if init_state else None
    model, metrics = shotnet.train(
        samples + p["real_samples"], _cfg(p["physics"]), init_state=state,
        epochs=int(p["epochs"]), log=lambda m: None,
    )
    buf, npz = io.BytesIO(), io.BytesIO()
    torch.save(model.state_dict(), buf)
    np.savez(npz, **shotnet.export_numpy(model))
    return {"state": buf.getvalue(), "npz": npz.getvalue(), "metrics": metrics, "n_samples": len(samples)}


def run_match(p: dict) -> dict:
    from carrom_rl.match import run_match_process

    cfg = _cfg(p["physics"])
    weights = _npz_to_dict(p["net_npz"])
    cpus = int(p["cpus"])
    seed = int(p["seed"])
    with ProcessPoolExecutor(cpus) as ex:
        futs = [ex.submit(run_match_process, cfg, seed * 100 + k, float(p["seconds"]), weights,
                          p["variants"], p.get("planner_kw")) for k in range(cpus)]
        games = [g for f in futs for g in f.result()]
    return {"games": games}


def run_archive(p: dict) -> dict:
    src = Path("/data/selfplay")
    out = Path("/data") / p["dest"]
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    if src.exists():
        for f in list(src.glob("*.json.gz")):
            # bucket volumes allow neither rename nor copying timestamps: plain byte copy + delete
            (out / f.name).write_bytes(f.read_bytes())
            f.unlink()
            n += 1
    return {"n": n}


def run_rl_bc(p: dict) -> dict:
    from carrom_rl.rl_train import remote_bc

    return remote_bc(p)


def run_rl_ppo(p: dict) -> dict:
    from carrom_rl.rl_train import remote_ppo

    return remote_ppo(p)


def main() -> int:
    mode = sys.argv[1]
    payload = pickle.loads(Path("/workspace/in.pkl").read_bytes())
    handlers = {"calib": run_calib, "selfplay": run_selfplay, "train": run_train, "archive": run_archive, "match": run_match,
                "rl_bc": run_rl_bc, "rl_ppo": run_rl_ppo}
    res = handlers[mode](payload)
    Path("/workspace/out.pkl").write_bytes(pickle.dumps(res, protocol=4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _collect_carrom_files() -> dict[str, bytes]:
    pkg_dir = Path(__file__).resolve().parent
    return {
        f"/workspace/carrom_rl/{p.name}": p.read_bytes()
        for p in sorted(pkg_dir.glob("*.py"))
    }


def _sandbox_cost(vcpus: int, mem_gib: float, wall_seconds: float) -> float:
    return (vcpus * VCPU_HOUR_USD + mem_gib * GIB_HOUR_USD) * max(0.0, wall_seconds) / 3600.0


@dataclass
class _Limits:
    max_cores: float = 2.0
    max_mem_gib: float = 8.0
    max_parallel: int = 2
    total_vcpus: int = 10
    total_mem_gib: float = 10.0


class DaytonaBackend:
    """Manages Daytona image, volume, limits, and parallel sandbox jobs for one session."""

    def __init__(self, settings: dict, log_fn=None) -> None:
        self.settings = settings
        self.log = log_fn or (lambda _m: None)
        self._client = None
        self._v2 = None
        self._volume = None
        self._image_ref: str | None = None
        self._limits = _Limits(
            max_parallel=max(1, int(settings.get("daytona_max_parallel", 2))),
            total_vcpus=max(1, int(settings.get("daytona_total_vcpus", 10))),
            total_mem_gib=max(0.5, float(settings.get("daytona_total_mem_gib", 10.0))),
        )
        self._code_files: dict[str, bytes] = {}

    def _api_key(self) -> str:
        key = (os.environ.get("DAYTONA_API_KEY") or self.settings.get("daytona_api_key") or "").strip()
        if not key:
            raise RuntimeError(
                "DAYTONA_API_KEY is not set. Set the DAYTONA_API_KEY environment variable "
                "(or add daytona_api_key to data/settings.json) to use Daytona."
            )
        return key

    @contextmanager
    def session(self):
        from daytona import Daytona, DaytonaConfig

        api_key = self._api_key()
        self._client = Daytona(DaytonaConfig(api_key=api_key, request_timeout=120.0))
        self._v2 = self._client.v2
        try:
            self._prepare()
            yield self
        finally:
            self._v2 = None
            try:
                self._client.close()
            finally:
                self._client = None

    def _prepare(self) -> None:
        assert self._v2 is not None
        self._code_files = _collect_carrom_files()
        self._image_ref = self._ensure_image()
        self._volume = self._ensure_volume()
        self._read_limits()

    def _ensure_volume(self):
        assert self._v2 is not None
        from daytona.v2.errors import FeatureNotEnabledError, NotFoundError

        try:
            vol = self._v2.volumes.get(VOLUME_NAME)
        except NotFoundError:
            try:
                vol = self._v2.volumes.create(name=VOLUME_NAME, type="bucket")
            except FeatureNotEnabledError:
                vol = self._v2.volumes.create(name=VOLUME_NAME)
        deadline = time.monotonic() + 30.0
        while vol.status not in ("ready", "error") and time.monotonic() < deadline:
            time.sleep(1.0)
            vol = self._v2.volumes.get(vol.id, id_only=True)
        if vol.status == "error":
            raise RuntimeError(f"Daytona volume {VOLUME_NAME} failed: {vol.error}")
        return vol

    def _read_limits(self) -> None:
        assert self._v2 is not None
        req_par = max(1, int(self.settings.get("daytona_max_parallel", 2)))
        tot_vcpus = max(1, int(self.settings.get("daytona_total_vcpus", 10)))
        tot_mem = max(0.5, float(self.settings.get("daytona_total_mem_gib", 10.0)))
        cap_cores = max(0.5, float(self.settings.get("daytona_max_vcpus_per_sandbox", 4)) / 2.0)
        cap_mem = max(0.5, float(self.settings.get("daytona_max_mem_per_sandbox", 8.0)))
        try:
            lim = self._v2.get_limits()
            max_cores = cap_cores
            max_mem = cap_mem
            if lim.sandbox_resources is not None:
                max_cores = min(cap_cores, max(0.5, float(lim.sandbox_resources.max_cores)))
                max_mem = min(cap_mem, max(0.5, float(lim.sandbox_resources.max_memory_mib) / 1024.0))
            conc = lim.sandboxes.concurrent if lim.sandboxes else None
            conc_lim = conc.limit if conc else None
            conc_used = conc.usage if conc else 0
            if conc_lim is not None:
                avail = max(1, int(conc_lim) - int(conc_used or 0))
                req_par = min(req_par, avail)
            self._limits = _Limits(
                max_cores=max_cores, max_mem_gib=max_mem, max_parallel=max(1, req_par),
                total_vcpus=tot_vcpus, total_mem_gib=tot_mem,
            )
            self.log(f"daytona ready (image={self._image_ref}, max_vcpus={int(max_cores * 2)}, "
                     f"max_mem={max_mem:.1f}GiB, max_parallel={self._limits.max_parallel})")
        except Exception as exc:
            self._limits = _Limits(
                max_cores=cap_cores, max_mem_gib=cap_mem, max_parallel=req_par,
                total_vcpus=tot_vcpus, total_mem_gib=tot_mem,
            )
            self.log(f"daytona ready (image={self._image_ref}, limits check skipped: {exc})")

    def _ensure_image(self) -> str:
        assert self._v2 is not None
        from daytona.v2.image import ImageBuilder

        existing = [im for im in self._v2.images.list(name=IMAGE_NAME).items if im.name == IMAGE_NAME]
        for im in existing:
            if im.status == "ready":
                return im.id
        if existing:
            ready = self._v2.images.get(existing[0].id, wait="ready", timeout=900)
            if ready.status == "ready":
                return ready.id

        self.log(f"building Daytona image {IMAGE_NAME} (one-time setup)...")
        builder = (
            ImageBuilder.debian_slim("3.10")
            .run_commands(
                "python -m pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu",
                "python -m pip install --no-cache-dir 'numpy<2.3' scipy",
                "mkdir -p /workspace/carrom_rl",
            )
        )
        img = self._v2.images.build(builder, name=IMAGE_NAME)
        ready = self._v2.images.get(img.id, wait="ready", timeout=900)
        if ready.status != "ready":
            raise RuntimeError(f"Daytona image build failed: status={ready.status}, error={ready.error}")
        self.log(f"built Daytona image {IMAGE_NAME} ({ready.id})")
        return ready.id

    def _shape(self, target_vcpus: int, target_mem_gib: float) -> tuple[float, float, int]:
        cores = min(max(0.5, target_vcpus / 2.0), self._limits.max_cores)
        # Daytona uses 0.5-core increments for cpu_max
        cores = max(0.5, round(cores * 2.0) / 2.0)
        mem = min(target_mem_gib, self._limits.max_mem_gib, cores * 4.0)
        mem = max(0.5, round(mem * 2.0) / 2.0)
        vcpus = max(1, int(round(cores * 2.0)))
        return cores, mem, vcpus

    def _create_sandbox(self, cores: float, mem_gib: float, mount_volume: bool = True):
        assert self._v2 is not None and self._image_ref is not None
        from daytona.v2.types import Resources, VolumeMount

        vols = [VolumeMount(volume_id=self._volume.id, mount_path="/data")] if (mount_volume and self._volume) else None
        sbx = self._v2.create(
            self._image_ref,
            resources=Resources(cpu=cores, cpu_max=cores, memory=mem_gib, memory_max=mem_gib),
            volumes=vols,
            lifecycle_policy=_LIFECYCLE,
            wait_seconds=180,
        )
        if sbx.state != "started":
            err = sbx.error or sbx.state
            try:
                sbx.delete(timeout=60)
            except Exception:
                pass
            raise RuntimeError(f"Daytona sandbox failed to start: {err}")
        return sbx

    def _mkdir_retry(self, sbx, path: str) -> None:
        for attempt in range(3):
            try:
                sbx.exec(f"mkdir -p {path}", timeout=30)
                return
            except Exception as exc:
                if attempt == 2 or "ConnectionError" not in type(exc).__name__:
                    raise
                time.sleep(2.0 * (attempt + 1))

    def _run_job(self, mode: str, payload: dict[str, Any], target_vcpus: int, target_mem_gib: float,
                 timeout_s: float, mount_volume: bool = True,
                 shape: tuple[float, float, int] | None = None) -> tuple[dict, float]:
        cores, mem, vcpus = shape or self._shape(target_vcpus, target_mem_gib)
        job_payload = {**payload, "cpus": vcpus}
        t0 = time.monotonic()
        sbx = self._create_sandbox(cores, mem, mount_volume=mount_volume)
        try:
            self._mkdir_retry(sbx, "/workspace/carrom_rl")
            files = {
                **self._code_files,
                "/workspace/run_job.py": _REMOTE_RUNNER.encode("utf-8"),
                "/workspace/in.pkl": pickle.dumps(job_payload, protocol=4),
            }
            sbx.fs.write_many(files)
            res = sbx.exec(
                f"python -u /workspace/run_job.py {mode}",
                cwd="/workspace",
                env={"PYTHONPATH": "/workspace"},
                timeout=timeout_s,
                execution_timeout=timeout_s,
            )
            if res.exit_code != 0:
                tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-800:]
                raise RuntimeError(f"Daytona {mode} exited with {res.exit_code}: {tail}")
            out_bytes = sbx.fs.read_bytes("/workspace/out.pkl", max_response_bytes=0)
            return pickle.loads(out_bytes), _sandbox_cost(vcpus, mem, time.monotonic() - t0)
        finally:
            try:
                sbx.delete(timeout=60)
            except Exception as exc:
                self.log(f"warning: failed to delete Daytona sandbox {sbx.id}: {exc}")

    # ------------------------------------------------------------------ 4 learner operations
    def upload_samples(self, name: str, blob: bytes) -> float:
        t0 = time.monotonic()
        cores, mem, vcpus = self._shape(2, 1.0)
        sbx = self._create_sandbox(cores, mem, mount_volume=True)
        try:
            self._mkdir_retry(sbx, "/data/selfplay")
            # Volume mounts do not support atomic rename; write straight to /data/selfplay.
            sbx.fs.write_bytes(f"/data/selfplay/{name}", blob, atomic=False)
            return _sandbox_cost(vcpus, mem, time.monotonic() - t0)
        finally:
            try:
                sbx.delete(timeout=60)
            except Exception as exc:
                self.log(f"warning: failed to delete Daytona sandbox {sbx.id}: {exc}")

    def _pool_workers(self, target_vcpus: int, target_mem_gib: float, n_items: int) -> int:
        _, mem, vcpus = self._shape(target_vcpus, target_mem_gib)
        by_vcpu = max(1, self._limits.total_vcpus // vcpus)
        by_mem = max(1, int(self._limits.total_mem_gib // mem))
        return max(1, min(self._limits.max_parallel, by_vcpu, by_mem, n_items))

    def _run_pool(self, label: str, fn, items: list[dict[str, Any]],
                  target_vcpus: int, target_mem_gib: float) -> tuple[list[dict], float]:
        results: list[dict] = []
        cost = 0.0
        if not items:
            return results, cost
        workers = self._pool_workers(target_vcpus, target_mem_gib, len(items))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in [ex.submit(fn, it) for it in items]:
                try:
                    res, c = fut.result()
                    results.append(res)
                    cost += c
                except Exception as exc:
                    self.log(f"  [{label} worker failed] {exc}")
        return results, cost

    def calib_restarts(self, items: list[dict[str, Any]]) -> tuple[list[dict], float]:
        return self._run_pool(
            "calib",
            lambda it: self._run_job("calib", it, CALIB_VCPUS, CALIB_MEM_GIB, timeout_s=1200, mount_volume=False),
            items,
            CALIB_VCPUS,
            CALIB_MEM_GIB,
        )

    def selfplay_workers(self, items: list[dict[str, Any]]) -> tuple[list[dict], float]:
        return self._run_pool(
            "selfplay",
            lambda it: self._run_job(
                "selfplay", it, SELFPLAY_VCPUS, SELFPLAY_MEM_GIB,
                timeout_s=max(300.0, float(it["seconds"]) + 300.0), mount_volume=True,
            ),
            items,
            SELFPLAY_VCPUS,
            SELFPLAY_MEM_GIB,
        )

    def train_shotnet(self, physics: dict, init_state: bytes | None, real_samples: list[dict],
                      epochs: int, max_samples: int) -> tuple[dict, float]:
        payload = {
            "physics": physics,
            "init_state": init_state,
            "real_samples": real_samples,
            "epochs": epochs,
            "max_samples": max_samples,
        }
        return self._run_job("train", payload, TRAIN_VCPUS, TRAIN_MEM_GIB, timeout_s=1800, mount_volume=True)

    def match_workers(self, items: list[dict[str, Any]]) -> tuple[list[dict], float]:
        """Full-game planner A/B matches (carrom_rl/match.py), one process per vCPU."""
        return self._run_pool(
            "match",
            lambda it: self._run_job("match", it, SELFPLAY_VCPUS, SELFPLAY_MEM_GIB,
                                     timeout_s=float(it["seconds"]) + 1200.0, mount_volume=False),
            items, SELFPLAY_VCPUS, SELFPLAY_MEM_GIB,
        )

    def run_rl(self, mode: str, payload: dict[str, Any], vcpus: int, mem_gib: float,
               timeout_s: float) -> tuple[dict, float]:
        """RL training jobs (carrom_rl/rl_train.py): one big sandbox, sized explicitly by the caller.

        Bypasses the learner's per-sandbox cap (daytona_max_vcpus_per_sandbox); the RL driver has its
        own spending cap. Output stays on the volume under /data/rl.
        """
        cores = max(1.0, min(32.0, round(vcpus) / 2.0))
        mem = max(1.0, min(32.0, float(mem_gib)))
        shape = (cores, mem, int(round(cores * 2)))
        self.log(f"  daytona {mode}: {shape[2]} vCPU / {mem:.0f} GiB sandbox")
        return self._run_job(mode, payload, vcpus, mem, timeout_s=timeout_s, mount_volume=True, shape=shape)

    def archive_selfplay(self, dest: str) -> tuple[int, float]:
        """Move all /data/selfplay samples to /data/<dest>/ (kept, no longer used for training)."""
        res, cost = self._run_job("archive", {"dest": dest}, 2, 1.0, timeout_s=900, mount_volume=True)
        return int(res["n"]), cost

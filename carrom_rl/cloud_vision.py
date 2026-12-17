"""Vision v2: generate synthetic data and train on Modal (capped spend), evaluate, export ONNX.

    python -m carrom_rl.cloud_vision smoke                 # local end-to-end check (tiny, local GPU/CPU)
    python -m carrom_rl.cloud_vision gen                   # Modal CPUs: render the dataset into a Volume
    python -m carrom_rl.cloud_vision train --hours 3       # Modal GPU: train (detached; PC can sleep)
    python -m carrom_rl.cloud_vision status                # training log so far
    python -m carrom_rl.cloud_vision fetch                 # download best model -> models/vision_v2.onnx
    python -m carrom_rl.cloud_vision evalreal              # local: score an ONNX/ckpt on data/vision_real

Data lives on the Modal Volume "carrom-vision-data":
  shards/train_XXXX.pkl, shards/val_0000.pkl, runs/<run>/{log.jsonl, best.pt, last.pt, best.onnx}
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "vision2"
REAL = ROOT / "data" / "vision_real"
MODELS = ROOT / "models"

# ---- spend caps (Modal prices Dec 2026, rough): L4 ~$0.80/h, CPU core ~$0.05/h
GEN_SHARD = 1000            # samples per shard (one container call)
GEN_CPUS = 4
GEN_MAX_CONTAINERS = 50
TRAIN_GPU = "L4"
TRAIN_CPUS = 8
MAX_TRAIN_HOURS = 6.0       # hard ceiling regardless of --hours

try:
    import modal
except ImportError:  # local-only use (smoke / evalreal) still works
    modal = None


# =============================================================================== shared (local + cloud)
def encode_sample(s: dict) -> dict:
    import cv2

    ok, b = cv2.imencode(".jpg", s["board"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    ok2, ic = cv2.imencode(".png", np.concatenate(list(s["icons"]), axis=1))
    return {"board": b.tobytes(), "icons": ic.tobytes(),
            "pieces": np.array(s["pieces"], np.float32).reshape(-1, 4),
            "pockets": np.array(s["pockets"], np.float32).reshape(-1, 2), "meta": s.get("meta", {})}


def decode_sample(e: dict) -> dict:
    import cv2

    board = cv2.imdecode(np.frombuffer(e["board"], np.uint8), cv2.IMREAD_COLOR)
    ic = cv2.imdecode(np.frombuffer(e["icons"], np.uint8), cv2.IMREAD_COLOR)
    icons = np.stack([ic[:, :48], ic[:, 48:96]])
    return {"board": board, "icons": icons, "pieces": [tuple(r) for r in e["pieces"]],
            "pockets": [tuple(r) for r in e["pockets"]], "meta": e.get("meta", {})}


def gen_samples(seed: int, n: int, split: str) -> list[dict]:
    from carrom_rl import v2_data

    return v2_data.gen_encoded(seed, n, split)


def _augment(s: dict, rng: np.random.Generator) -> dict:
    """Cheap on-the-fly augmentation of a stored sample: 90-degree rotations/flip + colour."""
    from carrom_rl import v2_data

    img, pieces, pockets = s["board"], list(s["pieces"]), list(s["pockets"])
    W = img.shape[1]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        pieces = [(W - 1 - x, y, c, t) for x, y, c, t in pieces]
        pockets = [(W - 1 - x, y) for x, y in pockets]
    rot = int(rng.integers(4))
    if rot:
        img = np.rot90(img, rot)
        for _ in range(rot):
            pieces = [(y, W - 1 - x, c, t) for x, y, c, t in pieces]
            pockets = [(y, W - 1 - x) for x, y in pockets]
    img = np.ascontiguousarray(img)
    if rng.random() < 0.5:
        img, p = v2_data._colour(img, rng)
        icons = np.stack([v2_data._colour(i, rng, p)[0] for i in s["icons"]])
    else:
        icons = s["icons"]
    return {**s, "board": img, "icons": icons, "pieces": pieces, "pockets": pockets}


class Packed:
    """Encoded samples in flat numpy buffers, so DataLoader workers share them without copying
    (a list of 100k Python bytes objects gets duplicated page by page by refcount writes)."""

    def __init__(self) -> None:
        self._b, self._i, self._lab = [], [], []
        self.n = 0

    def add(self, entries: list[dict]) -> None:
        for e in entries:
            self._b.append(e["board"])
            self._i.append(e["icons"])
            self._lab.append(np.concatenate([e["pieces"].reshape(-1), e["pockets"].reshape(-1)]).astype(np.float32))
            self.n += 1

    def freeze(self) -> "Packed":
        def flat(chunks, dtype=np.uint8):
            off = np.zeros(len(chunks) + 1, np.int64)
            off[1:] = np.cumsum([len(c) for c in chunks])
            buf = np.empty(int(off[-1]), dtype)
            for k, c in enumerate(chunks):
                buf[off[k]:off[k + 1]] = np.frombuffer(c, dtype) if isinstance(c, bytes) else c
            return buf, off
        self.B, self.Bo = flat(self._b)
        self.I, self.Io = flat(self._i)
        self.L, self.Lo = flat(self._lab, np.float32)
        self.npk = np.array([len(l) for l in self._lab], np.int32)  # noqa: F841
        del self._b, self._i, self._lab
        return self

    def __len__(self) -> int:
        return self.n

    def entry(self, k: int) -> dict:
        lab = self.L[self.Lo[k]:self.Lo[k + 1]]
        # last 8 numbers are the 4 pockets
        return {"board": self.B[self.Bo[k]:self.Bo[k + 1]].tobytes(), "icons": self.I[self.Io[k]:self.Io[k + 1]].tobytes(),
                "pieces": lab[:-8].reshape(-1, 4), "pockets": lab[-8:].reshape(4, 2)}


def pack(entries: list[dict]) -> Packed:
    p = Packed()
    p.add(entries)
    return p.freeze()


class ShardData:
    """torch Dataset over a Packed set of encoded samples."""

    def __init__(self, data: Packed, augment: bool) -> None:
        self.data, self.augment = data, augment

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        import torch

        from carrom_rl.v2_model import build_targets

        s = decode_sample(self.data.entry(i))
        if self.augment:
            s = _augment(s, np.random.default_rng((os.getpid() * 7919 + i * 104729 + int(time.time() * 1e3)) % 2**32))
        tg = build_targets(s["pieces"], s["pockets"])
        return (torch.from_numpy(np.ascontiguousarray(s["board"].transpose(2, 0, 1))).float(),
                torch.from_numpy(np.ascontiguousarray(s["icons"].transpose(0, 3, 1, 2))).float(), tg)


def collate(batch):
    import torch

    boards = torch.stack([b[0] for b in batch])
    icons = torch.stack([b[1] for b in batch])
    tg = {"heat": torch.from_numpy(np.stack([b[2]["heat"] for b in batch])),
          "ind": [torch.from_numpy(b[2]["ind"]) for b in batch],
          "off": [torch.from_numpy(b[2]["off"]) for b in batch],
          "team": [torch.from_numpy(b[2]["team"]) for b in batch],
          "team_m": [torch.from_numpy(b[2]["team_m"]) for b in batch]}
    return boards, icons, tg


def _to(tg, dev):
    return {k: (v.to(dev, non_blocking=True) if hasattr(v, "to") else [x.to(dev) for x in v]) for k, v in tg.items()}


def predict(model, samples: list[dict], dev, bs: int = 16) -> list[list[dict]]:
    import torch

    from carrom_rl.v2_model import decode

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(samples), bs):
            chunk = samples[i:i + bs]
            b = torch.stack([torch.from_numpy(np.ascontiguousarray(s["board"].transpose(2, 0, 1))) for s in chunk]).float().to(dev)
            ic = torch.stack([torch.from_numpy(np.ascontiguousarray(s["icons"].transpose(0, 3, 1, 2))) for s in chunk]).float().to(dev)
            h, o, t = model(b, ic)
            h, o, t = h.float().cpu().numpy(), o.float().cpu().numpy(), t.float().cpu().numpy()
            out += [decode(h[j], o[j], t[j]) for j in range(len(chunk))]
    return out


def score(samples: list[dict], preds: list[list[dict]], px_per_unit: float = 512 / 80.0) -> dict:
    """Detection + team metrics. Match radius 1.0 game unit; errors reported in game units."""
    from carrom_rl.v2_model import HEADS

    tp = {h: 0 for h in HEADS}
    fp = dict(tp)
    fn = dict(tp)
    err = {h: [] for h in HEADS}
    team_ok = team_n = perfect = 0
    tol = 1.0 * px_per_unit
    for s, pr in zip(samples, preds):
        gts = [(x, y, HEADS[int(c)], t) for x, y, c, t in s["pieces"]] + [(x, y, "pocket", -1) for x, y in s["pockets"]]
        gts = [g for g in gts if -10 <= g[0] <= 522 and -10 <= g[1] <= 522]
        ok_board = True
        for h in HEADS:
            G = [g for g in gts if g[2] == h]
            P = sorted([p for p in pr if p["cls"] == h], key=lambda p: -p["score"])
            used = set()
            for p in P:
                best, bd = None, tol
                for gi, g in enumerate(G):
                    d = math.hypot(p["x"] - g[0], p["y"] - g[1])
                    if gi not in used and d < bd:
                        best, bd = gi, d
                if best is None:
                    fp[h] += 1
                    ok_board = False
                    continue
                used.add(best)
                tp[h] += 1
                err[h].append(bd / px_per_unit)
                if h == "coin" and G[best][3] in (0, 1):
                    team_n += 1
                    good = (p["p_ours"] > 0.5) == (G[best][3] == 0)
                    team_ok += int(good)
                    ok_board &= good
            fn[h] += len(G) - len(used)
            if len(G) - len(used):
                ok_board = False
        perfect += int(ok_board)
    res = {"n": len(samples), "perfect_board": perfect / max(1, len(samples)),
           "team_acc": team_ok / max(1, team_n)}
    for h in HEADS:
        res[f"{h}_recall"] = tp[h] / max(1, tp[h] + fn[h])
        res[f"{h}_precision"] = tp[h] / max(1, tp[h] + fp[h])
        res[f"{h}_err_units"] = float(np.mean(err[h])) if err[h] else None
    return res


def load_real(max_n: int = 400) -> list[dict]:
    """Labelled emulator frames saved by the bot (data/vision_real or $CARROM_REAL)."""
    import cv2

    from carrom_rl import v2_data

    d = Path(os.environ.get("CARROM_REAL") or REAL)
    out = []
    for jf in sorted(d.glob("*.json"))[:max_n]:
        rec = json.loads(jf.read_text())
        img = cv2.imread(str(d / rec["img"]))
        if img is not None:
            out.append(v2_data.real_sample(rec, img, ours=0))
    return out


def train_loop(entries: Packed, val: list[dict], real: list[dict], steps: int, batch: int, out_dir: Path,
               deadline: float, workers: int, pretrained: bool = True, log=print, resume: bool = True,
               eval_every: int = 2000, init: Path | None = None, lr_scale: float = 1.0) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from carrom_rl.v2_model import VisionV2, loss_fn

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VisionV2(pretrained=pretrained).to(dev)
    bb = [p for n, p in model.named_parameters() if n.split(".")[0] in ("stem", "l1", "l2", "l3", "l4")]
    other = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("stem", "l1", "l2", "l3", "l4")]
    if init is not None and Path(init).exists() and not (resume and (out_dir / "last.pt").exists()):
        model.load_state_dict(torch.load(init, map_location=dev)["model"])
        log({"event": "init_from", "path": str(init)})
    opt = torch.optim.AdamW([{"params": bb, "lr": 4e-4 * lr_scale}, {"params": other, "lr": 1.5e-3 * lr_scale}],
                            weight_decay=1e-4)
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    step, best = 0, -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        log({"event": "resumed", "step": step, "best": best})
    dl = DataLoader(ShardData(entries, True), batch_size=batch, shuffle=True, num_workers=workers,
                    collate_fn=collate, drop_last=True, persistent_workers=workers > 0, pin_memory=dev.type == "cuda")
    t0, run_loss = time.time(), {}

    def evaluate():
        r = {"step": step, "elapsed_min": round((time.time() - t0) / 60, 1)}
        if val:
            r["val"] = score(val, predict(model, val, dev))
        if real:
            r["real"] = score(real, predict(model, real, dev))
        return r

    done = False
    while not done:
        for boards, icons, tg in dl:
            model.train()
            warm = min(1.0, (step + 1) / 500)
            cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, steps))))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * warm * (0.02 + 0.98 * cos)
            boards, icons, tg = boards.to(dev, non_blocking=True), icons.to(dev, non_blocking=True), _to(tg, dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(boards, icons)
            loss, parts = loss_fn(tuple(o.float() for o in out), tg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            for k, v in parts.items():
                run_loss[k] = 0.98 * run_loss.get(k, v) + 0.02 * v
            if step % 100 == 0:
                log({"step": step, "loss": {k: round(v, 4) for k, v in run_loss.items()},
                     "it_s": round(step / max(1e-6, time.time() - t0), 2)})
            last = step >= steps or time.time() > deadline
            if step % eval_every == 0 or last:
                r = evaluate()
                key = r.get("val", {}).get("perfect_board", 0.0) + r.get("val", {}).get("team_acc", 0.0)
                r["best"] = key > best
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": max(best, key)}
                torch.save(ck, out_dir / "last.pt")
                if key > best:
                    best = key
                    torch.save({"model": model.state_dict(), "step": step, "metrics": r}, out_dir / "best.pt")
                log(r)  # after saving: the Modal log() commits the volume, so best.pt is visible right away
            if last:
                done = True
                break
    return {"step": step, "best": best}


def export_onnx(ckpt: Path, out: Path) -> None:
    import torch

    from carrom_rl.v2_model import VisionV2

    model = VisionV2(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.eval()
    b, ic = torch.zeros(1, 3, 512, 512), torch.zeros(1, 2, 3, 48, 48)
    torch.onnx.export(model, (b, ic), str(out), input_names=["board", "icons"], output_names=["heat", "off", "team"],
                      opset_version=17, dynamo=False)


# =============================================================================== Modal
if modal is not None:
    app = modal.App("carrom-vision")
    vol = modal.Volume.from_name("carrom-vision-data", create_if_missing=True)
    REAL.mkdir(parents=True, exist_ok=True)
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2.3", "opencv-python-headless<4.11", "onnx")
        .env({"CARROM_ASSETS": "/root/v2/assets", "CARROM_LAYOUTS": "/root/v2/layouts.json",
              "CARROM_REAL": "/root/real"})
        .add_local_dir(str(V2 / "assets"), "/root/v2/assets")
        .add_local_file(str(V2 / "layouts.json"), "/root/v2/layouts.json")
        .add_local_dir(str(REAL), "/root/real")
        .add_local_python_source("carrom_rl")
    )

    @app.function(image=image, cpu=GEN_CPUS, memory=4096, timeout=1800, max_containers=GEN_MAX_CONTAINERS,
                  volumes={"/data": vol})
    def gen_shard(idx: int, split: str, n: int, out: str = "shards") -> str:
        from concurrent.futures import ProcessPoolExecutor

        from carrom_rl.v2_data import gen_encoded

        path = Path(f"/data/{out}/{split}_{idx:04d}.pkl")
        if path.exists():
            return f"{path.name} (exists)"
        per = math.ceil(n / GEN_CPUS)
        base = (1 if split == "train" else 10_000_000) + idx * 1000 + (0 if out == "shards" else 50_000_000)
        with ProcessPoolExecutor(GEN_CPUS) as ex:
            parts = list(ex.map(gen_encoded, [base + k for k in range(GEN_CPUS)], [per] * GEN_CPUS, [split] * GEN_CPUS))
        entries = [e for p in parts for e in p][:n]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(entries, protocol=5))
        vol.commit()
        return f"{path.name} ({len(entries)})"

    @app.function(image=image, gpu=TRAIN_GPU, cpu=TRAIN_CPUS, memory=32768, volumes={"/data": vol},
                  timeout=int(MAX_TRAIN_HOURS * 3600) + 900)
    def train_remote(run: str, hours: float, steps: int, batch: int, shards: str = "shards",
                     init: str | None = None, lr_scale: float = 1.0) -> dict:
        hours = min(hours, MAX_TRAIN_HOURS)
        out_dir = Path(f"/data/runs/{run}")
        out_dir.mkdir(parents=True, exist_ok=True)
        # the time cap counts from the FIRST start: a preemption restart must not reset it
        start_f = out_dir / "start.json"
        if start_f.exists():
            t_start = json.loads(start_f.read_text())["t"]
        else:
            t_start = time.time()
            start_f.write_text(json.dumps({"t": t_start}))
            vol.commit()
        deadline = t_start + hours * 3600 - 600
        logf = out_dir / "log.jsonl"

        def log(r):
            r = r if isinstance(r, dict) else {"msg": str(r)}
            r["t"] = time.time()
            with logf.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
            if "val" in r or r.get("event"):
                vol.commit()

        entries = Packed()
        for p in sorted(Path(f"/data/{shards}").glob("train_*.pkl")):
            entries.add(pickle.loads(p.read_bytes()))
        entries.freeze()
        val = [decode_sample(e) for p in sorted(Path(f"/data/{shards}").glob("val_*.pkl")) for e in pickle.loads(p.read_bytes())][:1500]
        real = load_real()
        log({"event": "start", "train": len(entries), "val": len(val), "real": len(real), "hours": hours})
        res = train_loop(entries, val, real, steps, batch, out_dir, deadline, workers=TRAIN_CPUS - 1, log=log,
                         init=Path(f"/data/{init}") if init else None, lr_scale=lr_scale)
        export_onnx(out_dir / "best.pt", out_dir / "best.onnx")
        log({"event": "done", **res})
        vol.commit()
        return res


def _cmd_gen(a) -> None:
    n_train = math.ceil(a.train / GEN_SHARD)
    n_val = math.ceil(a.val / GEN_SHARD)
    est = (a.train + a.val) * 0.2 / 3600 * 0.05 * 1.3
    print(f"Rendering {a.train} train + {a.val} val samples on Modal ({n_train + n_val} containers x {GEN_CPUS} CPUs),"
          f" est. cost ~${est:.2f}")
    with modal.enable_output(), app.run():
        jobs = ([(i, "train", GEN_SHARD, a.out) for i in range(n_train)]
                + [(i, "val", GEN_SHARD, a.out) for i in range(n_val)])
        for r in gen_shard.starmap(jobs):
            print("  ", r, flush=True)


def _cmd_train(a) -> None:
    hours = min(a.hours, MAX_TRAIN_HOURS)
    print(f"Training run '{a.run}' on Modal {TRAIN_GPU}: up to {hours} h, {a.steps} steps, batch {a.batch}. "
          f"Max cost ~${hours * (0.8 + TRAIN_CPUS * 0.05):.2f}. Runs detached (PC can be off).")
    with modal.enable_output(), app.run(detach=True):
        call = train_remote.spawn(a.run, hours, a.steps, a.batch, a.shards, a.init, a.lr_scale)
    V2.mkdir(parents=True, exist_ok=True)
    (V2 / "train_call.json").write_text(json.dumps({"run": a.run, "call_id": call.object_id, "t": time.time()}))
    print(f"started: call {call.object_id}. Check with:  python -m carrom_rl.cloud_vision status")


def _read_vol(path: str) -> bytes | None:
    v = modal.Volume.from_name("carrom-vision-data")
    try:
        return b"".join(v.read_file(path))
    except Exception:
        return None


def _cmd_status(a) -> None:
    raw = _read_vol(f"runs/{a.run}/log.jsonl")
    if not raw:
        print("no log yet")
        return
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    for r in rows:
        if "val" in r or "event" in r:
            print(json.dumps({k: v for k, v in r.items() if k != "t"}))
    print("last:", json.dumps(rows[-1]))


def _cmd_fetch(a) -> None:
    raw = _read_vol(f"runs/{a.run}/best.onnx")
    if raw is None:
        print("no best.onnx yet (training still running?)")
        return
    MODELS.mkdir(exist_ok=True)
    out = MODELS / "vision_v2.onnx"
    out.write_bytes(raw)
    print(f"saved {out} ({len(raw) / 1e6:.1f} MB)")


def _cmd_smoke(a) -> None:
    """Tiny local run of every stage: render -> encode -> dataset -> train -> eval -> ONNX."""
    import tempfile

    t = time.time()
    tr = pack(gen_samples(1, a.n, "train"))
    va = [decode_sample(e) for e in gen_samples(10_000_001, 16, "val")]
    print(f"rendered {a.n}+16 samples in {time.time() - t:.0f}s; real frames: {len(load_real())}")
    out = Path(tempfile.mkdtemp(prefix="v2smoke_"))
    res = train_loop(tr, va, load_real(50), a.steps, 4, out, time.time() + 3600, workers=0,
                     pretrained=a.pretrained, resume=False, eval_every=a.steps)
    export_onnx(out / "best.pt", out / "best.onnx")
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out / "best.onnx"))
    o = sess.run(None, {"board": np.zeros((1, 3, 512, 512), np.float32), "icons": np.zeros((1, 2, 3, 48, 48), np.float32)})
    print("onnx outputs", [x.shape for x in o], "->", out, res)


def _cmd_evalreal(a) -> None:
    import torch

    from carrom_rl.v2_model import VisionV2

    real = load_real(2000)
    print(f"{len(real)} real frames")
    if not real:
        return
    model = VisionV2(pretrained=False)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(score(real, predict(model.to(dev), real, dev)), indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m carrom_rl.cloud_vision")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--train", type=int, default=100_000)
    g.add_argument("--val", type=int, default=2_000)
    g.add_argument("--out", default="shards", help="Volume folder for the shards")
    t = sub.add_parser("train")
    t.add_argument("--run", default="v2a")
    t.add_argument("--hours", type=float, default=3.0)
    t.add_argument("--steps", type=int, default=40_000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--shards", default="shards", help="Volume folder with train_/val_ shards")
    t.add_argument("--init", default=None, help="start from this checkpoint on the Volume, e.g. runs/v2a/best.pt")
    t.add_argument("--lr-scale", dest="lr_scale", type=float, default=1.0)
    for name in ("status", "fetch"):
        s = sub.add_parser(name)
        s.add_argument("--run", default="v2a")
    sm = sub.add_parser("smoke")
    sm.add_argument("--n", type=int, default=48)
    sm.add_argument("--steps", type=int, default=30)
    sm.add_argument("--pretrained", action="store_true")
    e = sub.add_parser("evalreal")
    e.add_argument("--ckpt", required=True)
    a = ap.parse_args(argv)
    if a.cmd in ("gen", "train", "status", "fetch") and modal is None:
        sys.exit("modal is not installed in this Python")
    {"gen": _cmd_gen, "train": _cmd_train, "status": _cmd_status, "fetch": _cmd_fetch,
     "smoke": _cmd_smoke, "evalreal": _cmd_evalreal}[a.cmd](a)


if __name__ == "__main__":
    main()

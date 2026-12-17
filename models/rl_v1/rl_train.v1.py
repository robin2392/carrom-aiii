"""Train RLNet (carrom_rl/rl_policy.py) by self-play reinforcement learning, on Daytona.

Stages (each runs inside one Daytona sandbox; the driver at the bottom chains them):
  1. "rl_bc"  : the current planner plays thousands of sim turns -> its shot choices are saved
               (/data/rl/bc/*.json.gz). Also measures the planner's own score on the fixed eval
               boards, so we know the bar the network has to beat.
  2. "rl_ppo" : (first chunk only) warm start: the network copies the planner's shots (behaviour
               cloning). Then PPO: worker processes play whole self-play games with the current
               network, rewards from the game rules, zero-sum between the two sides; the network
               is updated from those games, again and again, until the chunk's time is up.
               Every chunk ends with an evaluation and returns the weights (checkpoint).

Run (owner never needs to; the assistant launches it):
  python -m carrom_rl.rl_train --budget 2.0             # Daytona, stops before spending more than $2
  python -m carrom_rl.rl_train --local --smoke          # quick local smoke test, no cloud
Output: models/rl/rlnet.pt (latest), models/rl/metrics.jsonl, models/rl/state.json, data/rl_train.log
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from carrom_rl.rl_env import CarromEnv, EnvConfig, rl_board_config
from carrom_rl.rl_policy import REWARD_SCALE, build_model, encode_batch, load_model, mixture_logp, state_bytes
from carrom_rl.shotnet import encode

ROOT = Path(__file__).resolve().parents[1]
RL_MODELS = ROOT / "models" / "rl"
LOG = ROOT / "data" / "rl_train.log"

PPO_DEFAULTS = dict(
    gamma=0.97, lam=0.9, clip=0.2, lr=2e-4, epochs=3, minibatch=2048, steps_per_iter=24000,
    vf_coef=0.5, max_grad_norm=1.0, target_kl=0.03, value_warmup_iters=3,
    bc_coef=0.5, bc_decay=0.93, bc_min=0.02,
)
EVAL_SEED = 777


# ============================================================================ worker side
_W: dict = {}


def _worker_init(table: str) -> None:
    import torch

    torch.set_num_threads(1)
    os.environ["CARROM_GAME_TABLE"] = table


def _worker_model(blob: bytes, key: str):
    if _W.get("key") != key:
        _W["model"] = load_model(blob)
        _W["key"] = key
    return _W["model"]


def rollout_worker(args: tuple) -> dict:
    """Play self-play shots with the current network; return transitions + GAE advantages."""
    import torch

    blob, key, seed, n_steps, ecfg, gamma, lam = args
    model = _worker_model(blob, key)
    env = CarromEnv(EnvConfig(**ecfg), seed=seed)
    cfg = env.cfg
    rng = np.random.default_rng(seed + 1)
    env.reset()

    def fwd(board):
        p, m, g = encode(cfg, board.own, board.opp, board.queen, board.must_cover)
        with torch.no_grad():
            lg, mu, ls, v = model(torch.from_numpy(p[None]), torch.from_numpy(m[None]), torch.from_numpy(g[None]))
        return (p, m, g), lg, mu, ls, float(v[0])

    P, M, G, A, LP, V, R, SG, DN, TR, BOOT = ([] for _ in range(11))
    st = {"shots": 0, "pots": 0, "fouls": 0, "points": 0.0, "games": 0, "game_shots": 0, "turns": 0}
    game_len = 0
    for _ in range(n_steps):
        obs = env.observe()
        (p, m, g), lg, mu, ls, v = fwd(obs)
        w = torch.softmax(lg[0], -1).numpy().astype(np.float64)
        k = int(rng.choice(len(w), p=w / w.sum()))
        a = mu[0, k].numpy() + np.exp(ls[0, k].numpy()) * rng.normal(size=3)
        a = a.astype(np.float32)
        with torch.no_grad():
            logp = float(mixture_logp(lg, mu, ls, torch.from_numpy(a[None]))[0])
        r, passed, over, trunc, info = env.step(a)
        game_len += 1
        P.append(p); M.append(m); G.append(g); A.append(a); LP.append(logp); V.append(v)
        R.append(r * REWARD_SCALE); SG.append(-1.0 if passed else 1.0); DN.append(over); TR.append(trunc)
        st["shots"] += 1; st["pots"] += int(info["potted"] > 0); st["fouls"] += int(info["foul"])
        st["points"] += r; st["turns"] += int(passed or over)
        boot = 0.0
        if trunc and not over:
            boot = fwd(env.observe())[4]
        BOOT.append(boot)
        if over or trunc:
            if over:
                st["games"] += 1; st["game_shots"] += game_len
            game_len = 0
            env.reset()
    last_v = fwd(env.observe())[4]

    n = len(R)
    adv = np.zeros(n, dtype=np.float32)
    carry, next_v = 0.0, last_v
    for t in range(n - 1, -1, -1):
        if DN[t]:
            nv, c = 0.0, 0.0
        elif TR[t]:
            nv, c = BOOT[t], 0.0
        else:
            nv, c = next_v, carry
        delta = R[t] + gamma * SG[t] * nv - V[t]
        carry = delta + gamma * lam * SG[t] * c
        adv[t] = carry
        next_v = V[t]
    ret = adv + np.asarray(V, dtype=np.float32)
    return {"P": np.stack(P), "M": np.stack(M), "G": np.stack(G), "A": np.stack(A),
            "LP": np.asarray(LP, np.float32), "ADV": adv, "RET": ret, "stats": st}


def _eval_boards(n: int, table: str) -> list:
    """Fixed mid-game + opening boards, the same every evaluation."""
    out = []
    for i in range(n):
        env = CarromEnv(EnvConfig(table=table, p_opening=0.15), seed=EVAL_SEED * 1000 + i)
        out.append(env.reset())
    return out


def eval_worker(args: tuple) -> list[dict]:
    """Play each board's turn to the end (greedy) and report the points scored in that visit.

    mode "net": the network's top component mean. mode "planner": the live planner (no lookahead).
    """
    mode, blob, key, table, idxs, n_total = args
    boards = _eval_boards(n_total, table)
    if mode == "net":
        import torch

        model = _worker_model(blob, key)
    else:
        from carrom_rl.planner import ShotPlanner
        from carrom_rl.selfplay import SELFPLAY_PLANNER_KW

    out = []
    for i in idxs:
        env = CarromEnv(EnvConfig(table=table), seed=EVAL_SEED + 31 * i)
        env.board = boards[i]
        if mode != "net":
            planner = ShotPlanner(env.cfg, workers=1, seed=i, **SELFPLAY_PLANNER_KW)
        pts, shots, pots, fouls = 0.0, 0, 0, 0
        for _ in range(12):
            if mode == "net":
                p, m, g = encode(env.cfg, env.board.own, env.board.opp, env.board.queen, env.board.must_cover)
                with torch.no_grad():
                    lg, mu, _, _ = model(torch.from_numpy(p[None]), torch.from_numpy(m[None]), torch.from_numpy(g[None]))
                a = mu[0, int(torch.argmax(lg[0]))].numpy()
            else:
                a = planner.plan(env.board).action
            r, passed, over, _, info = env.step(a)
            pts += r; shots += 1; pots += int(info["potted"] > 0); fouls += int(info["foul"])
            if passed or over:
                break
        out.append({"i": int(i), "points": pts, "shots": shots, "pots": pots, "fouls": fouls})
        if mode != "net":
            planner.close()
    return out


def _summarize_eval(rows: list[dict]) -> dict:
    if not rows:
        return {}
    shots = sum(r["shots"] for r in rows)
    return {"boards": len(rows), "turn_points": round(float(np.mean([r["points"] for r in rows])), 3),
            "pot_rate": round(sum(r["pots"] for r in rows) / max(1, shots), 4),
            "foul_rate": round(sum(r["fouls"] for r in rows) / max(1, shots), 4),
            "shots_per_turn": round(shots / len(rows), 3)}


def _run_eval(pool, mode: str, blob, key, table: str, n: int, cpus: int) -> dict:
    chunks = [list(range(n))[k::cpus] for k in range(cpus)]
    rows = [r for part in pool.map(eval_worker, [(mode, blob, key, table, c, n) for c in chunks if c]) for r in part]
    return _summarize_eval(rows)


def bc_data_worker(args: tuple) -> tuple[list[dict], dict]:
    table, seed, seconds = args
    from carrom_rl.selfplay import run_selfplay_process

    cfg = rl_board_config(table)
    return run_selfplay_process(cfg, seed, seconds, None)


# ============================================================================ learner side
def _pool(cpus: int, table: str) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(cpus, mp_context=mp.get_context("spawn"), initializer=_worker_init, initargs=(table,))


def _bc_tensors(samples: list[dict], cfg):
    import torch

    rows = []
    for s in samples:
        tw = np.asarray(s.get("target_w") or [1.0] * len(s["targets"]), dtype=np.float32)
        tw = tw / max(1e-6, float(tw.sum()))
        b = ([tuple(x) for x in s["own"]], [tuple(x) for x in s["opp"]],
             tuple(s["queen"]) if s.get("queen") else None, bool(s.get("must_cover")))
        for a, w in zip(s["targets"], tw):
            rows.append((b, a, w))
    if not rows:
        return None
    P, M, G = encode_batch(cfg, [r[0] for r in rows])
    T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))  # noqa: E731
    return T(P), T(M), T(G), T([r[1] for r in rows]), T([r[2] for r in rows])


def _bc_loss(model, bc, idx):
    P, M, G, A, W = bc
    lg, mu, ls, _ = model(P[idx], M[idx], G[idx])
    lp = mixture_logp(lg, mu, ls, A[idx])
    return -(lp * W[idx]).sum() / W[idx].sum().clamp(min=1e-6)


def bc_fit(model, bc, seconds: float, log, batch: int = 512, lr: float = 1e-3) -> dict:
    """Warm start: imitate the planner's shots until `seconds` run out (held-out NLL reported)."""
    import torch

    n = bc[0].shape[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    val, tr = perm[: max(1, n // 20)], perm[max(1, n // 20):]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t_end, ep = time.monotonic() + seconds, 0
    vnll = float("nan")
    last_log = 0.0
    while time.monotonic() < t_end:
        model.train()
        p = rng.permutation(tr)
        for b in range(0, len(p), batch):
            loss = _bc_loss(model, bc, torch.as_tensor(p[b:b + batch]))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if time.monotonic() > t_end:
                break
        ep += 1
        model.eval()
        with torch.no_grad():
            vnll = float(_bc_loss(model, bc, torch.as_tensor(val)))
        if time.monotonic() - last_log > 30 or time.monotonic() >= t_end:
            last_log = time.monotonic()
            log(f"  [BC] epoch {ep} held-out NLL {vnll:+.3f} ({n} rows)")
    return {"bc_epochs": ep, "bc_val_nll": vnll, "bc_rows": int(n)}


def ppo_update(model, opt, batch: dict, hp: dict, policy_on: bool, bc, bc_coef: float) -> dict:
    import torch

    T = torch.as_tensor
    P, M, G, A = T(batch["P"]), T(batch["M"]), T(batch["G"]), T(batch["A"])
    old_lp, ret = T(batch["LP"]), T(batch["RET"])
    adv = T(batch["ADV"])
    adv = (adv - adv.mean()) / adv.std().clamp(min=1e-6)
    n = A.shape[0]
    rng = np.random.default_rng()
    info = {"pg": 0.0, "vf": 0.0, "kl": 0.0, "clipfrac": 0.0, "bc": 0.0, "updates": 0}
    stop = False
    for _ in range(int(hp["epochs"])):
        perm = rng.permutation(n)
        for b in range(0, n, int(hp["minibatch"])):
            ii = T(perm[b:b + int(hp["minibatch"])])
            lg, mu, ls, v = model(P[ii], M[ii], G[ii])
            vf = torch.nn.functional.smooth_l1_loss(v, ret[ii])
            loss = float(hp["vf_coef"]) * vf
            if policy_on:
                lp = mixture_logp(lg, mu, ls, A[ii])
                log_ratio = (lp - old_lp[ii]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                c = float(hp["clip"])
                pg = -torch.min(ratio * adv[ii], ratio.clamp(1 - c, 1 + c) * adv[ii]).mean()
                loss = loss + pg
                with torch.no_grad():
                    kl = float(((ratio - 1) - log_ratio).mean())
                    info["kl"] += kl
                    info["clipfrac"] += float(((ratio - 1).abs() > c).float().mean())
                    info["pg"] += float(pg)
            if bc is not None and bc_coef > 0:
                bl = _bc_loss(model, bc, T(rng.integers(0, bc[0].shape[0], size=512)))
                loss = loss + bc_coef * bl
                info["bc"] += float(bl)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["max_grad_norm"]))
            opt.step()
            info["vf"] += float(vf); info["updates"] += 1
            if policy_on and info["kl"] / info["updates"] > float(hp["target_kl"]):
                stop = True
                break
        if stop:
            break
    u = max(1, info["updates"])
    return {k: (round(v / u, 5) if k != "updates" else v) for k, v in info.items()}


def _load_bc_samples(bc_dir: Path, limit: int = 200_000) -> list[dict]:
    out: list[dict] = []
    for f in sorted(bc_dir.glob("*.json.gz"), reverse=True):
        out.extend(json.loads(gzip.decompress(f.read_bytes())))
        if len(out) >= limit:
            break
    return out[:limit]


# ============================================================================ remote entry points
def remote_bc(p: dict, log=print) -> dict:
    """Generate planner shots for the warm start + measure the planner on the eval boards."""
    table, cpus, seconds = p["table"], int(p["cpus"]), float(p["seconds"])
    data_dir = Path(p.get("data_dir", "/data/rl"))
    rl_board_config(table)
    with _pool(cpus, table) as pool:
        parts = list(pool.map(bc_data_worker, [(table, int(p["seed"]) * 100 + k, seconds) for k in range(cpus)]))
        samples = [s for smp, _ in parts for s in smp]
        base = _run_eval(pool, "planner", None, "", table, int(p.get("eval_n", 0)), cpus) if p.get("eval_n") else {}
    out = data_dir / "bc"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bc_{int(time.time())}_{p['seed']}.json.gz").write_bytes(gzip.compress(json.dumps(samples).encode()))
    from carrom_rl.selfplay import merge_stats

    return {"n": len(samples), "stats": merge_stats([st for _, st in parts]), "planner_eval": base}


def remote_ppo(p: dict, log=print) -> dict:
    """One training chunk: optional BC warm start, PPO iterations until time is up, evaluation."""
    import torch

    t0 = time.monotonic()
    table, cpus, seconds = p["table"], int(p["cpus"]), float(p["seconds"])
    data_dir = Path(p.get("data_dir", "/data/rl"))
    hp = {**PPO_DEFAULTS, **(p.get("hp") or {})}
    ecfg = {**asdict(EnvConfig(table=table)), **(p.get("env") or {})}
    cfg = rl_board_config(table)
    torch.set_num_threads(cpus)
    torch.manual_seed(int(p["seed"]))

    model = build_model()
    if p.get("init_state"):
        model.load_state_dict(torch.load(__import__("io").BytesIO(p["init_state"]), map_location="cpu", weights_only=True))
    samples = _load_bc_samples(data_dir / "bc")
    bc = _bc_tensors(samples, cfg) if samples else None
    metrics: dict = {"bc_samples": len(samples)}
    if not p.get("init_state") and bc is not None:
        metrics.update(bc_fit(model, bc, float(p.get("bc_seconds", 300)), log))

    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), eps=1e-5)
    it0 = int(p.get("iter_offset", 0))
    eval_n = int(p.get("eval_n", 0))
    history = []
    it = 0
    reserve = 60.0 + 0.15 * eval_n            # keep time for the final evaluation
    with _pool(cpus, table) as pool:
        last_iter = 0.0
        while time.monotonic() - t0 + last_iter + reserve < seconds or it == 0:
            ti = time.monotonic()
            blob = state_bytes(model)
            key = f"{p['seed']}-{it}"
            per = int(math.ceil(int(hp["steps_per_iter"]) / cpus))
            parts = list(pool.map(rollout_worker, [(blob, key, int(p["seed"]) * 10_000 + (it0 + it) * 97 + k, per, ecfg,
                                                    float(hp["gamma"]), float(hp["lam"])) for k in range(cpus)]))
            batch = {k: np.concatenate([x[k] for x in parts]) for k in ("P", "M", "G", "A", "LP", "ADV", "RET")}
            st = {k: sum(x["stats"][k] for x in parts) for k in parts[0]["stats"]}
            t_roll = time.monotonic() - ti
            g_it = it0 + it
            policy_on = g_it >= int(hp["value_warmup_iters"])
            bc_coef = max(float(hp["bc_min"]), float(hp["bc_coef"]) * float(hp["bc_decay"]) ** g_it) if bc is not None else 0.0
            model.train()
            upd = ppo_update(model, opt, batch, hp, policy_on, bc, bc_coef)
            model.eval()
            row = {"iter": g_it, "shots": st["shots"], "pot_rate": round(st["pots"] / max(1, st["shots"]), 4),
                   "foul_rate": round(st["fouls"] / max(1, st["shots"]), 4),
                   "points_per_turn": round(st["points"] / max(1, st["turns"]), 3),
                   "shots_per_game": round(st["game_shots"] / max(1, st["games"]), 1),
                   "roll_s": round(t_roll, 1), "upd_s": round(time.monotonic() - ti - t_roll, 1),
                   "policy_on": policy_on, "bc_coef": round(bc_coef, 4), **upd}
            history.append(row)
            log(f"  [PPO {g_it}] " + json.dumps(row))
            last_iter = time.monotonic() - ti
            it += 1
        blob = state_bytes(model)
        ev = _run_eval(pool, "net", blob, f"eval-{p['seed']}-{it}", table, eval_n, cpus) if eval_n else {}
    metrics.update({"iters": it, "iter_end": it0 + it, "history": history, "eval": ev,
                    "seconds": round(time.monotonic() - t0, 1)})
    return {"state": blob, "metrics": metrics}


# ============================================================================ local driver
def _log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _load_state() -> dict:
    f = RL_MODELS / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"bc_jobs": 0, "chunks": 0, "iter_end": 0, "spent_usd": 0.0}


def _save_state(s: dict) -> None:
    RL_MODELS.mkdir(parents=True, exist_ok=True)
    (RL_MODELS / "state.json").write_text(json.dumps(s, indent=1))


def _publish(res: dict, st: dict) -> None:
    RL_MODELS.mkdir(parents=True, exist_ok=True)
    cur = RL_MODELS / "rlnet.pt"
    if cur.exists():
        (RL_MODELS / f"rlnet_chunk{st['chunks'] - 1}.pt").write_bytes(cur.read_bytes())
    cur.write_bytes(res["state"])
    m = {k: v for k, v in res["metrics"].items() if k != "history"}
    with (RL_MODELS / "metrics.jsonl").open("a", encoding="utf-8") as f:
        for row in res["metrics"].get("history", []):
            f.write(json.dumps(row) + "\n")
        f.write(json.dumps({"chunk": st["chunks"], "t": time.strftime("%Y-%m-%d %H:%M"), **m}) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="run the jobs on this PC (no cloud)")
    ap.add_argument("--smoke", action="store_true", help="tiny settings to check everything runs")
    ap.add_argument("--budget", type=float, default=2.0, help="stop before spending more than this (USD, this run)")
    ap.add_argument("--vcpus", type=int, default=16)
    ap.add_argument("--chunk-min", type=float, default=30.0)
    ap.add_argument("--bc-min", type=float, default=12.0)
    ap.add_argument("--bc-jobs", type=int, default=2, help="parallel planner-data sandboxes (first run only)")
    ap.add_argument("--max-chunks", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=240)
    ap.add_argument("--table", default="delhi_lounge")
    ap.add_argument("--fresh", action="store_true", help="ignore models/rl/rlnet.pt (start a new network)")
    a = ap.parse_args()

    global RL_MODELS
    if a.smoke:     # keep smoke tests away from the real model + the real cloud data
        RL_MODELS = ROOT / "models" / "rl_smoke"
        a.vcpus, a.chunk_min, a.bc_min, a.eval_n, a.max_chunks, a.bc_jobs = min(a.vcpus, 4), 2.5, 0.6, 8, 1, 1
    hp = {"steps_per_iter": 1200, "minibatch": 256, "value_warmup_iters": 1} if a.smoke else {}
    st = _load_state()
    spent = 0.0
    _log(f"=== RL training start ({'local' if a.local else 'daytona'}, vcpus {a.vcpus}, budget ${a.budget:.2f}) ===")

    if a.local:
        data_dir = Path(os.environ.get("CARROM_RL_DATA", ROOT / "data" / "rl_local"))
        run = lambda mode, payload, vcpus, mem, timeout: (  # noqa: E731
            (remote_bc if mode == "rl_bc" else remote_ppo)({**payload, "cpus": vcpus, "data_dir": str(data_dir)}, _log), 0.0)
        ctx = None
    else:
        from carrom_rl.cloud_daytona import DaytonaBackend
        from carrom_rl.learner import load_settings

        ctx = DaytonaBackend(load_settings(), log_fn=_log).session()
        backend = ctx.__enter__()
        remote_dir = "/data/rl_smoke" if a.smoke else "/data/rl"
        run = lambda mode, payload, vcpus, mem, timeout: backend.run_rl(  # noqa: E731
            mode, {**payload, "data_dir": remote_dir}, vcpus, mem, timeout)
    mem = max(4.0, a.vcpus * 1.0)
    cost_per_min = (a.vcpus * 0.0504 + mem * 0.0162) / 60.0
    try:
        need_bc = st["bc_jobs"] == 0 or a.smoke
        if need_bc:
            jobs = a.bc_jobs
            est = jobs * cost_per_min * (a.bc_min + 3)
            if spent + est > a.budget:
                _log(f"budget too small for the planner-data stage (est ${est:.2f})"); return 1
            _log(f"stage 1: planner plays {jobs} x {a.bc_min:.0f} min of sim turns (warm-start data) ...")
            from concurrent.futures import ThreadPoolExecutor

            payloads = [{"table": a.table, "seconds": a.bc_min * 60, "seed": 1 + k + 10 * st["bc_jobs"],
                         "eval_n": a.eval_n if k == 0 else 0} for k in range(jobs)]
            with ThreadPoolExecutor(jobs) as ex:
                outs = list(ex.map(lambda pl: run("rl_bc", pl, a.vcpus, mem, a.bc_min * 60 + 1800), payloads))
            for res, c in outs:
                spent += c
                _log(f"  planner data: {res['n']} decisions, sim pot rate "
                     f"{res['stats']['pots'] / max(1, res['stats']['shots']):.3f}"
                     + (f" | planner eval {res['planner_eval']}" if res.get("planner_eval") else ""))
                if res.get("planner_eval"):
                    st["planner_eval"] = res["planner_eval"]
            st["bc_jobs"] += jobs
            _save_state(st)

        init = None if (a.fresh or not (RL_MODELS / "rlnet.pt").exists()) else (RL_MODELS / "rlnet.pt").read_bytes()
        if a.fresh:
            st["iter_end"] = 0
        for _ in range(a.max_chunks):
            est = cost_per_min * (a.chunk_min + 2)
            if spent + est > a.budget:
                _log(f"budget reached (spent ${spent:.2f} of ${a.budget:.2f}); stopping"); break
            _log(f"stage 2: PPO chunk {st['chunks']} ({a.chunk_min:.0f} min, {'warm start from planner' if init is None else 'continuing'}) ...")
            payload = {"table": a.table, "seconds": a.chunk_min * 60, "seed": 1000 + st["chunks"], "init_state": init,
                       "iter_offset": st["iter_end"], "eval_n": a.eval_n, "hp": hp,
                       "bc_seconds": 30 if a.smoke else 420}
            res, c = run("rl_ppo", payload, a.vcpus, mem, a.chunk_min * 60 + 900)
            spent += c
            st["chunks"] += 1
            st["iter_end"] = res["metrics"]["iter_end"]
            st["spent_usd"] = round(st.get("spent_usd", 0.0) + c, 3)
            st["last_eval"] = res["metrics"].get("eval")
            _publish(res, st)
            _save_state(st)
            init = res["state"]
            h = res["metrics"]["history"]
            _log(f"  chunk done: {res['metrics']['iters']} iters, last self-play pot rate {h[-1]['pot_rate'] if h else '-'}"
                 f", eval {res['metrics'].get('eval')} | planner {st.get('planner_eval')} | cost ${c:.2f} (run ${spent:.2f})")
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    _log(f"=== RL training stopped, spent ${spent:.2f} this run ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

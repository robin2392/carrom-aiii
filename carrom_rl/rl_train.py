"""Train RLNet v2 (carrom_rl/rl_policy.py) by self-play reinforcement learning, on Daytona.

Each training chunk runs inside one Daytona sandbox ("rl_ppo"):
  worker processes play whole self-play games with the current network (both sides = the same
  network, rewards from the game rules, zero-sum between the sides); the network is updated with
  PPO from those games, again and again until the chunk's time is up; then it is evaluated on 240
  fixed boards and the weights come back (checkpoint). The driver at the bottom chains chunks
  under a spending cap.

The "rl_bc" job (the planner plays sim turns) is now only used to measure the planner on the same
eval boards (the bar to beat); v1's imitation warm start was dropped: v2 chooses among exact
geometric shot options, which already pot well before any learning.

Run (the owner never needs to; the assistant launches it):
  python -m carrom_rl.rl_train --budget 2.0             # Daytona, stops before spending more than $2
  python -m carrom_rl.rl_train --local --smoke          # quick local smoke test, no cloud
Output: models/rl/rlnet.pt (latest), models/rl/metrics.jsonl, models/rl/state.json, data/rl_train.log
(v1, the raw-angle network, is archived in models/rl_v1/.)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from carrom_rl.rl_env import CarromEnv, EnvConfig, rl_board_config
from carrom_rl.rl_policy import (REWARD_SCALE, action_logp, batch_tensors, build_model, encode_obs, load_model,
                                 state_bytes, to_action)
from carrom_rl.state_encoder import encode_action

ROOT = Path(__file__).resolve().parents[1]
RL_MODELS = ROOT / "models" / "rl"
LOG = ROOT / "data" / "rl_train.log"

PPO_DEFAULTS = dict(
    gamma=0.97, lam=0.9, clip=0.2, lr=2e-4, epochs=3, minibatch=1024, steps_per_iter=16000,
    vf_coef=0.5, ent_coef=0.003, max_grad_norm=1.0, target_kl=0.03, value_warmup_iters=2,
)
EVAL_SEED = 777
OBS_KEYS = ("P", "M", "G", "OF", "OM")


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


def _fwd(model, obs: dict):
    import torch

    with torch.no_grad():
        lg, mu, ls, v = model(*batch_tensors([obs]))
    return lg[0].numpy().astype(np.float64), mu[0].numpy(), ls[0].numpy(), float(v[0])


def rollout_worker(args: tuple) -> dict:
    """Play self-play shots with the current network; return transitions + GAE advantages."""
    blob, key, seed, n_steps, ecfg, gamma, lam = args
    model = _worker_model(blob, key)
    env = CarromEnv(EnvConfig(**ecfg), seed=seed)
    cfg = env.cfg
    rng = np.random.default_rng(seed + 1)
    env.reset()

    buf = {k: [] for k in (*OBS_KEYS, "K", "U", "LP", "V", "R", "SG", "DN", "TR", "BOOT")}
    st = {"shots": 0, "pots": 0, "fouls": 0, "points": 0.0, "games": 0, "game_shots": 0, "turns": 0}
    game_len = 0
    for _ in range(n_steps):
        obs = encode_obs(cfg, env.observe())
        lg, mu, ls, v = _fwd(model, obs)
        w = np.exp(lg - lg.max()); w /= w.sum()
        k = int(rng.choice(len(w), p=w))
        u = (mu[k] + np.exp(ls[k]) * rng.normal(size=2)).astype(np.float32)
        logp = float(np.log(max(w[k], 1e-12)) + (-0.5 * ((u - mu[k]) / np.exp(ls[k])) ** 2 - ls[k]
                                                 - 0.5 * math.log(2 * math.pi)).sum())
        r, passed, over, trunc, info = env.step(to_action(obs, k, u))
        game_len += 1
        for kk in OBS_KEYS:
            buf[kk].append(obs[kk])
        buf["K"].append(k); buf["U"].append(u); buf["LP"].append(logp); buf["V"].append(v)
        buf["R"].append(r * REWARD_SCALE); buf["SG"].append(-1.0 if passed else 1.0)
        buf["DN"].append(over); buf["TR"].append(trunc)
        st["shots"] += 1; st["pots"] += int(info["potted"] > 0); st["fouls"] += int(info["foul"])
        st["points"] += r; st["turns"] += int(passed or over)
        boot = 0.0
        if trunc and not over:
            boot = _fwd(model, encode_obs(cfg, env.observe()))[3]
        buf["BOOT"].append(boot)
        if over or trunc:
            if over:
                st["games"] += 1; st["game_shots"] += game_len
            game_len = 0
            env.reset()
    last_v = _fwd(model, encode_obs(cfg, env.observe()))[3]

    R, V, SG, DN, TR, BOOT = (buf[k] for k in ("R", "V", "SG", "DN", "TR", "BOOT"))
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
    out = {k: np.stack(buf[k]) for k in OBS_KEYS}
    out.update({"K": np.asarray(buf["K"], np.int64), "U": np.stack(buf["U"]), "LP": np.asarray(buf["LP"], np.float32),
                "ADV": adv, "RET": adv + np.asarray(V, np.float32), "stats": st})
    return out


def _eval_boards(n: int, table: str) -> list:
    """Fixed mid-game + opening boards, the same every evaluation (same as v1's, so numbers compare)."""
    out = []
    for i in range(n):
        env = CarromEnv(EnvConfig(table=table, p_opening=0.15), seed=EVAL_SEED * 1000 + i)
        out.append(env.reset())
    return out


def eval_worker(args: tuple) -> list[dict]:
    """Play each board's turn to the end (greedy) and report the points scored in that visit.

    mode "net": the network's best option. "geo": the top geometric option at power 0.75 (no learning).
    "planner": the live planner (no lookahead).
    """
    mode, blob, key, table, idxs, n_total = args
    boards = _eval_boards(n_total, table)
    if mode == "net":
        model = _worker_model(blob, key)
    elif mode == "planner":
        from carrom_rl.planner import ShotPlanner
        from carrom_rl.selfplay import SELFPLAY_PLANNER_KW

    out = []
    for i in idxs:
        env = CarromEnv(EnvConfig(table=table), seed=EVAL_SEED + 31 * i)
        env.board = boards[i]
        if mode == "planner":
            planner = ShotPlanner(env.cfg, workers=1, seed=i, **SELFPLAY_PLANNER_KW)
        pts, shots, pots, fouls = 0.0, 0, 0, 0
        for _ in range(12):
            if mode == "net":
                obs = encode_obs(env.cfg, env.board)
                lg, mu, _, _ = _fwd(model, obs)
                k = int(np.argmax(lg))
                a = to_action(obs, k, mu[k])
            elif mode == "geo":
                obs = encode_obs(env.cfg, env.board)
                a = encode_action(float(obs["base"][0]), float(obs["ang"][0]), 0.75)
            else:
                a = planner.plan(env.board).action
            r, passed, over, _, info = env.step(a)
            pts += r; shots += 1; pots += int(info["potted"] > 0); fouls += int(info["foul"])
            if passed or over:
                break
        out.append({"i": int(i), "points": pts, "shots": shots, "pots": pots, "fouls": fouls})
        if mode == "planner":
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


def ppo_update(model, opt, batch: dict, hp: dict, policy_on: bool) -> dict:
    import torch

    T = torch.as_tensor
    X = [T(batch[k]) for k in OBS_KEYS]
    K, U, old_lp, ret = T(batch["K"]), T(batch["U"]), T(batch["LP"]), T(batch["RET"])
    adv = T(batch["ADV"])
    adv = (adv - adv.mean()) / adv.std().clamp(min=1e-6)
    n = K.shape[0]
    rng = np.random.default_rng()
    info = {"pg": 0.0, "vf": 0.0, "kl": 0.0, "clipfrac": 0.0, "ent": 0.0, "updates": 0}
    stop = False
    for _ in range(int(hp["epochs"])):
        perm = rng.permutation(n)
        for b in range(0, n, int(hp["minibatch"])):
            ii = T(perm[b:b + int(hp["minibatch"])])
            lg, mu, ls, v = model(*(x[ii] for x in X))
            vf = torch.nn.functional.smooth_l1_loss(v, ret[ii])
            loss = float(hp["vf_coef"]) * vf
            if policy_on:
                lp, ent = action_logp(lg, mu, ls, K[ii], U[ii])
                log_ratio = (lp - old_lp[ii]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                c = float(hp["clip"])
                pg = -torch.min(ratio * adv[ii], ratio.clamp(1 - c, 1 + c) * adv[ii]).mean()
                loss = loss + pg - float(hp["ent_coef"]) * ent.mean()
                with torch.no_grad():
                    info["kl"] += float(((ratio - 1) - log_ratio).mean())
                    info["clipfrac"] += float(((ratio - 1).abs() > c).float().mean())
                    info["pg"] += float(pg); info["ent"] += float(ent.mean())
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


# ============================================================================ remote entry points
def remote_bc(p: dict, log=print) -> dict:
    """Planner self-play turns (saved) + the planner's score on the eval boards."""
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
    """One training chunk: PPO iterations until time is up, then evaluation."""
    import torch

    t0 = time.monotonic()
    table, cpus, seconds = p["table"], int(p["cpus"]), float(p["seconds"])
    hp = {**PPO_DEFAULTS, **(p.get("hp") or {})}
    ecfg = {**asdict(EnvConfig(table=table)), **(p.get("env") or {})}
    rl_board_config(table)
    torch.set_num_threads(cpus)
    torch.manual_seed(int(p["seed"]))

    model = build_model()
    if p.get("init_state"):
        model.load_state_dict(torch.load(io.BytesIO(p["init_state"]), map_location="cpu", weights_only=True))
    model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), eps=1e-5)
    it0 = int(p.get("iter_offset", 0))
    eval_n = int(p.get("eval_n", 0))
    history, it = [], 0
    reserve = 45.0 + 0.1 * eval_n            # keep time for the final evaluation
    with _pool(cpus, table) as pool:
        geo = _run_eval(pool, "geo", None, "", table, eval_n, cpus) if (eval_n and p.get("eval_geo")) else {}
        last_iter = 0.0
        while time.monotonic() - t0 + last_iter + reserve < seconds or it == 0:
            ti = time.monotonic()
            blob = state_bytes(model)
            key = f"{p['seed']}-{it}"
            per = int(math.ceil(int(hp["steps_per_iter"]) / cpus))
            parts = list(pool.map(rollout_worker, [(blob, key, int(p["seed"]) * 10_000 + (it0 + it) * 97 + k, per, ecfg,
                                                    float(hp["gamma"]), float(hp["lam"])) for k in range(cpus)]))
            batch = {k: np.concatenate([x[k] for x in parts]) for k in (*OBS_KEYS, "K", "U", "LP", "ADV", "RET")}
            st = {k: sum(x["stats"][k] for x in parts) for k in parts[0]["stats"]}
            t_roll = time.monotonic() - ti
            g_it = it0 + it
            policy_on = g_it >= int(hp["value_warmup_iters"])
            model.train()
            upd = ppo_update(model, opt, batch, hp, policy_on)
            model.eval()
            row = {"iter": g_it, "shots": st["shots"], "pot_rate": round(st["pots"] / max(1, st["shots"]), 4),
                   "foul_rate": round(st["fouls"] / max(1, st["shots"]), 4),
                   "points_per_turn": round(st["points"] / max(1, st["turns"]), 3),
                   "shots_per_game": round(st["game_shots"] / max(1, st["games"]), 1),
                   "roll_s": round(t_roll, 1), "upd_s": round(time.monotonic() - ti - t_roll, 1),
                   "policy_on": policy_on, **upd}
            history.append(row)
            log(f"  [PPO {g_it}] " + json.dumps(row))
            last_iter = time.monotonic() - ti
            it += 1
        blob = state_bytes(model)
        ev = _run_eval(pool, "net", blob, f"eval-{p['seed']}-{it}", table, eval_n, cpus) if eval_n else {}
    return {"state": blob, "metrics": {"iters": it, "iter_end": it0 + it, "history": history, "eval": ev,
                                       "geo_eval": geo, "seconds": round(time.monotonic() - t0, 1)}}


# ============================================================================ local driver
def _log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# the planner's score on the 240 eval boards, measured 2026-12-17 (Daytona, delhi_lounge)
PLANNER_EVAL_240 = {"boards": 240, "turn_points": 46.327, "pot_rate": 0.7948, "foul_rate": 0.002, "shots_per_turn": 4.162}


def _load_state() -> dict:
    f = RL_MODELS / "state.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"version": 2, "chunks": 0, "iter_end": 0, "spent_usd": 0.0, "planner_eval": PLANNER_EVAL_240}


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


def _trend(h: list[dict]) -> str:
    if not h:
        return "-"
    pick = [h[0], h[len(h) // 2], h[-1]] if len(h) > 2 else h
    return " -> ".join(f"it{r['iter']} pot {r['pot_rate']:.2f} pts/turn {r['points_per_turn']:+.1f}" for r in pick)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="run the jobs on this PC (no cloud)")
    ap.add_argument("--smoke", action="store_true", help="tiny settings to check everything runs")
    ap.add_argument("--budget", type=float, default=2.0, help="stop before spending more than this (USD, this run)")
    ap.add_argument("--vcpus", type=int, default=16)
    ap.add_argument("--chunk-min", type=float, default=15.0)
    ap.add_argument("--max-chunks", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=240)
    ap.add_argument("--table", default="delhi_lounge")
    ap.add_argument("--fresh", action="store_true", help="ignore models/rl/rlnet.pt (start a new network)")
    a = ap.parse_args()

    global RL_MODELS
    if a.smoke:     # keep smoke tests away from the real model
        RL_MODELS = ROOT / "models" / "rl_smoke"
        a.vcpus, a.chunk_min, a.eval_n, a.max_chunks = min(a.vcpus, 4), 2.0, 16, 1
    hp = {"steps_per_iter": 800, "minibatch": 256, "value_warmup_iters": 1} if a.smoke else {}
    st = _load_state()
    spent = 0.0
    _log(f"=== RL v2 training start ({'local' if a.local else 'daytona'}, vcpus {a.vcpus}, budget ${a.budget:.2f}) ===")

    if a.local:
        run = lambda mode, payload, vcpus, mem, timeout: (remote_ppo({**payload, "cpus": vcpus}, _log), 0.0)  # noqa: E731
        ctx = None
    else:
        from carrom_rl.cloud_daytona import DaytonaBackend
        from carrom_rl.learner import load_settings

        ctx = DaytonaBackend(load_settings(), log_fn=_log).session()
        backend = ctx.__enter__()
        run = backend.run_rl
    mem = max(4.0, a.vcpus * 1.0)
    cost_per_min = (a.vcpus * 0.0504 + mem * 0.0162) / 60.0
    try:
        init = None if (a.fresh or not (RL_MODELS / "rlnet.pt").exists()) else (RL_MODELS / "rlnet.pt").read_bytes()
        if a.fresh:
            st["iter_end"] = 0
        for _ in range(a.max_chunks):
            est = cost_per_min * (a.chunk_min + 2)
            if spent + est > a.budget:
                _log(f"budget reached (spent ${spent:.2f} of ${a.budget:.2f}); stopping"); break
            _log(f"PPO chunk {st['chunks']} ({a.chunk_min:.0f} min, {'new network' if init is None else 'continuing'}) ...")
            payload = {"table": a.table, "seconds": a.chunk_min * 60, "seed": 2000 + st["chunks"], "init_state": init,
                       "iter_offset": st["iter_end"], "eval_n": a.eval_n, "hp": hp, "eval_geo": st["chunks"] == 0}
            res, c = run("rl_ppo", payload, a.vcpus, mem, a.chunk_min * 60 + 900)
            spent += c
            st["chunks"] += 1
            st["iter_end"] = res["metrics"]["iter_end"]
            st["spent_usd"] = round(st.get("spent_usd", 0.0) + c, 3)
            st["last_eval"] = res["metrics"].get("eval")
            if res["metrics"].get("geo_eval"):
                st["geo_eval"] = res["metrics"]["geo_eval"]
            _publish(res, st)
            _save_state(st)
            init = res["state"]
            _log(f"  chunk done: {res['metrics']['iters']} iters | self-play {_trend(res['metrics']['history'])}")
            _log(f"  EVAL network {res['metrics'].get('eval')}")
            _log(f"       planner {st.get('planner_eval')} | geometry-only {st.get('geo_eval')} | cost ${c:.2f} (run ${spent:.2f})")
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    _log(f"=== RL training stopped, spent ${spent:.2f} this run ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One-off: retrain ShotNet on fresh self-play with the GAME-EXACT physics (Daytona or Modal).

    python -m carrom_rl.retrain_shotnet                    # Daytona (default)
    python -m carrom_rl.retrain_shotnet --backend modal
    python -m carrom_rl.retrain_shotnet --dry              # only print the plan and cost estimate

Why: ShotNet v9 (2026-12-14) learned from self-play in the old fitted simulator; the game's real
physics were extracted on 2026-12-15. This script
  1. archives the old-physics self-play samples on the backend's volume (kept, not used),
  2. runs self-play with the game-exact sim (expert iteration: each round's new net proposes
     shots for the next round; the planner's search in the exact sim picks the targets),
  3. trains ShotNet on the new samples (+ real phone shots),
  4. measures the final net with one more self-play round and compares with round 1 (old net),
  5. installs it (old files kept in models/last_good_oldphysics/).
Self-play execution noise = the fitted phone noise from models/physics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SAMPLES_PER_PROC_HOUR = 2600   # measured: game-exact self-play, one process


def _stats_line(st: dict) -> str:
    pot = 100.0 * st["pots"] / max(1, st["shots"])
    ppt = st["points"] / max(1, st["turns"])
    foul = 100.0 * st["fouls"] / max(1, st["shots"])
    return f"{st['turns']} turns, {st['shots']} shots: pot rate {pot:.1f}%, fouls {foul:.1f}%, points/turn {ppt:+.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("daytona", "modal"), default="daytona")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=40, help="parallel self-play sandboxes/containers")
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--eval-minutes", type=float, default=3.0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=120_000)
    ap.add_argument("--keep-old", action="store_true", help="don't archive the old-physics samples")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    from carrom_rl.calibration import physics_dict
    from carrom_rl.config import load_board_config
    from carrom_rl.game_physics import engine_label
    from carrom_rl.learner import bump_version, get_backend, load_settings, log, real_success_samples
    from carrom_rl.selfplay import merge_stats

    settings = dict(load_settings())
    settings["cloud_backend"] = a.backend
    if a.backend == "daytona":
        from carrom_rl import cloud_daytona as cd

        procs = cd.SELFPLAY_VCPUS  # the runner starts one self-play process per vCPU
        # this run only: lift the bot's conservative Daytona caps (account allows 100 sandboxes)
        settings["daytona_max_parallel"] = a.workers
        settings["daytona_total_vcpus"] = a.workers * cd.SELFPLAY_VCPUS + cd.TRAIN_VCPUS
        settings["daytona_total_mem_gib"] = a.workers * cd.SELFPLAY_MEM_GIB + cd.TRAIN_MEM_GIB
        usd_per_worker_h = cd.SELFPLAY_VCPUS * cd.VCPU_HOUR_USD + cd.SELFPLAY_MEM_GIB * cd.GIB_HOUR_USD
        usd_train_h = cd.TRAIN_VCPUS * cd.VCPU_HOUR_USD + cd.TRAIN_MEM_GIB * cd.GIB_HOUR_USD
        overhead_min = 3.0
    else:
        from carrom_rl import cloud

        a.workers = min(a.workers, cloud.MAX_CONTAINERS)
        procs = cloud.SELFPLAY_CPUS
        usd_per_worker_h = procs * 0.05 + 4 * 0.008
        usd_train_h = cloud.TRAIN_CPUS * 0.05 + 8 * 0.008
        overhead_min = 1.0
    worker_h = (a.rounds * (a.minutes + overhead_min) + a.eval_minutes + overhead_min) / 60 * a.workers
    est = worker_h * usd_per_worker_h + a.rounds * 0.4 * usd_train_h
    per_round = int(a.workers * procs * a.minutes / 60 * SAMPLES_PER_PROC_HOUR * (1.33 if a.backend == "daytona" else 1.0))  # Daytona measured 3480/process-hour
    print(f"physics: {engine_label()}")
    print(f"backend: {a.backend} | {a.rounds} rounds x {a.workers} workers x {procs} processes x {a.minutes} min "
          f"(~{per_round // 1000}k samples/round) + training, then a {a.eval_minutes}-min eval round")
    print(f"estimated cost ~${est:.2f}, time ~{int(a.rounds * (a.minutes + overhead_min + 12) + a.eval_minutes + 5)} min")
    if a.dry:
        return 0

    phys = physics_dict(load_board_config())
    net_npz = (MODELS / "shotnet.npz").read_bytes() if (MODELS / "shotnet.npz").exists() else None
    state = (MODELS / "shotnet.pt").read_bytes() if (MODELS / "shotnet.pt").exists() else None
    real = real_success_samples()
    report: dict = {"backend": a.backend, "rounds": []}
    spent = 0.0
    _, backend = get_backend(settings)
    with backend.session():
        if not a.keep_old:
            n, c = backend.archive_selfplay("selfplay_oldphysics_" + time.strftime("%Y%m%d"))
            spent += c
            print(f"archived {n} old-physics self-play files", flush=True)
        for r in range(a.rounds + 1):
            evaluating = r == a.rounds
            minutes = a.eval_minutes if evaluating else a.minutes
            tag = time.strftime("%Y%m%d-%H%M%S") + ("_eval" if evaluating else "")
            seed0 = int(time.time()) % 100000 * 1000
            items = [{"seed": seed0 + i, "seconds": minutes * 60, "physics": phys, "net_npz": net_npz, "tag": tag}
                     for i in range(a.workers)]
            t0 = time.time()
            parts, c = backend.selfplay_workers(items)
            spent += c
            if not parts:
                print("self-play failed on every worker -> stopping, nothing installed")
                return 1
            st = merge_stats([p["stats"] for p in parts])
            n_s = sum(p["n"] for p in parts)
            label = "eval (new net)" if evaluating else f"round {r + 1} self-play ({'old v9 net' if r == 0 else 'new net'})"
            print(f"[{label}] {len(parts)}/{a.workers} workers, {n_s} samples in {time.time() - t0:.0f}s | "
                  f"{_stats_line(st)} | spent ~${spent:.2f}", flush=True)
            report["rounds"].append({"label": label, "samples": n_s,
                                     **{k: st[k] for k in ("turns", "shots", "pots", "fouls", "points")}})
            if evaluating:
                break
            t0 = time.time()
            res, c = backend.train_shotnet(phys, state, real, a.epochs, a.max_samples)
            spent += c
            state, net_npz = res["state"], res["npz"]
            print(f"[round {r + 1} training] {res['n_samples']} self-play + {len(real)} real samples, "
                  f"{time.time() - t0:.0f}s | spent ~${spent:.2f}", flush=True)

    first, last = report["rounds"][0], report["rounds"][-1]
    ppt0, ppt1 = first["points"] / max(1, first["turns"]), last["points"] / max(1, last["turns"])
    pot0, pot1 = first["pots"] / max(1, first["shots"]), last["pots"] / max(1, last["shots"])
    print(f"\nold v9 net: points/turn {ppt0:+.2f}, pot rate {100 * pot0:.1f}%")
    print(f"new net   : points/turn {ppt1:+.2f}, pot rate {100 * pot1:.1f}%")
    backup = MODELS / "last_good_oldphysics"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("shotnet.npz", "shotnet.pt", "version.json"):
        if (MODELS / name).exists():
            shutil.copy2(MODELS / name, backup / name)
    (MODELS / "shotnet.pt").write_bytes(state)
    (MODELS / "shotnet.npz").write_bytes(net_npz)
    v = bump_version("ShotNet retrained on game-exact physics", selfplay_pot_rate=round(100 * pot1, 1),
                     selfplay_points_per_turn=round(ppt1, 2), oldnet_points_per_turn=round(ppt0, 2))
    report["spent_usd"] = round(spent, 2)
    (MODELS / "retrain_report.json").write_text(json.dumps(report, indent=1))
    log(f"retrain_shotnet: installed v{v} ({a.backend}, ~${spent:.2f}); old net {ppt0:+.2f} -> new {ppt1:+.2f} points/turn")
    print(f"installed ShotNet v{v} (old one saved in {backup}); total spent ~${spent:.2f}")
    if ppt1 < ppt0 - 0.5:
        print("WARNING: the new net scored worse than the old one in self-play. To roll back, copy "
              f"{backup}\\shotnet.* back into models\\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

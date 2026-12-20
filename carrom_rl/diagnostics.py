"""Non-invasive per-run and per-shot diagnostic capture and comparison reporting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np

from .config import AndroidLayout, BoardConfig, RewardConfig
from .game_physics import GAME_SCALE, TABLES, V_GAME_PER_CANON, GamePhysicsWorld, engine_settings
from .planner import Board, PlanResult, _build_world, classify_shot, simulate_full
from .state_encoder import decode_action


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, tuple):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(_to_jsonable(data), indent=2), encoding="utf-8")


def _canon_to_px(
    x: float,
    y: float,
    layout: AndroidLayout,
    detector: Any = None,
    player: int = 0,
) -> tuple[int, int]:
    sx, sy = (x, y) if player == 0 else (1.0 - x, 1.0 - y)
    if detector is not None and hasattr(detector, "to_screen"):
        px, py = detector.to_screen(sx, sy, layout)
    else:
        px, py = layout.from_canonical(sx, sy)
    return int(round(px)), int(round(py))


def extract_predicted_trajectory(
    cfg: BoardConfig,
    board: Board,
    baseline_pos: float,
    angle_rad: float,
    power: float,
    opp_penalty: float = 6.0,
    reward_cfg: RewardConfig | None = None,
) -> dict[str, Any]:
    """Run one deterministic noiseless simulation and capture full paths & collisions."""
    rcfg = reward_cfg or RewardConfig()
    w, own_idx, opp_idx, q_idx = _build_world(cfg, board)
    events: list[dict[str, Any]] = []
    paths_frames: list[list[tuple[float, float, bool]]] = []

    if isinstance(w, GamePhysicsWorld):
        w._event_log = events
        w._frame_log = paths_frames
    try:
        w.place_striker(baseline_pos)
        launch_game = w.launch_speed(power) if isinstance(w, GamePhysicsWorld) else None
        if isinstance(w, GamePhysicsWorld):
            v = launch_game / V_GAME_PER_CANON
            w.vel[0] = [v * math.cos(angle_rad), v * math.sin(angle_rad)]
            res = w._run(record_first_velocity=True, snapshot_every=2)
        else:
            res = w.shoot(baseline_pos, angle_rad, power, record_first_velocity=True)
    finally:
        if isinstance(w, GamePhysicsWorld):
            w._event_log = None
            w._frame_log = None

    piece_labels: dict[int, str] = {0: "striker"}
    for k, idx in enumerate(own_idx):
        piece_labels[idx] = f"own_{k}"
    for k, idx in enumerate(opp_idx):
        piece_labels[idx] = f"opp_{k}"
    if q_idx is not None:
        piece_labels[q_idx] = "queen"

    score, pots, foul, after_board, cont = simulate_full(
        cfg, board, baseline_pos, angle_rad, power, rcfg, opp_penalty
    )

    downsampled_paths: list[dict[str, Any]] = []
    if res.snapshots:
        for step, xs, ys, acts in res.snapshots:
            downsampled_paths.append(
                {
                    "step": int(step),
                    "t_s": round(float(step * cfg.dt), 4),
                    "pieces": {
                        piece_labels.get(i, f"p_{i}"): {
                            "x": round(float(xs[i]), 5),
                            "y": round(float(ys[i]), 5),
                            "active": bool(acts[i]),
                        }
                        for i in range(len(xs))
                    },
                }
            )
    elif paths_frames:
        for f_idx in range(0, len(paths_frames), 2):
            fr = paths_frames[f_idx]
            downsampled_paths.append(
                {
                    "step": f_idx + 1,
                    "t_s": round((f_idx + 1) / 60.0, 4),
                    "pieces": {
                        piece_labels.get(i, f"p_{i}"): {
                            "x": round(float(fr[i][0] / GAME_SCALE + 0.5), 5),
                            "y": round(float(fr[i][1] / GAME_SCALE + 0.5), 5),
                            "active": bool(fr[i][2]),
                        }
                        for i in range(len(fr))
                    },
                }
            )

    end_positions = {
        piece_labels.get(i, f"p_{i}"): {
            "x": round(float(w.pos[i, 0]), 5),
            "y": round(float(w.pos[i, 1]), 5),
            "active": bool(w.active[i]),
        }
        for i in range(w.num_pieces)
    }

    labeled_events = []
    for ev in events:
        item = dict(ev)
        if "a_idx" in item:
            item["a"] = piece_labels.get(item.pop("a_idx"), "unknown")
        if "b_idx" in item and item["b_idx"] is not None:
            item["b"] = piece_labels.get(item.pop("b_idx"), "unknown")
        else:
            item.pop("b_idx", None)
        labeled_events.append(item)

    return {
        "engine": type(w).__name__,
        "input_action_player": {
            "baseline_pos": round(float(baseline_pos), 5),
            "angle_rad": round(float(angle_rad), 6),
            "angle_deg": round(float(math.degrees(angle_rad)), 2),
            "power": round(float(power), 5),
            "launch_speed_game": None if launch_game is None else round(float(launch_game), 3),
            "launch_speed_canon": None if launch_game is None else round(float(launch_game / V_GAME_PER_CANON), 4),
        },
        "noiseless_summary": {
            "reward": round(float(score), 4),
            "own_pocketed": int(pots),
            "opp_pocketed": sum(1 for i in opp_idx if not w.active[i]),
            "pocketed_pieces": [piece_labels.get(i, f"p_{i}") for i in res.pocketed_indices],
            "striker_foul": bool(foul),
            "keeps_turn": bool(cont),
            "striker_cushions": int(res.striker_cushions),
            "first_contact": None if res.first_contact_coin is None else piece_labels.get(res.first_contact_coin),
            "sim_steps": int(res.steps),
            "after_own": _to_jsonable(after_board.own),
            "after_opp": _to_jsonable(after_board.opp),
            "after_queen": _to_jsonable(after_board.queen),
        },
        "collision_sequence": labeled_events,
        "end_positions": end_positions,
        "trajectory_samples": downsampled_paths,
    }


def render_diagnostic_frame(
    frame: np.ndarray,
    layout: AndroidLayout,
    det: Any,
    detector: Any,
    board: Board,
    plan: PlanResult,
    screen_action: tuple[float, float, float],
    player: int,
    cfg: BoardConfig,
    traj_data: dict[str, Any] | None = None,
) -> np.ndarray:
    """Create a rich non-invasive diagnostic overlay without modifying live overlay logic."""
    vis = frame.copy()
    diag = getattr(detector, "last_diag", None) or {}

    # 1. Calibrated layout rectangle (yellow) vs vision_v2 pocket-derived cushion box (cyan)
    cv2.rectangle(
        vis,
        (int(layout.board_left), int(layout.board_top)),
        (int(layout.board_left + layout.board_width), int(layout.board_top + layout.board_height)),
        (0, 220, 255),
        2,
    )
    v2_bounds = diag.get("board_bounds_px")
    if v2_bounds and len(v2_bounds) == 4:
        cv2.rectangle(
            vis,
            (int(round(v2_bounds[0])), int(round(v2_bounds[1]))),
            (int(round(v2_bounds[2])), int(round(v2_bounds[3]))),
            (255, 255, 0),
            2,
        )

    # 2. Pocket detections + canonical pocket centers
    for pk in diag.get("pockets", []):
        px, py = int(round(pk["screen"][0])), int(round(pk["screen"][1]))
        cv2.circle(vis, (px, py), 16, (255, 200, 0), 2)
        cv2.putText(vis, f"PK {pk['conf']:.2f}", (px - 24, py - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1)

    # 3. HUD crop regions (if present)
    hud_px = diag.get("hud_px")
    if hud_px and len(hud_px) == 2:
        for idx, pt in enumerate(hud_px):
            hx, hy = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(vis, (hx, hy), 20, (255, 0, 255), 2)
            cv2.putText(vis, f"HUD{idx}", (hx - 20, hy - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    # 4. Coins with team label, confidence, and index
    if diag.get("coins"):
        for ci, c in enumerate(diag["coins"]):
            cx, cy = int(round(c["screen"][0])), int(round(c["screen"][1]))
            accepted = c.get("accepted", True)
            team = c.get("team", "?")
            if not accepted:
                col = (0, 140, 255)
            elif team == "p0":
                col = (0, 255, 0)
            elif team == "p1":
                col = (0, 0, 255)
            else:
                col = (200, 200, 200)
            cv2.circle(vis, (cx, cy), 18, col, 2)
            cv2.putText(
                vis,
                f"{team}#{ci} {c['conf']:.2f}",
                (cx - 28, cy - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                col,
                1,
            )

    # 5. Striker + Queen
    if diag.get("striker"):
        st = diag["striker"]
        sx_px, sy_px = int(round(st["screen"][0])), int(round(st["screen"][1]))
        cv2.circle(vis, (sx_px, sy_px), 24, (255, 255, 255), 2)
        cv2.putText(vis, f"STR {st['conf']:.2f}", (sx_px - 30, sy_px - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    if diag.get("queen"):
        qn = diag["queen"]
        qx_px, qy_px = int(round(qn["screen"][0])), int(round(qn["screen"][1]))
        cv2.circle(vis, (qx_px, qy_px), 20, (0, 165, 255), 2)
        cv2.putText(vis, f"Q {qn['conf']:.2f}", (qx_px - 18, qy_px - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 2)

    # 6. Slider bar + knob
    cv2.line(vis, (int(layout.slider_x_min), int(layout.slider_y)), (int(layout.slider_x_max), int(layout.slider_y)), (255, 180, 50), 2)
    if det.slider_knob_x is not None and det.slider_knob_y is not None:
        cv2.circle(vis, (int(round(det.slider_knob_x)), int(round(det.slider_knob_y))), 16, (0, 255, 255), 2)

    # 7. Planned shot ray + predicted striker/piece paths
    b_pos, ang, pwr = screen_action
    sx_c = cfg.baseline_x_from_pos(b_pos)
    sy_c = cfg.baseline_y
    sx_p = _canon_to_px(sx_c, sy_c, layout, detector, player=0)
    ray_len = 0.28
    ex_p = _canon_to_px(sx_c + ray_len * math.cos(ang), sy_c + ray_len * math.sin(ang), layout, detector, player=0)
    cv2.arrowedLine(vis, sx_p, ex_p, (0, 255, 0), 3, tipLength=0.18)

    if traj_data and traj_data.get("trajectory_samples"):
        samples = traj_data["trajectory_samples"]
        for name, color in [("striker", (255, 255, 255))] + [
            (f"own_{i}", (0, 255, 120)) for i in range(len(board.own))
        ]:
            pts = []
            for sm in samples:
                pc = sm["pieces"].get(name)
                if pc and pc["active"]:
                    pt = _canon_to_px(pc["x"], pc["y"], layout, detector, player=player)
                    if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) >= 4:
                        pts.append(pt)
            if len(pts) >= 2:
                for k in range(len(pts) - 1):
                    cv2.line(vis, pts[k], pts[k + 1], color, 2 if name == "striker" else 1)

    header = (
        f"P{player} | {plan.shot_type} ({plan.source}) | exp_pots={plan.expected_pocketed:.2f} "
        f"exp_sc={plan.expected_score:.2f} | pos={b_pos:.3f} ang={math.degrees(ang):.1f}deg pwr={pwr:.3f}"
    )
    cv2.putText(vis, header, (20, max(40, int(layout.board_top) - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
    return vis


def _expand_candidates(
    cfg: BoardConfig,
    board: Board,
    plan: PlanResult,
    opp_penalty: float = 6.0,
) -> dict[str, Any]:
    diag = plan.diagnostics or {}
    raw_ranked = diag.get("ranked_candidates") or []
    expanded: list[dict[str, Any]] = []
    best_by_type: dict[str, dict[str, Any]] = {}
    rcfg = RewardConfig()

    for idx, item in enumerate(raw_ranked):
        act = np.asarray(item["action"], dtype=np.float32)
        b_pos, ang, pwr = decode_action(act, cfg)
        shot_cls = classify_shot(cfg, board, act)
        sc0, pots0, foul0, after0, cont0 = simulate_full(
            cfg, board, float(b_pos), float(ang), float(pwr), rcfg, opp_penalty
        )
        entry = {
            "rank": idx + 1,
            "selected": bool(item.get("selected", False)),
            "source": item.get("source", ""),
            "shot_type": shot_cls,
            "action_norm": [round(float(x), 5) for x in act],
            "baseline_pos": round(float(b_pos), 5),
            "angle_rad": round(float(ang), 6),
            "angle_deg": round(float(math.degrees(ang)), 2),
            "power": round(float(pwr), 5),
            "screen_score": None if item.get("screen_score") is None else round(float(item["screen_score"]), 4),
            "expected_score": round(float(item["expected_score"]), 4),
            "expected_pocketed": round(float(item["expected_pocketed"]), 4),
            "foul_prob": round(float(item["foul_prob"]), 4),
            "my_next_value": round(float(item.get("my_next_value", 0.0)), 4),
            "opp_next_value": round(float(item.get("opp_next_value", 0.0)), 4),
            "keeps_turn": bool(item.get("keeps_turn", False)),
            "lookahead_total": None if item.get("lookahead_total") is None else round(float(item["lookahead_total"]), 4),
            "noiseless_pots_own": int(pots0),
            "noiseless_pots_opp": int(len(board.opp) - len(after0.opp)),
            "noiseless_foul": bool(foul0),
            "noiseless_reward": round(float(sc0), 4),
        }
        expanded.append(entry)
        if shot_cls not in best_by_type or entry["expected_score"] > best_by_type[shot_cls]["expected_score"]:
            best_by_type[shot_cls] = entry

    other_screen: list[dict[str, Any]] = []
    for item in diag.get("screen_top_other") or []:
        act = np.asarray(item["action"], dtype=np.float32)
        b_pos, ang, pwr = decode_action(act, cfg)
        other_screen.append(
            {
                "source": item.get("source", ""),
                "shot_type": classify_shot(cfg, board, act),
                "baseline_pos": round(float(b_pos), 5),
                "angle_deg": round(float(math.degrees(ang)), 2),
                "power": round(float(pwr), 5),
                "screen_score": round(float(item["screen_score"]), 4),
            }
        )

    sel_b, sel_a, sel_p = decode_action(plan.action, cfg)
    return {
        "n_candidates_evaluated": int(plan.n_candidates),
        "planning_seconds": round(float(plan.seconds), 4),
        "stage_counts": diag.get("stage_counts", {}),
        "n_screen_evaluated": diag.get("n_screen_evaluated"),
        "n_robust_evaluated": diag.get("n_robust_evaluated"),
        "n_lookahead_evaluated": diag.get("n_lookahead_evaluated"),
        "strategy": diag.get("strategy"),
        "prior_score": round(float(plan.prior_score), 4),
        "selected": {
            "shot_type": plan.shot_type,
            "source": plan.source,
            "action_norm": [round(float(x), 5) for x in plan.action],
            "baseline_pos": round(float(sel_b), 5),
            "angle_rad": round(float(sel_a), 6),
            "angle_deg": round(float(math.degrees(sel_a)), 2),
            "power": round(float(sel_p), 5),
            "expected_score": round(float(plan.expected_score), 4),
            "expected_pocketed": round(float(plan.expected_pocketed), 4),
            "foul_prob": round(float(plan.foul_prob), 4),
            "my_next_value": round(float(plan.my_next_value), 4),
            "opp_next_value": round(float(plan.opp_next_value), 4),
            "keeps_turn": bool(plan.keeps_turn),
        },
        "best_by_shot_type": best_by_type,
        "ranked_candidates": expanded,
        "rejected_screen_sample": other_screen,
    }


def _classify_mismatch(
    plan: PlanResult,
    board: Board,
    post_own: list[tuple[float, float]],
    post_det: Any,
    info: dict[str, Any],
    foul: bool,
    sim_match: bool,
    turn_switched: bool,
) -> str:
    if sim_match:
        return "match"
    if foul:
        if len(post_own) > len(board.own):
            return "foul_own_count_increased_likely_team_flip"
        if post_det.obscured:
            return "foul_board_obscured"
        if not post_det.striker_on_any_baseline and len(post_own) > 0:
            return "foul_striker_missing_from_baseline_vision"
        if turn_switched and (int(info["pucks_pocketed"]) > 0 or bool(info["queen_gone"])):
            return "foul_scored_and_turn_switched"
        return "foul_other"
    real_pots = int(info["pucks_pocketed"]) + int(bool(info["queen_covered"]))
    if real_pots > 0 and plan.expected_pocketed < 0.5:
        return "underpredicted_expected_pots_noise_or_calibration"
    if real_pots == 0 and plan.expected_pocketed >= 0.5:
        return "predicted_pot_missed_in_reality"
    return "other_mismatch"


class RunDiagnostics:
    """Writes linked per-shot evidence artifacts under data/runs/<run_id>/."""

    def __init__(self, root_dir: Path, run_id: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.run_dir = root_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.shots_summary: list[dict[str, Any]] = []
        self._pending: dict[int, dict[str, Any]] = {}
        self._io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diag-io")
        self._io_futures: list[Any] = []
        if metadata is not None:
            _write_json(self.run_dir / "run_meta.json", metadata)

    def submit_io(self, fn: Callable[..., Any], *args: Any) -> None:
        """Run non-critical diagnostic file encoding/writes on the sequential background I/O worker."""
        self._io_futures = [f for f in self._io_futures if not f.done()]
        self._io_futures.append(self._io_pool.submit(fn, *args))

    def flush(self) -> None:
        for fut in list(self._io_futures):
            try:
                fut.result(timeout=15.0)
            except Exception:
                pass
        self._io_futures.clear()

    def close(self) -> None:
        self.flush()
        self._io_pool.shutdown(wait=True)

    def record_pre_shot(
        self,
        shot_num: int,
        pre_frame: np.ndarray,
        pre_det: Any,
        detector: Any,
        layout: AndroidLayout,
        cfg: BoardConfig,
        player: int,
        board: Board,
        plan: PlanResult,
        canon_action: tuple[float, float, float],
        screen_action: tuple[float, float, float],
        opp_penalty: float = 6.0,
    ) -> None:
        ts_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        prefix = f"shot_{shot_num:04d}"
        pre_path = self.run_dir / f"{prefix}_pre.png"
        det_path = self.run_dir / f"{prefix}_det.png"
        board_path = self.run_dir / f"{prefix}_board.json"
        cand_path = self.run_dir / f"{prefix}_candidates.json"
        traj_path = self.run_dir / f"{prefix}_trajectory.json"

        traj_data = extract_predicted_trajectory(
            cfg,
            board,
            float(canon_action[0]),
            float(canon_action[1]),
            float(canon_action[2]),
            opp_penalty=opp_penalty,
        )
        det_vis = render_diagnostic_frame(
            pre_frame, layout, pre_det, detector, board, plan, screen_action, player, cfg, traj_data=traj_data
        )
        vis_diag = getattr(detector, "last_diag", None)
        active_t = TABLES[engine_settings()["game_table"]]
        board_json = {
            "timestamp": ts_iso,
            "shot_num": int(shot_num),
            "pre_screenshot": str(pre_path.name),
            "annotated_screenshot": str(det_path.name),
            "player": int(player),
            "active_player_detected": pre_det.active_player,
            "must_cover": bool(board.must_cover),
            "layout": asdict(layout),
            "cfg_geometry": {
                "baseline_y": cfg.baseline_y,
                "baseline_x_min": cfg.baseline_x_min,
                "baseline_x_max": cfg.baseline_x_max,
                "coin_radius": cfg.coin_radius,
                "striker_radius": cfg.striker_radius,
                "pocket_radius": cfg.pocket_radius,
                "pocket_inset": cfg.pocket_inset,
                "pocket_centers": cfg.pocket_centers,
                "table_game_scale": GAME_SCALE,
                "table_standard_pockets_game": active_t.pockets,
                "table_standard_pockets_canon": [
                    [round(px / GAME_SCALE + 0.5, 5), round(py / GAME_SCALE + 0.5, 5)]
                    for px, py in active_t.pockets
                ],
            },
            "vision_detections": vis_diag,
            "planner_board_player_frame": {
                "own": board.own,
                "opp": board.opp,
                "queen": board.queen,
            },
        }
        pre_copy = pre_frame.copy()

        def _flush_pre() -> None:
            cv2.imwrite(str(pre_path), pre_copy)
            cv2.imwrite(str(det_path), det_vis)
            _write_json(traj_path, traj_data)
            _write_json(board_path, board_json)
            cand_json = _expand_candidates(cfg, board, plan, opp_penalty=opp_penalty)
            cand_json["shot_num"] = int(shot_num)
            cand_json["timestamp"] = ts_iso
            _write_json(cand_path, cand_json)

        self.submit_io(_flush_pre)

        self._pending[shot_num] = {
            "timestamp": ts_iso,
            "shot_num": int(shot_num),
            "prefix": prefix,
            "player": int(player),
            "board": board,
            "plan": plan,
            "canon_action": canon_action,
            "screen_action": screen_action,
            "traj_summary": traj_data["noiseless_summary"],
            "traj_end_positions": traj_data["end_positions"],
            "n_candidates": int(plan.n_candidates),
        }

    def record_post_shot(
        self,
        shot_num: int,
        exec_log: dict[str, Any] | None,
        striker_x: float | None,
        angle_bias_used: float,
        traj_id: str | None,
        post_frame: np.ndarray,
        post_det: Any,
        detector: Any,
        post_own: list[tuple[float, float]],
        post_opp: list[tuple[float, float]],
        post_q: tuple[float, float] | None,
        turn_switched: bool,
        scored: bool,
        foul: bool,
        moved: bool,
        settled: bool,
        reward: float,
        reward_info: dict[str, Any],
        sim_match: bool,
        skipped: bool = False,
    ) -> None:
        prefix = f"shot_{shot_num:04d}"
        pending = self._pending.pop(shot_num, None)
        exec_path = self.run_dir / f"{prefix}_exec.json"
        post_path = self.run_dir / f"{prefix}_post.png"
        comp_path = self.run_dir / f"{prefix}_comparison.json"

        post_copy = post_frame.copy()
        exec_payload = {
            "shot_num": int(shot_num),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "traj_id": traj_id,
            "striker_x_canon": striker_x,
            "angle_bias_used": angle_bias_used,
            "skipped": bool(skipped),
            "details": exec_log,
        }
        if pending is not None:
            ca = pending["canon_action"]
            sa = pending["screen_action"]
            exec_payload["selected_canon_player"] = {
                "pos": ca[0],
                "angle_rad": ca[1],
                "angle_deg": math.degrees(ca[1]),
                "power": ca[2],
            }
            exec_payload["selected_canon_screen"] = {
                "pos": sa[0],
                "angle_rad": sa[1],
                "angle_deg": math.degrees(sa[1]),
                "power": sa[2],
            }

        if pending is None:
            def _flush_exec_only() -> None:
                cv2.imwrite(str(post_path), post_copy)
                _write_json(exec_path, exec_payload)

            self.submit_io(_flush_exec_only)
            return

        board: Board = pending["board"]
        plan: PlanResult = pending["plan"]
        mismatch = _classify_mismatch(
            plan, board, post_own, post_det, reward_info, foul, sim_match, turn_switched
        )
        real_pots = int(reward_info["pucks_pocketed"]) + int(bool(reward_info["queen_covered"]))
        traj_sum = pending["traj_summary"]

        comp_payload = {
            "shot_num": int(shot_num),
            "timestamp": pending["timestamp"],
            "skipped": bool(skipped),
            "files": {
                "pre_png": f"{prefix}_pre.png",
                "det_png": f"{prefix}_det.png",
                "board_json": f"{prefix}_board.json",
                "candidates_json": f"{prefix}_candidates.json",
                "trajectory_json": f"{prefix}_trajectory.json",
                "exec_json": f"{prefix}_exec.json",
                "post_png": f"{prefix}_post.png",
            },
            "post_board_state": {
                "active_player": post_det.active_player,
                "striker": post_det.striker,
                "striker_on_baseline": post_det.striker_on_baseline,
                "striker_on_any_baseline": post_det.striker_on_any_baseline,
                "obscured": bool(post_det.obscured),
                "settled": bool(settled),
                "post_own": post_own,
                "post_opp": post_opp,
                "post_queen": post_q,
                "post_pucks_all": post_det.pucks,
                "post_vision_detections": getattr(detector, "last_diag", None),
            },
            "actual_outcome": {
                "pucks_pocketed": int(reward_info["pucks_pocketed"]),
                "queen_gone": bool(reward_info["queen_gone"]),
                "queen_covered": bool(reward_info["queen_covered"]),
                "real_pots": real_pots,
                "scored": bool(scored),
                "foul": bool(foul),
                "moved": bool(moved),
                "turn_switched": bool(turn_switched),
                "reward": round(float(reward), 3),
                "reward_info": reward_info,
            },
            "simulation_vs_actual": {
                "sim_match": bool(sim_match),
                "mismatch_category": mismatch,
                "shot_type": plan.shot_type,
                "source": plan.source,
                "expected_pocketed_mc": round(float(plan.expected_pocketed), 4),
                "expected_score_mc": round(float(plan.expected_score), 4),
                "foul_prob_mc": round(float(plan.foul_prob), 4),
                "noiseless_predicted_pots": int(traj_sum["own_pocketed"]),
                "noiseless_predicted_opp_pots": int(traj_sum["opp_pocketed"]),
                "noiseless_predicted_foul": bool(traj_sum["striker_foul"]),
                "noiseless_predicted_reward": traj_sum["reward"],
                "actual_real_pots": real_pots,
                "actual_foul": bool(foul),
                "actual_reward": round(float(reward), 3),
                "delta_pots_mc": round(float(real_pots - plan.expected_pocketed), 4),
                "delta_reward": round(float(reward - plan.expected_score), 4),
                "pre_own_count": len(board.own),
                "post_own_count": len(post_own),
                "pre_opp_count": len(board.opp),
                "post_opp_count": len(post_opp),
            },
        }
        self.shots_summary.append(
            {
                "shot_num": int(shot_num),
                "shot_type": plan.shot_type,
                "source": plan.source,
                "n_candidates": pending["n_candidates"],
                "exp_pots": round(float(plan.expected_pocketed), 3),
                "noiseless_pots": int(traj_sum["own_pocketed"]),
                "actual_pots": real_pots,
                "foul": bool(foul),
                "sim_match": bool(sim_match),
                "mismatch": mismatch,
                "reward": round(float(reward), 2),
                "skipped": bool(skipped),
            }
        )
        summary_snap = list(self.shots_summary)

        def _flush_post() -> None:
            cv2.imwrite(str(post_path), post_copy)
            _write_json(exec_path, exec_payload)
            _write_json(comp_path, comp_payload)
            self._write_run_report(summary_snap)

        self.submit_io(_flush_post)

    def _write_run_report(self, shots_summary: list[dict[str, Any]] | None = None) -> None:
        rows = self.shots_summary if shots_summary is None else shots_summary
        lines = [
            f"# Carrom AI Diagnostic Run Report (`{self.run_id}`)",
            "",
            f"- Total shots logged: {len(rows)}",
            f"- Sim OK count: {sum(1 for s in rows if s['sim_match'])} / {len(rows)}",
            f"- Fouls logged: {sum(1 for s in rows if s['foul'])}",
            "",
            "| Shot | Type | Source | Cand | Exp Pots (MC) | Noiseless Pots | Actual Pots | Foul | Sim | Category | Artifacts |",
            "|---:|---|---|---:|---:|---:|---:|:---:|:---:|---|---|",
        ]
        for s in rows:
            p = f"shot_{s['shot_num']:04d}"
            links = (
                f"[pre]({p}_pre.png) [det]({p}_det.png) [post]({p}_post.png) "
                f"[board]({p}_board.json) [cand]({p}_candidates.json) "
                f"[traj]({p}_trajectory.json) [exec]({p}_exec.json) [cmp]({p}_comparison.json)"
            )
            lines.append(
                f"| {s['shot_num']} | {s['shot_type']} | {s['source']} | {s['n_candidates']} | "
                f"{s['exp_pots']:.3f} | {s['noiseless_pots']} | {s['actual_pots']} | "
                f"{'YES' if s['foul'] else 'no'} | {'OK' if s['sim_match'] else 'MISS'} | "
                f"{s['mismatch']} | {links} |"
            )
        (self.run_dir / "FINAL_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

"""ShotNet: a policy + value network that sees the whole board.

  input : every piece on the board (own coins, opponent coins, queen) as a SET, so the order
          of detections doesn't matter (DeepSets: per-piece MLP, then mean+max pooling)
  policy: a mixture of K Gaussians over the absolute action (baseline_pos, angle, power) in
          normalized [-1, 1]^3, because a board usually has several good, very different shots
          (a direct cut, a combo, a bank...). Averaging them would give a shot that hits nothing.
  value : expected points still to come from this board in the current turn (keep potting ->
          keep shooting), used by the planner to prefer shots that leave a good next shot.

Trained by imitation of the sim search (expert iteration) plus real successful shots.
Inference runs in pure NumPy, so the planner's worker processes can use it cheaply.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from carrom_rl.config import BoardConfig

MAX_PIECES = 19       # 9 own + 9 opponent + queen
PIECE_FEATS = 6       # x, y, is_own, is_opp, is_queen, dist to nearest pocket
GLOBAL_FEATS = 4      # must_cover, n_own/9, n_opp/9, queen_on_board
K_MIX = 8
HIDDEN = 128

Point = tuple[float, float]


def encode(cfg: BoardConfig, own: Sequence[Point], opp: Sequence[Point], queen: Point | None, must_cover: bool):
    """Board -> (pieces [MAX_PIECES, PIECE_FEATS], mask [MAX_PIECES], glob [GLOBAL_FEATS]) float32."""
    pockets = cfg.pocket_centers
    pieces = np.zeros((MAX_PIECES, PIECE_FEATS), dtype=np.float32)
    mask = np.zeros((MAX_PIECES,), dtype=np.float32)
    rows = [(p, 0) for p in list(own)[:9]] + [(p, 1) for p in list(opp)[:9]] + ([(queen, 2)] if queen is not None else [])
    for k, (p, t) in enumerate(rows):
        d = float(np.min(np.hypot(pockets[:, 0] - p[0], pockets[:, 1] - p[1])))
        pieces[k] = (p[0], p[1], t == 0, t == 1, t == 2, d)
        mask[k] = 1.0
    glob = np.array([float(must_cover), min(len(own), 9) / 9.0, min(len(opp), 9) / 9.0, float(queen is not None)],
                    dtype=np.float32)
    return pieces, mask, glob


# ----------------------------------------------------------------------------- torch model
def build_torch_model():
    import torch
    import torch.nn as nn

    class ShotNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(PIECE_FEATS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.trunk = nn.Sequential(
                nn.Linear(128 + GLOBAL_FEATS, 2 * HIDDEN), nn.ReLU(), nn.Linear(2 * HIDDEN, 2 * HIDDEN), nn.ReLU()
            )
            self.logits = nn.Linear(2 * HIDDEN, K_MIX)
            self.mean = nn.Linear(2 * HIDDEN, K_MIX * 3)
            self.logstd = nn.Linear(2 * HIDDEN, K_MIX * 3)
            self.value = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

        def forward(self, pieces, mask, glob):
            h = self.phi(pieces) * mask.unsqueeze(-1)
            n = mask.sum(1, keepdim=True).clamp(min=1.0)
            mean_pool = h.sum(1) / n
            max_pool = (h - (1.0 - mask.unsqueeze(-1)) * 1e4).max(1).values.clamp(min=0.0)
            z = self.trunk(torch.cat([mean_pool, max_pool, glob], dim=-1))
            logits = self.logits(z)
            mu = torch.tanh(self.mean(z)).view(-1, K_MIX, 3)
            logstd = self.logstd(z).view(-1, K_MIX, 3).clamp(-5.0, 0.0)
            return logits, mu, logstd, self.value(z).squeeze(-1)

    return ShotNet()


def mdn_log_prob(logits, mu, logstd, target):
    """Per-sample log-probability of `target` [B, 3] under the Gaussian mixture."""
    import math

    import torch

    t = target.unsqueeze(1)  # [B, 1, 3]
    z = (t - mu) / logstd.exp()
    comp = -0.5 * (z * z).sum(-1) - logstd.sum(-1) - 1.5 * math.log(2 * math.pi)  # [B, K]
    return torch.logsumexp(torch.log_softmax(logits, -1) + comp, dim=-1)


def mdn_nll(logits, mu, logstd, target, weight):
    """Weighted negative log-likelihood of target actions [B, 3] under the mixture."""
    ll = mdn_log_prob(logits, mu, logstd, target)
    return -(ll * weight).sum() / weight.sum().clamp(min=1e-6)


def export_numpy(model) -> dict[str, np.ndarray]:
    return {k.replace(".", "_"): v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- numpy inference
def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class NumpyShotNet:
    """Pure-NumPy forward pass of ShotNet (no torch needed)."""

    def __init__(self, weights: dict[str, np.ndarray] | str | Path, cfg: BoardConfig) -> None:
        if not isinstance(weights, dict):
            with np.load(weights) as d:
                weights = {k: d[k] for k in d.files}
        self.w = weights
        self.cfg = cfg

    def _lin(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.w[f"{name}_weight"].T + self.w[f"{name}_bias"]

    def forward(self, pieces: np.ndarray, mask: np.ndarray, glob: np.ndarray):
        """Batched: pieces [B,P,F], mask [B,P], glob [B,G] -> (logits, mu, logstd, value)."""
        h = _relu(self._lin(_relu(self._lin(pieces, "phi_0")), "phi_2")) * mask[..., None]
        n = np.maximum(mask.sum(1, keepdims=True), 1.0)
        mean_pool = h.sum(1) / n
        max_pool = np.maximum((h - (1.0 - mask[..., None]) * 1e4).max(1), 0.0)
        z = np.concatenate([mean_pool, max_pool, glob], axis=-1)
        z = _relu(self._lin(_relu(self._lin(z, "trunk_0")), "trunk_2"))
        logits = self._lin(z, "logits")
        mu = np.tanh(self._lin(z, "mean")).reshape(-1, K_MIX, 3)
        logstd = np.clip(self._lin(z, "logstd").reshape(-1, K_MIX, 3), -5.0, 0.0)
        value = self._lin(_relu(self._lin(z, "value_0")), "value_2")[:, 0]
        return logits, mu, logstd, value

    def values(self, boards: list[tuple]) -> np.ndarray:
        """boards: [(own, opp, queen, must_cover)] -> predicted value per board."""
        if not boards:
            return np.zeros((0,), dtype=np.float32)
        enc = [encode(self.cfg, *b) for b in boards]
        P = np.stack([e[0] for e in enc]); M = np.stack([e[1] for e in enc]); G = np.stack([e[2] for e in enc])
        return self.forward(P, M, G)[3]

    def propose(self, own, opp, queen, must_cover, n_samples_per_comp: int, rng: np.random.Generator,
                min_weight: float = 0.02) -> list[tuple[np.ndarray, str]]:
        """Candidate shots: each mixture component's mean (+ a few samples), skipping negligible ones."""
        P, M, G = encode(self.cfg, own, opp, queen, must_cover)
        logits, mu, logstd, _ = self.forward(P[None], M[None], G[None])
        w = np.exp(logits[0] - logits[0].max())
        w /= w.sum()
        out: list[tuple[np.ndarray, str]] = []
        for k in np.argsort(w)[::-1]:
            if w[k] < min_weight:
                break
            out.append((np.clip(mu[0, k], -0.999, 0.999).astype(np.float32), f"net#{len(out)}"))
            std = np.exp(logstd[0, k])
            for _ in range(n_samples_per_comp):
                a = mu[0, k] + rng.normal(0.0, 1.0, size=3) * np.minimum(std, 0.08)
                out.append((np.clip(a, -0.999, 0.999).astype(np.float32), f"net#{len(out)}+s"))
        return out


# ----------------------------------------------------------------------------- training
def _encode_training_rows(samples: list[dict], cfg: BoardConfig):
    """Encode mixed positive-target, negative-action (foul/miss), and value-only samples into tensors."""
    import torch

    P, M, G, A, W, V, VM, NA, NW = [], [], [], [], [], [], [], [], []
    for s in samples:
        p, m, g = encode(cfg, [tuple(x) for x in s["own"]], [tuple(x) for x in s["opp"]],
                         tuple(s["queen"]) if s.get("queen") else None, bool(s.get("must_cover")))
        targets = list(s.get("targets") or [])
        neg_actions = list(s.get("neg_actions") or [])
        has_val = s.get("value") is not None
        val_f = float(s["value"]) if has_val else 0.0
        base_w = float(s.get("weight", 1.0))

        if targets:
            tw = np.asarray(s.get("target_w") or [1.0] * len(targets), dtype=np.float32)
            tw = tw / max(1e-6, tw.sum())
            for j, (a, w) in enumerate(zip(targets, tw)):
                P.append(p); M.append(m); G.append(g)
                A.append(a); W.append(float(w) * base_w)
                V.append(val_f); VM.append(1.0 if (j == 0 and has_val) else 0.0)
                if j == 0 and neg_actions:
                    NA.append(neg_actions[0]); NW.append(float(s.get("neg_weight", base_w)))
                else:
                    NA.append([0.0, 0.0, 0.0]); NW.append(0.0)
        elif neg_actions or has_val:
            P.append(p); M.append(m); G.append(g)
            A.append([0.0, 0.0, 0.0]); W.append(0.0)
            V.append(val_f); VM.append(1.0 if has_val else 0.0)
            if neg_actions:
                NA.append(neg_actions[0]); NW.append(float(s.get("neg_weight", base_w)))
            else:
                NA.append([0.0, 0.0, 0.0]); NW.append(0.0)

        for extra_neg in neg_actions[1:]:
            P.append(p); M.append(m); G.append(g)
            A.append([0.0, 0.0, 0.0]); W.append(0.0)
            V.append(0.0); VM.append(0.0)
            NA.append(extra_neg); NW.append(float(s.get("neg_weight", base_w)))

    T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))  # noqa: E731
    return tuple(map(T, (P, M, G, A, W, V, VM, NA, NW)))


def _shotnet_losses(model, tensors, ii, value_weight: float, neg_coef: float):
    import torch

    P, M, G, A, W, V, VM, NA, NW = tensors
    lg, mu, ls, v = model(P[ii], M[ii], G[ii])
    w_sum = W[ii].sum()
    if float(w_sum) > 1e-6:
        pol = mdn_nll(lg, mu, ls, A[ii], W[ii])
    else:
        pol = lg.sum() * 0.0
    vm_sum = VM[ii].sum()
    if float(vm_sum) > 1e-6:
        vl = (torch.nn.functional.smooth_l1_loss(v, V[ii], reduction="none") * VM[ii]).sum() / vm_sum
    else:
        vl = v.sum() * 0.0
    nw_sum = NW[ii].sum()
    if neg_coef > 0.0 and float(nw_sum) > 1e-6:
        ll_neg = mdn_log_prob(lg, mu, ls, NA[ii])
        # Smooth margin repulsion with damped small-count denominator so 1-2 foul rows cannot spike gradients.
        neg_loss = (torch.nn.functional.softplus(ll_neg + 1.0) * NW[ii]).sum() / (nw_sum + 8.0)
    else:
        neg_loss = lg.sum() * 0.0
    tot = pol + value_weight * vl + neg_coef * neg_loss
    return tot, pol, vl, neg_loss


def train(
    samples: list[dict],
    cfg: BoardConfig,
    init_state: dict | None = None,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    value_weight: float = 0.05,
    neg_coef: float = 0.25,
    seed: int = 0,
    log=print,
):
    """Fit ShotNet on samples.

    Each sample: {"own","opp","queen","must_cover", "targets": [[a0,a1,a2], ...], "target_w": [...],
                  "value": float | None, "weight": float, optional "neg_actions": [...], "neg_weight": float}
    Returns (torch model, metrics dict).
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensors = _encode_training_rows(samples, cfg)
    n = len(tensors[0])
    idx = rng.permutation(n)
    n_val = max(1, min(n - 1, n // 10)) if n >= 2 else 0
    val_i, tr_i = (idx[:n_val], idx[n_val:]) if n_val > 0 else (idx, idx)

    model = build_torch_model()
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    metrics: dict = {}
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_i)
        for b in range(0, len(perm), batch_size):
            ii = torch.as_tensor(perm[b:b + batch_size])
            loss, _, _, _ = _shotnet_losses(model, tensors, ii, value_weight, neg_coef)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep == epochs - 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                vtot, vp, vv, vneg = _shotnet_losses(model, tensors, torch.as_tensor(val_i), value_weight, neg_coef)
            metrics = {
                "epoch": ep,
                "val_loss": float(vtot),
                "val_policy_nll": float(vp),
                "val_value_loss": float(vv),
                "val_neg_loss": float(vneg),
                "rows": n,
            }
            log(f"  [ShotNet] epoch {ep:3d} | held-out policy NLL {float(vp):+.3f} | value loss {float(vv):.3f}")
    return model, metrics


def finetune_online(
    samples: list[dict],
    cfg: BoardConfig,
    init_state: dict | None = None,
    epochs: int = 2,
    batch_size: int = 256,
    lr: float = 5e-5,
    value_weight: float = 0.05,
    neg_coef: float = 0.25,
    seed: int = 0,
    max_val_degrade: float = 0.08,
) -> tuple[bytes, bytes, dict]:
    """Fast local CPU fine-tune on recent real shots (+ replay) with a before/after validation guard."""
    import io
    import math
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensors = _encode_training_rows(samples, cfg)
    n = len(tensors[0])
    if n < 8:
        raise ValueError(f"Need at least 8 encoded rows for online fine-tune, got {n}")
    idx = rng.permutation(n)
    n_val = max(1, min(n - 1, n // 10))
    val_t = torch.as_tensor(idx[:n_val])
    tr_i = idx[n_val:]

    model = build_torch_model()
    if init_state is not None:
        model.load_state_dict(init_state)

    model.eval()
    with torch.no_grad():
        pre_tot, pre_pol, pre_val, pre_neg = _shotnet_losses(model, tensors, val_t, value_weight, neg_coef)
    pre_loss = float(pre_tot)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(max(1, epochs)):
        model.train()
        perm = rng.permutation(tr_i)
        for b in range(0, len(perm), batch_size):
            ii = torch.as_tensor(perm[b:b + batch_size])
            loss, _, _, _ = _shotnet_losses(model, tensors, ii, value_weight, neg_coef)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        post_tot, post_pol, post_val, post_neg = _shotnet_losses(model, tensors, val_t, value_weight, neg_coef)
    post_loss = float(post_tot)
    accepted = bool(math.isfinite(post_loss) and (not math.isfinite(pre_loss) or post_loss <= pre_loss + max_val_degrade))

    buf, npz = io.BytesIO(), io.BytesIO()
    torch.save(model.state_dict(), buf)
    np.savez(npz, **export_numpy(model))
    metrics = {
        "rows": n,
        "pre_val_loss": pre_loss,
        "post_val_loss": post_loss,
        "val_policy_nll": float(post_pol),
        "val_value_loss": float(post_val),
        "val_neg_loss": float(post_neg),
        "accepted": accepted,
    }
    return buf.getvalue(), npz.getvalue(), metrics

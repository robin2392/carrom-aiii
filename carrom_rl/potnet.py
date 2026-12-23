"""PotNet: a tiny value network that tells the planner if a board is easy to pot from.

It answers one question for a board in the shooter's frame:
  - pots: expected own coins pocketed on the next shot
  - keep: chance that the next shot keeps the turn (pots something and no foul)

Trained locally (CPU, a few seconds) on real shots from data/shots.jsonl: each real shot
gives a board (before the shot) and its outcome (coins pocketed, turn kept). Saved as
models/potnet.npz and hot-loaded by play.py / emu_play.py, like ShotNet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from carrom_rl.config import BoardConfig
from carrom_rl.shotnet import encode

Point = tuple[float, float]

PIECE_HIDDEN = 16
HIDDEN = 32
OUT_HIDDEN = 24


# ----------------------------------------------------------------------------- torch model
def build_torch_model():
    import torch
    import torch.nn as nn

    class PotNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(6, PIECE_HIDDEN), nn.ReLU())
            self.trunk = nn.Sequential(
                nn.Linear(2 * PIECE_HIDDEN + 4, HIDDEN), nn.ReLU(),
                nn.Linear(HIDDEN, OUT_HIDDEN), nn.ReLU(),
            )
            self.pots = nn.Linear(OUT_HIDDEN, 1)
            self.keep = nn.Linear(OUT_HIDDEN, 1)

        def forward(self, pieces, mask, glob):
            h = self.phi(pieces) * mask.unsqueeze(-1)
            n = mask.sum(1, keepdim=True).clamp(min=1.0)
            mean_pool = h.sum(1) / n
            max_pool = (h - (1.0 - mask.unsqueeze(-1)) * 1e4).max(1).values.clamp(min=0.0)
            z = self.trunk(torch.cat([mean_pool, max_pool, glob], dim=-1))
            return self.pots(z).squeeze(-1), self.keep(z).squeeze(-1)

    return PotNet()


def export_numpy(model) -> dict[str, np.ndarray]:
    return {k.replace(".", "_"): v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- numpy inference
def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class NumpyPotNet:
    """Pure-NumPy inference for PotNet (fast, no torch needed in the planner)."""

    def __init__(self, weights: dict[str, np.ndarray] | str | Path, cfg: BoardConfig) -> None:
        if not isinstance(weights, dict):
            with np.load(weights) as d:
                weights = {k: d[k] for k in d.files}
        self.w = weights
        self.cfg = cfg

    def _lin(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.w[f"{name}_weight"].T + self.w[f"{name}_bias"]

    def forward(self, pieces: np.ndarray, mask: np.ndarray, glob: np.ndarray):
        h = _relu(self._lin(pieces, "phi_0")) * mask[..., None]
        n = np.maximum(mask.sum(1, keepdims=True), 1.0)
        mean_pool = h.sum(1) / n
        max_pool = np.maximum((h - (1.0 - mask[..., None]) * 1e4).max(1), 0.0)
        z = np.concatenate([mean_pool, max_pool, glob], axis=-1)
        z = _relu(self._lin(_relu(self._lin(z, "trunk_0")), "trunk_2"))
        pots = self._lin(z, "pots")[:, 0]
        keep_logit = self._lin(z, "keep")[:, 0]
        return pots, keep_logit

    def predict(self, boards: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray]:
        """boards: [(own, opp, queen, must_cover)] -> (expected next pots, keep-turn chance)."""
        if not boards:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        enc = [encode(self.cfg, *b) for b in boards]
        P = np.stack([e[0] for e in enc])
        M = np.stack([e[1] for e in enc])
        G = np.stack([e[2] for e in enc])
        pots, keep_logit = self.forward(P, M, G)
        keep = 1.0 / (1.0 + np.exp(-np.clip(keep_logit, -30.0, 30.0)))
        return np.clip(pots, 0.0, 4.0).astype(np.float32), keep.astype(np.float32)


# ----------------------------------------------------------------------------- training
def _encode_targets(samples: list[dict], cfg: BoardConfig):
    P, M, G, TP, TK = [], [], [], [], []
    for s in samples:
        p, m, g = encode(
            cfg, [tuple(x) for x in s["own"]], [tuple(x) for x in (s.get("opp") or [])],
            tuple(s["queen"]) if s.get("queen") else None, bool(s.get("must_cover")),
        )
        P.append(p); M.append(m); G.append(g)
        TP.append(float(s.get("pots", 0.0))); TK.append(float(s.get("keep", 0.0)))
    return P, M, G, TP, TK


def _val_loss(pots: np.ndarray, keep: np.ndarray, tp: np.ndarray, tk: np.ndarray) -> float:
    eps = 1e-6
    k = np.clip(keep, eps, 1.0 - eps)
    bce = -(tk * np.log(k) + (1.0 - tk) * np.log(1.0 - k)).mean()
    return float(((pots - tp) ** 2).mean() + bce)


def eval_npz(path: str | Path, samples: list[dict], cfg: BoardConfig) -> float | None:
    """Validation loss of a saved PotNet npz on `samples` (None if it cannot load)."""
    try:
        net = NumpyPotNet(path, cfg)
        P, M, G, TP, TK = _encode_targets(samples, cfg)
        pots, keep_logit = net.forward(
            np.stack(P), np.stack(M), np.stack(G),
        )
        keep = 1.0 / (1.0 + np.exp(-np.clip(keep_logit, -30.0, 30.0)))
        return _val_loss(pots.astype(np.float64), keep.astype(np.float64),
                         np.asarray(TP, dtype=np.float64), np.asarray(TK, dtype=np.float64))
    except Exception:
        return None


def train_potnet(
    train_samples: list[dict],
    val_samples: list[dict],
    cfg: BoardConfig,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 0,
) -> tuple[bytes, float]:
    """Train a fresh PotNet on real boards; return (npz bytes, validation loss)."""
    import io
    import math
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P, M, G, TP, TK = _encode_targets(train_samples, cfg)
    VP, VM, VG, VTP, VTK = _encode_targets(val_samples, cfg)
    P = torch.as_tensor(np.stack(P), dtype=torch.float32)
    M = torch.as_tensor(np.stack(M), dtype=torch.float32)
    G = torch.as_tensor(np.stack(G), dtype=torch.float32)
    TP = torch.as_tensor(np.asarray(TP, dtype=np.float32))
    TK = torch.as_tensor(np.asarray(TK, dtype=np.float32))
    VP = torch.as_tensor(np.stack(VP), dtype=torch.float32)
    VM = torch.as_tensor(np.stack(VM), dtype=torch.float32)
    VG = torch.as_tensor(np.stack(VG), dtype=torch.float32)
    VTP = torch.as_tensor(np.asarray(VTP, dtype=np.float32))
    VTK = torch.as_tensor(np.asarray(VTK, dtype=np.float32))

    model = build_torch_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(P)
    for _ in range(max(1, int(epochs))):
        model.train()
        perm = rng.permutation(n)
        for b in range(0, n, batch_size):
            ii = torch.as_tensor(perm[b:b + batch_size])
            pots, keep_logit = model(P[ii], M[ii], G[ii])
            loss = F.mse_loss(pots, TP[ii]) + F.binary_cross_entropy_with_logits(keep_logit, TK[ii])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        vp, vk = model(VP, VM, VG)
        vp = torch.clamp(vp, 0.0, 4.0).numpy().astype(np.float64)
        vk = torch.sigmoid(torch.clamp(vk, -30.0, 30.0)).numpy().astype(np.float64)
    val_loss = _val_loss(vp, vk, VTP.numpy().astype(np.float64), VTK.numpy().astype(np.float64))
    if not math.isfinite(val_loss):
        val_loss = float("inf")

    npz = io.BytesIO()
    np.savez(npz, **export_numpy(model))
    return npz.getvalue(), float(val_loss)

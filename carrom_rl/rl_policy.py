"""RLNet v2: the single "brain" trained by reinforcement learning (carrom_rl/rl_train.py).

v1 (2026-12-17 morning) output a raw (striker spot, angle, power) and had to compute aim itself to a
fraction of a degree: after 1 h of self-play it potted 22% vs the planner's 79%. v2 keeps one network
but changes what it chooses:

  input : the board (every piece as a token, shooter's view) + up to 48 shot OPTIONS from exact
          ghost-ball geometry (carrom_rl/rl_shots.py), each option also a token. A small transformer
          lets pieces and options look at each other (blockers, follow-up position, ...).
  output: which option to play (pointer over the option tokens), the power, and a tiny aim
          correction (+-1.15 deg max) for that option, plus a value: expected (my points - opponent's
          points) from here to the end of the game, in units of 10 points.
"""

from __future__ import annotations

import io
import math

import numpy as np

from carrom_rl.config import BoardConfig
from carrom_rl.rl_shots import N_OPT, OPT_FEATS, shot_options
from carrom_rl.shotnet import GLOBAL_FEATS, MAX_PIECES, PIECE_FEATS, encode
from carrom_rl.state_encoder import encode_action

D_MODEL = 96
N_LAYERS = 2
ANG_RES = 0.02                     # rad: aim correction at |u| = 1 (~1.15 deg)
LOGSTD_MIN, LOGSTD_MAX = -5.0, 0.0
REWARD_SCALE = 0.1                 # value head works in units of 10 points
VERSION = 2


def build_model():
    import torch
    import torch.nn as nn

    class RLNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.piece = nn.Sequential(nn.Linear(PIECE_FEATS, D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, D_MODEL))
            self.opt = nn.Sequential(nn.Linear(OPT_FEATS, D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, D_MODEL))
            self.glob = nn.Linear(GLOBAL_FEATS, D_MODEL)
            self.kind = nn.Parameter(torch.zeros(3, D_MODEL))         # token type: global / piece / option
            layer = nn.TransformerEncoderLayer(D_MODEL, nhead=4, dim_feedforward=2 * D_MODEL, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
            self.opt_head = nn.Sequential(nn.Linear(2 * D_MODEL, 128), nn.ReLU(), nn.Linear(128, 5))
            self.val = nn.Sequential(nn.Linear(2 * D_MODEL, 256), nn.ReLU(), nn.Linear(256, 1))
            with torch.no_grad():
                last = self.opt_head[-1]
                last.bias.copy_(torch.tensor([0.0, 0.0, 0.35, -1.0, -1.5]))   # logit, ang mu, pow mu, logstds

        def forward(self, pieces, mask, glob, ofeat, omask):
            B = pieces.shape[0]
            tok = torch.cat([(self.glob(glob) + self.kind[0]).unsqueeze(1),
                             self.piece(pieces) + self.kind[1],
                             self.opt(ofeat) + self.kind[2]], dim=1)
            keep = torch.cat([torch.ones_like(mask[:, :1]), mask, omask], dim=1)
            h = self.enc(tok, src_key_padding_mask=keep < 0.5)
            g = h[:, 0]
            P = pieces.shape[1]
            ho = h[:, 1 + P:]
            o = self.opt_head(torch.cat([ho, g.unsqueeze(1).expand(-1, ho.shape[1], -1)], dim=-1))
            logits = o[..., 0].masked_fill(omask < 0.5, -1e9)
            mu = torch.tanh(o[..., 1:3])                       # [B, N_OPT, 2]: aim corr, power (normalized)
            logstd = o[..., 3:5].clamp(LOGSTD_MIN, LOGSTD_MAX)
            m = mask.unsqueeze(-1)
            pooled = (h[:, 1:1 + P] * m).sum(1) / m.sum(1).clamp(min=1.0)
            v = self.val(torch.cat([g, pooled], dim=-1)).squeeze(-1)
            return logits, mu, logstd, v

    return RLNet()


def action_logp(logits, mu, logstd, k, u):
    """log pi(option k, continuous u [B, 2]) and the option-choice entropy."""
    import torch

    lsm = torch.log_softmax(logits, -1)
    lp_k = lsm.gather(1, k.view(-1, 1)).squeeze(1)
    idx = k.view(-1, 1, 1).expand(-1, 1, 2)
    m = mu.gather(1, idx).squeeze(1)
    ls = logstd.gather(1, idx).squeeze(1)
    z = (u - m) / ls.exp()
    lp_u = (-0.5 * z * z - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
    ent = -(lsm.exp() * lsm.clamp(min=-1e4)).sum(-1)
    return lp_k + lp_u, ent


def encode_obs(cfg: BoardConfig, board) -> dict:
    """One board (planner Board, shooter's view) -> network inputs + the options' raw shots."""
    p, m, g = encode(cfg, board.own, board.opp, board.queen, board.must_cover)
    base, ang, of, om = shot_options(cfg, board.own, board.opp, board.queen, board.must_cover)
    return {"P": p, "M": m, "G": g, "OF": of, "OM": om, "base": base, "ang": ang}


def to_action(obs: dict, k: int, u: np.ndarray) -> np.ndarray:
    """Option k + continuous u (aim corr, power; normalized) -> normalized env action [-1, 1]^3."""
    u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
    power = 0.1 + 0.9 * 0.5 * (float(u[1]) + 1.0)
    return encode_action(float(obs["base"][k]), float(obs["ang"][k]) + ANG_RES * float(u[0]), power)


def batch_tensors(obs_list: list[dict]):
    import torch

    return tuple(torch.from_numpy(np.stack([o[k] for o in obs_list])) for k in ("P", "M", "G", "OF", "OM"))


def state_bytes(model) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def load_model(blob: bytes | str | None):
    import torch

    m = build_model()
    if blob is not None:
        src = io.BytesIO(blob) if isinstance(blob, (bytes, bytearray)) else blob
        m.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
    m.eval()
    return m


class RLPolicy:
    """Inference wrapper for live play (torch CPU, a few ms per board)."""

    def __init__(self, blob: bytes | str, cfg: BoardConfig) -> None:
        import torch

        self.torch = torch
        self.model = load_model(blob)
        self.cfg = cfg

    def _forward(self, board):
        obs = encode_obs(self.cfg, board)
        with self.torch.no_grad():
            lg, mu, ls, v = self.model(*batch_tensors([obs]))
        return obs, lg[0].numpy(), mu[0].numpy(), float(v[0])

    def act(self, board) -> np.ndarray:
        """Greedy shot: the most likely option with its mean power / aim correction."""
        obs, lg, mu, _ = self._forward(board)
        k = int(np.argmax(lg))
        return to_action(obs, k, mu[k])

    def proposals(self, board, top: int = 3) -> list[tuple[np.ndarray, float]]:
        """The `top` most likely options as actions: [(action, probability)], best first."""
        obs, lg, mu, _ = self._forward(board)
        w = np.exp(lg - lg.max()); w /= w.sum()
        return [(to_action(obs, int(k), mu[k]), float(w[k])) for k in np.argsort(w)[::-1][:top]]

    def value(self, board) -> float:
        """Expected (my - opponent) points to the end of the game."""
        return self._forward(board)[3] / REWARD_SCALE

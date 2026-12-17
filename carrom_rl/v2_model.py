"""Vision v2 network: piece centres + skin-agnostic "ours vs opponent" via the HUD coin icons.

Inputs
  board : (B, 3, 512, 512) float, BGR 0..255 (normalised inside the model)
  icons : (B, 2, 3, 48, 48) float, BGR 0..255 -- icons[:, 0] = OUR coin icon, icons[:, 1] = opponent's
Outputs (stride 4 -> 128x128)
  heat  : (B, 4, 128, 128) sigmoid -- coin, queen, striker, pocket centres
  off   : (B, 2, 128, 128)        -- sub-cell offset of the centre (cells)
  team  : (B, 1, 128, 128) sigmoid -- P(coin at this cell is OURS)

"Ours" is decided by comparing each coin's appearance embedding with the two icon embeddings, so
the model never memorises skin colours: it learns "looks like icon 0" vs "looks like icon 1".
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4
HEADS = ("coin", "queen", "striker", "pocket")
EMB = 32
_MEAN = torch.tensor([0.406, 0.456, 0.485]).view(1, 3, 1, 1) * 255.0  # BGR order of ImageNet stats
_STD = torch.tensor([0.225, 0.224, 0.229]).view(1, 3, 1, 1) * 255.0


def _cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class _Basic(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, s, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.downsample = (nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))
                           if s != 1 or i != o else None)

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + idt)


class ResNet18(nn.Module):
    """Same module names as torchvision.models.resnet18 (so its ImageNet weights load directly)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(_Basic(64, 64, 1), _Basic(64, 64, 1))
        self.layer2 = nn.Sequential(_Basic(64, 128, 2), _Basic(128, 128, 1))
        self.layer3 = nn.Sequential(_Basic(128, 256, 2), _Basic(256, 256, 1))
        self.layer4 = nn.Sequential(_Basic(256, 512, 2), _Basic(512, 512, 1))


def resnet18(pretrained: bool) -> ResNet18:
    r = ResNet18()
    if pretrained:
        import torchvision

        sd = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).state_dict()
        r.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
    return r


class IconNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(_cbr(3, 32), _cbr(32, 32, 2), _cbr(32, 64), _cbr(64, 64, 2), _cbr(64, 128),
                               _cbr(128, 128, 2), _cbr(128, 128))
        self.fc = nn.Linear(128, EMB)

    def forward(self, x):  # (N, 3, 48, 48) normalised
        h = self.f(x)
        # central pooling: the coin sits near the middle of the crop
        c = h[:, :, 1:-1, 1:-1]
        return F.normalize(self.fc(c.mean((2, 3))), dim=1)


class VisionV2(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        r = resnet18(pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)  # /4
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 /8 /16 /32
        C = 96
        self.lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(_cbr(C, C), _cbr(C, C))
        self.heat = nn.Sequential(_cbr(C, 64), nn.Conv2d(64, len(HEADS), 1))
        self.off = nn.Sequential(_cbr(C, 64), nn.Conv2d(64, 2, 1))
        self.emb = nn.Sequential(_cbr(C, 64), nn.Conv2d(64, EMB, 1))
        self.icon = IconNet()
        self.t_scale = nn.Parameter(torch.tensor(8.0))
        nn.init.constant_(self.heat[-1].bias, -2.19)  # prior 0.1

    def forward(self, board, icons):
        x = (board - _MEAN.to(board)) / _STD.to(board)
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        p = self.lat[3](c4)
        for lat, c in ((self.lat[2], c3), (self.lat[1], c2), (self.lat[0], c1)):
            p = F.interpolate(p, size=c.shape[-2:], mode="nearest") + lat(c)
        f = self.smooth(p)
        heat = torch.sigmoid(self.heat(f))
        off = self.off(f)
        e = F.normalize(self.emb(f), dim=1)  # (B, EMB, H, W)
        B = icons.shape[0]
        ic = (icons.reshape(B * 2, 3, icons.shape[-2], icons.shape[-1]) - _MEAN.to(board)) / _STD.to(board)
        ie = self.icon(ic).reshape(B, 2, -1)  # (B, 2, EMB)
        s0 = torch.einsum("bchw,bc->bhw", e, ie[:, 0])
        s1 = torch.einsum("bchw,bc->bhw", e, ie[:, 1])
        team = torch.sigmoid(self.t_scale * (s0 - s1)).unsqueeze(1)
        return heat, off, team


# -------------------------------------------------------------------------------- targets / loss
def build_targets(pieces, pockets, size: int = 512) -> dict:
    """numpy targets for one sample (CenterNet style)."""
    H = size // STRIDE
    heat = np.zeros((len(HEADS), H, H), np.float32)
    ind, off, team, team_m = [], [], [], []
    yy, xx = np.mgrid[0:H, 0:H].astype(np.float32)
    pts = [(float(x), float(y), int(c), int(t)) for x, y, c, t in pieces] + [(float(x), float(y), 3, -1) for x, y in pockets]
    for x, y, c, t in pts:
        gx, gy = (x + 0.5) / STRIDE - 0.5, (y + 0.5) / STRIDE - 0.5  # cell coordinates
        if not (0 <= gx < H and 0 <= gy < H):
            continue
        sig = {0: 1.2, 1: 1.2, 2: 1.5, 3: 2.0}[c]
        g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * sig * sig))
        ix, iy = int(round(gx)), int(round(gy))
        ix, iy = min(max(ix, 0), H - 1), min(max(iy, 0), H - 1)
        g[iy, ix] = 1.0
        heat[c] = np.maximum(heat[c], g)
        ind.append(iy * H + ix)
        off.append((gx - ix, gy - iy))
        team.append(1.0 if t == 0 else 0.0)
        team_m.append(1.0 if (c == 0 and t in (0, 1)) else 0.0)
    return {"heat": heat, "ind": np.array(ind, np.int64), "off": np.array(off, np.float32).reshape(-1, 2),
            "team": np.array(team, np.float32), "team_m": np.array(team_m, np.float32)}


def focal_loss(pred, gt):
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pl = torch.log(pred) * (1 - pred) ** 2 * pos
    nl = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pl.sum() + nl.sum()) / n


def loss_fn(out, tg) -> tuple[torch.Tensor, dict]:
    heat, off, team = out
    B, _, H, W = heat.shape
    lh = focal_loss(heat, tg["heat"])
    offf = off.reshape(B, 2, H * W)
    teamf = team.reshape(B, H * W)
    lo, lt, n_o, n_t = heat.new_zeros(()), heat.new_zeros(()), 0, 0
    for b in range(B):
        ind = tg["ind"][b]
        if len(ind) == 0:
            continue
        po = offf[b][:, ind].t()
        lo = lo + F.l1_loss(po, tg["off"][b], reduction="sum")
        n_o += len(ind)
        m = tg["team_m"][b] > 0
        if m.any():
            pt = teamf[b][ind[m]].clamp(1e-4, 1 - 1e-4)
            lt = lt + F.binary_cross_entropy(pt, tg["team"][b][m], reduction="sum")
            n_t += int(m.sum())
    lo = lo / max(1, n_o)
    lt = lt / max(1, n_t)
    total = lh + lo + 2.0 * lt
    return total, {"heat": float(lh), "off": float(lo), "team": float(lt)}


# -------------------------------------------------------------------------------- decoding
def decode(heat: np.ndarray, off: np.ndarray, team: np.ndarray, thr: float = 0.3, max_per: int = 40) -> list[dict]:
    """numpy (4,H,W),(2,H,W),(1,H,W) -> [{'x','y' (512 px), 'cls', 'score', 'p_ours'}]."""
    import cv2

    out = []
    for c in range(heat.shape[0]):
        h = heat[c]
        mx = cv2.dilate(h, np.ones((3, 3), np.uint8))
        ys, xs = np.where((h == mx) & (h >= thr))
        order = np.argsort(-h[ys, xs])[:max_per]
        for i in order:
            y, x = ys[i], xs[i]
            gx, gy = x + off[0, y, x], y + off[1, y, x]
            out.append({"x": (gx + 0.5) * STRIDE - 0.5, "y": (gy + 0.5) * STRIDE - 0.5, "cls": HEADS[c],
                        "score": float(h[y, x]), "p_ours": float(team[0, y, x])})
    return out

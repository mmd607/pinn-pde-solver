"""Network architectures: a plain tanh MLP, the modified MLP of Wang, Teng & Perdikaris (2021), random
Fourier feature embeddings (Tancik et al. 2020) and an exact periodic embedding."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """gamma(x) = [cos(2 pi B x), sin(2 pi B x)] with B ~ N(0, sigma^2); several sigmas give a multi-scale embedding."""

    def __init__(self, din, m=64, sigmas=(1.0,), seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        per = m // len(sigmas)
        B = torch.cat([torch.randn(din, per, generator=g) * s for s in sigmas], 1)
        self.register_buffer("B", B)
        self.out_dim = 2 * B.shape[1]

    def forward(self, x):
        z = 2 * math.pi * x @ self.B
        return torch.cat([torch.cos(z), torch.sin(z)], -1)


class PeriodicEmbedding(nn.Module):
    """Makes the network exactly periodic in one input: x -> [cos(k w x), sin(k w x)]_{k=1..K}; other inputs pass through."""

    def __init__(self, din, dim=0, period=2.0, K=4):
        super().__init__()
        self.dim, self.w, self.K = dim, 2 * math.pi / period, K
        self.out_dim = din - 1 + 2 * K

    def forward(self, x):
        p = x[:, self.dim:self.dim + 1]
        k = torch.arange(1, self.K + 1, device=x.device, dtype=x.dtype)
        rest = torch.cat([x[:, :self.dim], x[:, self.dim + 1:]], 1)
        return torch.cat([rest, torch.cos(k * self.w * p), torch.sin(k * self.w * p)], 1)


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class MLP(nn.Module):
    def __init__(self, din, dout=1, width=64, depth=4, embed=None):
        super().__init__()
        self.embed = embed
        d = embed.out_dim if embed is not None else din
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, dout))
        self.net = nn.Sequential(*layers)
        self.apply(_init)

    def forward(self, x):
        return self.net(self.embed(x) if self.embed is not None else x)


class ModifiedMLP(nn.Module):
    """H_{k+1} = (1 - Z_k) * U + Z_k * V with gates U, V computed from the input: multiplicative interactions
    that improve gradient flow in PINNs (Wang, Teng & Perdikaris 2021)."""

    def __init__(self, din, dout=1, width=64, depth=4, embed=None):
        super().__init__()
        self.embed = embed
        d = embed.out_dim if embed is not None else din
        self.U, self.V, self.inp = nn.Linear(d, width), nn.Linear(d, width), nn.Linear(d, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.out = nn.Linear(width, dout)
        self.apply(_init)

    def forward(self, x):
        x = self.embed(x) if self.embed is not None else x
        u, v = torch.tanh(self.U(x)), torch.tanh(self.V(x))
        h = torch.tanh(self.inp(x))
        h = (1 - h) * u + h * v
        for lin in self.hidden:
            z = torch.tanh(lin(h))
            h = (1 - z) * u + z * v
        return self.out(h)


def build(din, arch="mlp", width=64, depth=4, fourier=None, periodic=None, seed=0):
    """fourier: tuple of sigmas; periodic: (dim, period, K)."""
    torch.manual_seed(seed)
    embed = None
    if periodic is not None:
        embed = PeriodicEmbedding(din, *periodic)
    elif fourier is not None:
        embed = FourierFeatures(din, 128, fourier, seed)
    cls = ModifiedMLP if arch == "modified" else MLP
    return cls(din, 1, width, depth, embed)

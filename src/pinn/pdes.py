"""PDE problems: residuals through automatic differentiation, initial / boundary losses, and a reference grid."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from . import reference as R


@lru_cache(maxsize=None)
def _burgers_grid(nx, nt, nu):
    x, t = np.linspace(-1, 1, nx), np.linspace(0, 1, nt)
    return x, t, R.burgers_exact(x, t, nu)


@lru_cache(maxsize=None)
def _allen_cahn_grid():
    return R.allen_cahn_etdrk4()


def d(u, x):
    """du/dx for every input column, keeping the graph for higher derivatives and for the parameter gradient."""
    return torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]


class Problem:
    name = "problem"
    lo = hi = None
    time_dim = None          # index of t in the inputs, for causal training
    hard = False

    def __init__(self, device):
        self.device = device
        self._ref = None

    def u(self, model, x):
        return model(x)

    def uniform(self, n, gen):
        lo = torch.tensor(self.lo, device=self.device, dtype=torch.float32)
        hi = torch.tensor(self.hi, device=self.device, dtype=torch.float32)
        return lo + (hi - lo) * torch.rand(n, len(self.lo), generator=gen, device=self.device)

    def residual(self, model, x):
        raise NotImplementedError

    def constraint_losses(self, model) -> dict:
        return {}

    def reference(self):
        raise NotImplementedError

    @torch.no_grad()
    def rel_l2(self, model, batch=20_000):
        X, U = self.reference_tensors()
        pred = torch.cat([self.u(model, X[s:s + batch]) for s in range(0, len(X), batch)])[:, 0]
        return float(torch.linalg.norm(pred - U) / torch.linalg.norm(U))

    def reference_tensors(self):
        if self._ref is None:
            X, U = self.reference()
            self._ref = (torch.as_tensor(X, dtype=torch.float32, device=self.device),
                         torch.as_tensor(U, dtype=torch.float32, device=self.device))
        return self._ref

    def _t(self, a):
        return torch.as_tensor(np.asarray(a, np.float32), device=self.device)


class Burgers(Problem):
    """u_t + lam1 u u_x - lam2 u_xx = 0, x in [-1, 1], t in [0, 1]; lam1 = 1, lam2 = 0.01/pi."""
    name = "Burgers"
    lo, hi = (-1.0, 0.0), (1.0, 1.0)
    time_dim = 1

    def __init__(self, device, n_ic=256, n_bc=256, seed=0):
        super().__init__(device)
        self.nu = 0.01 / np.pi
        g = np.random.default_rng(seed)
        x0 = g.uniform(-1, 1, n_ic)
        self.ic = (self._t(np.stack([x0, np.zeros_like(x0)], 1)), self._t(-np.sin(np.pi * x0))[:, None])
        tb = g.uniform(0, 1, n_bc)
        xb = np.where(np.arange(n_bc) % 2 == 0, -1.0, 1.0)
        self.bc = self._t(np.stack([xb, tb], 1))

    def residual(self, model, x, lam1=1.0, lam2=None):
        x = x.requires_grad_(True)
        u = self.u(model, x)
        g = d(u, x)
        u_x, u_t = g[:, :1], g[:, 1:]
        u_xx = d(u_x, x)[:, :1]
        return u_t + lam1 * u * u_x - (self.nu if lam2 is None else lam2) * u_xx

    def constraint_losses(self, model):
        return {"ic": ((self.u(model, self.ic[0]) - self.ic[1]) ** 2).mean(), "bc": (self.u(model, self.bc) ** 2).mean()}

    def grid(self, nx=256, nt=101):
        return _burgers_grid(nx, nt, self.nu)

    def reference(self):
        x, t, U = self.grid()
        XX, TT = np.meshgrid(x, t)
        return np.stack([XX.ravel(), TT.ravel()], 1), U.ravel()


class AllenCahn(Problem):
    """u_t - 1e-4 u_xx + 5 u^3 - 5 u = 0, x in [-1, 1] periodic, t in [0, 1], u(x, 0) = x^2 cos(pi x)."""
    name = "Allen-Cahn"
    lo, hi = (-1.0, 0.0), (1.0, 1.0)
    time_dim = 1

    def __init__(self, device, n_ic=512, n_bc=256, periodic_hard=False, seed=0):
        super().__init__(device)
        self.periodic_hard = periodic_hard
        x0 = np.linspace(-1, 1, n_ic)
        self.ic = (self._t(np.stack([x0, np.zeros_like(x0)], 1)), self._t(x0 ** 2 * np.cos(np.pi * x0))[:, None])
        tb = np.random.default_rng(seed).uniform(0, 1, n_bc)
        self.bl = self._t(np.stack([-np.ones_like(tb), tb], 1))
        self.br = self._t(np.stack([np.ones_like(tb), tb], 1))

    def residual(self, model, x):
        x = x.requires_grad_(True)
        u = self.u(model, x)
        g = d(u, x)
        u_x, u_t = g[:, :1], g[:, 1:]
        u_xx = d(u_x, x)[:, :1]
        return u_t - 1e-4 * u_xx + 5 * u ** 3 - 5 * u

    def constraint_losses(self, model):
        out = {"ic": ((self.u(model, self.ic[0]) - self.ic[1]) ** 2).mean()}
        if not self.periodic_hard:
            l = self.bl.clone().requires_grad_(True)
            r = self.br.clone().requires_grad_(True)
            ul, ur = self.u(model, l), self.u(model, r)
            out["bc"] = ((ul - ur) ** 2).mean() + ((d(ul, l)[:, :1] - d(ur, r)[:, :1]) ** 2).mean()
        return out

    def grid(self):
        return _allen_cahn_grid()

    def reference(self):
        x, t, U = self.grid()
        XX, TT = np.meshgrid(x, t)
        return np.stack([XX.ravel(), TT.ravel()], 1), U.ravel()


class Helmholtz(Problem):
    """u_xx + u_yy + k^2 u = q on [-1, 1]^2, u = 0 on the boundary; exact u = sin(a1 pi x) sin(a2 pi y)."""
    name = "Helmholtz"
    lo, hi = (-1.0, -1.0), (1.0, 1.0)

    def __init__(self, device, a1=1.0, a2=4.0, k=1.0, n_bc=400, hard=False, seed=0):
        super().__init__(device)
        self.a1, self.a2, self.k, self.hard = a1, a2, k, hard
        g = np.random.default_rng(seed)
        s = g.uniform(-1, 1, n_bc)
        side = np.arange(n_bc) % 4
        xb = np.where(side == 0, -1, np.where(side == 1, 1, s))
        yb = np.where(side == 2, -1, np.where(side == 3, 1, s))
        self.bc = self._t(np.stack([xb, yb], 1))

    def u(self, model, x):
        out = model(x)
        if self.hard:  # exact Dirichlet condition by construction
            out = out * (1 - x[:, :1] ** 2) * (1 - x[:, 1:] ** 2)
        return out

    def residual(self, model, x):
        x = x.requires_grad_(True)
        u = self.u(model, x)
        g = d(u, x)
        u_xx = d(g[:, :1], x)[:, :1]
        u_yy = d(g[:, 1:], x)[:, 1:]
        a1, a2, k = self.a1 * np.pi, self.a2 * np.pi, self.k
        q = (-a1 ** 2 - a2 ** 2 + k ** 2) * torch.sin(a1 * x[:, :1]) * torch.sin(a2 * x[:, 1:])
        return u_xx + u_yy + k ** 2 * u - q

    def constraint_losses(self, model):
        return {} if self.hard else {"bc": (self.u(model, self.bc) ** 2).mean()}

    def reference(self, n=201):
        x = np.linspace(-1, 1, n)
        XX, YY = np.meshgrid(x, x)
        return np.stack([XX.ravel(), YY.ravel()], 1), R.helmholtz_exact(XX, YY, self.a1, self.a2).ravel()


class MultiScalePoisson(Problem):
    """-u'' = f on [0, 1], u(0) = u(1) = 0, u = sin(2 pi x) + 0.1 sin(50 pi x): a low and a high frequency."""
    name = "Poisson (multi-scale)"
    lo, hi = (0.0,), (1.0,)

    def __init__(self, device):
        super().__init__(device)
        self.bc = self._t([[0.0], [1.0]])

    def residual(self, model, x):
        x = x.requires_grad_(True)
        u = self.u(model, x)
        u_xx = d(d(u, x), x)
        f = (2 * np.pi) ** 2 * torch.sin(2 * np.pi * x) + 0.1 * (50 * np.pi) ** 2 * torch.sin(50 * np.pi * x)
        return (u_xx + f) / 1000.0   # rescaled so the residual is O(1)

    def constraint_losses(self, model):
        return {"bc": (self.u(model, self.bc) ** 2).mean()}

    def reference(self, n=2001):
        x = np.linspace(0, 1, n)
        return x[:, None], R.multiscale_exact(x)

import numpy as np
import pytest
import torch

from pinn import nets, pdes, reference as R
from pinn.train import Sampler, fit, losses

DEV = torch.device("cpu")


class Exact(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return self.f(x) + 0 * self.dummy


def test_burgers_reference_initial_condition_and_symmetry():
    x = np.linspace(-1, 1, 101)
    U = R.burgers_exact(x, [0.0, 1e-4, 0.5])
    assert np.allclose(U[0], -np.sin(np.pi * x))
    assert np.allclose(U[1], -np.sin(np.pi * x), atol=1e-3)
    assert np.allclose(U[2], -U[2][::-1], atol=1e-10)          # odd in x
    assert abs(U[2][0]) < 1e-8 and abs(U[2][-1]) < 1e-8       # boundary condition


def test_burgers_reference_satisfies_the_pde_away_from_the_shock():
    nu = 0.01 / np.pi
    xs = np.linspace(-0.9, -0.3, 121)
    dt = 1e-4
    V = R.burgers_exact(xs, [0.3 - dt, 0.3, 0.3 + dt])
    dx = xs[1] - xs[0]
    ut = (V[2] - V[0]) / (2 * dt)
    u = V[1]
    ux = np.gradient(u, dx)
    uxx = np.gradient(ux, dx)
    r = ut + u * ux - nu * uxx
    assert np.abs(r[3:-3]).max() < 1e-2 * np.abs(ut).max()


def test_allen_cahn_reference_converges_in_time_step():
    _, _, A = R.allen_cahn_etdrk4(n=128, dt=1e-4, t_end=0.2, n_out=5)
    _, _, B = R.allen_cahn_etdrk4(n=128, dt=5e-5, t_end=0.2, n_out=5)
    assert np.abs(A - B).max() < 1e-7
    assert np.abs(A).max() <= 1.0 + 1e-6


def test_exact_solutions_have_zero_residual():
    h = pdes.Helmholtz(DEV)
    m = Exact(lambda x: torch.sin(np.pi * x[:, :1]) * torch.sin(4 * np.pi * x[:, 1:]))
    x = h.uniform(500, torch.Generator().manual_seed(0))
    assert h.residual(m, x).abs().max() < 1e-2
    assert h.constraint_losses(m)["bc"] < 1e-10
    assert h.rel_l2(m) < 1e-6
    p = pdes.MultiScalePoisson(DEV)
    mp = Exact(lambda x: torch.sin(2 * np.pi * x) + 0.1 * torch.sin(50 * np.pi * x))
    xp = p.uniform(500, torch.Generator().manual_seed(0))
    assert p.residual(mp, xp).abs().max() < 1e-2


def test_hard_boundary_and_exact_periodicity():
    h = pdes.Helmholtz(DEV, hard=True)
    m = nets.build(2, seed=0)
    assert h.u(m, h.bc).abs().max() < 1e-6
    pm = nets.build(2, arch="modified", periodic=(0, 2.0, 4), seed=0)
    t = torch.rand(50, 1)
    left, right = torch.cat([-torch.ones_like(t), t], 1), torch.cat([torch.ones_like(t), t], 1)
    with torch.no_grad():
        assert torch.allclose(pm(left), pm(right), atol=1e-5)


def test_fourier_features_shape_and_scale():
    ff = nets.FourierFeatures(2, m=64, sigmas=(1.0, 10.0))
    assert ff(torch.rand(7, 2)).shape == (7, 128) and ff.out_dim == 128
    assert ff.B[:, 32:].std() > 5 * ff.B[:, :32].std()


def test_causal_weights_are_non_increasing_in_time():
    p = pdes.AllenCahn(DEV, periodic_hard=True)
    m = nets.build(2, arch="modified", periodic=(0, 2.0, 4), seed=0)
    s = Sampler(p, 32 * 16, "resample", causal_chunks=32)
    pts = s(0, m)
    t = pts[:, 1].reshape(32, 16)
    assert torch.all(t.max(1).values[:-1] <= t.min(1).values[1:] + 1e-6)   # chunks ordered in time
    L, info = losses(p, m, pts, causal_eps=0.01, M=32)
    assert 0 < info["causal_min_weight"] <= 1 and torch.isfinite(L["res"])


def test_rad_sampler_concentrates_on_large_residuals():
    p = pdes.Burgers(DEV)
    m = Exact(lambda x: -torch.sin(np.pi * x[:, :1]) * torch.exp(-5 * x[:, 1:]))
    s = Sampler(p, 500, "rad", rad_pool=5000, rad_k=2.0, rad_c=0.0)
    pts = s(0, m)
    assert pts.shape == (500, 2)
    r_sel = p.residual(m, pts.clone()).detach().abs().mean()
    r_all = p.residual(m, p.uniform(5000, torch.Generator().manual_seed(1))).detach().abs().mean()
    assert r_sel > 1.2 * r_all


def test_short_fit_reduces_error_and_lbfgs_runs():
    p = pdes.Helmholtz(DEV, a2=1.0, hard=True)
    m = nets.build(2, width=32, depth=3, seed=0)
    e0 = p.rel_l2(m)
    r = fit(p, m, iters=300, n_col=512, lr=3e-3, lbfgs_iters=30, log_every=100, log=None)
    assert r["rel_l2"] < 0.3 * e0
    assert r["hist"][-1]["phase"] == "lbfgs"


def test_gradnorm_weights_update():
    p = pdes.Burgers(DEV)
    m = nets.build(2, width=16, depth=2, seed=0)
    r = fit(p, m, iters=101, n_col=256, weighting="gradnorm", log_every=100, log=None)
    assert set(r["weights"]) == {"res", "ic", "bc"}
    assert any(abs(v - 1.0) > 1e-3 for v in r["weights"].values())

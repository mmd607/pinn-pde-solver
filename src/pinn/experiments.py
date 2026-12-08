"""The benchmark behind the README: four forward problems and one inverse problem, every configuration scored
by relative L2 error against an independent reference solution."""
from __future__ import annotations

import time

import numpy as np
import torch

from . import nets, pdes
from .train import fit, inverse_burgers


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_grid(problem, model, X):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=problem.device)
    return torch.cat([problem.u(model, Xt[s:s + 20_000]) for s in range(0, len(Xt), 20_000)])[:, 0].cpu().numpy()


def _summ(runs):
    e = np.array([r["rel_l2"] for r in runs])
    return dict(rel_l2_mean=float(e.mean()), rel_l2_sd=float(e.std()), rel_l2_min=float(e.min()),
                seconds_mean=float(np.mean([r["seconds"] for r in runs])), runs=runs)


def run_config(make_problem, build_kw, fit_kw, seeds, log, label):
    runs, best = [], None
    for sd in seeds:
        p = make_problem()
        m = nets.build(len(p.lo), seed=sd, **build_kw)
        r = fit(p, m, seed=sd, log=log, label=f"{label} s{sd}", **fit_kw)
        runs.append(r)
        if best is None or r["rel_l2"] < best[0]:
            best = (r["rel_l2"], p, m)
    s = _summ(runs)
    log(f"  {label:42s} rel L2 {s['rel_l2_mean']:.2e} +- {s['rel_l2_sd']:.1e} (best {s['rel_l2_min']:.2e})  {s['seconds_mean']:.0f}s/run")
    return s, best


def run(quick=False, device=None, log=print, only=None):
    dev = device or device_default()
    q = quick
    seeds = (0,) if q else (0, 1, 2)
    it = (lambda n: 200) if q else (lambda n: n)
    lb = (lambda n: 20) if q else (lambda n: n)
    ncol = 1024 if q else 8192
    res = dict(config=dict(device=str(dev), seeds=list(seeds), n_col=ncol), seconds={})
    fields = {}
    stages = only or ["burgers", "helmholtz", "multiscale", "allen_cahn", "inverse"]
    le = 50 if q else 1000

    if "burgers" in stages:
        t0 = time.time()
        log("== Burgers (nu = 0.01/pi): shock formation")
        P = lambda: pdes.Burgers(dev)
        cfgs = [("Adam", {}, dict(iters=it(20_000))),
                ("Adam -> L-BFGS", {}, dict(iters=it(20_000), lbfgs_iters=lb(5000))),
                ("RAD sampling, Adam -> L-BFGS", {}, dict(iters=it(20_000), lbfgs_iters=lb(5000), sampling="rad",
                                                          )),]
        out, best_all = [], None
        for name, bk, fk in cfgs:
            s, best = run_config(P, bk, dict(n_col=ncol, log_every=le, **fk), seeds, log, f"Burgers | {name}")
            out.append(dict(method=name, **s))
            if best_all is None or best[0] < best_all[0]:
                best_all = best
        p, m = best_all[1], best_all[2]
        x, t, U = p.grid()
        XX, TT = np.meshgrid(x, t)
        fields.update(burgers_x=x, burgers_t=t, burgers_ref=U,
                      burgers_pred=predict_grid(p, m, np.stack([XX.ravel(), TT.ravel()], 1)).reshape(U.shape))
        res["burgers"] = out
        res["seconds"]["burgers"] = time.time() - t0

    if "helmholtz" in stages:
        t0 = time.time()
        log("== Helmholtz (a1 = 1, a2 = 4): stiff gradient imbalance")
        cfgs = [("vanilla PINN", lambda: pdes.Helmholtz(dev), {}, {}),
                ("gradient-norm loss balancing", lambda: pdes.Helmholtz(dev), {}, dict(weighting="gradnorm")),
                ("hard boundary condition", lambda: pdes.Helmholtz(dev, hard=True), {}, {}),
                ("modified MLP + gradient-norm balancing", lambda: pdes.Helmholtz(dev), dict(arch="modified"), dict(weighting="gradnorm"))]
        out = []
        for name, P, bk, fk in cfgs:
            s, best = run_config(P, bk, dict(iters=it(20_000), n_col=ncol, log_every=le * 2, **fk), seeds, log, f"Helmholtz | {name}")
            out.append(dict(method=name, **s))
        res["helmholtz"] = out
        res["seconds"]["helmholtz"] = time.time() - t0

    if "multiscale" in stages:
        t0 = time.time()
        log("== Multi-scale Poisson: spectral bias and Fourier features")
        P = lambda: pdes.MultiScalePoisson(dev)
        cfgs = [("tanh MLP", {}), ("Fourier features sigma=1", dict(fourier=(1.0,))),
                ("Fourier features sigma=10", dict(fourier=(10.0,))), ("Fourier features sigma=1,10", dict(fourier=(1.0, 10.0)))]
        out = []
        x = np.linspace(0, 1, 2001)
        for name, bk in cfgs:
            s, best = run_config(P, bk, dict(iters=it(10_000), n_col=2048 if not q else 512, log_every=le), seeds, log, f"Poisson | {name}")
            out.append(dict(method=name, **s))
            fields[f"ms_pred_{len(out) - 1}"] = predict_grid(best[1], best[2], x[:, None])
        fields["ms_x"] = x
        res["multiscale"] = out
        res["seconds"]["multiscale"] = time.time() - t0

    if "allen_cahn" in stages:
        t0 = time.time()
        log("== Allen-Cahn: sharp interfaces in time; causality")
        cfgs = [("tanh MLP, soft periodic BC", lambda: pdes.AllenCahn(dev), {}, {}),
                ("modified MLP + exact periodicity", lambda: pdes.AllenCahn(dev, periodic_hard=True),
                 dict(arch="modified", periodic=(0, 2.0, 4)), {}),
                ("+ causal training", lambda: pdes.AllenCahn(dev, periodic_hard=True),
                 dict(arch="modified", periodic=(0, 2.0, 4)), dict(causal_eps=(1.0, 10.0, 100.0)))]
        out = []
        for k, (name, P, bk, fk) in enumerate(cfgs):
            s, best = run_config(P, bk, dict(iters=it(40_000), n_col=ncol, log_every=le * 2, **fk), seeds[:1], log, f"Allen-Cahn | {name}")
            out.append(dict(method=name, **s))
            p, m = best[1], best[2]
            x, t, U = p.grid()
            XX, TT = np.meshgrid(x, t)
            fields[f"ac_pred_{k}"] = predict_grid(p, m, np.stack([XX.ravel(), TT.ravel()], 1)).reshape(U.shape)
        fields.update(ac_x=x, ac_t=t, ac_ref=U)
        res["allen_cahn"] = out
        res["seconds"]["allen_cahn"] = time.time() - t0

    if "inverse" in stages:
        t0 = time.time()
        log("== Inverse Burgers: identify lam1 and lam2 from 2,000 scattered observations")
        out = []
        for noise in (0.0, 0.01, 0.05):
            for sd in seeds:
                p = pdes.Burgers(dev)
                r = inverse_burgers(p, nets.build(2, seed=sd), noise=noise, iters=it(20_000), lbfgs_iters=lb(5000), seed=sd, log=log)
                r["seed"] = sd
                out.append(r)
        res["inverse"] = out
        res["seconds"]["inverse"] = time.time() - t0

    res["total_seconds"] = sum(res["seconds"].values())
    return res, fields

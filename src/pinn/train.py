"""The PINN trainer.

* collocation sampling: fixed, resampled every step, or residual-based adaptive (RAD, Wu et al. 2023)
* loss balancing by gradient norms (Wang, Teng & Perdikaris 2021; Wang et al. 2023)
* causal training: residual chunks in time weighted by exp(-eps * accumulated earlier residual) (Wang et al. 2022)
* Adam with exponential decay, optionally followed by L-BFGS
"""
from __future__ import annotations

import time

import numpy as np
import torch


def _grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((x ** 2).sum() for x in g if x is not None))


class Sampler:
    def __init__(self, problem, n, mode="resample", seed=0, rad_every=1000, rad_pool=50_000, rad_k=1.0, rad_c=1.0,
                 causal_chunks=None):
        self.p, self.n, self.mode = problem, n, mode
        self.gen = torch.Generator(device=problem.device).manual_seed(seed)
        self.rad_every, self.pool, self.k, self.c = rad_every, rad_pool, rad_k, rad_c
        self.M = causal_chunks
        self.fixed = self._uniform()

    def _uniform(self):
        if self.M:  # rows ordered by time chunk, n // M points per chunk
            per = self.n // self.M
            x = self.p.uniform(self.M * per, self.gen)
            td = self.p.time_dim
            lo, hi = self.p.lo[td], self.p.hi[td]
            u = torch.rand(self.M, per, generator=self.gen, device=self.p.device)
            t = (torch.arange(self.M, device=self.p.device)[:, None] + u) / self.M
            x[:, td] = (lo + (hi - lo) * t).reshape(-1)
            return x
        return self.p.uniform(self.n, self.gen)

    def __call__(self, it, model):
        if self.mode == "fixed":
            return self.fixed.detach().clone()
        if self.mode == "rad":
            if it % self.rad_every == 0:
                pool = self.p.uniform(self.pool, self.gen)
                r = torch.cat([self.p.residual(model, pool[s:s + 10_000].clone()).detach().abs()[:, 0]
                               for s in range(0, self.pool, 10_000)])
                w = r ** self.k / (r ** self.k).mean() + self.c
                idx = torch.multinomial(w, self.n, replacement=False, generator=self.gen)
                self.fixed = pool[idx].detach()
            return self.fixed.detach().clone()
        return self._uniform()


def losses(problem, model, pts, causal_eps=None, M=None):
    r = problem.residual(model, pts)
    out = {}
    info = {}
    if causal_eps is not None:
        lr = (r ** 2).reshape(M, -1).mean(1)
        with torch.no_grad():
            w = torch.exp(-causal_eps * torch.cat([torch.zeros(1, device=lr.device), torch.cumsum(lr, 0)[:-1]]))
        out["res"] = (w * lr).mean()
        info["causal_min_weight"] = float(w.min())
    else:
        out["res"] = (r ** 2).mean()
    out.update(problem.constraint_losses(model))
    return out, info


def fit(problem, model, iters=20_000, lr=1e-3, decay=0.9, decay_every=2000, n_col=8192, sampling="resample",
        weighting="none", weight_every=100, causal_eps=None, causal_chunks=32, lbfgs_iters=0, log_every=1000,
        seed=0, log=print, label=""):
    model = model.to(problem.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, decay ** (1 / decay_every))
    M = causal_chunks if causal_eps is not None else None
    # causal_eps may be a schedule: move to the next (larger) value once every chunk's weight exceeds 0.99
    eps_list = list(causal_eps) if isinstance(causal_eps, (list, tuple)) else [causal_eps]
    eps_i = 0
    sampler = Sampler(problem, n_col, sampling, seed=seed, causal_chunks=M)
    lam = None
    hist = []
    t0 = time.time()
    for it in range(iters + 1):
        pts = sampler(it, model)
        L, info = losses(problem, model, pts, eps_list[eps_i], M)
        if info and info["causal_min_weight"] > 0.99 and eps_i < len(eps_list) - 1:
            eps_i += 1
        if lam is None:
            lam = {k: 1.0 for k in L}
        if weighting == "gradnorm" and it % weight_every == 0:
            norms = {k: float(_grad_norm(v, params)) for k, v in L.items()}
            tot = sum(norms.values())
            for k in L:
                lam[k] = 0.9 * lam[k] + 0.1 * tot / max(norms[k], 1e-12)
        total = sum(lam[k] * v for k, v in L.items())
        if it % log_every == 0 or it == iters:
            err = problem.rel_l2(model)
            row = dict(iter=it, rel_l2=err, loss=float(total.detach()), seconds=time.time() - t0,
                       **{f"L_{k}": float(v) for k, v in L.items()}, **{f"w_{k}": v for k, v in lam.items()}, **info)
            hist.append(row)
            if log:
                extra = f"  eps {eps_list[eps_i]:g}  min causal w {info['causal_min_weight']:.2e}" if info else ""
                log(f"    {label} it {it:6d}  loss {float(total.detach()):.3e}  rel L2 {err:.3e}{extra}")
        if it == iters:
            break
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        sched.step()
    if lbfgs_iters:
        pts = sampler(iters, model).detach()
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, max_eval=int(lbfgs_iters * 1.25), history_size=50,
                               tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            L, _ = losses(problem, model, pts.clone(), eps_list[eps_i], M)
            tot = sum(lam[k] * v for k, v in L.items())
            tot.backward()
            return tot

        lb.step(closure)
        L, info = losses(problem, model, pts.clone(), eps_list[eps_i], M)
        total = sum(lam[k] * v for k, v in L.items())
        err = problem.rel_l2(model)
        hist.append(dict(iter=iters + lbfgs_iters, rel_l2=err, loss=float(total.detach()), seconds=time.time() - t0, phase="lbfgs"))
        if log:
            log(f"    {label} L-BFGS {lbfgs_iters} its  loss {float(total.detach()):.3e}  rel L2 {err:.3e}")
    return dict(rel_l2=hist[-1]["rel_l2"], seconds=time.time() - t0, hist=hist, weights=lam)


def inverse_burgers(problem, model, n_data=2000, noise=0.0, iters=10_000, lbfgs_iters=5000, lr=1e-3, seed=0, log=print):
    """Recover lam1 (advection) and lam2 (viscosity) of Burgers' equation from scattered noisy observations
    (Raissi, Perdikaris & Karniadakis 2019). The residual is enforced at the observation points."""
    dev = problem.device
    X, U = problem.reference_tensors()
    g = np.random.default_rng(seed)
    idx = torch.as_tensor(g.choice(len(X), n_data, replace=False), device=dev)
    x, u = X[idx], U[idx][:, None]
    u_obs = u + noise * float(u.std()) * torch.as_tensor(g.standard_normal(u.shape), dtype=torch.float32, device=dev)
    lam1 = torch.nn.Parameter(torch.zeros((), device=dev))
    log_lam2 = torch.nn.Parameter(torch.tensor(-6.0, device=dev))
    model = model.to(dev)
    params = list(model.parameters()) + [lam1, log_lam2]

    def objective():
        r = problem.residual(model, x.clone(), lam1=lam1, lam2=torch.exp(log_lam2))
        return ((model(x) - u_obs) ** 2).mean() + (r ** 2).mean()

    t0 = time.time()
    opt = torch.optim.Adam(params, lr=lr)
    for it in range(iters):
        loss = objective()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (it + 1) % max(1, iters // 4) == 0:
            log(f"    inverse noise {noise:.0%} it {it + 1}  loss {float(loss):.3e}  lam1 {float(lam1):.4f}  lam2 {float(torch.exp(log_lam2)):.5f}")
    if lbfgs_iters:
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, history_size=50, tolerance_grad=1e-9,
                               tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            l = objective()
            l.backward()
            return l

        lb.step(closure)
    l1, l2 = float(lam1), float(torch.exp(log_lam2))
    nu = problem.nu
    out = dict(noise=noise, n_data=n_data, lam1=l1, lam2=l2, err_lam1=abs(l1 - 1.0), err_lam2=abs(l2 - nu) / nu,
               rel_l2=problem.rel_l2(model), seconds=time.time() - t0)
    if log:
        log(f"  inverse noise {noise:.0%}: lam1 {l1:.5f} (error {out['err_lam1']:.2%})  lam2 {l2:.6f} vs {nu:.6f} "
            f"(error {out['err_lam2']:.2%})  solution rel L2 {out['rel_l2']:.2e}")
    return out

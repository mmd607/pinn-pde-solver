"""pinn: physics-informed neural networks from scratch, scored against independent reference solvers.

    python -m pinn benchmark [--quick] [--out docs] [--only burgers helmholtz multiscale allen_cahn inverse]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import run  # noqa: E402

STAGES = ["burgers", "helmholtz", "multiscale", "allen_cahn", "inverse"]


def plot(res, F, path):
    fig, axes = plt.subplots(2, 4, figsize=(22, 9.5))
    x, t, U, Pb = F["burgers_x"], F["burgers_t"], F["burgers_ref"], F["burgers_pred"]
    ext = [t[0], t[-1], x[0], x[-1]]
    ax = axes[0, 0]
    im = ax.imshow(U.T, aspect="auto", origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax)
    ax.set(xlabel="t", ylabel="x", title="(a) Burgers: Cole-Hopf reference u(t, x)")
    ax = axes[0, 1]
    im = ax.imshow(np.abs(Pb - U).T, aspect="auto", origin="lower", extent=ext, cmap="magma")
    fig.colorbar(im, ax=ax)
    best = min(res["burgers"], key=lambda r: r["rel_l2_min"])
    ax.set(xlabel="t", ylabel="x", title=f"(b) |PINN - reference|, best run ({best['method']}, rel L2 {best['rel_l2_min']:.1e})")
    ax = axes[0, 2]
    for ti, c in ((0.25, "#2563eb"), (0.5, "#16a34a"), (0.75, "#dc2626")):
        k = int(np.argmin(np.abs(t - ti)))
        ax.plot(x, U[k], color=c, lw=2, alpha=0.5, label=f"reference t={ti}")
        ax.plot(x, Pb[k], "--", color=c, lw=1.2, label=f"PINN t={ti}")
    ax.set(xlabel="x", ylabel="u", title="(c) Burgers slices: the shock at x = 0")
    ax.legend(fontsize=7)

    ax = axes[0, 3]
    groups = [("Burgers", res["burgers"]), ("Helmholtz", res["helmholtz"]), ("Poisson", res["multiscale"]), ("Allen-Cahn", res["allen_cahn"])]
    labels, vals, errs, cols = [], [], [], []
    palette = ["#2563eb", "#16a34a", "#dc2626", "#7c3aed"]
    for gi, (g, rows) in enumerate(groups):
        for r in rows:
            labels.append(f"{g}: {r['method']}")
            vals.append(r["rel_l2_mean"])
            errs.append(r["rel_l2_sd"])
            cols.append(palette[gi])
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, xerr=errs, color=cols, alpha=0.85)
    ax.set_yticks(y, labels, fontsize=6.5)
    ax.set(xscale="log", xlabel="relative L2 error (mean +- sd over seeds)", title="(d) Every configuration")

    ax = axes[1, 0]
    xs = F["ms_x"]
    sel = (xs > 0.2) & (xs < 0.45)
    from .reference import multiscale_exact
    ax.plot(xs[sel], multiscale_exact(xs)[sel], color="black", lw=2.5, alpha=0.4, label="exact")
    for k, r in enumerate(res["multiscale"]):
        ax.plot(xs[sel], F[f"ms_pred_{k}"][sel], lw=1, label=f"{r['method']} ({r['rel_l2_min']:.1e})")
    ax.set(xlabel="x (zoom)", ylabel="u", title="(e) Spectral bias: sin(2 pi x) + 0.1 sin(50 pi x)")
    ax.legend(fontsize=6.5)

    ax = axes[1, 1]
    xa, ta, Ua = F["ac_x"], F["ac_t"], F["ac_ref"]
    ax.plot(xa, Ua[-1], color="black", lw=2.5, alpha=0.4, label="ETDRK4 reference, t = 1")
    for k, r in enumerate(res["allen_cahn"]):
        ax.plot(xa, F[f"ac_pred_{k}"][-1], lw=1.1, label=f"{r['method']} ({r['rel_l2_mean']:.1e})")
    ax.set(xlabel="x", ylabel="u(1, x)", title="(f) Allen-Cahn at the final time")
    ax.legend(fontsize=6.5)

    ax = axes[1, 2]
    for r in res["allen_cahn"]:
        h = r["runs"][0]["hist"]
        ax.plot([e["iter"] for e in h], [e["rel_l2"] for e in h], label=r["method"])
    for r in res["burgers"]:
        h = r["runs"][0]["hist"]
        ax.plot([e["iter"] for e in h], [e["rel_l2"] for e in h], ":", label=f"Burgers: {r['method']}")
    ax.set(yscale="log", xlabel="iteration", ylabel="relative L2 error", title="(g) Error during training")
    ax.legend(fontsize=6.5)

    ax = axes[1, 3]
    inv = res["inverse"]
    noises = sorted({r["noise"] for r in inv})
    for key, lab, c in (("err_lam1", "lam1 (advection) abs. error", "#2563eb"), ("err_lam2", "lam2 (viscosity) rel. error", "#dc2626")):
        m = [np.mean([r[key] for r in inv if r["noise"] == n]) for n in noises]
        s = [np.std([r[key] for r in inv if r["noise"] == n]) for n in noises]
        ax.errorbar([100 * n for n in noises], [100 * v for v in m], yerr=[100 * v for v in s], fmt="o-", color=c, label=lab, capsize=3)
    ax.set(xlabel="observation noise (% of std of u)", ylabel="parameter error (%)", title="(h) Inverse problem: identifying the PDE")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="pinn")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    a = p.parse_args(argv)
    res, fields = run(quick=a.quick, only=a.only)
    os.makedirs(a.out, exist_ok=True)
    jpath, fpath = os.path.join(a.out, "results.json"), os.path.join(a.out, "fields.npz")
    if a.only and os.path.exists(jpath):
        with open(jpath) as f:
            old = json.load(f)
        secs = old.get("seconds", {})
        secs.update(res["seconds"])
        old.update(res)
        old["seconds"] = secs
        old["total_seconds"] = sum(secs.values())
        res = old
        if os.path.exists(fpath):
            prev = dict(np.load(fpath))
            prev.update(fields)
            fields = prev
    with open(jpath, "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(fpath, **{k: np.asarray(v, np.float32) for k, v in fields.items()})
    if all(s in res for s in STAGES):
        plot(res, fields, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()

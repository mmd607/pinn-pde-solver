"""Reference solutions, computed independently of any network, to score the PINNs against.

* Burgers: exact solution through the Cole-Hopf transform, evaluated by log-sum-exp quadrature
* Allen-Cahn: ETDRK4 exponential time differencing on a Fourier grid (Cox & Matthews 2002; Kassam & Trefethen 2005)
* Helmholtz and the multi-scale Poisson problem: closed form
"""
from __future__ import annotations

import numpy as np


def burgers_exact(x, t, nu=0.01 / np.pi, n_quad=8001):
    """u_t + u u_x = nu u_xx on [-1, 1], u(x, 0) = -sin(pi x), u(+-1, t) = 0.

    Cole-Hopf: u = -int sin(pi(x - e)) f(x - e) G(e) de / int f(x - e) G(e) de,
    f(y) = exp(-cos(pi y) / (2 pi nu)), G(e) = exp(-e^2 / (4 nu t)). Weights are handled in log space
    because f spans e^(+-50) for the classic nu = 0.01/pi."""
    x = np.asarray(x, np.float64)
    out = np.empty((len(t), len(x)))
    for i, ti in enumerate(t):
        if ti <= 0:
            out[i] = -np.sin(np.pi * x)
            continue
        w = 12 * np.sqrt(4 * nu * ti)
        eta = np.linspace(-w, w, n_quad)
        y = x[:, None] - eta[None, :]
        logw = -np.cos(np.pi * y) / (2 * np.pi * nu) - eta[None, :] ** 2 / (4 * nu * ti)
        logw -= logw.max(1, keepdims=True)
        wts = np.exp(logw)
        out[i] = -(np.sin(np.pi * y) * wts).sum(1) / wts.sum(1)
    return out


def allen_cahn_etdrk4(n=512, dt=1e-5, t_end=1.0, n_out=201, eps=1e-4, a=5.0, m_contour=32):
    """u_t = eps u_xx + a u - a u^3 on [-1, 1), periodic, u(x, 0) = x^2 cos(pi x).

    Returns (x, t, U) with U of shape (n_out, n)."""
    x = -1 + 2 * np.arange(n) / n
    u = x ** 2 * np.cos(np.pi * x)
    v = np.fft.fft(u)
    k = np.pi * np.fft.fftfreq(n, d=1.0 / n)          # wavenumbers for a period of 2
    L = -eps * k ** 2 + a
    h = dt
    E, E2 = np.exp(h * L), np.exp(h * L / 2)
    r = np.exp(1j * np.pi * (np.arange(1, m_contour + 1) - 0.5) / m_contour)
    LR = h * L[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, 1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, 1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, 1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, 1))

    def nl(vv):
        return np.fft.fft(-a * np.real(np.fft.ifft(vv)) ** 3)

    steps = int(round(t_end / dt))
    every = steps // (n_out - 1)
    t_out, U = [0.0], [u.copy()]
    for s in range(1, steps + 1):
        Nv = nl(v)
        aa = E2 * v + Q * Nv
        Na = nl(aa)
        bb = E2 * v + Q * Na
        Nb = nl(bb)
        cc = E2 * aa + Q * (2 * Nb - Nv)
        Nc = nl(cc)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if s % every == 0:
            t_out.append(s * dt)
            U.append(np.real(np.fft.ifft(v)))
    return x, np.array(t_out), np.array(U)


def helmholtz_exact(x, y, a1=1.0, a2=4.0):
    return np.sin(a1 * np.pi * x) * np.sin(a2 * np.pi * y)


def multiscale_exact(x):
    return np.sin(2 * np.pi * x) + 0.1 * np.sin(50 * np.pi * x)

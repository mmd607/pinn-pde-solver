# pinn-pde-solver: physics-informed neural networks, scored against independent reference solutions

A physics-informed neural network (PINN) solves a partial differential equation by training a network u_θ(x, t) to make the PDE residual zero at random collocation points, with automatic differentiation supplying the derivatives. The idea is simple, and the method has well-documented failure modes: **shocks, stiff loss imbalance, spectral bias, and violations of causality in time**. Many remedies have been proposed for each.

This repository implements the PINN and the main remedies from scratch in PyTorch. It measures each remedy on a PDE chosen to expose one failure mode, and scores every run by **relative L2 error against a reference solution computed independently of any network**. It also solves an **inverse problem**: recovering the coefficients of an unknown PDE from noisy data.

| Problem | What makes it hard | Reference solution |
|---|---|---|
| **Burgers**, ν = 0.01/π | a shock forms at x = 0 | exact Cole-Hopf solution, log-sum-exp quadrature (converged to 3e-16) |
| **Helmholtz** on [−1, 1]², a₁ = 1, a₂ = 4 | the residual and boundary losses differ by orders of magnitude | closed form sin(a₁πx) sin(a₂πy) |
| **Multi-scale Poisson** on [0, 1] | u = sin(2πx) + 0.1 sin(50πx): a low and a high frequency | closed form |
| **Allen-Cahn**, periodic | sharp interfaces that form over time; training must respect causality | ETDRK4 spectral solver (time-step converged to 5e-11) |
| **Inverse Burgers** | identify λ₁ (advection) and λ₂ (viscosity) from 2,000 noisy observations | the true coefficients |

| Remedy | Implementation |
|---|---|
| **Optimiser** | Adam (exponential decay), optionally followed by **L-BFGS** |
| **Sampling** | collocation points resampled every step, or **residual-based adaptive sampling (RAD)** (Wu et al. 2023) |
| **Loss balancing** | weights set from **gradient norms** of each loss term (Wang, Teng & Perdikaris 2021) |
| **Architecture** | tanh MLP (4 × 64), the **modified MLP** with gated encoders (Wang et al. 2021), **random Fourier features** (Tancik et al. 2020), an **exact periodic embedding** |
| **Constraints** | **hard boundary conditions** built into the network output |
| **Causality** | residual chunks in time weighted by exp(−ε · earlier residual), with an ε schedule (Wang, Sankaran & Perdikaris 2022) |

All forward problems use 8,192 collocation points per step (2,048 for the 1-D Poisson problem) and Adam at learning rate 1e-3 decaying ×0.9 every 2,000 steps. Each configuration runs with 3 seeds, except Allen-Cahn (1 seed, 40,000 iterations, because of cost). The full benchmark takes 2.8 hours on an RTX 4050 laptop GPU.

![Benchmark](docs/benchmark.png)

## 1. Burgers: L-BFGS finishes what Adam starts

20,000 Adam iterations, then optionally 5,000 L-BFGS iterations:

| Configuration | Relative L2 (mean ± sd, 3 seeds) | Best | Time / run |
|---|---|---|---|
| Adam | 1.14e-2 ± 4.1e-3 | 7.1e-3 | 182 s |
| **Adam → L-BFGS** | **6.98e-4 ± 9.6e-5** | 6.2e-4 | 231 s |
| RAD sampling, Adam → L-BFGS | 2.06e-3 ± 1.0e-3 | 7.5e-4 | 233 s |

- **L-BFGS cuts the error 16× for 27% more time.** Adam's error plateaus and oscillates around 1e-2 (panel g). L-BFGS, a quasi-Newton method, converges quickly once the network is in the right basin. The remaining error sits on the shock itself (panel b).
- **Adaptive sampling did not help here.** RAD moves collocation points towards large residuals, i.e. the shock. It is 3× worse on average than uniform resampling and more variable across seeds (its best seed nearly matches). One likely reason: with 8,192 fresh uniform points every step, the shock region is already sampled densely enough, and concentrating points there under-samples the smooth regions. RAD is usually reported to help with far fewer points.

## 2. Helmholtz: the loss imbalance is the problem

20,000 Adam iterations:

| Configuration | Relative L2 | Time / run |
|---|---|---|
| vanilla PINN | 1.57e-1 ± 2.9e-2 | 202 s |
| gradient-norm loss balancing | 8.24e-3 ± 4.7e-3 | 205 s |
| hard boundary condition | 2.75e-3 ± 1.1e-3 | 279 s |
| **modified MLP + gradient-norm balancing** | **1.94e-3 ± 5.9e-4** | 490 s |

- **The vanilla PINN fails at 16% error.** With a₂ = 4, the residual term's gradients are much larger than the boundary term's, so Adam fits the PDE inside and neglects the boundary.
- **Re-weighting the loss by gradient norms fixes most of it (19×) at no extra cost.**
- **Removing the boundary loss altogether is better still (57×).** The network output is multiplied by a function that vanishes on the boundary, so the condition holds exactly and there is nothing to balance. Each step is about 35% slower (279 s vs 202 s per run).
- **The modified MLP with balancing is best (81×)** but takes 2.4× the time per run.

## 3. Multi-scale Poisson: spectral bias

10,000 Adam iterations:

| Embedding | Relative L2 |
|---|---|
| none (tanh MLP) | 2.64e-1 ± 1.7e-1 |
| **Fourier features, σ = 1** | **1.54e-2 ± 4.6e-3** |
| Fourier features, σ = 10 | 1.09e-1 ± 4.9e-3 |
| Fourier features, σ = 1 and 10 | 1.78e-2 ± 7.9e-3 |

- **A plain MLP learns only the low frequency** (panel e, blue): it fits sin(2πx) and smooths away the 0.1 sin(50πx) ripple. This is the spectral bias of neural networks (Rahaman et al. 2019).
- **Fourier features with σ = 1 capture both scales** (17× better). With 64 random frequencies drawn from N(0, 1), enough of them land near 25 cycles to represent the ripple.
- **σ = 10 has the opposite problem.** It reproduces the ripple, but the slow component comes out biased (panel e, green): too few of its random frequencies are low. Combining σ = 1 and σ = 10 is as good as σ = 1 alone, so it is a safe choice when the scales are unknown.

## 4. Allen-Cahn: architecture matters most

40,000 Adam iterations, one seed per configuration:

| Configuration | Relative L2 |
|---|---|
| tanh MLP, periodic BC as a loss term | 6.34e-1 |
| **modified MLP + exact periodic embedding** | **1.06e-1** |
| + causal training (ε = 1 → 10 → 100) | 3.63e-1 |

- **The plain PINN converges to the wrong solution** (panel f, blue). It never forms the two plateaus, which is the well-known Allen-Cahn failure.
- **Building periodicity into the input embedding, with the modified MLP, gets the shape right** and reaches 10.6% error. It is still not accurate: the interfaces are slightly misplaced.
- **Causal training made it worse in this run, and the log shows why the comparison is not informative.** Causal training weights each time chunk by exp(−ε · residual accumulated before it), so later times are trained only once earlier ones are fitted. With residuals of order 1e-3 here, ε = 10 left every chunk's weight above 0.87 (above 0.97 most of the time). The method was barely active, and ε moved to 100 only at iteration 34,000. In effect this was a second, nearly unweighted run, which sat on a plateau at ~50% error for 25,000 iterations. The ε schedule needs to be scaled to the size of the residual, which this run did not do. With one seed per configuration, nothing should be concluded about causal training from this table.

## 5. Inverse problem: identifying the PDE from data

The network and the two coefficients are trained jointly on 2,000 scattered observations of the Burgers solution, with the PDE residual enforced at the observation points (Raissi et al. 2019). The coefficients start at λ₁ = 0 and λ₂ = e⁻⁶ ≈ 0.0025; the true values are 1 and 0.01/π ≈ 0.00318. 20,000 Adam steps, then 5,000 L-BFGS steps, 3 seeds per noise level:

| Noise (% of std of u) | λ₁ error | λ₂ error (mean, range) | Solution rel. L2 |
|---|---|---|---|
| 0% | 0.07% | 0.54% (0.24 – 0.70) | 1.3e-3 – 2.0e-3 |
| 1% | 0.06% | 0.74% (0.20 – 1.47) | 1.3e-3 – 1.8e-3 |
| 5% | 0.13% | 2.6% (0.57 – 6.2) | 4.4e-3 – 7.1e-3 |

- **The advection coefficient is recovered to about 0.1% even with 5% noise.**
- **The viscosity is harder.** It multiplies a second derivative that matters only near the shock, so few observations constrain it. Its error grows with noise and varies more across seeds: one 5%-noise seed is off by 6.2%.
- The recovered solution stays within 0.7% of the reference in every run: the network smooths the noise because it is forced to satisfy a PDE.

## Honest caveats

- **Seeds.** Three per configuration (one for Allen-Cahn). The ranking between close configurations, such as hard BC vs the modified MLP on Helmholtz, is not established; the large effects (L-BFGS, loss balancing, Fourier features, the vanilla failures) are.
- **Fixed budgets, no per-method tuning.** Every configuration of a problem gets the same iterations and learning-rate schedule. RAD and causal training each have hyper-parameters (the RAD exponents, the ε schedule) that were set once and, for causal training, set badly for this problem's residual scale.
- **Wall-clock times** are from one laptop GPU and are comparable only within this table.
- The reference solutions are independent of the networks, and their accuracy was checked: Cole-Hopf quadrature converged to 3e-16, the ETDRK4 time step to 5e-11, and grid resolution n = 512 vs 1,024 differs by 6e-4. The Allen-Cahn errors are therefore network errors, not reference errors, down to about 1e-3.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                        # 10 tests
pinn benchmark --out docs                        # full run, ~3 h on a laptop GPU
pinn benchmark --quick --out /tmp/q              # smoke test
pinn benchmark --out docs --only helmholtz       # re-run some stages, keep the rest
```

```python
import torch
from pinn import nets, pdes
from pinn.train import fit

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
problem = pdes.Burgers(dev)
model = nets.build(2, seed=0)
result = fit(problem, model, iters=20_000, lbfgs_iters=5000)
print(result["rel_l2"])                          # relative L2 error against the Cole-Hopf solution
```

## Layout

```
src/pinn/
  reference.py     Cole-Hopf quadrature for Burgers, ETDRK4 for Allen-Cahn, closed forms
  pdes.py          residuals by autograd, initial / boundary losses, hard BCs, reference grids
  nets.py          tanh MLP, modified MLP, Fourier features, exact periodic embedding
  train.py         samplers (uniform / RAD / causal chunks), gradient-norm balancing, causal weights, Adam -> L-BFGS,
                   inverse Burgers
  experiments.py   the five benchmark stages
  cli.py           runner, figure, and the solution fields (docs/fields.npz)
tests/             10 tests, including: the Burgers reference satisfies the PDE away from the shock, the Allen-Cahn
                   reference converges in the time step, exact solutions have zero residual, hard BCs and periodic
                   embeddings hold exactly, causal weights are non-increasing in time, RAD concentrates points on
                   large residuals, gradient-norm weights update
```

## References

- Raissi, Perdikaris & Karniadakis (2019). *Physics-informed neural networks.* Journal of Computational Physics.
- Wang, Teng & Perdikaris (2021). *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM J. Sci. Comput.
- Wang, Sankaran & Perdikaris (2022). *Respecting causality is all you need for training physics-informed neural networks.* arXiv:2203.07404.
- Wang et al. (2023). *An expert's guide to training physics-informed neural networks.* arXiv:2308.08468.
- Wu, Zhu, Tan, Kartha & Lu (2023). *A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs.* CMAME.
- Tancik et al. (2020). *Fourier features let networks learn high frequency functions in low dimensional domains.* NeurIPS.
- Rahaman et al. (2019). *On the spectral bias of neural networks.* ICML.
- Krishnapriyan et al. (2021). *Characterizing possible failure modes in physics-informed neural networks.* NeurIPS.
- Cox & Matthews (2002); Kassam & Trefethen (2005). *Exponential time differencing for stiff systems.*

## License

MIT

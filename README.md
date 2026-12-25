# Axially Symmetric Ghost Stars via Hard-Constrained PINNs

PyTorch implementation accompanying the manuscript *"Hard-Constrained Physics-Informed Neural Networks for Axially Symmetric Ghost Stars: Baseline Verification, Finite-Complexity Extensions, and Pure Inverse Discovery"*.

This repository reproduces the static axially symmetric ghost-star model of Herrera et al. (arXiv:2506.05114v1) and extends it across three directions using double-precision (`float64`), hard-constrained neural networks and 64×64 Gauss–Legendre quadrature audits.

## Repository contents

* `train_ghost_star_multiseed.py` — 5-seed (`42–46`) baseline verification for $\hat{a}=0$ ($n=3$ and $n=5$, $\delta=1.0$). Saves checkpoints and `multiseed_metrics.csv` to `ghost_star_outputs/`.
* `plot_ghost_star_figs.py` — Loads the best saved baseline checkpoints and regenerates Figures 1–4 of Herrera et al. (2025) overlaid with PINN predictions.
* `ext1_a_nonzero_ghost_star.py` — Extension 1: dual-PINN with $\hat{a} \neq 0$ ($\alpha=0.05$) producing finite complexity ($\max|Y^r_r| \approx 9.37\times 10^{-2}$).
* `ext1_gauss_legendre_audit.py` — Post-training 64×64 Gauss–Legendre audit on $[0,1]\times[-1,1]$ verifying vanishing mass $M_{\mathrm{GL}}$ and interior multipole integrals $I_0$–$I_3$ to $\mathcal{O}(10^{-17}\text{--}10^{-20})$.
* `ext2_general_families.py` — Extension 2: multi-seed solutions for the even-power angular polynomial $J(y)$ (Case A) and radial linear combination $H(s)$ (Case B).
* `ext3_no_anchor_ablation.py` — Extension 3: pure physics-only inverse discovery without the metric anchor loss $\mathcal{L}_g$.
* `plot_extensions_figs.py` — Generates Figures 5–8 (2D $T^0_0$ energy-density contours, $|Y^r_r|$ complexity map, polar cross-sections, and no-anchor error map).

## Key 5-seed results (medians)

| Experiment | Median Max\|err\| | Median $L_2$ | Median $\|M\|$ | Neg. $T^0_0$ |
| :--- | :---: | :---: | :---: | :---: |
| Baseline $n=3$ ($\hat{a}=0$, anchored) | $3.849\times 10^{-6}$ | $1.203\times 10^{-6}$ | $4.024\times 10^{-7}$ | — |
| Baseline $n=5$ ($\hat{a}=0$, anchored) | $6.631\times 10^{-6}$ | $1.679\times 10^{-6}$ | $5.522\times 10^{-7}$ | — |
| Ext. 1 ($\hat{a}\neq 0, \alpha=0.05$) | — | $1.699\times 10^{-6}$ ($\hat{a}$), $1.124\times 10^{-4}$ ($\hat{g}$) | $5.294\times 10^{-6}$ (GL) | 63.7% |
| Ext. 2A (Even $J(y)$) | $5.028\times 10^{-4}$ | $1.655\times 10^{-4}$ | $7.669\times 10^{-4}$ (GL) | 71.7% |
| Ext. 2B (Radial $H(s)$) | $4.288\times 10^{-5}$ | $1.548\times 10^{-5}$ | $2.134\times 10^{-6}$ (GL) | 57.6% |
| Ext. 3 (No-anchor, $n=3$) | $4.390\times 10^{-6}$ | $1.087\times 10^{-6}$ | $1.824\times 10^{-7}$ (GL) | — |

## Requirements

```bash
pip install torch numpy matplotlib

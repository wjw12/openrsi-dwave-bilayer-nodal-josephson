# Non-Analytic Nodal Remainder Bounds for Twisted $d$-Wave Bilayer Josephson Harmonics

Reference 4x4 Bogoliubov-de Gennes (BdG) quadrature baseline and verifier for quantifying the non-analytic nodal remainder
$$\mathcal{R}_n(\eta, \tau) = \frac{|J_n^{\mathrm{exact}}(\eta, \tau) - J_n^{(4)}(\eta, \tau)|}{|J_n^{\mathrm{exact}}(\eta, \tau)|}$$
and interlayer superfluid-stiffness correction in a twisted $d$-wave bilayer across $\eta = t_\perp / \Delta_d \in [0.01, 0.5]$ and $\tau = T / \Delta_d \in [0, 0.2]$.

## Quick start

```bash
python3 baseline.py
```

`baseline.py` requires only Python 3.10+ and NumPy. It evaluates the exact 4x4 BdG bilayer free energy $f(\phi; \eta, \tau)$ via piecewise Gauss-Legendre quadrature (convergence $|\Delta J_2| = 3.24 \times 10^{-8}$ at $\eta=0.05, \tau=0$), extracts $J_1, J_2$ by 16-point discrete cosine transform, and writes `results.json`.

## Verified baseline (`results.json`, $\theta = 45^\circ, \tau = 0, \Lambda/\Delta_d = 10$)

| $\eta = t_\perp/\Delta_d$ | $J_1$ (exact $0$ by $C_4$) | $J_2$ | $J_2 / \eta^4$ | $|J_2 - c_4 \eta^4| / |J_2|$ |
| :---: | :---: | :---: | :---: | :---: |
| $0.01$ | $-9.55\times 10^{-15}$ | $-1.885407\times 10^{-9}$ | $-0.18854$ | $0.00000$ |
| $0.05$ | $-1.13\times 10^{-14}$ | $-1.178261\times 10^{-6}$ | $-0.18852$ | $0.00010$ |
| $0.10$ | $-7.78\times 10^{-15}$ | $-1.882230\times 10^{-5}$ | $-0.18822$ | $0.00169$ |
| $0.20$ | $-1.13\times 10^{-14}$ | $-2.934959\times 10^{-4}$ | $-0.18343$ | $0.02783$ |
| $0.35$ | $-6.89\times 10^{-15}$ | $-2.392751\times 10^{-3}$ | $-0.15945$ | $0.18244$ |
| $0.50$ | $-1.67\times 10^{-14}$ | $-7.986173\times 10^{-3}$ | $-0.12778$ | $0.47552$ |

*(Sign convention: $f(\phi) = f_0 - J_1\cos\phi - J_2\cos(2\phi) - \dots$, so $J_2 < 0$ stabilizes the TRSB chiral $d+id$ phase at $\phi = \pm\pi/2$.)*

## Files

- `baseline.py`: Exact 4x4 BdG bilayer quadrature reference and harmonic extractor.
- `results.json`: Exact output produced by `python3 baseline.py`.
- `log.md`: Problem refinement and verification log.

# Verification Log

- Implemented exact closed-form positive eigenvalues $E_1, E_2$ of the 4x4 twisted $d$-wave bilayer BdG Hamiltonian and piecewise Gauss-Legendre integration in `baseline.py`.
- Verified convergence $|\Delta J_2| = 3.24\times 10^{-8}$ between `(n_xi=180, n_th=192)` and `(n_xi=360, n_th=384)` at $\eta=0.05, \tau=0, \theta=45^\circ$.
- Verified $J_1 = 0$ to machine precision ($\le 1.7\times 10^{-14}$) at $\theta=45^\circ$ and quantified the non-analytic deviation from pure $\eta^4$ scaling reaching $47.6\%$ at $\eta = 0.50$.

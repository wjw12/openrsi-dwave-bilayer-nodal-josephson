# Remainder bounds for the Josephson harmonics and the in-plane stiffness of a twisted $d$-wave bilayer

This repository defines the model, gives benchmark values with error estimates, and tests three conjectured inequalities (claims A, B, C below). The problem is to prove or disprove them.

## Run

```bash
uv run --with numpy --with scipy python baseline.py          # benchmark values, writes results.json (5 s)
uv run --with numpy --with scipy python check.py             # independent tests, including wrong inputs (7 s)
uv run --with numpy --with scipy python scan.py              # claims A, B, C on a grid (several minutes)
uv run --with numpy --with scipy python scan.py 40 0.35 0.1  # claims at one point: theta in degrees, eta, tau
```

## Model

Energies are in units of the fixed gap amplitude $\Delta_d$, $\eta=t_\perp/\Delta_d$, $\tau=k_BT/\Delta_d$. There is no gap equation: $\Delta_d$ does not depend on $\eta$, $\tau$ or $\phi$. On a circular Fermi surface with angle $\theta_k$ and with $\Delta_1=\cos 2\theta_k$, $\Delta_2=\cos 2(\theta_k-\theta)$,

$$H=\begin{pmatrix}\xi&\eta&\Delta_1&0\\ \eta&\xi&0&\Delta_2e^{i\phi}\\ \Delta_1&0&-\xi&-\eta\\ 0&\Delta_2e^{-i\phi}&-\eta&-\xi\end{pmatrix}.$$

Its characteristic polynomial is $E^4-(2\xi^2+2\eta^2+\Delta_1^2+\Delta_2^2)E^2+(\xi^2+\Delta_1^2)(\xi^2+\Delta_2^2)+2\eta^2(\Delta_1\Delta_2\cos\phi-\xi^2)+\eta^4$, hence

$$E_\pm^2=\xi^2+\eta^2+\tfrac12(\Delta_1^2+\Delta_2^2)\pm\sqrt{\tfrac14(\Delta_1^2-\Delta_2^2)^2+\eta^2\left(4\xi^2+\Delta_1^2+\Delta_2^2-2\Delta_1\Delta_2\cos\phi\right)}.$$

The free energy per area in units of $N_F\Delta_d^2$ ($N_F$: density of states per layer, both spins) is, up to a constant that does not depend on $\phi$,

$$f(\phi)=-\int_0^{2\pi}\frac{d\theta_k}{2\pi}\int_{-\infty}^{\infty}d\xi\sum_\pm\left[\tfrac12E_\pm+\tau\ln\left(1+e^{-E_\pm/\tau}\right)\right],\qquad f(\phi)=f_0-\sum_{n\ge1}J_n\cos n\phi .$$

The $\phi$-dependent part of the integrand falls off as $|\xi|^{-3}$, so no cutoff is needed.

## Exact reduction

With $\chi=4\theta_k-2\theta$, $X=\Delta_1\Delta_2=\frac12(\cos2\theta+\cos\chi)$, $g=\Delta_1^2+\Delta_2^2=1+\cos2\theta\cos\chi$, $\omega_m=(2m+1)\pi\tau$, the $\xi$ integral gives

$$f(\phi)=\mathrm{const}-\pi\tau\sum_{m\in\mathbb Z}\int_0^\pi\frac{d\chi}{\pi}F,\qquad F=\sqrt{2\omega_m^2+g-2\eta^2+2s},$$

$$s^2=(X+\eta^2\cos\phi)^2+\eta^4\sin^2\phi+\omega_m^2(\omega_m^2+2\eta^2+g).$$

At $\tau=0$ replace $\pi\tau\sum_m$ by $\frac12\int d\omega$. As a function of $c=\cos\phi$, $\partial_cF=\eta^2X/(sF)$ and $\partial_c^2F=-\eta^4X^2\left(\frac1{s^3F}+\frac1{s^2F^3}\right)$. Integration by parts removes the $\phi$-independent part exactly:

$$J_1=\pi\tau\sum_m\int_0^\pi\frac{d\chi}{\pi}\,\frac2\pi\int_0^\pi d\phi\,\sin^2\phi\,\partial_cF,\qquad J_2=\pi\tau\sum_m\int_0^\pi\frac{d\chi}{\pi}\,\frac2{3\pi}\int_0^\pi d\phi\,\sin^4\phi\,\partial_c^2F .$$

Consequences, all exact for $\eta>0$:

- $J_2<0$ for every $\theta$, $\eta$, $\tau$.
- $f$ is strictly convex in $\cos\phi$, so the equilibrium phase $\phi_{\rm eq}\in[0,\pi]$ is unique. It is $0$ if $\partial_cf(c=1)\le0$, $\pi$ if $\partial_cf(c=-1)\ge0$, and otherwise lies strictly between.
- $\theta\to90^\circ-\theta$ is equivalent to $\phi\to\phi+\pi$, so $J_n\to(-1)^nJ_n$. At $45^\circ$ all odd harmonics vanish and $\phi_{\rm eq}=90^\circ$.

## Fourth-order truncation

For fixed $\tau>0$ the harmonics are power series in $\eta^2$ near $\eta=0$ (every $\omega_m$ is at least $\pi\tau$ in modulus). $J_n^{(4)}=a_n(\tau)\eta^2+b_n(\tau)\eta^4$ is this series cut after $\eta^4$, and $R_n=J_n-J_n^{(4)}$. With $s_0^2=X^2+\omega^2(\omega^2+g)$ and $S=\sqrt{2\omega^2+g+2s_0}$, $a_2=0$ and $a_1,b_1,b_2$ are $\pi\tau\sum_m\int_0^\pi d\chi/\pi$ of

$$\frac{X}{s_0S},\qquad -X\left[\frac{\omega^2}{Ss_0^3}+\frac{\omega^2/s_0-1}{S^3s_0}\right],\qquad-\frac{X^2}4\left[\frac1{Ss_0^3}+\frac1{S^3s_0^2}\right].$$

At $\tau=0$ and $0<\theta<90^\circ$ these integrals converge at the nodes, and the $\tau=0$ expansion has no logarithm up to $\eta^4$:

$$a_1=\frac{\theta}{\sin2\theta}-\frac\pi4\tan\theta,\qquad b_1=0,\qquad b_2=-\frac{\pi}{16\sin2\theta}.$$

Derivation: at $\tau=0$ the determinant depends on the direction in the $(\omega,\xi)$ plane only through $2\eta^2(\omega^2-\xi^2)$, so the $\eta^4\cos\phi$ term averages to zero and $b_1=0$. The radial integral over $y=\omega^2+\xi^2$ gives, with $p=\Delta_1^2$ and $q=\Delta_2^2$,

$$a_1=\int_0^\pi\frac{d\chi}\pi\frac{\Delta_1\Delta_2}{p-q}\ln\left|\frac{\Delta_1}{\Delta_2}\right|,\qquad b_2=-\int_0^\pi\frac{d\chi}\pi\frac{pq}4\left[\frac{p^{-1}+q^{-1}}{(p-q)^2}-\frac{2\ln(p/q)}{(p-q)^3}\right].$$

Shift the contour of $\psi=\chi/2$ to $+i\infty$, where the integrands tend to $\theta/\sin2\theta$ and $0$. The logarithm has an imaginary part $\pi$ where $\Delta_1/\Delta_2<0$; it adds $\pi$ times the residue, at $\Delta_1=-\Delta_2$, of the factor that multiplies $\ln|\Delta_1/\Delta_2|$.

$b_2$ diverges for $\theta\to0$, which is therefore excluded.

The relative remainder is $\mathcal R_n=|R_n|/|J_n|$ if $J_n\ne0$, $0$ if $J_n=R_n=0$ (this is the case $n=1$, $\theta=45^\circ$), and $+\infty$ if only $J_n=0$. For $n=2$ it is always finite.

## Leading remainder near the nodes

Near each of the eight gap nodes the lower branch is a Dirac cone with gap $M(\phi)=\eta^2|\sin\phi|/\sin2\theta$. Expanding there, for $\eta\to0$ with $\tau=\kappa\eta^2$ and fixed $\kappa\ge0$,

$$\frac{R_2}{\eta^6}\to\mathcal N(\kappa)=-\frac{8\kappa}{\pi}\int_0^\pi d\phi\cos2\phi\int_0^{\sin\phi/\sin2\theta}dx\,x\ln\cosh\frac{x}{2\kappa},\qquad\mathcal N(0)=\frac{16}{15\pi\sin^32\theta},$$

$$\frac{R_1}{\eta^6}\to\frac{5\pi\cos2\theta}{64\sin^32\theta}\quad\text{for every }\kappa .$$

The first limit comes from the term $\frac23M^3\propto|\sin\phi|^3$, which contains only even harmonics; it therefore does not contribute to $R_1$, whose $\eta^6$ term is the next ordinary order. Its coefficient follows in the same way from the $\eta^6\cos\phi$ term of the $\tau=0$ expansion, $\frac14\int_0^\infty dy\left[-2XQ^{-2}+(2X^3+4y^2X)Q^{-3}\right]$ with $Q=(y+p)(y+q)$, averaged over $\chi$ with principal values at the nodes. These limits are derived by a local expansion without an error bound. At $\eta=0.01$ and $\kappa=0,0.1,0.3,1$ the quadrature agrees with them within $5\times10^{-5}$.

## In-plane stiffness

Both layers carry the same uniform in-plane phase gradient, $\Delta_l\to\Delta_le^{i\mathbf q\cdot\mathbf r}$ for $l=1,2$, at fixed $\phi$ and $\Delta_d$ (total-current channel; opposite gradients are not considered). $\rho_s$ is defined by $F(\mathbf q)-F(0)=\frac12\rho_sq^2+o(q^2)$. This gradient shifts all energies by $\frac12\hbar v_Fq\cos(\theta_k-\theta_q)$ and

$$\frac{\rho_s(\eta,\tau;\phi)}{\rho_0}=1-\int\frac{d\theta_k}{2\pi}\int d\xi\sum_\pm\frac1{8\tau}\mathrm{sech}^2\frac{E_\pm}{2\tau}=\frac{\pi\tau}2\sum_m\int_0^\pi\frac{d\chi}\pi\,\partial_\omega^2F,\qquad\rho_0=\tfrac14\hbar^2N_Fv_F^2 .$$

At $\tau=0$, $\rho_s=\rho_0$ exactly for every $\eta$ and $\phi$. The reference is the decoupled bilayer at the same temperature, and the phase is the equilibrium phase:

$$\delta\rho_s(\eta,\tau)=\left[\rho_s(\eta,\tau;\phi_{\rm eq}(\eta,\tau))-\rho_s(0,\tau)\right]/\rho_0 .$$

The contribution of the Dirac cones is, with $M_{\rm eq}=\eta^2\sin\phi_{\rm eq}/\sin2\theta$,

$$\delta\rho_{\rm node}=2\tau\ln2-2\left[\frac{M_{\rm eq}}{e^{M_{\rm eq}/\tau}+1}+\tau\ln\left(1+e^{-M_{\rm eq}/\tau}\right)\right],$$

which vanishes when $\phi_{\rm eq}=0$. For $\phi=0$ and $\tau\to0$ at fixed $\eta<\sin\theta$ the velocities of the cones give $1-\rho_s/\rho_0\simeq2\ln2\,\tau\,\sqrt{1+\eta^2/\cos^2\theta}\,/(1-\eta^2/\sin^2\theta)$.

## Claims

Domain: $0<\eta\le\frac12$, $0\le\tau\le\frac15$, $\theta=45^\circ$ or $40^\circ$.

- A (both angles): $0\le R_2\le\dfrac{256\,\eta^2}{15\pi^2\sin^22\theta}\,|b_2(\tau)|\,\eta^4$.
- B ($\theta=40^\circ$; at $45^\circ$ both sides vanish): $|R_1|\le\dfrac{5\pi\cos2\theta}{64\sin^32\theta}\,\eta^6$.
- C (both angles, $\tau>0$): $|\delta\rho_s-\delta\rho_{\rm node}|\le8\,\eta^2\tau$.

If A holds then $\mathcal R_2\le x/(1-x)$ with $x=256\eta^2/(15\pi^2\sin^22\theta)\le0.446$. The constants in A and B are the smallest possible if the limits above are right, because the bounds are reached for $\eta\to0$ at $\tau=0$.

Status: conjectures from numerical evidence, none proved. `scan.py` evaluates them for $\eta=0.01,0.02,\dots,0.50$ with $\tau=0$, $\tau=0.005,0.010,\dots,0.200$ and six values $\tau/\eta^2$ between $0.03$ and $10$ (2280 points per angle). With each claim written as a ratio of its middle quantity to its bound, the ranges found are

| Claim | $\theta$ | allowed | smallest ratio | largest ratio |
| :---: | :---: | :---: | :---: | :---: |
| A | $45^\circ$ | $[0,1]$ | $0.0140$ | $0.99988$ |
| A | $40^\circ$ | $[0,1]$ | $0.0142$ | $0.99988$ |
| B | $40^\circ$ | $[-1,1]$ | $-0.316$ | $0.99981$ |
| C | $45^\circ$ | $[-1,1]$ | $-0.674$ | $0.0003$ |
| C | $40^\circ$ | $[-1,1]$ | $-0.891$ | $0.0002$ |

A grid scan does not exclude a violation between grid points.

## Accuracy

`results.json` holds $J_1$, $J_2$, $a_1$, $b_1$, $b_2$, $R_1$, $R_2$, $\phi_{\rm eq}$, $\rho_s$, $\delta\rho_s$ and $\delta\rho_{\rm node}$ at the 56 points $\theta=45^\circ,40^\circ$; $\tau=0,0.05,0.1,0.2$; $\eta=0.01,0.02,0.05,0.1,0.2,0.35,0.5$.

- Two grids (different node density in $\omega$, $\chi$ and $\phi$): $J_1$ and $J_2$ agree within $4\times10^{-17}$ absolute and $5\times10^{-15}$ relative, $R_2$ within $4\times10^{-10}$ relative, $R_1$ within $2\times10^{-6}$ relative.
- Second method (`check.py`: sum over quasiparticle energies with the $\xi$ integral done numerically, only first derivatives in $\phi$): $J_1$ and $J_2$ agree within $2\times10^{-15}$ absolute and $2\times10^{-12}$ relative at all 56 points, $\rho_s$ within $10^{-13}$.
- Direct diagonalization of the $4\times4$ matrices on a $(\xi,\theta_k,\phi)$ grid with a cutoff correction, at one point ($\theta=40^\circ$, $\eta=0.3$, $\tau=0.1$): relative difference $1.4\times10^{-6}$ for $J_1$ and $5\times10^{-10}$ for $J_2$.

The relative rounding error of $R_1$ is about $10^{-6}$ at $\eta=0.01$ and grows as $\eta^{-4}$ for smaller $\eta$.

## Reference

arXiv:2607.00630 (v4) gives the same quasiparticle energies (with a pairing shell of finite width), the $T=0$, $\theta=45^\circ$ fourth-order coefficient as a momentum integral, which equals $\pi/16$ in the units used here (its harmonics have the opposite sign convention), and the low-temperature slope of the overall stiffness at $\phi=0$, $\theta=45^\circ$. It writes the remainder of the expansion as $o(t^4)$.

## License

The author’s original code, text, data and agent trajectories in this revision are licensed under a [custom license based on MITNC-1.1](LICENSE). It explicitly excludes **Anthropic, PBC**, Anthropic Ireland, Limited and their Controlled Group, including for training and evaluating Claude. Independent users retain the limited inference exception in Section 2(d). Third-party materials retain their own terms. Earlier grants and Physics Commons submission terms remain unchanged.

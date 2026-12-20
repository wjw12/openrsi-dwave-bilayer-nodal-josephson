#!/usr/bin/env python3
"""
Baseline & verification reference for:
  Non-analytic nodal remainder bounds for the twisted d-wave bilayer
  Josephson harmonics J_1(eta, tau), J_2(eta, tau) and superfluid stiffness.

Model:
  4x4 Bogoliubov-de Gennes (BdG) bilayer Hamiltonian on a circular Fermi
  surface parameterized by angle theta_k in [0, 2*pi) and radial energy
  xi in [-Lambda, +Lambda]:
    H_BdG(xi, theta_k; phi) =
      [[ xi,            t_perp,        Delta_1,              0 ],
       [ t_perp,        xi,            0,                    Delta_2 * e^{i phi} ],
       [ Delta_1,       0,            -xi,                  -t_perp ],
       [ 0,             Delta_2*e^{-i phi}, -t_perp,        -xi ]]
  with d-wave gaps:
    Delta_1(theta_k) = Delta_d * cos(2 * theta_k)
    Delta_2(theta_k) = Delta_d * cos(2 * (theta_k - theta_twist))
  dimensionless parameters:
    eta = t_perp / Delta_d in [0.01, 0.5]
    tau = T / Delta_d in [0, 0.2]
    Lambda / Delta_d = 10.0 (benchmark cutoff; convergence tested vs N_q).

Free energy per unit N_0 Delta_d^2 (N_0 = single-spin Fermi-level DOS):
  f(phi; eta, tau) = - int_0^{2pi} (d theta_k / 2pi) int_{-Lambda}^{Lambda} d xi
                       sum_{a=1,2} [ E_a/2 + tau * log(1 + exp(-E_a / tau)) ]
  where E_1, E_2 >= 0 are the two positive BdG quasiparticle branches:
    E_{1,2}^2 = xi^2 + eta^2 + (D1^2 + D2^2)/2
                +/- sqrt( eta^2 * (4 xi^2 + D1^2 + D2^2 + 2 D1 D2 cos phi)
                          + ((D1^2 - D2^2)/2)^2 ).

Josephson harmonics:
  f(phi) = f_0 - J_1 cos(phi) - J_2 cos(2 phi) - ...
  (so I(phi) = 2e df/dphi = 2e [J_1 sin(phi) + 2 J_2 sin(2 phi) + ...]).

Dependencies: Python 3.10+, NumPy only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def positive_bdg_energies(
    xi: np.ndarray, d1: np.ndarray, d2: np.ndarray, eta: float, phi: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form positive eigenvalues E_1, E_2 of the 4x4 bilayer BdG matrix."""
    s_avg = 0.5 * (d1 * d1 + d2 * d2)
    s_diff = 0.5 * (d1 * d1 - d2 * d2)
    base = xi * xi + eta * eta + s_avg
    rad_sq = (eta * eta) * (4.0 * xi * xi + d1 * d1 + d2 * d2 + 2.0 * d1 * d2 * math.cos(phi)) + s_diff * s_diff
    rad = np.sqrt(np.maximum(rad_sq, 0.0))
    e1 = np.sqrt(np.maximum(base + rad, 0.0))
    e2 = np.sqrt(np.maximum(base - rad, 0.0))
    return e1, e2


def free_energy_density(
    eta: float, tau: float, theta_twist_deg: float, phi: float, lam: float = 10.0, n_xi: int = 240, n_th: int = 256
) -> float:
    """
    Compute dimensionless free energy f(phi) - f(phi_ref=0) via Gauss-Legendre in xi
    (split at xi=0 for nodal accuracy) and uniform trapezoidal rule in periodic theta_k.
    """
    # Split [-lam, lam] using sinh-clustered or piecewise Gauss-Legendre for sharp nodal structure
    # Use 3-panel Gauss-Legendre on [0, lam] (symmetric in xi -> multiply by 2)
    edges = [0.0, 0.15, 1.5, lam]
    n_per = n_xi // 3
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_per)
    xi_pts = []
    xi_wts = []
    for a, b in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        xi_pts.append(mid + half * gl_x)
        xi_wts.append(half * gl_w)
    xi = np.concatenate(xi_pts)[:, None]  # (N_xi, 1)
    w_xi = (2.0 * np.concatenate(xi_wts))[:, None]  # factor 2 for [-lam, 0]

    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)[None, :]
    th_twist = math.radians(theta_twist_deg)
    d1 = np.cos(2.0 * th)
    d2 = np.cos(2.0 * (th - th_twist))

    e1, e2 = positive_bdg_energies(xi, d1, d2, eta, phi)
    if tau <= 1e-12:
        integrand = -0.5 * (e1 + e2)
    else:
        integrand = -(
            0.5 * (e1 + e2)
            + tau * np.log1p(np.exp(-np.minimum(e1 / tau, 700.0)))
            + tau * np.log1p(np.exp(-np.minimum(e2 / tau, 700.0)))
        )
    return float(np.sum(w_xi * np.mean(integrand, axis=1, keepdims=True)))


def extract_harmonics(
    eta: float, tau: float, theta_twist_deg: float, lam: float = 10.0, n_xi: int = 240, n_th: int = 256, n_phi: int = 16
) -> Dict[str, float]:
    """Extract J_1, J_2, J_3, J_4 by discrete cosine transform over phi in [0, 2*pi)."""
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    f_vals = np.array(
        [free_energy_density(eta, tau, theta_twist_deg, float(p), lam, n_xi, n_th) for p in phis],
        dtype=np.float64,
    )
    # f(phi) = f_0 - sum_{n>=1} J_n cos(n phi)
    out = {}
    for n in (1, 2, 3, 4):
        jn = -2.0 * float(np.mean(f_vals * np.cos(n * phis)))
        out[f"J_{n}"] = jn
    return out


def main():
    etas = [0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    taus = [0.0, 0.05, 0.10, 0.20]

    # Convergence check at eta=0.05, tau=0.0, theta=45 deg
    h_coarse = extract_harmonics(0.05, 0.0, 45.0, n_xi=180, n_th=192)
    h_fine = extract_harmonics(0.05, 0.0, 45.0, n_xi=360, n_th=384)
    conv_err_j2 = abs(h_fine["J_2"] - h_coarse["J_2"])

    # Sweep at theta = 45 deg (where J_1 = 0 by C4 symmetry, isolating pure J_2)
    sweep_45 = []
    for tau in taus:
        # Estimate asymptotic c_4 = J_2 / eta^4 at eta = 0.01
        h_ref = extract_harmonics(0.01, tau, 45.0, n_xi=240, n_th=256)
        c4_ref = h_ref["J_2"] / (0.01 ** 4)
        for eta in etas:
            h = extract_harmonics(eta, tau, 45.0, n_xi=240, n_th=256)
            j2_pert = c4_ref * (eta ** 4)
            rel_rem = abs(h["J_2"] - j2_pert) / max(abs(h["J_2"]), 1e-30)
            sweep_45.append({
                "theta_deg": 45.0,
                "tau": tau,
                "eta": eta,
                "J_1": h["J_1"],
                "J_2": h["J_2"],
                "J_2_over_eta4": h["J_2"] / (eta ** 4),
                "rel_dev_from_eta0p01_quartic": rel_rem,
            })

    # Also evaluate theta = 40 deg (chiral competition between J_1 ~ O(eta^2) and J_2 ~ O(eta^4))
    sweep_40 = []
    for eta in [0.05, 0.10, 0.20, 0.35, 0.50]:
        h = extract_harmonics(eta, 0.0, 40.0, n_xi=240, n_th=256)
        sweep_40.append({
            "theta_deg": 40.0,
            "tau": 0.0,
            "eta": eta,
            "J_1": h["J_1"],
            "J_2": h["J_2"],
            "J_1_over_eta2": h["J_1"] / (eta ** 2),
            "J_2_over_eta4": h["J_2"] / (eta ** 4),
        })

    out = {
        "problem": "dwave-bilayer-nodal-josephson-baseline",
        "cutoff_Lambda_over_Delta": 10.0,
        "convergence_check_eta0p05_tau0_abs_dJ2": conv_err_j2,
        "sweep_theta45": sweep_45,
        "sweep_theta40_tau0": sweep_40,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    print(f"Convergence check (eta=0.05, tau=0, theta=45 deg): |dJ_2| = {conv_err_j2:.3e}")
    print("\ntheta = 45 deg, tau = 0.0 (exact J_1 = 0 by C4 symmetry):")
    print(f"{'eta':>6} {'J_1':>12} {'J_2':>14} {'J_2/eta^4':>12} {'|J2-c4*eta^4|/|J2|':>20}")
    for r in sweep_45:
        if r["tau"] == 0.0:
            print(
                f"{r['eta']:>6.2f} {r['J_1']:>12.3e} {r['J_2']:>14.6e} "
                f"{r['J_2_over_eta4']:>12.5f} {r['rel_dev_from_eta0p01_quartic']:>20.5f}"
            )
    print("\ntheta = 40 deg, tau = 0.0:")
    for r in sweep_40:
        print(f"  eta={r['eta']:.2f}: J_1={r['J_1']:.6e} (J_1/eta^2={r['J_1_over_eta2']:.5f}), J_2={r['J_2']:.6e}")


if __name__ == "__main__":
    main()

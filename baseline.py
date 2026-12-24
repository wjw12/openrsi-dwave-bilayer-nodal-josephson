#!/usr/bin/env python3
"""Josephson harmonics and in-plane stiffness of a clean twisted d-wave bilayer.

Definitions, reduction and formulas: README.md. Run without arguments to write results.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

THETAS = (45.0, 40.0)
ETAS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)
TAUS = (0.0, 0.05, 0.10, 0.20)
COARSE = dict(n=10, ratio=2.2, n_phi=36)
FINE = dict(n=14, ratio=1.8, n_phi=52)


def cos2(theta_deg):
    return np.sin(np.radians(90.0 - 2.0 * theta_deg))


def sin2(theta_deg):
    return np.cos(np.radians(90.0 - 2.0 * theta_deg))


def panels(edges, n):
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
    return (0.5 * (a + b) + 0.5 * (b - a) * x).ravel(), (0.5 * (b - a) * w).ravel()


def graded(smallest, length, ratio):
    k = int(np.ceil(np.log(length / smallest) / np.log(ratio)))
    return np.concatenate([[0.0], length * ratio ** (-np.arange(k, -1, -1.0))])


def chi_rule(center, smallest, n, ratio):
    """Average over chi in [0, pi], panels refined towards `center`."""
    a, wa = panels(graded(smallest, center, ratio), n)
    b, wb = panels(graded(smallest, np.pi - center, ratio), n)
    return np.concatenate([center - a, center + b]), np.concatenate([wa, wb]) / np.pi


def omega_rule(tau, smallest, n, ratio, n_sum=48):
    """2 pi tau sum_{n>=0} g(omega_n); for tau = 0 the integral of g over omega > 0.

    For tau > 0: n_sum Matsubara terms, then the Euler-Maclaurin formula for the rest.
    """
    y, v = panels(np.linspace(0.0, 1.0, 5), n)
    if tau == 0.0:
        x, w = panels(graded(smallest, 1.0, ratio), n)
        return np.concatenate([x, 1.0 / y]), np.concatenate([w, v / y**2])
    h = 2.0 * np.pi * tau
    edge = h * n_sum
    upper = max(edge, 1.0)
    x, w = panels(np.geomspace(edge, upper, 2 + int(np.log(upper / edge) / np.log(ratio))), n)
    d = 0.01 * edge
    first = np.array([1.0, -8.0, 8.0, -1.0]) / (12.0 * d)
    third = np.array([-1.0, 2.0, -2.0, 1.0]) / (2.0 * d**3)
    nodes = [h * (np.arange(n_sum) + 0.5), x, upper / y, edge + d * np.array([-2.0, -1.0, 1.0, 2.0])]
    weights = [np.full(n_sum, h), w, v * upper / y**2, h**2 / 24.0 * first - 7.0 * h**4 / 5760.0 * third]
    return np.concatenate(nodes), np.concatenate(weights)


def grid(e, tau, ct, c, n, ratio):
    scale = 0.05 * max(np.hypot(e * np.sqrt(1.0 - c * c), np.pi * tau), 1e-8)
    chi, w_chi = chi_rule(np.arccos(-ct - 2.0 * e * c), scale, n, ratio)
    om, w_om = omega_rule(tau, scale, n, ratio)
    return om[:, None], chi[None, :], w_om, w_chi


def parts(om, chi, e, ct, c):
    X = 0.5 * (ct + np.cos(chi))
    g = 1.0 + ct * np.cos(chi)
    s = np.sqrt((X + e * c) ** 2 + e * e * (1.0 - c * c) + om**2 * (om**2 + 2.0 * e + g))
    return X, g, s, np.sqrt(2.0 * om**2 + g - 2.0 * e + 2.0 * s)


def dfree_dcos(c, eta, tau, theta, n=10, ratio=2.2, **_):
    e, ct = eta**2, cos2(theta)
    om, chi, w_om, w_chi = grid(e, tau, ct, c, n, ratio)
    X, _, s, F = parts(om, chi, e, ct, c)
    return -float(w_om @ (e * X / (s * F)) @ w_chi)


def harmonics(eta, tau, theta, n=10, ratio=2.2, n_phi=36):
    e, ct = eta**2, cos2(theta)
    j1 = j2 = 0.0
    for phi, w in zip(*panels([0.0, np.pi], n_phi)):
        c, sn = np.cos(phi), np.sin(phi)
        om, chi, w_om, w_chi = grid(e, tau, ct, c, n, ratio)
        X, _, s, F = parts(om, chi, e, ct, c)
        d1 = e * X / (s * F)
        d2 = -((e * X) ** 2) * (1.0 / (s**3 * F) + 1.0 / (s**2 * F**3))
        j1 += w * 2.0 / np.pi * sn**2 * (w_om @ d1 @ w_chi)
        j2 += w * 2.0 / (3.0 * np.pi) * sn**4 * (w_om @ d2 @ w_chi)
    return float(j1), float(j2)


def coefficients(tau, theta, n=10, ratio=2.2, **_):
    """a1, b1, b2 of J1 = a1 eta^2 + b1 eta^4 + ..., J2 = b2 eta^4 + ... at fixed tau."""
    ct = cos2(theta)
    om, chi, w_om, w_chi = grid(0.0, tau, ct, 0.0, n, ratio)
    X, _, s, S = parts(om, chi, 0.0, ct, 0.0)
    a1 = X / (s * S)
    b1 = -X * (om**2 / (S * s**3) + (om**2 / s - 1.0) / (S**3 * s))
    b2 = -0.25 * X**2 * (1.0 / (S * s**3) + 1.0 / (S**3 * s**2))
    return tuple(float(w_om @ d @ w_chi) for d in (a1, b1, b2))


def equilibrium_cos(eta, tau, theta, **q):
    """The free energy is strictly convex in cos(phi), so its minimum is unique."""
    if dfree_dcos(1.0, eta, tau, theta, **q) <= 0.0:
        return 1.0
    return brentq(lambda c: dfree_dcos(c, eta, tau, theta, **q), -1.0, 1.0, xtol=1e-14)


def stiffness(eta, tau, theta, c, n=10, ratio=2.2, **_):
    """rho_s / rho_0 for equal in-plane phase gradients in the two layers."""
    if tau == 0.0:
        return 1.0
    e, ct = eta**2, cos2(theta)
    om, chi, w_om, w_chi = grid(e, tau, ct, c, n, ratio)
    _, g, s, F = parts(om, chi, e, ct, c)
    c1 = 4.0 * om**3 + 2.0 * om * (2.0 * e + g)
    c2 = 12.0 * om**2 + 2.0 * (2.0 * e + g)
    s1 = c1 / (2.0 * s)
    s2 = c2 / (2.0 * s) - c1**2 / (4.0 * s**3)
    curvature = (2.0 + s2) / F - (2.0 * om + s1) ** 2 / F**3
    return 0.5 * float(w_om @ curvature @ w_chi)


def nodal_stiffness_shift(eta, tau, theta, c):
    if tau == 0.0:
        return 0.0
    mass = eta**2 * np.sqrt(1.0 - c * c) / sin2(theta)
    fermi = np.exp(-mass / tau) / (1.0 + np.exp(-mass / tau))
    return 2.0 * float(tau * np.log(2.0) - mass * fermi - tau * np.log1p(np.exp(-mass / tau)))


def evaluate(eta, tau, theta, q=COARSE):
    e = eta**2
    a1, b1, b2 = coefficients(tau, theta, **q)
    j1, j2 = harmonics(eta, tau, theta, **q)
    c = equilibrium_cos(eta, tau, theta, **q)
    rho = stiffness(eta, tau, theta, c, **q)
    return {
        "theta_deg": theta, "tau": tau, "eta": eta,
        "J1": j1, "J2": j2, "a1": a1, "b1": b1, "b2": b2,
        "R1": j1 - a1 * e - b1 * e**2, "R2": j2 - b2 * e**2,
        "phi_eq_deg": float(np.degrees(np.arccos(c))),
        "rho_s": rho,
        "delta_rho_s": rho - stiffness(0.0, tau, theta, 0.0, **q),
        "delta_rho_node": nodal_stiffness_shift(eta, tau, theta, c),
    }


def main():
    rows = []
    worst = {}
    for theta in THETAS:
        for tau in TAUS:
            for eta in ETAS:
                row, other = evaluate(eta, tau, theta, FINE), evaluate(eta, tau, theta, COARSE)
                for key in ("J1", "J2", "a1", "b1", "b2", "R1", "R2", "phi_eq_deg", "rho_s", "delta_rho_s"):
                    diff = abs(row[key] - other[key])
                    zero = abs(row[key]) < 1e-14
                    old = worst.get(key, (0.0, 0.0))
                    worst[key] = (max(old[0], diff), old[1] if zero else max(old[1], diff / abs(row[key])))
                rows.append(row)
    out = {
        "units": "energies in Delta_d, J_n in N_F Delta_d^2, stiffness in rho_0",
        "largest_difference_between_two_grids": {k: {"absolute": v[0], "relative": v[1]} for k, v in worst.items()},
        "points": rows,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in worst.items():
        print(f"{k:12s} two grids differ by at most {v[0]:.1e} (absolute), {v[1]:.1e} (relative)")
    print("theta  tau   eta        J1             J2           R2/eta^6   |R2/J2|  phi_eq   delta_rho_s")
    for r in rows:
        print(f"{r['theta_deg']:4.0f} {r['tau']:5.2f} {r['eta']:5.2f} {r['J1']:14.7e} {r['J2']:14.7e} "
              f"{r['R2'] / r['eta']**6:9.5f} {abs(r['R2'] / r['J2']):9.5f} {r['phi_eq_deg']:8.4f} {r['delta_rho_s']:13.6e}")


if __name__ == "__main__":
    main()

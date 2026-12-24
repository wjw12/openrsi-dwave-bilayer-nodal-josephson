#!/usr/bin/env python3
"""Independent tests of baseline.py and of the formulas in README.md."""
import json
from pathlib import Path

import numpy as np

import baseline as b
import scan


def report(name, value, limit):
    print(f"{'pass' if value <= limit else 'FAIL'}  {name}: {value:.2e} (limit {limit:.0e})")


def rejected(name, wrong):
    print(f"{'pass' if wrong else 'FAIL'}  rejected: {name}")


def matrix(xi, d1, d2, eta, phi):
    p = d2 * np.exp(1j * phi)
    return np.array([[xi, eta, d1, 0], [eta, xi, 0, p], [d1, 0, -xi, -eta], [0, np.conj(p), -eta, -xi]])


def energies(xi, d1, d2, eta, c, sign=-1.0):
    mean = xi**2 + eta**2 + 0.5 * (d1**2 + d2**2)
    rad = np.sqrt(0.25 * (d1**2 - d2**2) ** 2 + eta**2 * (4 * xi**2 + d1**2 + d2**2 + 2 * sign * d1 * d2 * c))
    return np.sqrt(mean + rad), np.sqrt(np.maximum(mean - rad, 0.0)), rad


def spectrum_error(sign, rng):
    worst = 0.0
    for _ in range(2000):
        xi, eta, phi = 2 * rng.normal(), rng.uniform(0, 0.5), rng.uniform(0, 2 * np.pi)
        d1, d2 = rng.uniform(-1, 1, 2)
        exact = np.linalg.eigvalsh(matrix(xi, d1, d2, eta, phi))[2:]
        high, low, _ = energies(xi, d1, d2, eta, np.cos(phi), sign)
        worst = max(worst, np.abs(exact - [low, high]).max())
    return worst


def xi_grid(e, tau, ct, c, n=12, ratio=2.0):
    """Half line xi > 0 (weights doubled) and chi, for sums over quasiparticle energies."""
    scale = 0.05 * max(np.hypot(e * np.sqrt(1 - c * c), np.pi * tau), 1e-8)
    x, w = b.panels(b.graded(scale, 2.0, ratio), n)
    y, v = b.panels(np.linspace(0, 1, 9), n)
    chi, w_chi = b.chi_rule(np.arccos(-ct - 2 * e * c), scale, n, ratio)
    return np.concatenate([x, 2 / y])[:, None], 2 * np.concatenate([w, 2 * v / y**2]), chi[None, :], w_chi


def gaps(chi, theta):
    half = np.radians(theta)
    return np.cos(chi / 2 + half), np.cos(chi / 2 - half)


def harmonics_from_energies(eta, tau, theta, n_phi=44):
    j1 = j2 = 0.0
    for phi, w in zip(*b.panels([0, np.pi], n_phi)):
        c, sn = np.cos(phi), np.sin(phi)
        xi, w_xi, chi, w_chi = xi_grid(eta**2, tau, b.cos2(theta), c)
        d1, d2 = gaps(chi, theta)
        high, low, rad = energies(xi, d1, d2, eta, c)
        if tau == 0:
            kernel = -1 / (2 * high * low * (high + low))
        else:
            kernel = (np.tanh(high / (2 * tau)) / high - np.tanh(low / (2 * tau)) / low) / (4 * rad)
        slope = w_xi @ (eta**2 * d1 * d2 * kernel) @ w_chi
        j1 -= w * 2 / np.pi * sn**2 * slope
        j2 -= w * 2 / np.pi * sn**2 * c * slope
    return j1, j2


def stiffness_from_energies(eta, tau, theta, c):
    xi, w_xi, chi, w_chi = xi_grid(eta**2, tau, b.cos2(theta), c)
    d1, d2 = gaps(chi, theta)
    thermal = sum(1 / np.cosh(np.minimum(E / (2 * tau), 350)) ** 2 / (4 * tau)
                  for E in energies(xi, d1, d2, eta, c)[:2])
    return 1 - 0.5 * float(w_xi @ thermal @ w_chi)


def harmonics_from_matrices(eta, tau, theta, cutoff=20.0, d_xi=0.05, n_k=48, n_phi=16):
    xi = np.arange(-cutoff + d_xi / 2, cutoff, d_xi)
    k = np.arange(n_k) * np.pi / (2 * n_k)
    d1, d2 = np.cos(2 * k), np.cos(2 * (k - np.radians(theta)))
    f = []
    for phi in 2 * np.pi * np.arange(n_phi // 2 + 1) / n_phi:
        H = np.array([[matrix(x, p, q, eta, phi) for p, q in zip(d1, d2)] for x in xi])
        E = np.linalg.eigvalsh(H)[..., 2:]
        f.append(-d_xi * np.sum(E / 2 + tau * np.log1p(np.exp(-E / tau))) / n_k)
    f = np.array(f + f[-2:0:-1])
    phis = 2 * np.pi * np.arange(n_phi) / n_phi
    j1, j2 = (-2 * np.mean(f * np.cos(m * phis)) for m in (1, 2))
    return j1 + eta**2 * b.cos2(theta) / (8 * cutoff**2), j2


def nodal_function(kappa, theta):
    """Limit of R2/eta^6 for eta -> 0 with tau = kappa eta^2."""
    k = kappa * b.sin2(theta)
    total = 0.0
    y, v = b.panels([0, 1], 64)
    for phi, w in zip(*b.panels([0, np.pi], 64)):
        z = np.sin(phi) * y
        log_cosh = z / 2 if k == 0 else k * (np.logaddexp(z / (2 * k), -z / (2 * k)) - np.log(2))
        total -= w * 2 / np.pi * np.cos(2 * phi) * np.sum(v * np.sin(phi) * 4 * z * log_cosh)
    return total / b.sin2(theta) ** 3


def main():
    rng = np.random.default_rng(1)
    report("spectrum with -2 eta^2 d1 d2 cos(phi) against 2000 diagonalizations", spectrum_error(-1.0, rng), 1e-12)
    rejected("spectrum with +2 eta^2 d1 d2 cos(phi)", spectrum_error(1.0, rng) > 0.1)

    points = json.loads(Path(__file__).with_name("results.json").read_text())["points"]
    absolute, relative, stiff = [], [], []
    for r in points:
        j1, j2 = harmonics_from_energies(r["eta"], r["tau"], r["theta_deg"])
        absolute += [abs(j1 - r["J1"]), abs(j2 - r["J2"])]
        relative += [abs(j2 / r["J2"] - 1)] + ([abs(j1 / r["J1"] - 1)] if r["theta_deg"] != 45 else [])
        if r["tau"] > 0:
            c = np.cos(np.radians(r["phi_eq_deg"]))
            stiff.append(abs(stiffness_from_energies(r["eta"], r["tau"], r["theta_deg"], c) - r["rho_s"]))
    report(f"J1, J2 at {len(points)} points from quasiparticle energies, absolute", max(absolute), 1e-12)
    report(f"J1, J2 at {len(points)} points from quasiparticle energies, relative", max(relative), 1e-9)
    report("rho_s from quasiparticle energies, absolute", max(stiff), 1e-12)

    exact = b.harmonics(0.3, 0.1, 40.0)
    brute = harmonics_from_matrices(0.3, 0.1, 40.0)
    report("J1 from 4x4 matrices, eta 0.3, tau 0.1, theta 40, relative", abs(brute[0] / exact[0] - 1), 1e-5)
    report("J2 from 4x4 matrices, eta 0.3, tau 0.1, theta 40, relative", abs(brute[1] / exact[1] - 1), 1e-5)
    rejected("negative J1 at 40 degrees", all(r["J1"] > 0 for r in points if r["theta_deg"] == 40))

    worst = 0.0
    for theta in (10.0, 25.0, 40.0, 45.0, 60.0):
        t = np.radians(theta)
        closed = (t / np.sin(2 * t) - np.pi / 4 * np.tan(t), 0.0, -np.pi / (16 * np.sin(2 * t)))
        worst = max(worst, np.abs(np.subtract(closed, b.coefficients(0.0, theta, n=14, ratio=1.8))).max())
    report("closed forms of a1, b1, b2 at tau = 0, five angles", worst, 1e-10)
    xi, w_xi, chi, w_chi = xi_grid(0.0, 0.0, 0.0, 0.0)
    d1, d2 = gaps(chi, 45.0)
    e0, e1 = np.sqrt(xi**2 + d1**2), np.sqrt(xi**2 + d2**2)
    b4 = 0.5 * w_xi @ ((d1 * d2) ** 2 * (e0**2 + 3 * e0 * e1 + e1**2) / (4 * (e0 * e1 * (e0 + e1)) ** 3)) @ w_chi
    report("fourth-order coefficient b_4 of arXiv:2607.00630 against pi/16", abs(b4 - np.pi / 16), 1e-9)

    for theta in (45.0, 40.0):
        joint1, joint2 = [], []
        for kappa in (0.0, 0.1, 0.3, 1.0):
            r = b.evaluate(0.01, kappa * 1e-4, theta, b.FINE)
            joint2.append(abs(r["R2"] / 1e-12 - nodal_function(kappa, theta)))
            joint1.append(abs(r["R1"] / 1e-12 - 5 * np.pi * b.cos2(theta) / (64 * b.sin2(theta) ** 3)))
        report(f"R2/eta^6 against nodal function, eta 0.01, tau = kappa eta^2, theta {theta:.0f}", max(joint2), 1e-4)
        report(f"R1/eta^6 against its limit, eta 0.01, tau = kappa eta^2, theta {theta:.0f}", max(joint1), 1e-4)
    tau = 1e-3
    for eta, theta in ((0.3, 40.0), (0.2, 45.0)):
        t, e = np.radians(theta), eta**2
        slope = (1 - b.stiffness(eta, tau, theta, 1.0, **b.FINE)) / (2 * np.log(2) * tau)
        formula = np.sqrt(1 + e / np.cos(t) ** 2) / (1 - e / np.sin(t) ** 2)
        report(f"low-temperature slope of rho_s at phi = 0, eta {eta}, theta {theta:.0f}, relative", abs(slope / formula - 1), 1e-4)

    first = scan.ratios(b.evaluate(0.01, 0.0, 45.0))
    third = scan.ratios(b.evaluate(0.35, 0.10, 40.0))
    second = scan.ratios(b.evaluate(0.50, 0.20, 40.0))
    print("pass" if all(scan.holds(k, v) for r in (first, second, third) for k, v in r.items()) else "FAIL",
          " claims A, B, C hold at three points")
    rejected("claim A with its constant reduced by 1 percent", not scan.holds("A", first["A"] / 0.99))
    rejected("claim A with the opposite sign of R2", not scan.holds("A", -first["A"]))
    rejected("claim B with its constant multiplied by 0.3", not scan.holds("B", second["B"] / 0.3))
    rejected("claim C with 8 replaced by 7", not scan.holds("C", third["C"] * 8 / 7))


if __name__ == "__main__":
    main()

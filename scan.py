#!/usr/bin/env python3
"""Numerical test of claims A, B, C of README.md.

python scan.py                    scan the domain
python scan.py THETA ETA TAU      test one point (degrees, dimensionless)
"""
import sys

import numpy as np

from baseline import COARSE, FINE, cos2, evaluate, sin2

BOUNDS = {"A": (0.0, 1.0), "B": (-1.0, 1.0), "C": (-1.0, 1.0)}


def ratios(row):
    """Each claim says that its ratio lies in the interval BOUNDS[claim]."""
    theta, tau, eta = row["theta_deg"], row["tau"], row["eta"]
    out = {"A": row["R2"] / (256.0 * eta**2 / (15.0 * np.pi**2 * sin2(theta) ** 2) * abs(row["b2"]) * eta**4)}
    if theta != 45.0:
        out["B"] = row["R1"] / (5.0 * np.pi * cos2(theta) / (64.0 * sin2(theta) ** 3) * eta**6)
    if tau > 0.0:
        out["C"] = (row["delta_rho_s"] - row["delta_rho_node"]) / (8.0 * eta**2 * tau)
    return out


def holds(claim, ratio):
    low, high = BOUNDS[claim]
    return low <= ratio <= high


def scan(theta, etas):
    extremes = {}
    for eta in etas:
        taus = np.concatenate([[0.0], eta**2 * np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0]), np.arange(0.005, 0.2001, 0.005)])
        for tau in np.unique(taus[taus <= 0.2]):
            for claim, value in ratios(evaluate(float(eta), float(tau), theta)).items():
                extremes.setdefault(claim, []).append((value, round(float(eta), 4), round(float(tau), 6)))
    return extremes


def main():
    if len(sys.argv) == 4:
        theta, eta, tau = map(float, sys.argv[1:])
        coarse, fine = (ratios(evaluate(eta, tau, theta, q)) for q in (COARSE, FINE))
        for claim, value in fine.items():
            print(f"claim {claim}: ratio {value:.8f}, allowed {BOUNDS[claim]}, "
                  f"holds: {holds(claim, value)}, two grids differ by {abs(value - coarse[claim]):.1e}")
        return
    for theta in (45.0, 40.0):
        for claim, values in scan(theta, np.arange(0.01, 0.5001, 0.01)).items():
            print(f"theta {theta:.0f}  claim {claim}: {len(values)} points, allowed {BOUNDS[claim]}, "
                  f"min (ratio, eta, tau) = {min(values)}, max = {max(values)}")


if __name__ == "__main__":
    main()

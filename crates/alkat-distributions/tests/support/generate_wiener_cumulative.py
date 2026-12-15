#!/usr/bin/env python3
"""Generate ordinary-region Wiener5/7 log CDF and log survival fixtures.

This oracle integrates a fixed-drift spectral tail analytically in time,
then averages it and the independent hitting probability with high-precision
Gauss-Hermite and Gauss-Legendre rules. Rule agreement checks convergence.
This is a numerical reference rather than a ball enclosure.
"""

from functools import lru_cache

import mpmath as mp

mp.mp.dps = 45
A, TAU, BETA, DELTA = map(mp.mpf, ("1.35", "0.23", "0.43", "0.65"))


@lru_cache(None)
def rule(order, kind):
    nodes, weights = mp.gauss_quadrature(order, kind)
    if kind == "hermite":
        return [(x * mp.sqrt(2), w / mp.sqrt(mp.pi)) for x, w in zip(nodes, weights)]
    return [(x / 2, w / 2) for x, w in zip(nodes, weights)]


def average(t, sv, sw, st, lower, order):
    normal = rule(2 * order, "hermite") if sv else [(0, 1)]
    start = rule(order, "legendre") if sw else [(0, 1)]
    time = rule(order, "legendre") if st else [(0, 1)]
    cdf, tail = 0, 0
    for z, wz in normal:
        v = (DELTA + sv * z) * (-1 if lower else 1)
        for x, wx in start:
            w = BETA + sw * x
            w = 1 - w if lower else w
            mass = mp.expm1(-2 * A * v * w) / mp.expm1(-2 * A * v) if v else w
            q = 1 - w
            rates = [(v * v + (n * mp.pi / A) ** 2) / 2 for n in range(1, 21)]
            coefficients = [n * mp.sin(n * mp.pi * q) / k for n, k in enumerate(rates, 1)]
            for u, wu in time:
                dt = t - TAU - st * (u + mp.mpf("0.5"))
                h = mp.pi / A**2 * mp.exp(A * v * q) * mp.fsum(
                    c * mp.exp(-k * dt) for c, k in zip(coefficients, rates)
                )
                factor = wz * wx * wu
                cdf += factor * (mass - h)
                tail += factor * h
    return mp.log(cdf), mp.log(tail)


if __name__ == "__main__":
    print("rt,s_delta,s_beta,s_tau,lower,log_cdf,log_survival")
    for rt, sv, sw, st, lower in [
        ("0.78", "0.45", "0", "0", 0),
        ("1.8", "0.45", "0", "0", 1),
        ("0.78", "0", "0.17", "0.22", 0),
        ("0.78", "0.45", "0.17", "0.22", 1),
        ("1.8", "0.45", "0.17", "0.22", 0),
    ]:
        params = (*map(mp.mpf, (rt, sv, sw, st)), lower)
        a = average(*params, 16)
        b = average(*params, 20)
        assert max(abs(x - y) for x, y in zip(a, b)) < mp.mpf("1e-16"), (params, a, b)
        print(rt, sv, sw, st, lower, *(mp.nstr(value, 25) for value in b), sep=",")

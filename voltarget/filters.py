"""Numba filter shared by GJR-GARCH, jump GARCH with a separate jump channel and ARJI.

Returns are scaled by 100 before they reach the filter. The conditional variance has a diffusive part ``hc`` and a
jump part ``hj``; a return is a mixture of a diffusive normal shock and a normal jump with mean ``m`` and variance
``s**2`` (both in units of ``sqrt(h)``), and the jump probability ``pi`` follows the ARJI recursion
``pi' = (1 - prho) pbar + (prho - pg) pi + pg w`` with ``w`` the posterior probability that today was a jump.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@nb.njit(cache=True)
def _t_logpdf(e, h, nu):
    return (
        math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(math.pi * (nu - 2.0))
        - 0.5 * math.log(h)
        - 0.5 * (nu + 1.0) * math.log(1.0 + e * e / ((nu - 2.0) * h))
    )


@nb.njit(cache=True)
def _posterior(u, pi, m, sj):
    a = math.log(1.0 - pi) - 0.5 * u * u
    z = (u - m) / sj
    b = math.log(pi) - 0.5 * z * z - math.log(sj)
    top = max(a, b)
    lse = top + math.log(math.exp(a - top) + math.exp(b - top))
    return lse, math.exp(b - lse)


@nb.njit(cache=True)
def run(r, mu, omega, alpha, gamma, beta, nu, pbar, m, s, rho, aj, gj, prho, pg, student, h0):
    """Filter a return path.

    ``h[t]``, ``pis[t]`` are the variance scale and jump probability for day ``t`` given data up to ``t - 1``;
    ``hc_next[t]``, ``hj_next[t]``, ``pi_next[t]`` are the states after observing day ``t``, i.e. the inputs of the
    forecast made at the close of day ``t``.
    """
    n = r.shape[0]
    ll = np.empty(n)
    h = np.empty(n)
    w = np.zeros(n)
    pis = np.zeros(n)
    hc_next = np.empty(n)
    hj_next = np.empty(n)
    pi_next = np.zeros(n)
    hc = h0
    hj = 0.0
    pi = pbar
    sj = math.sqrt(1.0 + s * s)
    for t in range(n):
        ht = hc + hj
        if ht < 1e-12:
            ht = 1e-12
        h[t] = ht
        pis[t] = pi
        sd = math.sqrt(ht)
        e = r[t] - mu
        if pbar > 0.0:
            lse, wt = _posterior(e / sd + pi * m, pi, m, sj)
            ll[t] = lse - LOG_SQRT_2PI - 0.5 * math.log(ht)
        elif student:
            ll[t] = _t_logpdf(e, ht, nu)
            wt = 0.0
        else:
            ll[t] = -LOG_SQRT_2PI - 0.5 * math.log(ht) - 0.5 * e * e / ht
            wt = 0.0
        w[t] = wt
        neg = 1.0 if e < 0.0 else 0.0
        e2 = e * e
        hc = omega + beta * hc + (alpha + gamma * neg) * (1.0 - wt) * e2
        hj = rho * hj + (aj + gj * neg) * wt * e2
        if pbar > 0.0:
            pi = (1.0 - prho) * pbar + (prho - pg) * pi + pg * wt
        hc_next[t] = hc
        hj_next[t] = hj
        pi_next[t] = pi
    return ll, h, w, pis, hc_next, hj_next, pi_next


@nb.njit(cache=True)
def simulate(n, mu, omega, alpha, gamma, beta, nu, pbar, m, s, rho, aj, gj, prho, pg, student, hc0, hj0, pi0, seed):
    """Simulate ``n`` days starting from the state (hc0, hj0, pi0) with the same recursion as ``run``."""
    np.random.seed(seed)
    out = np.empty(n)
    hc = hc0
    hj = hj0
    pi = pi0
    sj = math.sqrt(1.0 + s * s)
    for t in range(n):
        sd = math.sqrt(hc + hj)
        if pbar > 0.0:
            if np.random.random() < pi:
                x = m + sj * np.random.standard_normal()
            else:
                x = np.random.standard_normal()
            e = sd * (x - pi * m)
            _, wt = _posterior(x, pi, m, sj)
        elif student:
            e = sd * np.random.standard_t(nu) * math.sqrt((nu - 2.0) / nu)
            wt = 0.0
        else:
            e = sd * np.random.standard_normal()
            wt = 0.0
        out[t] = mu + e
        neg = 1.0 if e < 0.0 else 0.0
        e2 = e * e
        hc = omega + beta * hc + (alpha + gamma * neg) * (1.0 - wt) * e2
        hj = rho * hj + (aj + gj * neg) * wt * e2
        if pbar > 0.0:
            pi = (1.0 - prho) * pbar + (prho - pg) * pi + pg * wt
    return out

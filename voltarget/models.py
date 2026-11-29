"""GJR-GARCH, jump GARCH with a separate jump channel and ARJI: estimation and multi-day variance forecasts.

The estimation code is the one of the commodity-aftershocks project (parts 2 and 3), restricted to the models used here.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from . import filters

SCALE = 100.0
ORDER = ("gjr_n", "gjr_t", "jump_equal", "jump_split", "arji_equal", "arji_split")
DYNAMIC = ("arji_equal", "arji_split")
STUDENT = ("gjr_t",)

BASE = ("mu", "omega", "alpha", "gamma", "beta")
JUMP = ("pi", "m", "s")
FREE = {
    "gjr_n": BASE,
    "gjr_t": BASE + ("nu",),
    "jump_equal": BASE + JUMP,
    "jump_split": BASE + JUMP + ("rho", "aj", "gj"),
    "arji_equal": BASE + JUMP + ("prho", "pshare"),
    "arji_split": BASE + JUMP + ("rho", "aj", "gj", "prho", "pshare"),
}

BOUNDS = {
    "mu": (-1.0, 1.0),
    "omega": (1e-6, 5.0),
    "alpha": (0.0, 0.5),
    "gamma": (-0.3, 0.5),
    "beta": (0.0, 0.9995),
    "nu": (2.2, 100.0),
    "pi": (1e-4, 0.5),
    "m": (-3.0, 3.0),
    "s": (0.3, 12.0),
    "rho": (0.0, 0.9995),
    "aj": (0.0, 1.5),
    "gj": (-1.5, 1.5),
    "prho": (0.0, 0.999),
    "pshare": (0.0, 1.0),
}

DEFAULTS = {
    "mu": 0.0,
    "omega": 0.02,
    "alpha": 0.05,
    "gamma": 0.0,
    "beta": 0.92,
    "nu": 1e6,
    "pi": 0.0,
    "m": 0.0,
    "s": 1.0,
    "rho": 0.0,
    "aj": 0.0,
    "gj": 0.0,
    "prho": 0.0,
    "pshare": 0.0,
}

LIMIT = 0.999


@dataclass
class Fit:
    model: str
    params: dict
    loglik: float
    nobs: int
    h0: float

    @property
    def k(self) -> int:
        return len(FREE[self.model])

    @property
    def aic(self) -> float:
        return 2.0 * self.k - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * math.log(self.nobs) - 2.0 * self.loglik


def full_params(model: str, values: dict) -> dict:
    p = dict(DEFAULTS)
    p.update(values)
    if model in ("jump_equal", "arji_equal"):
        p["rho"], p["aj"], p["gj"] = p["beta"], p["alpha"], p["gamma"]
    p["pg"] = p["prho"] * p["pshare"]
    return p


def mixture_moments(p: dict, pi: float | np.ndarray | None = None):
    pi = p["pi"] if pi is None else pi
    m, s = p["m"], p["s"]
    return 1.0 + pi * (m * m + s * s) - (pi * m) ** 2


def feedback_matrix(p: dict) -> np.ndarray:
    if p["pi"] <= 0.0:
        return np.array([[p["beta"] + p["alpha"] + 0.5 * p["gamma"], 0.0], [0.0, 0.0]])
    a = (p["alpha"] + 0.5 * p["gamma"]) * (1.0 - p["pi"])
    b = (p["aj"] + 0.5 * p["gj"]) * p["pi"] * (1.0 + p["m"] ** 2 + p["s"] ** 2)
    return np.array([[p["beta"] + a, a], [b, p["rho"] + b]])


def persistence(p: dict) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(feedback_matrix(p)))))


def penalty(p: dict) -> float:
    gap = max(0.0, persistence(p) - LIMIT) + max(0.0, -(p["alpha"] + p["gamma"])) + max(0.0, -(p["aj"] + p["gj"]))
    return 1e6 * gap * gap


def valid(p: dict) -> bool:
    return penalty(p) == 0.0


def half_life(x: float) -> float:
    return math.log(0.5) / math.log(x) if 0.0 < x < 1.0 else float("inf")


def loglik_path(r: np.ndarray, model: str, p: dict, h0: float):
    return filters.run(
        np.asarray(r, float),
        p["mu"],
        p["omega"],
        p["alpha"],
        p["gamma"],
        p["beta"],
        p["nu"],
        p["pi"],
        p["m"],
        p["s"],
        p["rho"],
        p["aj"],
        p["gj"],
        p["prho"],
        p["pg"],
        model in STUDENT,
        h0,
    )


def _objective(x, r, model, names, h0):
    p = full_params(model, dict(zip(names, x)))
    pen = penalty(p)
    if p["alpha"] + p["gamma"] < 0.0 or p["aj"] + p["gj"] < 0.0:
        p["gamma"] = max(p["gamma"], -p["alpha"])
        p["gj"] = max(p["gj"], -p["aj"])
    total = loglik_path(r, model, p, h0)[0].sum()
    if not np.isfinite(total):
        return 1e10
    return -float(total) + pen


def _starts(model: str, var: float, mean: float) -> list[dict]:
    base = {"mu": mean, "omega": 0.03 * var, "alpha": 0.05, "gamma": 0.02, "beta": 0.92, "nu": 6.0}
    jump = {"pi": 0.05, "m": 0.0, "s": 2.5}
    split = {"rho": 0.6, "aj": 0.05, "gj": 0.0}
    dyn = {"prho": 0.9, "pshare": 0.3}
    if model in ("gjr_n", "gjr_t"):
        return [base, {**base, "alpha": 0.08, "beta": 0.88, "omega": 0.05 * var}]
    out = [{**base, **jump, **split, **dyn}, {**base, **jump, **split, **dyn, "pi": 0.02, "s": 4.0, "beta": 0.95, "omega": 0.02 * var, "rho": 0.9, "aj": 0.02}]
    return out


def fit(r: np.ndarray, model: str, warm: dict | None = None, h0: float | None = None, extra: list[dict] | None = None, scaled: bool = False) -> Fit:
    r = np.asarray(r, float) if scaled else SCALE * np.asarray(r, float)
    var = float(np.var(r))
    h0 = var if h0 is None else h0
    names = FREE[model]
    bounds = [BOUNDS[n] for n in names]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    starts = (extra or []) + ([dict(warm)] if warm else _starts(model, var, float(np.mean(r))))
    best = None
    for start in starts:
        x0 = np.clip(np.array([start.get(n, DEFAULTS[n]) for n in names], float), lo + 1e-6, hi - 1e-6)
        if _objective(x0, r, model, names, h0) >= 1e10:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(_objective, x0, args=(r, model, names, h0), method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise RuntimeError(f"no valid starting point for {model}")
    params = dict(zip(names, map(float, best.x)))
    ll = float(loglik_path(r, model, full_params(model, params), h0)[0].sum())
    return Fit(model, params, ll, len(r), h0)


def nested_starts(model: str, fits: dict) -> list[dict]:
    out = []
    if model == "jump_equal" and "gjr_n" in fits:
        g = fits["gjr_n"].params
        out.append({**g, "beta": min(g["beta"], 0.95) - 0.02, "pi": 0.03, "m": 0.0, "s": 2.5})
    if model == "jump_split" and "jump_equal" in fits:
        e = fits["jump_equal"].params
        out.append({**e, "rho": e["beta"], "aj": e["alpha"], "gj": e["gamma"]})
        out.append({**e, "rho": 0.7, "aj": e["alpha"] + 0.05, "gj": 0.0})
    if model == "arji_equal" and "jump_equal" in fits:
        e = fits["jump_equal"].params
        out.append({**e, "prho": 0.0, "pshare": 0.0})
        out.append({**e, "prho": 0.9, "pshare": 0.2})
    if model == "arji_split":
        if "jump_split" in fits:
            sp = fits["jump_split"].params
            out.append({**sp, "prho": 0.0, "pshare": 0.0})
            out.append({**sp, "prho": 0.9, "pshare": 0.2})
            out.append({**sp, "prho": 0.98, "pshare": 0.05})
        if "arji_equal" in fits:
            e = fits["arji_equal"].params
            out.append({**e, "rho": e["beta"], "aj": e["alpha"], "gj": e["gamma"]})
    return out


def fit_family(r: np.ndarray, names=ORDER, warm: dict | None = None) -> dict:
    need = set(names)
    if "arji_split" in need:
        need |= {"jump_split", "arji_equal"}
    if "arji_equal" in need or "jump_split" in need:
        need.add("jump_equal")
    if "jump_equal" in need:
        need.add("gjr_n")
    fits = {}
    for m in ORDER:
        if m in need:
            prior = (warm or {}).get(m)
            extra = nested_starts(m, fits)
            fits[m] = fit(r, m, prior, extra=extra[:1] if prior else extra)
    return fits


def filtered(r: np.ndarray, f: Fit) -> dict:
    """Filter ``r`` with fitted parameters; arrays are in return units (not scaled by 100)."""
    p = full_params(f.model, f.params)
    ll, h, w, pis, hc, hj, pin = loglik_path(SCALE * np.asarray(r, float), f.model, p, f.h0)
    s2 = SCALE**2
    kappa = mixture_moments(p, pis) if p["pi"] > 0 else np.ones_like(h)
    return {"ll": ll - math.log(SCALE), "var": kappa * h / s2, "w": w, "pi": pis, "hc_next": hc / s2, "hj_next": hj / s2, "pi_next": pin}


def _recursion(p: dict, horizon: int, grid: np.ndarray, nx: int = 1601) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of the exact multi-day variance forecast on a grid of jump probabilities.

    Given the jump probability path, both variance channels are linear in their starting values, and the jump
    probability is a Markov chain of its own (``pi' = c + d pi + pg w(x, pi)``). So for every lead ``k``

        E[kappa(pi_k) h_k | hc_0, hj_0, pi_0] = g_k(pi_0) . (hc_0, hj_0) + c_k(pi_0),

    and ``g_k``, ``c_k`` follow from ``g_{k-1}``, ``c_{k-1}`` by integrating over tomorrow's standardized shock ``x``
    (a mixture of a standard normal and a normal jump). Returns ``G`` (grid x 2) and ``C`` (grid), the sums over
    ``k = 1..horizon-1``; the ``k = 0`` term is ``kappa(pi_0) h_0`` and is added exactly by the caller.
    """
    m, s = p["m"], p["s"]
    sj = math.sqrt(1.0 + s * s)
    x = np.linspace(-12.0 * sj - abs(m), 12.0 * sj + abs(m), nx)
    q = grid[:, None]
    phi0 = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    phij = np.exp(-0.5 * ((x - m) / sj) ** 2) / (sj * math.sqrt(2.0 * math.pi))
    dens = (1.0 - q) * phi0 + q * phij
    w = q * phij / dens
    z = x - q * m
    z2 = z * z
    neg = z < 0.0
    A = (p["alpha"] + p["gamma"] * neg) * (1.0 - w) * z2
    B = (p["aj"] + p["gj"] * neg) * w * z2
    prob = dens * np.gradient(x)
    prob /= prob.sum(axis=1, keepdims=True)
    pi_next = (1.0 - p["prho"]) * p["pi"] + (p["prho"] - p["pg"]) * q + p["pg"] * w
    kappa = mixture_moments(p, grid)
    g = np.column_stack([kappa, kappa])
    c = np.zeros(len(grid))
    G, C = np.zeros_like(g), np.zeros_like(c)
    omega = p["omega"] / SCALE**2
    for _ in range(horizon - 1):
        g1 = np.interp(pi_next, grid, g[:, 0])
        g2 = np.interp(pi_next, grid, g[:, 1])
        ci = np.interp(pi_next, grid, c)
        g = np.column_stack([(prob * (g1 * (p["beta"] + A) + g2 * B)).sum(axis=1), (prob * (g1 * A + g2 * (p["rho"] + B))).sum(axis=1)])
        c = (prob * (ci + g1 * omega)).sum(axis=1)
        G += g
        C += c
    return G, C


def horizon_variance(f: Fit, path: dict, horizon: int) -> np.ndarray:
    """Average daily return variance over the next ``horizon`` days, forecast at the close of each day of ``path``.

    Without jumps this is the usual GJR mean reversion (``E 1{z<0} z^2 = 1/2`` for a symmetric shock). With jumps
    it is the exact conditional expectation of the jump GARCH / ARJI recursion, computed by ``_recursion`` on a grid
    of jump probabilities (the only approximation is linear interpolation on that grid).
    """
    p = full_params(f.model, f.params)
    hc, hj, pi = path["hc_next"], path["hj_next"], path["pi_next"]
    if p["pi"] <= 0.0:
        phi = p["alpha"] + 0.5 * p["gamma"] + p["beta"]
        omega = p["omega"] / SCALE**2
        total, h = np.zeros_like(hc), hc + hj
        for _ in range(horizon):
            total += h
            h = omega + phi * h
        return total / horizon
    if p["prho"] == 0.0 and p["pg"] == 0.0:
        grid = np.array([p["pi"]])
    else:
        d = p["prho"] - p["pg"]
        lo = (1.0 - p["prho"]) * p["pi"] / (1.0 - d) if d < 1.0 else 0.0
        hi = ((1.0 - p["prho"]) * p["pi"] + p["pg"]) / (1.0 - d) if d < 1.0 else 1.0
        grid = np.linspace(max(min(lo, pi.min(), p["pi"]), 1e-8), min(max(hi, pi.max(), p["pi"]), 1.0 - 1e-8), 161)
    G, C = _recursion(p, horizon, grid)
    first = mixture_moments(p, pi) * (hc + hj)
    return (first + np.interp(pi, grid, G[:, 0]) * hc + np.interp(pi, grid, G[:, 1]) * hj + np.interp(pi, grid, C)) / horizon

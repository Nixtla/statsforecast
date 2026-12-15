__all__ = ['garch_model', 'garch_forecast']


import numpy as np
from scipy.optimize import minimize

from ._lib import garch as _garch


def generate_garch_data(n, w, alpha, beta):
    alpha = np.asarray(alpha)
    beta = np.asarray(beta)
    p = len(alpha)
    q = len(beta)

    if w < 0 or any(alpha < 0) or any(beta < 0):
        raise ValueError("Coefficients must be nonnegative")
    if sum(alpha) + sum(beta) >= 1:
        raise ValueError(
            "Sum of coefficients of lagged versions of the series and lagged "
            "versions of volatility must be less than 1"
        )

    y = np.zeros(n)
    sigma2 = np.zeros(n)
    np.random.seed(1)

    if q != 0:
        sigma2[:q] = 1.0
    y[:p] = np.random.randn(p)

    alpha_rev = alpha[::-1]
    beta_rev = beta[::-1]

    start = max(p, q)
    for k in range(start, n):
        psum = np.sum(alpha_rev * y[k - p:k] ** 2)
        result = w + psum
        if q != 0:
            qsum = np.sum(beta_rev * sigma2[k - q:k])
            result += qsum
        sigma2[k] = result
        y[k] = np.random.randn() * np.sqrt(sigma2[k])
    return y


def garch_sigma2(x0, x, p, q):
    return _garch.compute_sigma2(np.asarray(x0, dtype=np.float64),
                                 np.asarray(x, dtype=np.float64), p, q)


def garch_loglik(x0, x, p, q):
    return _garch.loglik(np.asarray(x0, dtype=np.float64),
                         np.asarray(x, dtype=np.float64), p, q)


def garch_cons(x0):
    return _garch.constraint_value(np.asarray(x0, dtype=np.float64))


def garch_model(x, p, q):
    if any(
        isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer))
        for order in (p, q)
    ) or p < 1 or q < 0:
        raise ValueError("GARCH requires integer orders p >= 1 and q >= 0.")
    p, q = int(p), int(q)
    x = np.asarray(x, dtype=np.float64)
    burn = max(p, q)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("GARCH requires a finite one-dimensional series.")
    if x.size <= burn:
        raise ValueError("GARCH requires more than max(p, q) observations.")

    magnitude = np.max(np.abs(x))
    if magnitude == 0:
        raise ValueError("GARCH cannot estimate positive variance for an all-zero series.")
    scaled = x / magnitude
    rms = np.sqrt(np.mean(scaled**2))
    scaled /= rms
    with np.errstate(over="ignore", under="ignore"):
        scale2 = (magnitude * rms) ** 2
    if not np.isfinite(scale2) or scale2 == 0:
        raise ValueError("GARCH variance scale is out of range; rescale the series.")

    n_lags = p + q
    x0 = np.r_[0.5, np.full(n_lags, 0.5 / n_lags)]
    bounds = [(1e-8, None)] + [(0.0, None)] * n_lags
    # SLSQP treats an inequality of zero as feasible; leave room for its tolerance.
    margin = 1e-6
    constraints = {"type": "ineq", "fun": lambda params: garch_cons(params) - margin}

    def obj(params):
        return _garch.loglik(params, scaled, p, q) / (x.size - burn)

    result = minimize(
        obj,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )

    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"GARCH optimization failed: {result.message}")
    coeff = result.x.copy()
    if (
        not np.all(np.isfinite(coeff))
        or coeff[0] <= 0
        or np.any(coeff[1:] < 0)
        or garch_cons(coeff) <= 0
    ):
        raise ValueError("GARCH optimization returned inadmissible coefficients.")

    sigma2 = garch_sigma2(coeff, scaled, p, q)
    with np.errstate(over="ignore", under="ignore"):
        coeff[0] *= scale2
        sigma2 *= scale2
    if not np.isfinite(coeff[0]) or coeff[0] <= 0 or not (
        np.all(np.isfinite(sigma2)) and np.all(sigma2[burn:] > 0)
    ):
        raise ValueError("GARCH variance scale is out of range, so rescale the series.")

    fitted = np.zeros(x.size)
    fitted[:p] = np.nan

    res = {
        "p": p,
        "q": q,
        "coeff": coeff,
        "message": result.message,
        "y_vals": x[-p:],
        "sigma2_vals": sigma2[-q:] if q > 0 else np.array([]),
        "filtered_sigma2": sigma2,
        "fitted": fitted,
    }

    return res


def garch_forecast(mod, h):
    p = mod["p"]
    q = mod["q"]

    w = mod["coeff"][0]
    alpha_rev = mod["coeff"][1 : (p + 1)][::-1]
    beta_rev = mod["coeff"][(p + 1):][::-1]

    # E[y_t^2 | y_1..y_T]: the observed squares in-sample and the variance
    # forecast for future steps
    y2_vals = np.empty(h + p)
    y2_vals[:p] = mod["y_vals"] ** 2
    sigma2_vals = np.empty(h + q)
    sigma2_vals[:q] = mod["sigma2_vals"]

    for k in range(h):
        sigma2hat = (
            w + alpha_rev @ y2_vals[k : p + k] + beta_rev @ sigma2_vals[k : q + k]
        )
        y2_vals[p + k] = sigma2hat
        sigma2_vals[q + k] = sigma2hat

    # the conditional mean of a zero-mean GARCH process is 0 at every horizon
    res = {"mean": np.zeros(h), "sigma2": sigma2_vals[q:], "fitted": mod["fitted"]}

    return res

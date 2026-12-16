import warnings
from math import log, pi

import numpy as np
import pytest
import statsforecast.garch as garch
from scipy.optimize import OptimizeResult
from statsforecast.garch import (
    garch_cons,
    garch_forecast,
    garch_loglik,
    garch_model,
    garch_sigma2,
    generate_garch_data,
)

warnings.simplefilter("ignore")


@pytest.fixture
def garch_data_2_2():
    """Generate GARCH(2,2) data for testing."""

    def _make_data(n):
        w = 0.5
        alpha = np.array([0.1, 0.2])
        beta = np.array([0.3, 0.1])
        return generate_garch_data(n, w, alpha, beta)

    return _make_data


@pytest.mark.parametrize("p,q", [(2, 2), (1, 2), (2, 1), (2, 0)])
def test_garch_filter_and_zero_mean_loglik(p, q):
    # A nonzero sample mean catches demeaning anywhere in the filter or likelihood.
    x = np.array([2.0, -1.0, 3.0, 1.0, -0.5])
    omega, alpha, beta = 0.2, [0.18, 0.07][:p], [0.35, 0.12][:q]
    coeff = [omega, *alpha, *beta]
    burn = max(p, q)
    expected = [np.mean(x**2)] * burn
    nll = 0.0
    for t in range(burn, len(x)):
        variance = (
            omega
            + sum(a * x[t - i] ** 2 for i, a in enumerate(alpha, 1))
            + sum(b * expected[t - j] for j, b in enumerate(beta, 1))
        )
        expected.append(variance)
        nll += (log(2 * pi * variance) + x[t] ** 2 / variance) / 2
    np.testing.assert_allclose(garch_sigma2(coeff, x, p, q), expected)
    assert garch_loglik(coeff, x, p, q) == pytest.approx(nll)


def test_garch_cons():
    x0 = np.array([0.5, 0.3, 0.4])

    assert garch_cons(x0) == pytest.approx(0.3)


@pytest.mark.parametrize("p,q", [(1, 1), (2, 2), (2, 1), (1, 2), (2, 0)])
def test_garch_forecast_variance_recursion(p, q):
    omega, alpha, beta = 0.2, [0.18, 0.07][:p], [0.35, 0.12][:q]
    y = [1.5, -2.0][-p:]
    sigma2 = [0.4, 1.3][-q:] if q else []
    mod = {
        "p": p,
        "q": q,
        "coeff": [omega, *alpha, *beta],
        "y_vals": np.array(y),
        "sigma2_vals": sigma2,
        "fitted": np.zeros(len(y)),
    }
    h = 8
    fcst = garch_forecast(mod, h)
    moments = {i - p: v**2 for i, v in enumerate(y)}
    variances = {j - q: v for j, v in enumerate(sigma2)}
    for t in range(h):
        variance = (
            omega
            + sum(a * moments[t - i] for i, a in enumerate(alpha, 1))
            + sum(b * variances[t - j] for j, b in enumerate(beta, 1))
        )
        moments[t] = variances[t] = variance
    np.testing.assert_allclose(fcst["sigma2"], [variances[t] for t in range(h)])
    np.testing.assert_array_equal(fcst["mean"], np.zeros(h))


@pytest.mark.parametrize(
    "x,p,q,message",
    [
        ([1, 2, 3], 0, 1, "requires orders"),
        ([1, 2, np.nan], 1, 1, "finite"),
        ([1, 2], 1, 2, "more than"),
        ([0, 0, 0], 1, 1, "all zeros"),
    ],
)
def test_garch_rejects_invalid_input(x, p, q, message):
    with pytest.raises(ValueError, match=message):
        garch_model(x, p, q)


def test_garch_raises_when_optimization_fails(monkeypatch):
    result = OptimizeResult(success=False, x=np.array([0.5, 0.1, 0.2]), message="test")
    monkeypatch.setattr(garch, "minimize", lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match="optimization failed"):
        garch_model([1, 2, 3], 1, 1)


def test_garch_fit_rescales_variances(garch_data_2_2):
    y = garch_data_2_2(1000)
    scale = 1e-6
    ref = garch_model(y, 2, 2)
    small = garch_model(scale * y, 2, 2)
    np.testing.assert_allclose(small["coeff"][0] / scale**2, ref["coeff"][0], rtol=1e-4)
    np.testing.assert_allclose(small["coeff"][1:], ref["coeff"][1:], atol=1e-5)
    np.testing.assert_allclose(
        small["filtered_sigma2"] / scale**2, ref["filtered_sigma2"], rtol=1e-4
    )
    np.testing.assert_allclose(
        garch_forecast(small, 5)["sigma2"] / scale**2,
        garch_forecast(ref, 5)["sigma2"],
        rtol=1e-4,
    )


# Reference coefficients from arch 9.0.0:
# arch_model(y, mean="Zero", p=p, q=q, rescale=False).fit(
#     backcast=np.mean(y**2), first_obs=max(p, q), options={"ftol": 1e-13}
# )
# arch starts the recursion one step earlier, so the estimates differ slightly.
@pytest.mark.parametrize(
    "p,q,arch_coeff",
    [
        (1, 1, [0.32553846, 0.19400036, 0.59987064]),
        (2, 1, [0.52800804, 0.09112955, 0.30335203, 0.28754295]),
        (1, 2, [0.32391535, 0.19376727, 0.60112224, 0.0]),
        (1, 0, [1.3534225, 0.12098833]),
    ],
)
def test_garch_coefficients_vs_arch(garch_data_2_2, p, q, arch_coeff):
    coeff = garch_model(garch_data_2_2(1000), p, q)["coeff"]
    np.testing.assert_allclose(coeff, arch_coeff, rtol=0.02, atol=0.002)

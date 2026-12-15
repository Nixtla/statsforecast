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
def garch_data():
    """Generate GARCH(1,1) data for testing."""
    n = 100
    w = 0.5
    alpha = np.array([0.3])
    beta = np.array([0.4])
    return generate_garch_data(n, w, alpha, beta)


@pytest.fixture
def garch_data_2_2():
    """Generate GARCH(2,2) data for testing."""

    def _make_data(n):
        w = 0.5
        alpha = np.array([0.1, 0.2])
        beta = np.array([0.3, 0.1])
        return generate_garch_data(n, w, alpha, beta)

    return _make_data


def test_generate_garch_data(garch_data_2_2):
    garch_data = garch_data_2_2(100)
    assert len(garch_data) == 100
    assert isinstance(garch_data, np.ndarray)


def test_garch_model_1_1(garch_data_2_2):
    garch_data = garch_data_2_2(100)
    mod = garch_model(garch_data, 1, 1)

    assert "coeff" in mod
    assert len(mod["coeff"]) == 3


def test_garch_model_2_2(garch_data_2_2):
    garch_data = garch_data_2_2(100)
    mod = garch_model(garch_data, 2, 2)

    assert "coeff" in mod
    assert len(mod["coeff"]) == 5


@pytest.mark.parametrize("p,q", [(2, 2), (1, 2), (2, 1), (2, 0)])
def test_garch_filter_and_zero_mean_loglik(p, q):
    # Nonzero sample mean distinguishes the documented model from demeaning
    # only the current observation in the likelihood.
    x = np.array([2.0, -1.0, 3.0, 1.0, -0.5])
    omega, alpha, beta = 0.2, [0.18, 0.07][:p], [0.35, 0.12][:q]
    coeff = [omega, *alpha, *beta]
    burn = max(p, q)
    expected = [np.var(x)] * burn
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

    cons_val = garch_cons(x0)

    assert isinstance(cons_val, (float, np.floating, np.ndarray))


def test_garch_forecast(garch_data_2_2):
    garch_data = garch_data_2_2(100)
    mod = garch_model(garch_data, 1, 1)
    h = 10

    fcst = garch_forecast(mod, h)

    assert isinstance(fcst, dict)
    assert "mean" in fcst
    assert "sigma2" in fcst
    assert len(fcst["mean"]) == h
    assert len(fcst["sigma2"]) == h
    np.testing.assert_array_equal(fcst["mean"], np.zeros(h))
    # GARCH(1,1) closed form: s_{T+k+1} = w (1 - r^k) / (1 - r) + r^k s_{T+1}, r = a + b
    w, a, b = mod["coeff"]
    s1 = w + a * mod["y_vals"][-1] ** 2 + b * mod["sigma2_vals"][-1]
    r = a + b
    k = np.arange(h)
    np.testing.assert_allclose(fcst["sigma2"], w * (1 - r**k) / (1 - r) + r**k * s1)


@pytest.mark.parametrize("p,q", [(2, 2), (2, 1), (1, 2), (2, 0)])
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
        ([1, 2, 3], 0, 1, "integer orders"),
        ([1, 2, 3], 1, -1, "integer orders"),
        ([1, 2, 3], 1.5, 0, "integer orders"),
        ([1, 2, 3], True, 0, "integer orders"),
        ([], 1, 0, "more than"),
        ([1, 2], 1, 2, "more than"),
        ([[1, 2], [3, 4]], 1, 1, "one-dimensional"),
        ([1, 2, np.nan], 1, 1, "finite"),
        ([1, 2, np.inf], 1, 1, "finite"),
        ([0, 0, 0], 1, 1, "all-zero"),
    ],
)
def test_garch_rejects_invalid_input(x, p, q, message):
    with pytest.raises(ValueError, match=message):
        garch_model(x, p, q)


@pytest.mark.parametrize(
    "success,fun,coeff,message",
    [
        (False, 1.0, [0.5, 0.1, 0.2], "optimization failed"),
        (True, np.inf, [0.5, 0.1, 0.2], "optimization failed"),
        (True, 1.0, [0.5, 0.4, 0.6], "inadmissible coefficients"),
        (True, 1.0, [np.nan, 0.4, 0.3], "inadmissible coefficients"),
        (True, 1.0, [0.0, 0.4, 0.3], "inadmissible coefficients"),
        (True, 1.0, [0.5, -0.1, 0.3], "inadmissible coefficients"),
    ],
)
def test_garch_rejects_bad_optimizer_results(monkeypatch, success, fun, coeff, message):
    result = OptimizeResult(success=success, fun=fun, x=np.array(coeff), message="test")
    monkeypatch.setattr(garch, "minimize", lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match=message):
        garch_model([1, 2, 3], 1, 1)


def test_garch_high_order_starts_feasible(monkeypatch, garch_data_2_2):
    minimize = garch.minimize

    def check_start(fun, x0, *, bounds, constraints, **kwargs):
        assert constraints["fun"](x0) > 0
        assert bounds[1:] == [(0, None)] * 12
        return minimize(fun, x0, bounds=bounds, constraints=constraints, **kwargs)

    monkeypatch.setattr(garch, "minimize", check_start)
    coeff = garch_model(garch_data_2_2(1000), 6, 6)["coeff"]
    assert coeff[0] > 0
    assert np.all(coeff[1:] >= 0)
    assert coeff[1:].sum() < 1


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

def test_garch_coefficients_vs_arch(garch_data_2_2):
    """Test that GARCH(1,1) coefficients match arch library results for p=q case."""
    garch_data = garch_data_2_2(1000)
    mod = garch_model(garch_data, 1, 1)
    statsforecast_coeff = mod["coeff"]

    # Expected coefficients from arch library for comparison
    arch_coeff = np.array([0.3255423, 0.19400176, 0.59986725])

    assert len(statsforecast_coeff) == len(arch_coeff)
    np.testing.assert_allclose(
        statsforecast_coeff,
        arch_coeff,
        rtol=0.02,
        atol=0.002,
        err_msg="StatsForecast GARCH coefficients differ significantly from arch library",
    )


def test_garch_coefficients_vs_arch_p_greater_q(garch_data_2_2):
    """Test that GARCH(2,1) coefficients match arch library results for p>q case."""
    garch_data = garch_data_2_2(1000)
    mod = garch_model(garch_data, 2, 1)
    statsforecast_coeff = mod["coeff"]

    # Expected coefficients from arch library for GARCH(2,1)
    arch_coeff = np.array([0.52801078, 0.0911298, 0.30335412, 0.28753996])

    assert len(statsforecast_coeff) == len(arch_coeff)
    np.testing.assert_allclose(
        statsforecast_coeff,
        arch_coeff,
        rtol=0.02,
        atol=0.002,
        err_msg="StatsForecast GARCH(2,1) coefficients differ significantly from arch library",
    )


def test_garch_coefficients_vs_arch_p_less_q(garch_data_2_2):
    """Test that GARCH(1,2) coefficients match arch library results for p<q case."""
    garch_data = garch_data_2_2(1000)
    mod = garch_model(garch_data, 1, 2)
    statsforecast_coeff = mod["coeff"]

    # Expected coefficients from arch library for GARCH(1,2)
    arch_coeff = np.array([0.32392122, 0.19376918, 0.60111719, 0.0])

    assert len(statsforecast_coeff) == len(arch_coeff)
    np.testing.assert_allclose(
        statsforecast_coeff,
        arch_coeff,
        rtol=0.02,
        atol=0.002,
        err_msg="StatsForecast GARCH(1,2) coefficients differ significantly from arch library",
    )


def test_garch_coefficients_vs_arch_q_zero(garch_data_2_2):
    """Test that GARCH(1,0) coefficients match arch library results for q=0 case."""
    garch_data = garch_data_2_2(1000)
    mod = garch_model(garch_data, 1, 0)
    statsforecast_coeff = np.around(mod["coeff"], 5)

    # Expected coefficients from arch library for GARCH(1,0)
    arch_coeff = np.array([1.35342177, 0.12098855])

    assert len(statsforecast_coeff) == len(arch_coeff)
    np.testing.assert_allclose(
        statsforecast_coeff,
        arch_coeff,
        rtol=0.02,
        atol=0.002,
        err_msg="StatsForecast GARCH(1,0) coefficients differ significantly from arch library",
    )

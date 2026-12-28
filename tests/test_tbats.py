import numpy as np
import pytest
from coreforecast.scalers import boxcox

from statsforecast.models import AutoTBATS, TBATS
from statsforecast.tbats import (
    _compute_sigmah,
    _safe_inv_boxcox,
    _select_harmonics,
    _tbats,
    calcTBATSFaster,
    checkAdmissibility,
    makeTBATSFMatrix,
    makeTBATSGMatrix,
    makeTBATSWMatrix,
    tbats_forecast,
    tbats_model_generator,
    tbats_selection,
)
from statsforecast.utils import AirPassengers as ap


def test_tbats_selection_and_forecast():
    mod = tbats_selection(
        ap,
        np.array([12]),
        use_boxcox=None,
        bc_lower_bound=0,
        bc_upper_bound=1,
        use_trend=None,
        use_damped_trend=None,
        use_arma_errors=True,
    )

    assert np.isfinite(mod["aic"])
    assert mod["k_vector"][0] == 5
    assert mod["description"]["use_boxcox"] is True
    assert mod["description"]["use_trend"] is True

    fitted = mod["fitted"].ravel()
    if mod["BoxCox_lambda"] is not None:
        fitted = _safe_inv_boxcox(fitted, mod["BoxCox_lambda"])
    assert np.all(np.isfinite(fitted)) and np.all(fitted > 0)
    assert float(np.sqrt(np.mean((ap - fitted) ** 2))) < 15.0

    h = 24
    fcst = tbats_forecast(mod, h)["mean"]
    if mod["BoxCox_lambda"] is not None:
        fcst = _safe_inv_boxcox(fcst, mod["BoxCox_lambda"])
    assert len(fcst) == h
    assert np.all(np.isfinite(fcst)) and np.all(fcst > 0)


@pytest.mark.parametrize(
    "use_trend,periods,kv,p,q",
    [
        (False, [], [], 0, 0),
        (True, [12.0], [3], 2, 1),
        (False, [24.0, 168.0], [4, 6], 3, 2),
    ],
)
def test_sparse_filter_matches_dense(use_trend, periods, kv, p, q):
    rng = np.random.default_rng(100 + len(periods) * 10 + p * 3 + q)
    k_vec = np.array(kv, dtype=np.int32)
    tau = 2 * int(np.sum(k_vec))
    # Include non-contiguous deduplicated harmonic frequencies for multi-seasonal case
    freqs = np.array(
        [
            2.0 * np.pi * (j + (1 if m == 168.0 and j >= 5 else 0)) / m
            for m, k in zip(periods, kv)
            for j in range(1, k + 1)
        ],
        dtype=np.float64,
    )
    alpha = 0.14
    beta = 0.03 if use_trend else None
    phi = 0.93 if use_trend else None
    g1 = rng.uniform(-0.01, 0.01, size=len(kv))
    g2 = rng.uniform(-0.01, 0.01, size=len(kv))
    ar = rng.uniform(-0.2, 0.2, size=p) if p > 0 else None
    ma = rng.uniform(-0.2, 0.2, size=q) if q > 0 else None

    w = makeTBATSWMatrix(phi, k_vec, ar, ma, tau)
    g, gb = makeTBATSGMatrix(
        k_vec, alpha, 1 if use_trend else 0, beta, g1, g2, p, q, tau
    )
    F = makeTBATSFMatrix(
        phi,
        tau,
        alpha,
        beta,
        ar,
        ma,
        gb,
        np.array(periods, dtype=np.float64),
        k_vec.astype(np.float64),
        harmonic_freqs=freqs,
    )
    y = rng.normal(100.0, 10.0, size=180)
    x0 = rng.normal(0.0, 1.0, size=w.shape[1])

    yh_dense, e_dense, x_dense = calcTBATSFaster(y, w, g, F, x0)
    yh_sparse, e_sparse, x_sparse = _tbats.calcSparseFilter(
        y,
        use_trend,
        alpha,
        0.0 if beta is None else beta,
        1.0 if phi is None else phi,
        k_vec,
        np.cos(freqs),
        np.sin(freqs),
        g1,
        g2,
        np.zeros(0) if ar is None else ar,
        np.zeros(0) if ma is None else ma,
        x0,
    )
    np.testing.assert_allclose(yh_sparse, yh_dense, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_sparse, e_dense, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(x_sparse, x_dense, rtol=1e-12, atol=1e-12)


def test_sparse_w_tilde_and_boxcox_seed_matrix():
    y = ap.astype(np.float64)
    n = len(y)
    k_vec = np.array([4], dtype=np.int32)
    tau = 8
    freqs = np.array([2.0 * np.pi * j / 12.0 for j in range(1, 5)], dtype=np.float64)
    ct, st = np.cos(freqs), np.sin(freqs)
    alpha, beta, phi = 0.09, 0.05, 0.999
    g1, g2 = np.zeros(1), np.zeros(1)

    w = makeTBATSWMatrix(phi, k_vec, None, None, tau)
    g, gb = makeTBATSGMatrix(k_vec, alpha, 1, beta, g1, g2, 0, 0, tau)
    F = makeTBATSFMatrix(
        phi, tau, alpha, beta, None, None, gb, np.array([12.0]), k_vec.astype(float), freqs
    )
    D = F - g @ w
    m1 = w.shape[1]

    W_ref = np.zeros((n, m1))
    W_ref[0] = w[0]
    for t in range(1, n):
        W_ref[t] = W_ref[t - 1] @ D

    W_cpp = _tbats.computeWTilde(n, True, alpha, beta, phi, k_vec, ct, st, g1, g2)
    np.testing.assert_allclose(W_cpp, W_ref, rtol=1e-12, atol=1e-12)

    P0 = np.ascontiguousarray(np.linalg.pinv(W_cpp), dtype=np.float64)
    M0 = _tbats.computeBoxCoxSeedMatrix(
        P0, True, alpha, beta, phi, k_vec, ct, st, g1, g2
    )
    x0_zero = np.zeros(m1)
    for lam in (0.0, 1e-12, 0.5, 1.0):
        yt = boxcox(y, lam)
        _, e0, _ = calcTBATSFaster(yt, w, g, F, x0_zero)
        x_ols = np.linalg.lstsq(W_ref, e0.ravel(), rcond=None)[0]
        np.testing.assert_allclose(M0 @ yt, x_ols, rtol=1e-12, atol=1e-12)


def test_fast_admissibility_matches_full_D():
    rng = np.random.default_rng(2026)
    for _ in range(100):
        use_trend = bool(rng.integers(0, 2))
        n_seas = int(rng.integers(0, 3))
        kv = rng.integers(1, 5, size=n_seas).astype(np.int32)
        periods = np.sort(rng.uniform(3.0, 50.0, size=n_seas))
        tau = 2 * int(np.sum(kv))
        freqs = np.array(
            [
                2.0 * np.pi * (j + 1) / m
                for m, k in zip(periods, kv)
                for j in range(int(k))
            ],
            dtype=np.float64,
        )
        p, q = int(rng.integers(0, 5)), int(rng.integers(0, 5))
        alpha = float(rng.uniform(-0.2, 1.5))
        beta = float(rng.uniform(-0.2, 0.5)) if use_trend else None
        phi = float(rng.uniform(0.75, 1.05)) if use_trend else None
        g1 = rng.uniform(-0.2, 0.2, size=n_seas)
        g2 = rng.uniform(-0.2, 0.2, size=n_seas)
        ar = rng.uniform(-0.8, 0.8, size=p) if p > 0 else None
        ma = rng.uniform(-0.8, 0.8, size=q) if q > 0 else None

        w = makeTBATSWMatrix(phi, kv, ar, ma, tau)
        g, gb = makeTBATSGMatrix(
            kv, alpha, 1 if use_trend else 0, beta, g1, g2, p, q, tau
        )
        F = makeTBATSFMatrix(
            phi, tau, alpha, beta, ar, ma, gb, periods, kv.astype(float), freqs
        )
        ref = checkAdmissibility(None, 0.0, 1.0, phi, ar, ma, F - g @ w)
        fast = _tbats.checkAdmissibilityFast(
            False,
            0.0,
            0.0,
            1.0,
            use_trend,
            alpha,
            0.0 if beta is None else beta,
            1.0 if phi is None else phi,
            kv,
            np.cos(freqs),
            np.sin(freqs),
            g1,
            g2,
            np.zeros(0) if ar is None else ar,
            np.zeros(0) if ma is None else ma,
        )
        assert fast == ref


def test_compute_sigmah_matches_matrix_power():
    k_vec = np.array([3], dtype=np.int32)
    tau = 6
    ar, ma = np.array([0.3, -0.1]), np.array([0.2])
    w = makeTBATSWMatrix(0.95, k_vec, ar, ma, tau)
    g, gb = makeTBATSGMatrix(k_vec, 0.2, 1, 0.04, np.array([0.01]), np.array([-0.01]), 2, 1, tau)
    F = makeTBATSFMatrix(
        0.95, tau, 0.2, 0.04, ar, ma, gb, np.array([12.0]), k_vec.astype(float)
    )
    mod = {"F": F, "w_transpose": w, "g": g, "sigma2": 0.25}
    h = 48

    var_mult = np.ones(h)
    for j in range(1, h):
        f_running = np.eye(F.shape[1]) if j == 1 else f_running @ F
        cj = float(w[0] @ f_running @ g[:, 0])
        var_mult[j] = var_mult[j - 1] + cj**2
    np.testing.assert_allclose(
        _compute_sigmah(mod, h), np.sqrt(0.25 * var_mult), rtol=1e-12, atol=1e-12
    )


def test_non_integer_season_length():
    rng = np.random.default_rng(7)
    t = np.arange(200, dtype=np.float64)
    m = 365.25 / 7.0
    y = 100.0 + 0.1 * t + 15.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0, 1.5, 200)

    pred = TBATS(
        season_length=m,
        use_boxcox=True,
        use_trend=True,
        use_damped_trend=False,
        use_arma_errors=False,
    ).fit(y).predict(12, level=[80, 95])
    assert len(pred["mean"]) == 12
    assert np.all(np.isfinite(pred["mean"]))
    assert np.all(pred["lo-95"] <= pred["mean"])
    assert np.all(pred["mean"] <= pred["hi-95"])


def test_non_seasonal_season_length_one():
    rng = np.random.default_rng(11)
    t = np.arange(60, dtype=np.float64)
    y = 10.0 + 0.25 * t + rng.normal(0, 0.3, size=60)

    model = AutoTBATS(season_length=1, use_arma_errors=False).fit(y)
    assert len(model.model_["k_vector"]) == 0
    assert model.model_["F"].shape[0] <= 2
    pred = model.predict(8, level=[80, 95])
    expected = 10.0 + 0.25 * np.arange(60, 68, dtype=np.float64)
    assert float(np.mean(np.abs(pred["mean"] - expected))) < 1.5

    # Mixed [1, 12] strips the non-seasonal 1 and retains period 12
    periods, k_vec, _ = _select_harmonics(ap, [1, 12])
    assert list(periods) == [12.0] and len(k_vec) == 1


@pytest.mark.parametrize(
    "bad_period",
    [0, -1, 1.5, [], [12, -1], True, float("nan")],
)
def test_invalid_season_length_raises(bad_period):
    with pytest.raises(ValueError, match="season_length"):
        AutoTBATS(season_length=bad_period)


def test_nested_period_frequency_deduplication():
    """Drop colliding harmonics (j=7 of 168 == j=1 of 24) while keeping j=8 modulation."""
    rng = np.random.default_rng(19)
    t = np.arange(672, dtype=np.float64)
    y = (
        100.0
        + 25.0 * np.sin(2.0 * np.pi * t / 24.0)
        + 12.0 * np.cos(4.0 * np.pi * t / 24.0)
        + 15.0 * np.sin(2.0 * np.pi * t / 168.0)
        + 8.0 * np.cos(2.0 * np.pi * 2 * t / 168.0)
        + 6.0 * np.sin(2.0 * np.pi * 3 * t / 168.0)
        + 5.0 * np.cos(2.0 * np.pi * 4 * t / 168.0)
        + 5.0 * np.sin(2.0 * np.pi * 5 * t / 168.0)
        + 6.0 * np.cos(2.0 * np.pi * 6 * t / 168.0)
        + 9.0 * np.sin(2.0 * np.pi * 8 * t / 168.0)
        + rng.normal(0, 0.8, size=672)
    )

    periods, k_vec, freqs = _select_harmonics(y, [24, 168])
    assert list(periods) == [24.0, 168.0]
    diffs = np.abs(freqs[:, None] - freqs[None, :])
    np.fill_diagonal(diffs, np.inf)
    assert float(np.min(diffs)) > 1e-6
    assert k_vec[1] >= 7
    assert any(abs(f - 2.0 * np.pi * 8.0 / 168.0) < 1e-8 for f in freqs)

    W = _tbats.computeWTilde(
        len(y),
        False,
        0.09,
        0.0,
        1.0,
        k_vec.astype(np.int32),
        np.cos(freqs),
        np.sin(freqs),
        np.zeros(len(k_vec)),
        np.zeros(len(k_vec)),
    )
    assert np.linalg.matrix_rank(W) == W.shape[1]


def test_season_length_two():
    rng = np.random.default_rng(23)
    y = np.tile([10.0, 20.0], 15) + rng.normal(0, 0.3, size=30)

    # Box-Cox + period-2 must not explode the unobservable sine state or drift
    mod_bc = TBATS(season_length=2, use_trend=False).fit(y)
    assert mod_bc.model_["seed_states"][2] == 0.0
    fc_bc = mod_bc.predict(120)["mean"]
    np.testing.assert_allclose(fc_bc[:2], [10.0, 20.0], atol=1.5)
    np.testing.assert_allclose(fc_bc[118:120], fc_bc[:2], rtol=0, atol=1e-10)

    # Without Box-Cox/trend/ARMA: only alpha + gamma_1 (2 optim params) and l_0 + s_0 (2 seed states)
    mod = TBATS(
        season_length=2,
        use_boxcox=False,
        use_trend=False,
        use_damped_trend=False,
        use_arma_errors=False,
    ).fit(y)
    assert mod.model_["seed_states"][2] == 0.0
    assert len(mod.model_["optim_params"]) == 2
    sse = float(np.sum(mod.model_["errors"] ** 2))
    implied_K = (mod.model_["aic"] - len(y) * np.log(sse)) / 2.0
    assert implied_K == pytest.approx(4.0, abs=1e-6)


def test_exact_linear_fit_not_penalized():
    for y, expected in (
        (np.arange(0.0, 12.0), np.arange(12.0, 18.0)),
        (np.arange(10.0, 22.0), np.arange(22.0, 28.0)),
    ):
        mod = AutoTBATS(
            season_length=1,
            use_boxcox=False,
            use_damped_trend=False,
            use_arma_errors=False,
        ).fit(y)
        assert mod.model_["description"]["use_trend"] is True
        np.testing.assert_allclose(mod.predict(6)["mean"], expected, atol=1e-6)


def test_constant_and_short_series():
    for y in (np.full(50, 42.0), np.array([7.5])):
        mod = AutoTBATS(season_length=12).fit(y)
        for out in (mod.predict(6, level=[95]), mod.predict_in_sample(level=[95])):
            for v in out.values():
                np.testing.assert_allclose(v, y[0], rtol=0, atol=1e-12)

    mod_short = TBATS(
        season_length=12,
        use_boxcox=False,
        use_trend=False,
        use_damped_trend=False,
        use_arma_errors=False,
    ).fit(np.array([10.0, 12.0, 11.0, 13.0]))
    assert len(mod_short.model_["k_vector"]) == 0
    assert np.all(np.isfinite(mod_short.predict(3)["mean"]))

    # Multi-period short series must respect a shared state budget and not saturate W_tilde
    y_short_multi = 10.0 + np.random.default_rng(1).normal(size=8)
    mod_multi = AutoTBATS(season_length=[7, 12], use_arma_errors=False).fit(y_short_multi)
    assert len(mod_multi.model_["seed_states"]) <= len(y_short_multi) - 2
    assert mod_multi.model_["sigma2"] > 1e-6
    fc_multi = mod_multi.predict(6, level=[95])
    assert np.all((fc_multi["mean"] > 5.0) & (fc_multi["mean"] < 15.0))


def test_harmonic_selection_lazy_memory():
    import tracemalloc

    t = np.arange(4000, dtype=np.float64)
    y = 100.0 + 10.0 * np.sin(2.0 * np.pi * t / 720.0) + np.random.default_rng(0).normal(
        0, 0.5, size=4000
    )
    tracemalloc.start()
    try:
        _, k_vec, _ = _select_harmonics(y, np.array([720.0]))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(k_vec) == 1 and k_vec[0] >= 1
    assert peak_bytes < 10 * 1024 * 1024


def test_missing_values_and_cpp_empty_guard():
    for bad_y in (
        np.array([], dtype=np.float64),
        np.full(10, np.nan),
        np.concatenate([[np.nan], ap[:60]]),
        np.append(ap[:60], np.nan),
        np.concatenate([ap[:60], [np.nan], ap[61:71]]),
        np.append(ap[:60], np.inf),
    ):
        with pytest.raises(ValueError):
            AutoTBATS(season_length=12).fit(bad_y)

    with pytest.raises(ValueError):
        _tbats.calcFaster(
            np.array([], dtype=np.float64),
            np.array([1.0]),
            np.array([[0.1]]),
            np.array([[1.0]]),
            np.array([0.0]),
        )


def test_boxcox_prediction_interval_clamping():
    rng = np.random.default_rng(42)
    y = np.maximum(
        0.5,
        5.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(72) / 12.0) + rng.normal(0, 2.0, 72),
    )
    mod = TBATS(
        season_length=12,
        use_boxcox=True,
        use_trend=True,
        use_damped_trend=False,
        use_arma_errors=False,
    ).fit(y)
    assert 0.0 <= mod.model_["BoxCox_lambda"] <= 1.0

    for res in (mod.predict(24, level=[80, 95]), mod.predict_in_sample(level=[80, 95])):
        for k, v in res.items():
            assert np.all(np.isfinite(v))
            if "lo-" in k:
                assert np.all(v >= 0.0)


@pytest.mark.parametrize(
    "use_bc,use_tr,use_da,p,q",
    [
        (False, False, False, 0, 0),
        (False, True, False, 0, 0),
        (False, True, True, 0, 0),
        (True, True, False, 0, 0),
        (False, False, False, 1, 0),
        (True, True, True, 0, 1),
    ],
)
def test_aic_parameter_counting(use_bc, use_tr, use_da, p, q):
    y = ap.astype(np.float64)
    n = len(y)
    ar = np.zeros(p) if p > 0 else None
    ma = np.zeros(q) if q > 0 else None
    mod = tbats_model_generator(
        y, [12], [3], use_bc, 0.0, 1.0, use_tr, use_da, (p + q) > 0, ar, ma
    )
    sse = float(np.sum(mod["errors"] ** 2))
    ll = n * np.log(sse) - (
        2.0 * (mod["BoxCox_lambda"] - 1.0) * float(np.sum(np.log(y))) if use_bc else 0.0
    )
    implied_K = (mod["aic"] - ll) / 2.0

    n_optim = (1 if use_bc else 0) + 1 + (1 if use_tr else 0) + (1 if use_da else 0) + 2 + p + q
    n_free_seed = 1 + (1 if use_tr else 0) + 6  # excludes fixed-at-zero p + q ARMA states
    dec = (
        int(use_bc and abs(mod["BoxCox_lambda"] - 1.0) < 1e-8)
        + int(use_tr and abs(mod["optim_params"][2 if use_bc else 1]) < 1e-8)
        + int(use_da and abs(mod["optim_params"][3 if use_bc else 2] - 1.0) < 1e-8)
    )
    assert implied_K == pytest.approx(n_optim + n_free_seed - dec, abs=1e-6)

__all__ = ['tbats_model', 'tbats_selection', 'tbats_forecast']


import math
import warnings
from itertools import product

import numpy as np
import scipy.linalg
from coreforecast.scalers import boxcox, boxcox_lambda, inv_boxcox
from numpy.polynomial.polynomial import Polynomial

from ._lib import tbats as _tbats
from .arima import auto_arima_f


def _validate_season_length(seasonal_periods):
    """Validate seasonal periods: allow 1 (non-seasonal) or >= 2; reject m < 1 and 1 < m < 2."""
    if isinstance(seasonal_periods, bool):
        raise ValueError(
            f"Each season_length must be 1 (non-seasonal) or >= 2, got {seasonal_periods}."
        )
    if isinstance(seasonal_periods, (int, float, np.integer, np.floating)):
        periods = [float(seasonal_periods)]
    else:
        periods = []
        for m in seasonal_periods:
            if isinstance(m, bool) or not isinstance(
                m, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"Each season_length must be 1 (non-seasonal) or >= 2, got {m}."
                )
            periods.append(float(m))

    if len(periods) == 0:
        raise ValueError("season_length must not be empty.")

    for m in periods:
        if not np.isfinite(m) or m < 1.0 or (1.0 < m < 2.0):
            raise ValueError(
                f"Each season_length must be 1 (non-seasonal) or >= 2, got {m}."
            )

    return np.array(periods, dtype=np.float64)


def _safe_inv_boxcox(z, lam):
    """Back-transform Box-Cox values, clamping invalid lower bounds to 0 for 0 < lam < 1."""
    z = np.asarray(z, dtype=np.float64)
    if abs(lam) < 1e-12:
        return np.exp(z)
    if lam > 0.0:
        if lam < 1.0:
            inner = lam * z + 1.0
            return np.where(
                inner <= 0.0,
                0.0,
                np.power(np.maximum(inner, 0.0), 1.0 / lam),
            )
        return inv_boxcox(z, lam)
    # lam < 0: valid domain is lam * z + 1 > 0
    inner = lam * z + 1.0
    return np.where(
        inner <= 0.0,
        np.inf,
        np.power(np.maximum(inner, 1e-300), 1.0 / lam),
    )


def _find_harmonics_for_period(
    y, m, existing_norm_freqs=None, max_fourier_cols=None
):
    """Select Fourier harmonic indices for period `m` via AIC, skipping colliding frequencies."""
    n = len(y)
    m = float(m)
    if m < 2.0 or n < 4:
        return [], y

    # Enforce strictly < m / 2 for m > 2 so sin(pi * t) == 0 states are never created;
    # for m == 2, allow the single alternating Nyquist harmonic cos(pi * t).
    if m == 2.0:
        max_k = 1
    else:
        max_k = max(math.ceil(m / 2.0) - 1, 0)

    if max_k == 0:
        return [], y

    m_int = max(int(math.floor(m)), 2)
    t_full = np.arange(n, dtype=np.float64)

    # Detrend with exact centered 2 x floor(m) moving average on the valid interior when
    # n > 2 * m_int; otherwise use global OLS with intercept + linear trend.
    if n > 2 * m_int:
        half = m_int // 2
        if m_int % 2 == 0:
            weights = np.ones(m_int + 1, dtype=np.float64)
            weights[0] = 0.5
            weights[-1] = 0.5
            weights /= m_int
        else:
            weights = np.ones(m_int, dtype=np.float64) / m_int
        f_int = np.convolve(y, weights, mode="valid")
        sl = slice(half, n - half)
        z_fit = y[sl] - f_int
        t_fit = t_full[sl]
        base_cols = np.ones((len(z_fit), 1), dtype=np.float64)
    else:
        z_fit = y
        t_fit = t_full
        t_centered = (t_fit - t_fit.mean()) / max(float(n), 1.0)
        base_cols = np.column_stack([np.ones(n, dtype=np.float64), t_centered])

    n_fit = len(z_fit)
    n_base = base_cols.shape[1]

    # Guard against saturated / underdetermined OLS (respecting any cross-period budget)
    avail_cols = n_fit - n_base - 2
    if max_fourier_cols is not None:
        avail_cols = min(avail_cols, max_fourier_cols)
    if avail_cols <= 0:
        return [], y

    existing = existing_norm_freqs if existing_norm_freqs is not None else ()
    fit_cols = [base_cols]
    kept_harmonics = []
    total_fourier_cols = 0

    aic = np.inf
    best_h = 0
    best_coef = None
    tol = 2
    without_improv = 0
    tiny = float(np.finfo(np.float64).tiny)

    # Lazily generate Fourier columns one harmonic at a time until early stopping or budget exhaustion
    for j in range(1, max_k + 1):
        norm_freq = j / m
        if any(abs(norm_freq - f_prev) < 1e-8 for f_prev in existing):
            continue
        omega = 2.0 * np.pi * norm_freq
        has_sin = abs(math.sin(omega)) > 1e-12
        need_cols = 2 if has_sin else 1
        if total_fourier_cols + need_cols > avail_cols:
            break

        fit_cols.append(np.cos(omega * t_fit)[:, None])
        if has_sin:
            fit_cols.append(np.sin(omega * t_fit)[:, None])
        total_fourier_cols += need_cols
        kept_harmonics.append((j, omega, has_sin))

        X = np.hstack(fit_cols)
        coef, residuals = np.linalg.lstsq(X, z_fit, rcond=None)[:2]
        sse = (
            float(residuals[0])
            if residuals.size > 0
            else float(np.sum((z_fit - X @ coef) ** 2))
        )
        if not np.isfinite(sse) or sse < 0.0:
            break
        new_aic = n_fit * np.log(max(sse, tiny) / n_fit) + 2 * X.shape[1]
        if new_aic < aic:
            aic = new_aic
            best_h = len(kept_harmonics)
            best_coef = coef
            without_improv = 0
            if sse == 0.0:
                break
        else:
            without_improv += 1
            if without_improv >= tol:
                break

    if len(kept_harmonics) == 0:
        return [], y
    if best_h == 0:
        return [kept_harmonics[0][0]], y

    selected = kept_harmonics[:best_h]
    seasonal_fit = np.zeros(n, dtype=np.float64)
    c_idx = n_base
    for _, omega, has_sin in selected:
        seasonal_fit += best_coef[c_idx] * np.cos(omega * t_full)
        c_idx += 1
        if has_sin:
            seasonal_fit += best_coef[c_idx] * np.sin(omega * t_full)
            c_idx += 1
    return [j for j, _, _ in selected], y - seasonal_fit


def find_harmonics(y, m):
    harmonics, z_resid = _find_harmonics_for_period(y, m)
    return len(harmonics), z_resid


def _select_harmonics(y, seasonal_periods):
    """Select harmonics for all seasonal periods >= 2 with per-harmonic frequency deduplication."""
    seasonal_only = np.sort(np.unique([float(m) for m in seasonal_periods if m >= 2.0]))
    if seasonal_only.size == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )

    active_periods = []
    ks = []
    harmonic_freqs = []
    existing_norm_freqs = []
    z = y.copy()
    # Reserve 2 non-seasonal states (level + trend) and >= 2 residual df in W_tilde
    remaining_states = len(y) - 4

    for period in seasonal_only:
        if remaining_states <= 0:
            break
        harmonics, z = _find_harmonics_for_period(
            z, period, existing_norm_freqs, max_fourier_cols=remaining_states
        )
        if len(harmonics) > 0:
            active_periods.append(period)
            ks.append(len(harmonics))
            for j in harmonics:
                omega = 2.0 * np.pi * j / period
                existing_norm_freqs.append(j / period)
                harmonic_freqs.append(omega)
                remaining_states -= 2 if abs(math.sin(omega)) > 1e-12 else 1

    return (
        np.array(active_periods, dtype=np.float64),
        np.array(ks, dtype=np.int64),
        np.array(harmonic_freqs, dtype=np.float64),
    )


def _default_harmonic_freqs(seasonal_periods, k_vector):
    freqs = []
    for period, k in zip(seasonal_periods, k_vector):
        for j in range(int(k)):
            freqs.append(2.0 * np.pi * (j + 1) / float(period))
    return np.array(freqs, dtype=np.float64)


def initial_parameters(k_vector, use_trend, use_damped_trend, ar_coeffs, ma_coeffs):
    alpha = 0.09

    if use_trend:
        adj_beta = 1
        beta = 0.05
        b = 0
        if use_damped_trend:
            phi = 0.999
        else:
            phi = 1.0
    else:
        adj_beta = 0
        beta = None
        b = None
        phi = None
        use_damped_trend = False

    gamma_one_v = np.zeros(len(k_vector), dtype=np.float64)
    gamma_two_v = np.zeros(len(k_vector), dtype=np.float64)
    s_vector = np.zeros(2 * int(np.sum(k_vector)), dtype=np.float64)

    if ar_coeffs is not None:
        d_vector = np.zeros(len(ar_coeffs), dtype=np.float64)
    else:
        d_vector = None
    if ma_coeffs is not None:
        epsilon_vector = np.zeros(len(ma_coeffs), dtype=np.float64)
    else:
        epsilon_vector = None
    return (
        alpha,
        adj_beta,
        beta,
        b,
        phi,
        gamma_one_v,
        gamma_two_v,
        s_vector,
        d_vector,
        epsilon_vector,
    )


def makeXMatrix(b, s_vector, d_vector, epsilon_vector):
    # x = (l_t, b_t, s_vector, d_vector, epsilon_vector)
    x = np.array([0.0])
    if b is not None:
        x = np.append(x, b)
    if s_vector is not None:
        x = np.concatenate((x, s_vector))
    if d_vector is not None:
        x = np.concatenate((x, d_vector))
    if epsilon_vector is not None:
        x = np.concatenate((x, epsilon_vector))

    return x


def findPQ(ar_coeffs, ma_coeffs):
    p = 0 if ar_coeffs is None else len(ar_coeffs)
    q = 0 if ma_coeffs is None else len(ma_coeffs)
    return p, q


def makeTBATSWMatrix(phi, k_vector, ar_coeffs, ma_coeffs, tau):
    # w_transpose = (1, phi, a, varphi, theta)
    p, q = findPQ(ar_coeffs, ma_coeffs)
    adj_phi = 0
    numCols = 1

    if phi is not None:
        adj_phi += 1
        numCols += 1

    numCols += tau + p + q

    w_transpose = np.zeros((1, numCols))

    position = adj_phi
    for k in k_vector:
        k_int = int(k)
        w_transpose[0, position + 1 : position + 1 + k_int] = 1
        position += 2 * k_int

    w_transpose[0, 0] = 1

    if phi is not None:
        w_transpose[0, 1] = phi

    if ar_coeffs is not None:
        w_transpose[0, adj_phi + tau + 1 : adj_phi + tau + p + 1] = ar_coeffs

    if ma_coeffs is not None:
        w_transpose[0, adj_phi + tau + p + 1 : adj_phi + tau + p + q + 1] = ma_coeffs

    return w_transpose


def makeTBATSGMatrix(
    k_vector, alpha, adj_beta, beta, gamma_one_v, gamma_two_v, p, q, tau
):
    # g = (alpha, beta, gamma_bold, 1, 0_{p-1}, 1, 0_{q-1})
    sum_k = int(np.sum(k_vector))
    g = np.zeros((1 + adj_beta + 2 * sum_k + p + q, 1))

    g[0, 0] = alpha

    if beta is not None:
        g[1, 0] = beta

    gamma_bold = np.ones((1, 2 * sum_k))
    endPos = 0
    for k, gamma_one, gamma_two in zip(k_vector, gamma_one_v, gamma_two_v):
        k_int = int(k)
        gamma_bold[0, endPos : endPos + k_int] = gamma_one
        gamma_bold[0, endPos + k_int : endPos + 2 * k_int] = gamma_two
        endPos += 2 * k_int

    if gamma_bold.shape[1] > 0:
        g[1 + adj_beta : 1 + adj_beta + gamma_bold.shape[1], 0] = gamma_bold.ravel()

    if p != 0:
        g[1 + adj_beta + tau, 0] = 1
    if q != 0:
        g[1 + adj_beta + tau + p, 0] = 1

    return g, gamma_bold


def makeTBATSFMatrix(
    phi,
    tau,
    alpha,
    beta,
    ar_coeffs,
    ma_coeffs,
    gamma_bold,
    seasonal_periods,
    k_vector,
    harmonic_freqs=None,
):
    freqs_arg = (
        None
        if harmonic_freqs is None
        else np.asarray(harmonic_freqs, dtype=np.float64)
    )
    return _tbats.makeFMatrix(
        phi,
        int(tau),
        alpha,
        beta,
        ar_coeffs,
        ma_coeffs,
        np.asarray(gamma_bold, dtype=np.float64),
        np.asarray(seasonal_periods, dtype=np.float64),
        np.asarray(k_vector, dtype=np.float64),
        freqs_arg,
    )


def calcTBATSFaster(y_trans, w_transpose, g, F, x_nought):
    return _tbats.calcFaster(
        np.asarray(y_trans, dtype=np.float64).ravel(),
        np.asarray(w_transpose, dtype=np.float64).ravel(),
        np.asarray(g, dtype=np.float64),
        np.asarray(F, dtype=np.float64),
        np.asarray(x_nought, dtype=np.float64).ravel(),
    )


def extract_params(
    params,
    use_boxcox,
    use_trend,
    use_damped_trend,
    use_arma_errors,
    seasonal_periods,
    p,
    q,
    has_gamma_two=None,
):
    if use_boxcox:
        BoxCox_lambda = params[0]
        alpha = params[1]
        index = 2
    else:
        BoxCox_lambda = None
        alpha = params[0]
        index = 1
    if use_trend:
        beta = params[index]
        index += 1
        if use_damped_trend:
            phi = params[index]
            index += 1
        else:
            phi = 1.0
    else:
        beta = None
        phi = None
    n_seas = len(seasonal_periods)
    gamma_one_v = params[index : index + n_seas]
    index += n_seas
    if has_gamma_two is None:
        gamma_two_v = params[index : index + n_seas]
        index += n_seas
    else:
        gamma_two_v = np.zeros(n_seas, dtype=np.float64)
        for s in range(n_seas):
            if has_gamma_two[s]:
                gamma_two_v[s] = params[index]
                index += 1
    ar_coeffs = None
    ma_coeffs = None
    if use_arma_errors:  # if arma_errors = True, then p or q must be non-zero
        if p != 0 and q != 0:
            ar_coeffs = params[index : index + p]
            ma_coeffs = params[index + p : index + p + q]
        elif p != 0:
            ar_coeffs = params[index : index + p]
        elif q != 0:
            ma_coeffs = params[index : index + q]
    return (
        BoxCox_lambda,
        alpha,
        beta,
        phi,
        gamma_one_v,
        gamma_two_v,
        ar_coeffs,
        ma_coeffs,
    )


def updateTBATSWMatrix(w_transpose, phi, tau, ar_coeffs, ma_coeffs, p, q):
    adjBeta = 0

    if phi is not None:
        adjBeta = 1
        w_transpose[0, 1] = phi

    if p != 0:
        w_transpose[0, adjBeta + tau + 1 : adjBeta + tau + p + 1] = ar_coeffs
        if q != 0:
            w_transpose[0, adjBeta + tau + p + 1 : adjBeta + tau + p + q + 1] = (
                ma_coeffs
            )
    elif q != 0:
        # here p = 0
        w_transpose[0, adjBeta + tau + 1 : adjBeta + tau + q + 1] = ma_coeffs

    return w_transpose


def updateTBATSGMatrix(g, gamma_bold, alpha, beta, k_vector, gamma_one_v, gamma_two_v):
    # This function also updates gamma_bold
    adjBeta = 0
    g[0, 0] = alpha

    if beta is not None:
        g[1, 0] = beta
        adjBeta = 1

    endPos = 0
    for k, gamma_one, gamma_two in zip(k_vector, gamma_one_v, gamma_two_v):
        k_int = int(k)
        gamma_bold[0, endPos : endPos + k_int] = gamma_one
        gamma_bold[0, endPos + k_int : endPos + 2 * k_int] = gamma_two
        endPos += 2 * k_int

    if gamma_bold.shape[1] > 0:
        g[(adjBeta + 1) : (adjBeta + gamma_bold.shape[1] + 1), 0] = gamma_bold.ravel()

    return g


def updateTBATSFMatrix(
    F, phi, alpha, beta, gamma_bold, ar_coeffs, ma_coeffs, p, q, tau
):
    if beta is not None:
        F[0, 1] = phi
        F[1, 1] = phi
        betaAdjust = 1
    else:
        betaAdjust = 0
    if ar_coeffs is not None:
        F[0, (betaAdjust + tau + 1) : (betaAdjust + tau + p + 1)] = alpha * ar_coeffs
        if betaAdjust == 1:
            F[1, (betaAdjust + tau + 1) : (betaAdjust + tau + p + 1)] = beta * ar_coeffs
        if tau > 0:
            B = np.dot(gamma_bold.reshape(-1, 1), ar_coeffs.reshape(1, -1))
            F[
                (1 + betaAdjust) : (betaAdjust + tau + 1),
                (betaAdjust + tau + 1) : (betaAdjust + tau + p + 1),
            ] = B
        F[betaAdjust + tau + 1, (betaAdjust + tau + 1) : (betaAdjust + tau + p + 1)] = (
            ar_coeffs
        )
    if ma_coeffs is not None:
        F[0, (betaAdjust + tau + p + 1) : (betaAdjust + tau + p + q + 1)] = (
            alpha * ma_coeffs
        )
        if betaAdjust == 1:
            F[1, (betaAdjust + tau + p + 1) : (betaAdjust + tau + p + q + 1)] = (
                beta * ma_coeffs
            )
        if tau > 0:
            C = np.dot(gamma_bold.reshape(-1, 1), ma_coeffs.reshape(1, -1))
            F[
                (1 + betaAdjust) : (betaAdjust + tau + 1),
                (betaAdjust + tau + p + 1) : (betaAdjust + tau + p + q + 1),
            ] = C
        if ar_coeffs is not None:
            F[
                betaAdjust + tau + 1,
                (betaAdjust + tau + p + 1) : (betaAdjust + tau + p + q + 1),
            ] = ma_coeffs

    return F


def checkAdmissibility(
    BoxCox_lambda, bc_lower_bound, bc_upper_bound, phi, ar_coeffs, ma_coeffs, D
):
    if BoxCox_lambda is not None:
        if (BoxCox_lambda < bc_lower_bound) or (BoxCox_lambda > bc_upper_bound):
            return False

    if phi is not None:
        if (phi < 0.8) or (phi > 1):
            return False

    if ar_coeffs is not None:
        ar_lags = np.where(np.abs(ar_coeffs) > 1e-08)[0]
        if len(ar_lags) > 0:
            pval = max(ar_lags) + 1
            poly_coeffs = [1] + [-coef for coef in ar_coeffs[:pval]]
            roots = Polynomial(poly_coeffs).roots()
            if np.min(np.abs(roots)) < 1 + 1e-2:
                return False

    if ma_coeffs is not None:
        ma_lags = np.where(np.abs(ma_coeffs) > 1e-08)[0]
        if len(ma_lags) > 0:
            qval = max(ma_lags) + 1
            poly_coeffs = [1] + list(ma_coeffs[:qval])
            roots = Polynomial(poly_coeffs).roots()
            if np.min(np.abs(roots)) < 1 + 1e-2:
                return False

    D_eigen_values = scipy.linalg.eig(D, right=False)

    return np.all(abs(D_eigen_values) < 1 + 1e-2)


def _compute_boxcox_seed_state_matrix(W_tilde, w_0, g_0, D_11):
    """Precompute linear operator M_0 (m1 x n) such that M_0 @ y_trans == lstsq(W_tilde, e_0(y_trans)).

    Avoids the mathematically invalid elementwise inv_boxcox/boxcox transform on additive
    (possibly negative) slope and seasonal seed states when Box-Cox lambda varies.
    """
    n, m1 = W_tilde.shape
    P0 = np.linalg.pinv(W_tilde)  # m1 x n
    U = P0.T  # n x m1
    V = np.empty_like(U)
    adj = np.zeros((m1, m1), dtype=np.float64)
    DT = D_11.T
    for t in range(n - 1, -1, -1):
        V[t] = U[t] + g_0 @ adj
        adj = DT @ adj - np.outer(w_0, U[t])
    return V.T  # m1 x n


def _build_initial_simplex(
    params_scaled,
    scale,
    use_boxcox,
    BoxCox_lambda,
    bc_lower_bound,
    bc_upper_bound,
    use_trend,
    use_damped_trend,
    n_gamma,
    n_arma,
):
    """Build an explicit initial Nelder-Mead simplex with well-scaled admissible perturbations.

    Avoids SciPy's default zdelt=0.00025 collapse on zero-initialized gamma/ARMA parameters
    (which otherwise steps gamma by 2.5e-9 when scale=1e-5).
    """
    steps_unscaled = []
    if use_boxcox:
        bc_step = 0.05
        if BoxCox_lambda + bc_step > bc_upper_bound:
            if BoxCox_lambda - bc_step >= bc_lower_bound:
                bc_step = -0.05
            elif bc_upper_bound > bc_lower_bound:
                bc_step = 0.5 * (bc_upper_bound - bc_lower_bound)
        steps_unscaled.append(bc_step)
    steps_unscaled.append(0.05)  # alpha
    if use_trend:
        steps_unscaled.append(0.02)  # beta
        if use_damped_trend:
            steps_unscaled.append(-0.05)  # phi starts at 0.999 <= 1.0
    steps_unscaled.extend([0.001] * n_gamma)
    steps_unscaled.extend([0.05] * n_arma)

    d_opt = len(params_scaled)
    simplex = np.tile(params_scaled, (d_opt + 1, 1))
    for i in range(d_opt):
        simplex[i + 1, i] = params_scaled[i] + steps_unscaled[i] / scale[i]
    return simplex


def calcLikelihoodTBATS(
    params,
    use_boxcox,
    use_trend,
    use_damped_trend,
    use_arma_errors,
    y,
    y_trans,
    seasonal_periods,
    k_vector,
    tau,
    w_transpose,
    F,
    g,
    gamma_bold,
    x_nought,
    seed_state_matrix,
    sum_log_y,
    bc_lower_bound,
    bc_upper_bound,
    p,
    q,
    scale,
):
    BoxCox_lambda, alpha, beta, phi, gamma_one_v, gamma_two_v, ar_coeffs, ma_coeffs = (
        extract_params(
            params * scale,
            use_boxcox,
            use_trend,
            use_damped_trend,
            use_arma_errors,
            seasonal_periods,
            p,
            q,
        )
    )

    if use_boxcox and (
        not np.isfinite(BoxCox_lambda)
        or BoxCox_lambda < bc_lower_bound
        or BoxCox_lambda > bc_upper_bound
    ):
        return 1e20

    w_transpose = updateTBATSWMatrix(w_transpose, phi, tau, ar_coeffs, ma_coeffs, p, q)
    g = updateTBATSGMatrix(
        g, gamma_bold, alpha, beta, k_vector, gamma_one_v, gamma_two_v
    )
    F = updateTBATSFMatrix(
        F, phi, alpha, beta, gamma_bold, ar_coeffs, ma_coeffs, p, q, tau
    )

    # Check admissibility before Box-Cox transform and filtering
    D = F - np.dot(g, w_transpose)
    if not checkAdmissibility(
        BoxCox_lambda, bc_lower_bound, bc_upper_bound, phi, ar_coeffs, ma_coeffs, D
    ):
        return 1e20

    if use_boxcox:
        y_trans = boxcox(y, BoxCox_lambda)
        m1 = seed_state_matrix.shape[0]
        x_cur = np.zeros_like(x_nought)
        x_cur[:m1] = seed_state_matrix @ y_trans
    else:
        x_cur = x_nought

    _, e, _ = calcTBATSFaster(y_trans, w_transpose, g, F, x_cur)

    sse = float(np.sum(e * e))
    if not np.isfinite(sse) or sse < 0.0:
        return 1e20
    sse = max(sse, float(np.finfo(np.float64).tiny))

    n = len(y_trans)
    if use_boxcox:
        log_likelihood = n * np.log(sse) - 2.0 * (BoxCox_lambda - 1.0) * sum_log_y
    else:
        log_likelihood = n * np.log(sse)

    if not np.isfinite(log_likelihood):
        return 1e20

    return log_likelihood


def tbats_model_generator(
    y,
    seasonal_periods,
    k_vector,
    use_boxcox,
    bc_lower_bound,
    bc_upper_bound,
    use_trend,
    use_damped_trend,
    use_arma_errors,
    ar_coeffs,
    ma_coeffs,
    harmonic_freqs=None,
):
    seasonal_periods = np.asarray(seasonal_periods, dtype=np.float64)
    k_vector = np.asarray(k_vector, dtype=np.int64)
    if harmonic_freqs is None:
        harmonic_freqs = _default_harmonic_freqs(seasonal_periods, k_vector)
    else:
        harmonic_freqs = np.asarray(harmonic_freqs, dtype=np.float64)

    # Initial Box-Cox transformation (if required)
    if use_boxcox:
        if np.any(y <= 0):
            raise ValueError(
                "Box-Cox transformation requires strictly positive data."
            )
        guerrero_season = (
            max(int(round(float(np.max(seasonal_periods)))), 1)
            if seasonal_periods.size > 0
            else 1
        )
        BoxCox_lambda = boxcox_lambda(
            y,
            method="guerrero",
            season_length=guerrero_season,
            lower=bc_lower_bound,
            upper=bc_upper_bound,
        )
        if not np.isfinite(BoxCox_lambda):
            BoxCox_lambda = 0.5 * (bc_lower_bound + bc_upper_bound)
        BoxCox_lambda = float(np.clip(BoxCox_lambda, bc_lower_bound, bc_upper_bound))
        y_trans = boxcox(y, BoxCox_lambda)
        sum_log_y = float(np.sum(np.log(y)))
    else:
        BoxCox_lambda = None
        y_trans = y
        sum_log_y = 0.0

    p, q = findPQ(ar_coeffs, ma_coeffs)

    # select starting params
    (
        alpha,
        adj_beta,
        beta,
        b,
        phi,
        gamma_one_v,
        gamma_two_v,
        s_vector,
        d_vector,
        epsilon_vector,
    ) = initial_parameters(k_vector, use_trend, use_damped_trend, ar_coeffs, ma_coeffs)

    # seed states
    x_nought = makeXMatrix(b, s_vector, d_vector, epsilon_vector)

    # tau and precomputed cos/sin tables
    tau = 2 * int(np.sum(k_vector))
    m1 = 1 + adj_beta + tau
    k_vec_i32 = np.ascontiguousarray(k_vector, dtype=np.int32)
    cos_table = np.ascontiguousarray(np.cos(harmonic_freqs), dtype=np.float64)
    sin_table = np.ascontiguousarray(np.sin(harmonic_freqs), dtype=np.float64)
    sin_table = np.where(np.abs(sin_table) < 1e-12, 0.0, sin_table)
    has_gamma_two = np.empty(len(k_vector), dtype=bool)
    h_off = 0
    for s, k in enumerate(k_vector):
        k_int = int(k)
        has_gamma_two[s] = bool(np.any(sin_table[h_off : h_off + k_int] != 0.0))
        h_off += k_int
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    y_trans_arr = np.ascontiguousarray(y_trans, dtype=np.float64)
    beta_val = 0.0 if beta is None else float(beta)
    phi_val = 1.0 if phi is None else float(phi)
    ar_init = np.zeros(p, dtype=np.float64)
    ma_init = np.zeros(q, dtype=np.float64)

    # Find seed states via sparse filter + sparse W_tilde + SVD OLS
    _, e, _ = _tbats.calcSparseFilter(
        y_trans_arr,
        bool(use_trend),
        float(alpha),
        beta_val,
        phi_val,
        k_vec_i32,
        cos_table,
        sin_table,
        gamma_one_v,
        gamma_two_v,
        ar_init,
        ma_init,
        x_nought,
    )

    w_tilda_transpose = _tbats.computeWTilde(
        y_arr.shape[0],
        bool(use_trend),
        float(alpha),
        beta_val,
        phi_val,
        k_vec_i32,
        cos_table,
        sin_table,
        gamma_one_v,
        gamma_two_v,
    )

    x_nought = np.linalg.lstsq(w_tilda_transpose, e.ravel(), rcond=None)[0]

    if use_boxcox:
        P0 = np.ascontiguousarray(np.linalg.pinv(w_tilda_transpose), dtype=np.float64)
        seed_state_matrix = _tbats.computeBoxCoxSeedMatrix(
            P0,
            bool(use_trend),
            float(alpha),
            beta_val,
            phi_val,
            k_vec_i32,
            cos_table,
            sin_table,
            gamma_one_v,
            gamma_two_v,
        )
    else:
        seed_state_matrix = np.empty((0, 0), dtype=np.float64)

    if (p != 0) or (q != 0):
        arma_seed_states = np.zeros((p + q,), dtype=np.float64)
        x_nought = np.concatenate((x_nought, arma_seed_states))
    x_nought = np.ascontiguousarray(x_nought, dtype=np.float64)

    # Optimization
    # Create vector with parameters
    scale = []
    if use_boxcox:
        params = np.concatenate([np.array([BoxCox_lambda]), np.array([alpha])])
        scale.extend([0.001, 0.01])
    else:
        params = np.array([alpha])
        scale.append(0.01)
    if beta is not None:
        params = np.concatenate([params, np.array([beta])])
        scale.append(0.01)
    if phi is not None and phi != 1:
        use_damped_trend = True
        params = np.concatenate([params, np.array([phi])])
        scale.append(0.01)
    else:
        use_damped_trend = False
    gamma_two_active = gamma_two_v[has_gamma_two]
    params = np.concatenate([params, gamma_one_v, gamma_two_active])
    n_gamma = gamma_one_v.size + gamma_two_active.size
    scale.extend(n_gamma * [1e-5])
    n_arma = 0
    if ar_coeffs is not None:
        params = np.concatenate([params, ar_coeffs])
        scale.extend(ar_coeffs.size * [0.1])
        n_arma += ar_coeffs.size
    if ma_coeffs is not None:
        params = np.concatenate([params, ma_coeffs])
        scale.extend(ma_coeffs.size * [0.1])
        n_arma += ma_coeffs.size

    scale = np.ascontiguousarray(scale, dtype=np.float64)
    params_scaled = params / scale
    initial_simplex = np.ascontiguousarray(
        _build_initial_simplex(
            params_scaled,
            scale,
            use_boxcox,
            BoxCox_lambda,
            bc_lower_bound,
            bc_upper_bound,
            use_trend,
            use_damped_trend,
            n_gamma,
            n_arma,
        ),
        dtype=np.float64,
    )

    # Solve optimization problem in C++ 
    optim_params, log_likelihood, _ = _tbats.optimize(
        y_arr,
        y_trans_arr,
        initial_simplex,
        scale,
        bool(use_boxcox),
        float(bc_lower_bound),
        float(bc_upper_bound),
        bool(use_trend),
        bool(use_damped_trend),
        k_vec_i32,
        cos_table,
        sin_table,
        int(p),
        int(q),
        x_nought,
        seed_state_matrix,
        int(100 * params_scaled.size**2),
    )
    optim_params = np.asarray(optim_params, dtype=np.float64)

    (
        optim_BoxCox_lambda,
        optim_alpha,
        optim_beta,
        optim_phi,
        optim_gamma_one_v,
        optim_gamma_two_v,
        optim_ar_coeffs,
        optim_ma_coeffs,
    ) = extract_params(
        optim_params,
        use_boxcox,
        use_trend,
        use_damped_trend,
        use_arma_errors,
        seasonal_periods,
        p,
        q,
        has_gamma_two=has_gamma_two,
    )

    # Construct final state-space matrices once for forecasting / prediction intervals
    w_transpose = makeTBATSWMatrix(
        optim_phi, k_vector, optim_ar_coeffs, optim_ma_coeffs, tau
    )
    g, gamma_bold = makeTBATSGMatrix(
        k_vector,
        optim_alpha,
        adj_beta,
        optim_beta,
        optim_gamma_one_v,
        optim_gamma_two_v,
        p,
        q,
        tau,
    )
    F = makeTBATSFMatrix(
        optim_phi,
        tau,
        optim_alpha,
        optim_beta,
        optim_ar_coeffs,
        optim_ma_coeffs,
        gamma_bold,
        seasonal_periods,
        k_vector,
        harmonic_freqs=harmonic_freqs,
    )

    if use_boxcox:
        y_trans_final = np.ascontiguousarray(
            boxcox(y_arr, optim_BoxCox_lambda), dtype=np.float64
        )
        x_nought = np.zeros_like(x_nought)
        x_nought[:m1] = seed_state_matrix @ y_trans_final
    else:
        y_trans_final = y_trans_arr

    fitted, errors, x = _tbats.calcSparseFilter(
        y_trans_final,
        bool(use_trend),
        float(optim_alpha),
        0.0 if optim_beta is None else float(optim_beta),
        1.0 if optim_phi is None else float(optim_phi),
        k_vec_i32,
        cos_table,
        sin_table,
        np.ascontiguousarray(optim_gamma_one_v, dtype=np.float64),
        np.ascontiguousarray(optim_gamma_two_v, dtype=np.float64),
        np.zeros(0, dtype=np.float64)
        if optim_ar_coeffs is None
        else np.ascontiguousarray(optim_ar_coeffs, dtype=np.float64),
        np.zeros(0, dtype=np.float64)
        if optim_ma_coeffs is None
        else np.ascontiguousarray(optim_ma_coeffs, dtype=np.float64),
        x_nought,
    )

    sigma2 = float(np.sum(errors * errors)) / len(y_trans_final)

    # Log-likelihood returned by optimizer
    log_likelihood = float(log_likelihood)

    # AIC: free optimized parameters + free initial states
    # (excluding fixed-at-zero ARMA states and unobservable sine states)
    n_nyquist = int(np.sum(sin_table == 0.0))
    kval = len(optim_params) + (m1 - n_nyquist)
    # Boundary decrements only for parameters actually included in optim_params
    if use_boxcox and optim_BoxCox_lambda is not None and abs(optim_BoxCox_lambda - 1.0) < 1e-8:
        kval -= 1
    if use_trend and optim_beta is not None and abs(optim_beta) < 1e-8:
        kval -= 1
    if use_damped_trend and optim_phi is not None and abs(optim_phi - 1.0) < 1e-8:
        kval -= 1

    aic = log_likelihood + 2 * kval

    res = {
        "fitted": fitted,
        "errors": errors,
        "sigma2": sigma2,
        "aic": aic,
        "optim_params": optim_params,
        "F": F,
        "w_transpose": w_transpose,
        "g": g,
        "x": x,
        "k_vector": k_vector,
        "harmonic_freqs": harmonic_freqs,
        "BoxCox_lambda": optim_BoxCox_lambda,
        "p": p,
        "q": q,
        "seed_states": x_nought,
    }

    return res


def tbats_model(
    y,
    seasonal_periods,
    k_vector,
    use_boxcox,
    bc_lower_bound,
    bc_upper_bound,
    use_trend,
    use_damped_trend,
    use_arma_errors,
    harmonic_freqs=None,
):
    # First model - No ARMA errors
    ar_coeffs = None
    ma_coeffs = None

    best_model = tbats_model_generator(
        y,
        seasonal_periods,
        k_vector,
        use_boxcox,
        bc_lower_bound,
        bc_upper_bound,
        use_trend,
        use_damped_trend,
        use_arma_errors,
        ar_coeffs,
        ma_coeffs,
        harmonic_freqs=harmonic_freqs,
    )
    best_model["description"] = {
        "use_boxcox": use_boxcox,
        "use_trend": use_trend,
        "use_damped_trend": use_damped_trend,
        "use_arma_errors": False,
    }

    # Second model - ARMA errors
    if use_arma_errors:
        errors = best_model["errors"][0]  # ARMA errors from first model
        with np.errstate(invalid="ignore"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                fit = auto_arima_f(
                    errors,
                    d=0,
                    max_d=0,
                    seasonal=False,
                    allowmean=False,
                    allowdrift=False,
                )
        p, q = fit["arma"][:2]
        if p != 0 or q != 0:
            ar_coeffs = np.zeros(p) if p != 0 else None
            ma_coeffs = np.zeros(q) if q != 0 else None

            model_arma_errors = tbats_model_generator(
                y,
                seasonal_periods,
                k_vector,
                use_boxcox,
                bc_lower_bound,
                bc_upper_bound,
                use_trend,
                use_damped_trend,
                use_arma_errors,
                ar_coeffs,
                ma_coeffs,
                harmonic_freqs=harmonic_freqs,
            )

            if (
                model_arma_errors["aic"] < best_model["aic"]
            ):  # strict inequality prevents selecting ARMA without AIC improvement
                best_model = model_arma_errors
                best_model["description"] = {
                    "use_boxcox": use_boxcox,
                    "use_trend": use_trend,
                    "use_damped_trend": use_damped_trend,
                    "use_arma_errors": True,
                }

    return best_model


def _constant_series_model(y):
    n = len(y)
    c = float(y[0])
    return {
        "fitted": np.full((1, n), c, dtype=np.float64),
        "errors": np.zeros((1, n), dtype=np.float64),
        "sigma2": 0.0,
        "aic": 0.0,
        "optim_params": np.array([0.0], dtype=np.float64),
        "F": np.array([[1.0]], dtype=np.float64),
        "w_transpose": np.array([[1.0]], dtype=np.float64),
        "g": np.array([[0.0]], dtype=np.float64),
        "x": np.full((n, 1), c, dtype=np.float64),
        "k_vector": np.array([], dtype=np.int64),
        "harmonic_freqs": np.array([], dtype=np.float64),
        "BoxCox_lambda": None,
        "p": 0,
        "q": 0,
        "seed_states": np.array([c], dtype=np.float64),
        "description": {
            "use_boxcox": False,
            "use_trend": False,
            "use_damped_trend": False,
            "use_arma_errors": False,
        },
    }


def tbats_selection(
    y,
    seasonal_periods,
    use_boxcox,
    bc_lower_bound,
    bc_upper_bound,
    use_trend,
    use_damped_trend,
    use_arma_errors,
):
    # Check for banned parameter combinations
    if not use_trend and use_damped_trend:
        raise ValueError("Can't use damped trend without trend")

    # Validate seasonal periods (allow 1 as non-seasonal, or >= 2)
    seasonal_periods = _validate_season_length(seasonal_periods)

    # Validate input series (reject empty or missing/non-finite values)
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size == 0:
        raise ValueError("Input series `y` must not be empty.")
    if not np.all(np.isfinite(y)):
        raise ValueError("Input series `y` contains NaN or non-finite values.")

    # Short-circuit constant (or length-1) series
    if len(y) == 1 or np.ptp(y) == 0.0:
        return _constant_series_model(y)

    # Check if there are negative or zero values
    if use_boxcox in (True, None) and np.any(y <= 0):
        warnings.warn(
            "Data contains zero or negative values, disabling Box-Cox transformation."
        )
        use_boxcox = False

    # Choose the number of harmonics (with per-harmonic deduplication across periods)
    active_periods, k_vector, harmonic_freqs = _select_harmonics(y, seasonal_periods)

    # Select combinations to try out
    if use_boxcox is None:
        B = [True, False]
    else:
        B = [use_boxcox]

    if use_trend is None:
        if use_damped_trend is None:
            T = [[True, True], [True, False], [False, False]]
        elif use_damped_trend:
            T = [[True, True]]
        else:
            T = [[True, False], [False, False]]
    elif use_trend:
        if use_damped_trend is None:
            T = [[True, True], [True, False]]
        elif use_damped_trend:
            T = [[True, True]]
        else:
            T = [[True, False]]
    else:
        T = [[False, False]]

    A = [use_arma_errors]

    combinations = [(b, t, a) for b, t, a in product(B, T, A)]

    mod = {"aic": np.inf}
    for boxcox_var, (trend, damped_trend), arma_errors in combinations:
        new_mod = tbats_model(
            y,
            active_periods,
            k_vector,
            boxcox_var,
            bc_lower_bound,
            bc_upper_bound,
            trend,
            damped_trend,
            arma_errors,
            harmonic_freqs=harmonic_freqs,
        )
        if new_mod["aic"] < mod["aic"]:
            mod = new_mod

    return mod


def tbats_forecast(mod, h):  # this function is the same as bats_forecast
    fcst = np.zeros(h)
    xx = np.zeros((h, mod["x"].shape[1]))
    w = mod["w_transpose"][0]

    fcst[0] = np.dot(w, mod["x"][-1])
    xx[0] = np.dot(mod["F"], mod["x"][-1])

    if h > 1:
        for t in range(1, h):
            xx[t] = np.dot(mod["F"], xx[t - 1])
            fcst[t] = np.dot(w, xx[t - 1])

    res = {"mean": fcst}

    return res


def _compute_sigmah(obj, h):
    """Computes the forecast standard deviation sigmah required for prediction intervals.

    Uses exact matrix-vector recurrence v_j = F^j g, c_j = w' v_{j-1}.
    """
    var_mult = np.zeros(h, dtype=np.float64)
    var_mult[0] = 1.0
    if h > 1:
        w = obj["w_transpose"][0]
        F = obj["F"]
        v = obj["g"][:, 0].copy()
        for j in range(1, h):
            cj = float(np.dot(w, v))
            var_mult[j] = var_mult[j - 1] + cj * cj
            if j < h - 1:
                v = F @ v
    sigma2h = obj["sigma2"] * var_mult
    sigmah = np.sqrt(sigma2h)
    return sigmah

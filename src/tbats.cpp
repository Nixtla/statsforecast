#define _USE_MATH_DEFINES
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "nelder_mead.h"

// Named tbats_ns (not tbats) to avoid collision with the pybind11 submodule name
namespace tbats_ns {
namespace py = pybind11;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr double kAdmissibilityBound = 1.0 + 1e-2;
constexpr double kPenalty = 1e20;

// Exact Schur-Cohn / Levinson-Durbin test checking whether all roots of
// P(z) = 1 + sum_{k=1}^m c_k z^k   (c_k = negate_tail ? -coeffs[k-1] : coeffs[k-1])
// satisfy |z| > radius. Zero heap allocations for m <= 64.
static bool schurCohnAdmissible(const double *coeffs, int len, bool negate_tail,
                                double radius) {
  int deg = 0;
  for (int i = len - 1; i >= 0; --i) {
    if (!std::isfinite(coeffs[i])) return false;
    if (std::abs(coeffs[i]) > 1e-8) {
      deg = i + 1;
      break;
    }
  }
  if (deg == 0) return true;

  std::array<double, 65> stack_a{};
  std::array<double, 65> stack_b{};
  std::vector<double> heap_a, heap_b;
  double *a = stack_a.data();
  double *b = stack_b.data();
  if (deg > 64) {
    heap_a.resize(deg + 1);
    heap_b.resize(deg + 1);
    a = heap_a.data();
    b = heap_b.data();
  }

  a[0] = 1.0;
  double r_pow = radius;
  for (int k = 1; k <= deg; ++k) {
    double c = negate_tail ? -coeffs[k - 1] : coeffs[k - 1];
    a[k] = c * r_pow;
    if (!std::isfinite(a[k])) return false;
    r_pow *= radius;
  }

  for (int k = deg; k >= 1; --k) {
    const double kappa = a[k];
    if (!std::isfinite(kappa) || std::abs(kappa) >= 1.0) {
      return false;
    }
    if (k == 1) break;
    const double inv_denom = 1.0 / (1.0 - kappa * kappa);
    b[0] = 1.0;
    for (int j = 1; j < k; ++j) {
      b[j] = (a[j] - kappa * a[k - j]) * inv_denom;
    }
    std::swap(a, b);
  }
  return true;
}

// Check max |eig(D_11)| < kAdmissibilityBound using exact block lower-triangular
// reduction (D = F - g w' has spec(D) = spec(D_11) U {0^p} U {1/z_k^MA}).
static bool checkD11Admissible(
    bool use_trend, double alpha, double beta, double phi,
    const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two, MatrixXd &D11,
    Eigen::EigenSolver<MatrixXd> &eig_solver) {
  const int adj_beta = use_trend ? 1 : 0;
  const int n_seas = static_cast<int>(k_vector.size());
  int tau = 0;
  for (int s = 0; s < n_seas; ++s) tau += 2 * k_vector[s];
  const int m1 = 1 + adj_beta + tau;

  if (m1 == 1) {
    return std::isfinite(alpha) && std::abs(1.0 - alpha) < kAdmissibilityBound;
  }
  if (m1 == 2) {
    // D11 = [[1 - alpha, phi*(1 - alpha)], [-beta, phi*(1 - beta)]]
    // tr = (1 - alpha) + phi*(1 - beta), det = phi*(1 - alpha)
    if (!std::isfinite(alpha) || !std::isfinite(beta) || !std::isfinite(phi))
      return false;
    const double tr = (1.0 - alpha) + phi * (1.0 - beta);
    const double det = phi * (1.0 - alpha);
    const double disc = tr * tr - 4.0 * det;
    if (disc >= 0.0) {
      const double sq = std::sqrt(disc);
      const double r1 = std::abs(0.5 * (tr + sq));
      const double r2 = std::abs(0.5 * (tr - sq));
      return r1 < kAdmissibilityBound && r2 < kAdmissibilityBound;
    } else {
      return det < kAdmissibilityBound * kAdmissibilityBound;
    }
  }

  // General m1 >= 3: populate D11 = F_11 - g_11 * w_11' in-place
  D11.setZero();

  // Fill -g_11 * w_11' for columns where w_11(c) != 0
  // Helper lambda writes -w_c * g_11 into column c
  auto sub_g_col = [&](int c, double wc) {
    D11(0, c) = -alpha * wc;
    if (use_trend) D11(1, c) = -beta * wc;
    int pos = 1 + adj_beta;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = k_vector[s];
      const double g1 = -gamma_one[s] * wc;
      const double g2 = -gamma_two[s] * wc;
      for (int j = 0; j < ks; ++j) {
        D11(pos + j, c) = g1;
        D11(pos + ks + j, c) = g2;
      }
      pos += 2 * ks;
    }
  };

  sub_g_col(0, 1.0);
  if (use_trend) sub_g_col(1, phi);
  {
    int pos = 1 + adj_beta;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = k_vector[s];
      for (int j = 0; j < ks; ++j) {
        sub_g_col(pos + j, 1.0);
      }
      pos += 2 * ks;
    }
  }

  // Add F_11 entries
  D11(0, 0) += 1.0;
  if (use_trend) {
    D11(0, 1) += phi;
    D11(1, 1) += phi;
  }
  {
    int pos = 1 + adj_beta;
    int freq_idx = 0;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = k_vector[s];
      for (int j = 0; j < ks; ++j) {
        const double ct = cos_table[freq_idx];
        const double st = sin_table[freq_idx];
        ++freq_idx;
        const int r = pos + j;
        const int rk = pos + ks + j;
        D11(r, r) += ct;
        D11(r, rk) += st;
        D11(rk, r) -= st;
        D11(rk, rk) += ct;
      }
      pos += 2 * ks;
    }
  }

  if (!D11.allFinite()) return false;
  eig_solver.compute(D11, /*computeEigenvectors=*/false);
  if (eig_solver.info() != Eigen::Success) return false;
  const auto &eigs = eig_solver.eigenvalues();
  for (Eigen::Index i = 0; i < eigs.size(); ++i) {
    const double mod = std::abs(eigs[i]);
    if (!std::isfinite(mod) || mod >= kAdmissibilityBound) {
      return false;
    }
  }
  return true;
}

bool checkAdmissibilityFast(
    bool use_boxcox, double boxcox_lambda, double bc_lower_bound,
    double bc_upper_bound, bool use_trend, double alpha, double beta,
    double phi, const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two,
    const Eigen::Ref<const VectorXd> &ar_coeffs,
    const Eigen::Ref<const VectorXd> &ma_coeffs) {
  if (use_boxcox) {
    if (!std::isfinite(boxcox_lambda) || boxcox_lambda < bc_lower_bound ||
        boxcox_lambda > bc_upper_bound) {
      return false;
    }
  }
  if (!std::isfinite(alpha)) return false;
  if (use_trend) {
    if (!std::isfinite(beta) || !std::isfinite(phi) || phi < 0.8 || phi > 1.0) {
      return false;
    }
  }
  if (ar_coeffs.size() > 0 &&
      !schurCohnAdmissible(ar_coeffs.data(), static_cast<int>(ar_coeffs.size()),
                           /*negate_tail=*/true, kAdmissibilityBound)) {
    return false;
  }
  if (ma_coeffs.size() > 0 &&
      !schurCohnAdmissible(ma_coeffs.data(), static_cast<int>(ma_coeffs.size()),
                           /*negate_tail=*/false, kAdmissibilityBound)) {
    return false;
  }

  const int adj_beta = use_trend ? 1 : 0;
  int tau = 0;
  for (Eigen::Index s = 0; s < k_vector.size(); ++s) tau += 2 * k_vector[s];
  const int m1 = 1 + adj_beta + tau;
  MatrixXd D11(m1, m1);
  Eigen::EigenSolver<MatrixXd> eig_solver;
  return checkD11Admissible(use_trend, alpha, beta, phi, k_vector, cos_table,
                            sin_table, gamma_one, gamma_two, D11, eig_solver);
}

// Zero-allocation sparse scalar-SSE recurrence updating x_cur in-place.
static double calcSparseSSE(
    const Eigen::Ref<const VectorXd> &y_trans, bool use_trend, double alpha,
    double beta, double phi, const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two,
    const Eigen::Ref<const VectorXd> &ar_coeffs,
    const Eigen::Ref<const VectorXd> &ma_coeffs, VectorXd &x_cur) {
  const Eigen::Index n = y_trans.size();
  const int adj_beta = use_trend ? 1 : 0;
  const int seas_start = 1 + adj_beta;
  const int n_seas = static_cast<int>(k_vector.size());
  int tau = 0;
  for (int s = 0; s < n_seas; ++s) tau += 2 * k_vector[s];
  const int ar_start = seas_start + tau;
  const int p = static_cast<int>(ar_coeffs.size());
  const int ma_start = ar_start + p;
  const int q = static_cast<int>(ma_coeffs.size());

  double *x = x_cur.data();
  const double *yt = y_trans.data();
  const double *ct = cos_table.data();
  const double *st = sin_table.data();
  const double *g1_ptr = gamma_one.data();
  const double *g2_ptr = gamma_two.data();
  const double *ar_ptr = ar_coeffs.data();
  const double *ma_ptr = ma_coeffs.data();
  const int *kv_ptr = k_vector.data();

  double sse = 0.0;
  for (Eigen::Index t = 0; t < n; ++t) {
    // 1. ARMA linear combination
    double arma_sum = 0.0;
    for (int j = 0; j < p; ++j) arma_sum += ar_ptr[j] * x[ar_start + j];
    for (int j = 0; j < q; ++j) arma_sum += ma_ptr[j] * x[ma_start + j];

    // 2. Measurement yhat = w' * x
    double yhat = x[0];
    if (use_trend) yhat += phi * x[1];
    {
      int pos = seas_start;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        for (int j = 0; j < ks; ++j) yhat += x[pos + j];
        pos += 2 * ks;
      }
    }
    yhat += arma_sum;

    // 3. Residual and total disturbance d_t = arma_sum + e_t
    const double e = yt[t] - yhat;
    sse += e * e;
    const double d_t = arma_sum + e;

    // 4. In-place state update x_next = F * x + g * e
    if (use_trend) {
      const double phi_b = phi * x[1];
      x[0] = x[0] + phi_b + alpha * d_t;
      x[1] = phi_b + beta * d_t;
    } else {
      x[0] = x[0] + alpha * d_t;
    }

    {
      int pos = seas_start;
      int freq_idx = 0;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        const double g1_d = g1_ptr[s] * d_t;
        const double g2_d = g2_ptr[s] * d_t;
        for (int j = 0; j < ks; ++j) {
          const double c = ct[freq_idx];
          const double sn = st[freq_idx];
          ++freq_idx;
          const double s_old = x[pos + j];
          const double ss_old = x[pos + ks + j];
          x[pos + j] = c * s_old + sn * ss_old + g1_d;
          x[pos + ks + j] = -sn * s_old + c * ss_old + g2_d;
        }
        pos += 2 * ks;
      }
    }

    if (p > 0) {
      for (int j = p - 1; j >= 1; --j) x[ar_start + j] = x[ar_start + j - 1];
      x[ar_start] = d_t;
    }
    if (q > 0) {
      for (int j = q - 1; j >= 1; --j) x[ma_start + j] = x[ma_start + j - 1];
      x[ma_start] = e;
    }
  }
  return sse;
}

// Exact sparse TBATS filter returning (yhat, e, x) matching calcFaster.
std::tuple<RowMajorMatrixXd, RowMajorMatrixXd, RowMajorMatrixXd>
calcSparseFilter(
    const Eigen::Ref<const VectorXd> &y_trans, bool use_trend, double alpha,
    double beta, double phi, const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two,
    const Eigen::Ref<const VectorXd> &ar_coeffs,
    const Eigen::Ref<const VectorXd> &ma_coeffs,
    const Eigen::Ref<const VectorXd> &x_nought) {
  const Eigen::Index n = y_trans.size();
  const int adj_beta = use_trend ? 1 : 0;
  const int seas_start = 1 + adj_beta;
  const int n_seas = static_cast<int>(k_vector.size());
  int tau = 0;
  for (int s = 0; s < n_seas; ++s) tau += 2 * k_vector[s];
  const int ar_start = seas_start + tau;
  const int p = static_cast<int>(ar_coeffs.size());
  const int ma_start = ar_start + p;
  const int q = static_cast<int>(ma_coeffs.size());
  const Eigen::Index state_dim = 1 + adj_beta + tau + p + q;

  if (n <= 0) {
    throw std::invalid_argument("y_trans must be non-empty.");
  }
  if (x_nought.size() != state_dim) {
    throw std::invalid_argument("Inconsistent x_nought dimension.");
  }
  if (cos_table.size() * 2 != tau || sin_table.size() * 2 != tau) {
    throw std::invalid_argument("Inconsistent cos/sin table length.");
  }

  RowMajorMatrixXd yhat(1, n);
  RowMajorMatrixXd e(1, n);
  RowMajorMatrixXd x_hist(n, state_dim);
  VectorXd x_cur = x_nought;

  double *x = x_cur.data();
  const double *yt = y_trans.data();
  const double *ct = cos_table.data();
  const double *st = sin_table.data();
  const double *g1_ptr = gamma_one.data();
  const double *g2_ptr = gamma_two.data();
  const double *ar_ptr = ar_coeffs.data();
  const double *ma_ptr = ma_coeffs.data();
  const int *kv_ptr = k_vector.data();

  for (Eigen::Index t = 0; t < n; ++t) {
    double arma_sum = 0.0;
    for (int j = 0; j < p; ++j) arma_sum += ar_ptr[j] * x[ar_start + j];
    for (int j = 0; j < q; ++j) arma_sum += ma_ptr[j] * x[ma_start + j];

    double yh = x[0];
    if (use_trend) yh += phi * x[1];
    {
      int pos = seas_start;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        for (int j = 0; j < ks; ++j) yh += x[pos + j];
        pos += 2 * ks;
      }
    }
    yh += arma_sum;

    const double err = yt[t] - yh;
    const double d_t = arma_sum + err;
    yhat(0, t) = yh;
    e(0, t) = err;

    if (use_trend) {
      const double phi_b = phi * x[1];
      x[0] = x[0] + phi_b + alpha * d_t;
      x[1] = phi_b + beta * d_t;
    } else {
      x[0] = x[0] + alpha * d_t;
    }

    {
      int pos = seas_start;
      int freq_idx = 0;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        const double g1_d = g1_ptr[s] * d_t;
        const double g2_d = g2_ptr[s] * d_t;
        for (int j = 0; j < ks; ++j) {
          const double c = ct[freq_idx];
          const double sn = st[freq_idx];
          ++freq_idx;
          const double s_old = x[pos + j];
          const double ss_old = x[pos + ks + j];
          x[pos + j] = c * s_old + sn * ss_old + g1_d;
          x[pos + ks + j] = -sn * s_old + c * ss_old + g2_d;
        }
        pos += 2 * ks;
      }
    }

    if (p > 0) {
      for (int j = p - 1; j >= 1; --j) x[ar_start + j] = x[ar_start + j - 1];
      x[ar_start] = d_t;
    }
    if (q > 0) {
      for (int j = q - 1; j >= 1; --j) x[ma_start + j] = x[ma_start + j - 1];
      x[ma_start] = err;
    }

    x_hist.row(t) = x_cur.transpose();
  }

  return {yhat, e, x_hist};
}

// Exact sparse recursion for W_tilde[t] = W_tilde[t-1] @ D_11.
RowMajorMatrixXd computeWTilde(
    Eigen::Index n, bool use_trend, double alpha, double beta, double phi,
    const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two) {
  if (n <= 0) {
    throw std::invalid_argument("n must be positive.");
  }
  const int adj_beta = use_trend ? 1 : 0;
  const int seas_start = 1 + adj_beta;
  const int n_seas = static_cast<int>(k_vector.size());
  int tau = 0;
  for (int s = 0; s < n_seas; ++s) tau += 2 * k_vector[s];
  const int m1 = 1 + adj_beta + tau;

  RowMajorMatrixXd W = RowMajorMatrixXd::Zero(n, m1);

  // Row 0 = w_11'
  W(0, 0) = 1.0;
  if (use_trend) W(0, 1) = phi;
  {
    int pos = seas_start;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = k_vector[s];
      for (int j = 0; j < ks; ++j) W(0, pos + j) = 1.0;
      pos += 2 * ks;
    }
  }

  const double *ct = cos_table.data();
  const double *st = sin_table.data();
  const double *g1_ptr = gamma_one.data();
  const double *g2_ptr = gamma_two.data();
  const int *kv_ptr = k_vector.data();

  for (Eigen::Index t = 1; t < n; ++t) {
    const double *prev = W.row(t - 1).data();
    double *cur = W.row(t).data();

    // vg = prev . g_11
    double vg = alpha * prev[0];
    if (use_trend) vg += beta * prev[1];
    {
      int pos = seas_start;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        const double g1 = g1_ptr[s];
        const double g2 = g2_ptr[s];
        for (int j = 0; j < ks; ++j) {
          vg += g1 * prev[pos + j] + g2 * prev[pos + ks + j];
        }
        pos += 2 * ks;
      }
    }

    // cur = prev @ F_11 - vg * w_11'
    cur[0] = prev[0] - vg;
    if (use_trend) cur[1] = phi * (prev[0] + prev[1] - vg);

    int pos = seas_start;
    int freq_idx = 0;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = kv_ptr[s];
      for (int j = 0; j < ks; ++j) {
        const double c = ct[freq_idx];
        const double sn = st[freq_idx];
        ++freq_idx;
        const double vs = prev[pos + j];
        const double vss = prev[pos + ks + j];
        cur[pos + j] = c * vs - sn * vss - vg;
        cur[pos + ks + j] = sn * vs + c * vss;
      }
      pos += 2 * ks;
    }
  }

  return W;
}

// Exact sparse backward adjoint recursion computing M_0 = P_0 @ L_0
// where P_0 = pinv(W_tilde) has shape (m1, n).
RowMajorMatrixXd computeBoxCoxSeedMatrix(
    const Eigen::Ref<const RowMajorMatrixXd> &P0, bool use_trend, double alpha,
    double beta, double phi, const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table,
    const Eigen::Ref<const VectorXd> &gamma_one,
    const Eigen::Ref<const VectorXd> &gamma_two) {
  const Eigen::Index m1 = P0.rows();
  const Eigen::Index n = P0.cols();
  const int adj_beta = use_trend ? 1 : 0;
  const int seas_start = 1 + adj_beta;
  const int n_seas = static_cast<int>(k_vector.size());

  RowMajorMatrixXd M0(m1, n);
  RowMajorMatrixXd adj = RowMajorMatrixXd::Zero(m1, m1);
  Eigen::RowVectorXd g_adj(m1);
  Eigen::RowVectorXd v_t(m1);
  Eigen::RowVectorXd tmp_r(m1);
  Eigen::RowVectorXd tmp_rk(m1);

  const double *ct = cos_table.data();
  const double *st = sin_table.data();
  const double *g1_ptr = gamma_one.data();
  const double *g2_ptr = gamma_two.data();
  const int *kv_ptr = k_vector.data();

  for (Eigen::Index t = n - 1; t >= 0; --t) {
    // g_adj = g_0' @ adj (1 x m1)
    g_adj.noalias() = alpha * adj.row(0);
    if (use_trend) g_adj.noalias() += beta * adj.row(1);
    {
      int pos = seas_start;
      for (int s = 0; s < n_seas; ++s) {
        const int ks = kv_ptr[s];
        const double g1 = g1_ptr[s];
        const double g2 = g2_ptr[s];
        if (g1 != 0.0 || g2 != 0.0) {
          for (int j = 0; j < ks; ++j) {
            if (g1 != 0.0) g_adj.noalias() += g1 * adj.row(pos + j);
            if (g2 != 0.0) g_adj.noalias() += g2 * adj.row(pos + ks + j);
          }
        }
        pos += 2 * ks;
      }
    }

    // v_t = P0.col(t)' + g_adj; store into M0.col(t)
    v_t.noalias() = P0.col(t).transpose() + g_adj;
    M0.col(t) = v_t.transpose();

    // adj = F_11' @ adj - w_0 * v_t
    // Note: update row 1 BEFORE row 0 since row 1 uses old row 0!
    if (use_trend) {
      adj.row(1) = phi * (adj.row(0) + adj.row(1) - v_t);
    }
    adj.row(0) -= v_t;

    int pos = seas_start;
    int freq_idx = 0;
    for (int s = 0; s < n_seas; ++s) {
      const int ks = kv_ptr[s];
      for (int j = 0; j < ks; ++j) {
        const double c = ct[freq_idx];
        const double sn = st[freq_idx];
        ++freq_idx;
        const int r = pos + j;
        const int rk = pos + ks + j;
        tmp_r.noalias() = c * adj.row(r) - sn * adj.row(rk) - v_t;
        tmp_rk.noalias() = sn * adj.row(r) + c * adj.row(rk);
        adj.row(r) = tmp_r;
        adj.row(rk) = tmp_rk;
      }
      pos += 2 * ks;
    }
  }

  return M0;
}

struct TBATSScratch {
  VectorXd log_y;
  double sum_log_y = 0.0;
  VectorXd y_trans_buf;
  VectorXd x_cur;
  MatrixXd D11;
  Eigen::EigenSolver<MatrixXd> eig_solver;
  VectorXd gamma_one;
  VectorXd gamma_two;
  VectorXd ar_buf;
  VectorXd ma_buf;
  VectorXd unscaled;
};

// Full C++ Nelder-Mead TBATS MLE optimizer with GIL release, zero inner-loop
// heap allocation, admissibility-before-filtering, and exact sparse SSE.
std::tuple<VectorXd, double, int> optimizeTBATS(
    const Eigen::Ref<const VectorXd> &y,
    const Eigen::Ref<const VectorXd> &y_trans_init,
    const Eigen::Ref<const RowMajorMatrixXd> &init_simplex,
    const Eigen::Ref<const VectorXd> &scale, bool use_boxcox,
    double bc_lower_bound, double bc_upper_bound, bool use_trend,
    bool use_damped_trend, const Eigen::Ref<const VectorXi> &k_vector,
    const Eigen::Ref<const VectorXd> &cos_table,
    const Eigen::Ref<const VectorXd> &sin_table, int p, int q,
    const Eigen::Ref<const VectorXd> &x_nought,
    const Eigen::Ref<const RowMajorMatrixXd> &seed_state_matrix, int max_iter,
    double xatol, double fatol) {
  const Eigen::Index n = y.size();
  const int adj_beta = use_trend ? 1 : 0;
  const int n_seas = static_cast<int>(k_vector.size());
  int tau = 0;
  for (int s = 0; s < n_seas; ++s) tau += 2 * k_vector[s];
  const int m1 = 1 + adj_beta + tau;
  const int state_dim = m1 + p + q;
  const Eigen::Index d_opt = scale.size();

  if (n <= 0) throw std::invalid_argument("y must be non-empty.");
  if (init_simplex.rows() != d_opt + 1 || init_simplex.cols() != d_opt) {
    throw std::invalid_argument("init_simplex must have shape (d_opt + 1, d_opt).");
  }
  if (x_nought.size() != state_dim) {
    throw std::invalid_argument("Inconsistent x_nought size.");
  }
  if (use_boxcox &&
      (seed_state_matrix.rows() != m1 || seed_state_matrix.cols() != n)) {
    throw std::invalid_argument("Inconsistent seed_state_matrix dimensions.");
  }

  TBATSScratch scratch;
  if (use_boxcox) {
    scratch.log_y = y.array().log();
    scratch.sum_log_y = scratch.log_y.sum();
    scratch.y_trans_buf.resize(n);
  }
  scratch.x_cur.resize(state_dim);
  scratch.D11.resize(m1, m1);
  scratch.gamma_one.resize(n_seas);
  scratch.gamma_two.resize(n_seas);
  scratch.ar_buf.resize(p);
  scratch.ma_buf.resize(q);
  scratch.unscaled.resize(d_opt);

  // Component s needs gamma_two only when at least one harmonic has sin(omega) != 0
  std::vector<uint8_t> has_gamma_two(n_seas, 0);
  {
    int h_off = 0;
    for (int s = 0; s < n_seas; ++s) {
      for (int j = 0; j < k_vector[s]; ++j) {
        if (sin_table[h_off + j] != 0.0) {
          has_gamma_two[s] = 1;
        }
      }
      h_off += k_vector[s];
    }
  }

  auto eval_likelihood = [&](const VectorXd &params_scaled) -> double {
    // Unscale parameters
    scratch.unscaled.noalias() = params_scaled.cwiseProduct(scale);
    const double *u = scratch.unscaled.data();
    int idx = 0;

    double lam = 0.0;
    if (use_boxcox) {
      lam = u[idx++];
      if (!std::isfinite(lam) || lam < bc_lower_bound || lam > bc_upper_bound) {
        return kPenalty;
      }
    }
    const double alpha = u[idx++];
    if (!std::isfinite(alpha)) return kPenalty;

    double beta = 0.0;
    double phi = 1.0;
    if (use_trend) {
      beta = u[idx++];
      if (!std::isfinite(beta)) return kPenalty;
      if (use_damped_trend) {
        phi = u[idx++];
        if (!std::isfinite(phi) || phi < 0.8 || phi > 1.0) return kPenalty;
      }
    }

    for (int s = 0; s < n_seas; ++s) {
      scratch.gamma_one[s] = u[idx++];
      if (!std::isfinite(scratch.gamma_one[s])) return kPenalty;
    }
    for (int s = 0; s < n_seas; ++s) {
      if (has_gamma_two[s]) {
        scratch.gamma_two[s] = u[idx++];
        if (!std::isfinite(scratch.gamma_two[s])) return kPenalty;
      } else {
        scratch.gamma_two[s] = 0.0;
      }
    }
    for (int j = 0; j < p; ++j) scratch.ar_buf[j] = u[idx++];
    for (int j = 0; j < q; ++j) scratch.ma_buf[j] = u[idx++];

    // Fast admissibility FIRST (before Box-Cox and filtering)
    if (p > 0 && !schurCohnAdmissible(scratch.ar_buf.data(), p, true,
                                      kAdmissibilityBound)) {
      return kPenalty;
    }
    if (q > 0 && !schurCohnAdmissible(scratch.ma_buf.data(), q, false,
                                      kAdmissibilityBound)) {
      return kPenalty;
    }
    if (!checkD11Admissible(use_trend, alpha, beta, phi, k_vector, cos_table,
                            sin_table, scratch.gamma_one, scratch.gamma_two,
                            scratch.D11, scratch.eig_solver)) {
      return kPenalty;
    }

    // Box-Cox transform and seed-state update (when use_boxcox)
    const double sse = [&]() -> double {
      if (use_boxcox) {
        double *yt = scratch.y_trans_buf.data();
        const double *ly = scratch.log_y.data();
        if (std::abs(lam) < 1e-12) {
          for (Eigen::Index t = 0; t < n; ++t) yt[t] = ly[t];
        } else {
          const double inv_lam = 1.0 / lam;
          for (Eigen::Index t = 0; t < n; ++t) {
            yt[t] = std::expm1(lam * ly[t]) * inv_lam;
          }
        }
        scratch.x_cur.head(m1).noalias() = seed_state_matrix * scratch.y_trans_buf;
        if (p + q > 0) scratch.x_cur.tail(p + q).setZero();
        return calcSparseSSE(scratch.y_trans_buf, use_trend, alpha, beta, phi,
                             k_vector, cos_table, sin_table, scratch.gamma_one,
                             scratch.gamma_two, scratch.ar_buf, scratch.ma_buf,
                             scratch.x_cur);
      } else {
        scratch.x_cur = x_nought;
        return calcSparseSSE(y_trans_init, use_trend, alpha, beta, phi,
                             k_vector, cos_table, sin_table, scratch.gamma_one,
                             scratch.gamma_two, scratch.ar_buf, scratch.ma_buf,
                             scratch.x_cur);
      }
    }();

    if (!std::isfinite(sse) || sse < 0.0) return kPenalty;

    double ll = static_cast<double>(n) *
                std::log(std::max(sse, std::numeric_limits<double>::min()));
    if (use_boxcox) {
      ll -= 2.0 * (lam - 1.0) * scratch.sum_log_y;
    }
    if (!std::isfinite(ll)) return kPenalty;
    return ll;
  };

  RowMajorMatrixXd simplex_copy = init_simplex;
  auto [best_scaled, best_fval, n_iter, final_simplex] = nm::NelderMeadSimplex(
      eval_likelihood, std::move(simplex_copy), max_iter, xatol, fatol,
      /*alpha=*/1.0, /*gamma=*/2.0, /*rho=*/0.5, /*sigma=*/0.5);

  VectorXd best_unscaled = best_scaled.cwiseProduct(scale);
  return {best_unscaled, best_fval, n_iter};
}

RowMajorMatrixXd makeFMatrix(py::object phi_obj, int tau, double alpha,
                              py::object beta_obj,
                              py::object ar_coeffs_obj,
                              py::object ma_coeffs_obj,
                              const Eigen::Ref<const RowMajorMatrixXd> &gamma_bold,
                              const Eigen::Ref<const VectorXd> &seasonal_periods,
                              const Eigen::Ref<const VectorXd> &k_vector,
                              py::object harmonic_freqs_obj = py::none()) {
  bool has_phi = !phi_obj.is_none();
  bool has_beta = !beta_obj.is_none();
  bool has_ar = !ar_coeffs_obj.is_none();
  bool has_ma = !ma_coeffs_obj.is_none();
  bool has_freqs = !harmonic_freqs_obj.is_none();

  double phi = has_phi ? phi_obj.cast<double>() : 0.0;
  double beta = has_beta ? beta_obj.cast<double>() : 0.0;
  VectorXd ar_coeffs, ma_coeffs, harmonic_freqs;
  int p = 0, q = 0;
  if (has_ar) {
    ar_coeffs = ar_coeffs_obj.cast<VectorXd>();
    p = ar_coeffs.size();
  }
  if (has_ma) {
    ma_coeffs = ma_coeffs_obj.cast<VectorXd>();
    q = ma_coeffs.size();
  }
  if (has_freqs) {
    harmonic_freqs = harmonic_freqs_obj.cast<VectorXd>();
    if (harmonic_freqs.size() * 2 != tau) {
      throw std::invalid_argument(
          "harmonic_freqs length must equal tau / 2.");
    }
  }

  // Rows: 1 (level) + has_beta (trend) + tau (seasonal) + p (AR) + q (MA)
  // Cols: same (square matrix)
  int total_dim = 1 + (has_beta ? 1 : 0) + tau + p + q;
  RowMajorMatrixXd F = RowMajorMatrixXd::Zero(total_dim, total_dim);

  int row_offset = 0;
  int col_offset = 0;

  // Alpha row (row 0)
  F(0, 0) = 1.0; // level
  col_offset = 1;
  if (has_phi) {
    F(0, col_offset) = phi;
    col_offset++;
  }
  // Skip tau seasonal columns (zeros)
  col_offset = 1 + (has_beta ? 1 : 0) + tau;
  if (has_ar) {
    for (int j = 0; j < p; ++j) {
      F(0, col_offset + j) = alpha * ar_coeffs[j];
    }
    col_offset += p;
  }
  if (has_ma) {
    for (int j = 0; j < q; ++j) {
      F(0, col_offset + j) = alpha * ma_coeffs[j];
    }
  }
  row_offset = 1;

  // Beta row (row 1, if has_beta)
  if (has_beta) {
    F(row_offset, 0) = 0.0;
    F(row_offset, 1) = phi;
    int c = 1 + 1 + tau; // skip level, phi col, tau seasonal
    if (has_ar) {
      for (int j = 0; j < p; ++j) {
        F(row_offset, c + j) = beta * ar_coeffs[j];
      }
      c += p;
    }
    if (has_ma) {
      for (int j = 0; j < q; ++j) {
        F(row_offset, c + j) = beta * ma_coeffs[j];
      }
    }
    row_offset++;
  }

  // Seasonal rows (tau rows)
  // First fill with the A matrix (trigonometric)
  int seasonal_col_start = 1 + (has_beta ? 1 : 0);
  int pos = 0;
  int freq_idx = 0;
  for (Eigen::Index s = 0; s < k_vector.size(); ++s) {
    int k = (int)k_vector[s];
    double period = seasonal_periods[s];
    for (int j = 0; j < k; ++j) {
      double t = has_freqs ? harmonic_freqs[freq_idx++]
                           : 2.0 * M_PI * (j + 1) / period;
      double ct = std::cos(t);
      double st = std::sin(t);
      if (std::abs(st) < 1e-12) st = 0.0;
      int r = row_offset + pos + j;
      int rk = row_offset + pos + k + j;
      int c = seasonal_col_start + pos + j;
      int ck = seasonal_col_start + pos + k + j;
      // cos/sin block
      F(r, c) = ct;
      F(r, ck) = st;
      F(rk, c) = -st;
      F(rk, ck) = ct;
    }
    pos += 2 * k;
  }

  // gamma_bold^T * ar/ma_coeffs for seasonal rows
  int arma_col_start = seasonal_col_start + tau;
  if (has_ar) {
    for (int i = 0; i < tau; ++i) {
      for (int j = 0; j < p; ++j) {
        F(row_offset + i, arma_col_start + j) = gamma_bold(0, i) * ar_coeffs[j];
      }
    }
    arma_col_start += p;
  }
  if (has_ma) {
    for (int i = 0; i < tau; ++i) {
      for (int j = 0; j < q; ++j) {
        F(row_offset + i, arma_col_start + j) = gamma_bold(0, i) * ma_coeffs[j];
      }
    }
  }
  row_offset += tau;

  // AR rows
  if (has_ar) {
    int ar_col_start = 1 + (has_beta ? 1 : 0) + tau;
    // First row: ar_coeffs
    for (int j = 0; j < p; ++j) {
      F(row_offset, ar_col_start + j) = ar_coeffs[j];
    }
    // Identity shifted
    for (int i = 1; i < p; ++i) {
      F(row_offset + i, ar_col_start + i - 1) = 1.0;
    }
    // MA part in AR block
    if (has_ma) {
      int ma_col = ar_col_start + p;
      for (int j = 0; j < q; ++j) {
        F(row_offset, ma_col + j) = ma_coeffs[j];
      }
    }
    row_offset += p;
  }

  // MA rows
  if (has_ma) {
    int ma_col_start = 1 + (has_beta ? 1 : 0) + tau + p;
    // Identity shifted (skip first row which is zeros)
    for (int i = 1; i < q; ++i) {
      F(row_offset + i, ma_col_start + i - 1) = 1.0;
    }
    row_offset += q;
  }

  return F;
}

std::tuple<RowMajorMatrixXd, RowMajorMatrixXd, RowMajorMatrixXd>
calcFaster(const Eigen::Ref<const VectorXd> &y_trans,
           const Eigen::Ref<const VectorXd> &w_transpose,
           const Eigen::Ref<const RowMajorMatrixXd> &g,
           const Eigen::Ref<const RowMajorMatrixXd> &F,
           const Eigen::Ref<const VectorXd> &x_nought) {
  Eigen::Index n = y_trans.size();
  Eigen::Index state_dim = x_nought.size();

  if (n <= 0) {
    throw std::invalid_argument("y_trans must be non-empty.");
  }
  if (state_dim <= 0) {
    throw std::invalid_argument("x_nought must be non-empty.");
  }
  if (w_transpose.size() != state_dim || g.rows() != state_dim ||
      g.cols() < 1 || F.rows() != state_dim || F.cols() != state_dim) {
    throw std::invalid_argument("Inconsistent TBATS state-space dimensions.");
  }

  RowMajorMatrixXd yhat = RowMajorMatrixXd::Zero(1, n);
  RowMajorMatrixXd e = RowMajorMatrixXd::Zero(1, n);
  RowMajorMatrixXd x = RowMajorMatrixXd::Zero(n, state_dim);

  yhat(0, 0) = w_transpose.dot(x_nought);
  e(0, 0) = y_trans[0] - yhat(0, 0);
  x.row(0) = (F * x_nought + g.col(0) * e(0, 0)).transpose();

  for (Eigen::Index j = 1; j < n; ++j) {
    yhat(0, j) = w_transpose.dot(x.row(j - 1).transpose());
    e(0, j) = y_trans[j] - yhat(0, j);
    x.row(j) = (F * x.row(j - 1).transpose() + g.col(0) * e(0, j)).transpose();
  }

  return {yhat, e, x};
}

void init(py::module_ &m) {
  py::module_ tbats_mod = m.def_submodule("tbats");
  // makeFMatrix uses py::object for None-detection, so it needs the GIL
  tbats_mod.def("makeFMatrix", &makeFMatrix,
                py::arg("phi"), py::arg("tau"), py::arg("alpha"),
                py::arg("beta"), py::arg("ar_coeffs"), py::arg("ma_coeffs"),
                py::arg("gamma_bold"), py::arg("seasonal_periods"),
                py::arg("k_vector"), py::arg("harmonic_freqs") = py::none());
  tbats_mod.def("calcFaster", &calcFaster,
                py::call_guard<py::gil_scoped_release>());
  tbats_mod.def("calcSparseFilter", &calcSparseFilter,
                py::call_guard<py::gil_scoped_release>());
  tbats_mod.def("checkAdmissibilityFast", &checkAdmissibilityFast,
                py::call_guard<py::gil_scoped_release>());
  tbats_mod.def("computeWTilde", &computeWTilde,
                py::call_guard<py::gil_scoped_release>());
  tbats_mod.def("computeBoxCoxSeedMatrix", &computeBoxCoxSeedMatrix,
                py::call_guard<py::gil_scoped_release>());
  tbats_mod.def("optimize", &optimizeTBATS,
                py::call_guard<py::gil_scoped_release>(),
                py::arg("y"), py::arg("y_trans_init"), py::arg("init_simplex"),
                py::arg("scale"), py::arg("use_boxcox"),
                py::arg("bc_lower_bound"), py::arg("bc_upper_bound"),
                py::arg("use_trend"), py::arg("use_damped_trend"),
                py::arg("k_vector"), py::arg("cos_table"), py::arg("sin_table"),
                py::arg("p"), py::arg("q"), py::arg("x_nought"),
                py::arg("seed_state_matrix"), py::arg("max_iter"),
                py::arg("xatol") = 1e-4, py::arg("fatol") = 1e-4);
}

} // namespace tbats_ns

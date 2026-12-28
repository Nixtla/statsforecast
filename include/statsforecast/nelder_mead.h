#pragma once

#include <numeric>
#include <pybind11/eigen.h>

namespace nm {
using Eigen::VectorXd;
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using OptimResult = std::tuple<VectorXd, double, int, RowMajorMatrixXd>;

inline auto Clamp(const VectorXd &x, const VectorXd &lower,
                  const VectorXd &upper) {
  return x.cwiseMax(lower).cwiseMin(upper);
}

inline double StandardDeviation(const VectorXd &x) {
  return std::sqrt((x.array() - x.mean()).square().mean());
}

inline Eigen::VectorX<Eigen::Index> ArgSort(const VectorXd &v) {
  Eigen::VectorX<Eigen::Index> indices(v.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(),
            [&v](Eigen::Index i1, Eigen::Index i2) { return v(i1) < v(i2); });
  return indices;
}

template <typename Func, typename... Args>
OptimResult NelderMead(Func F, const VectorXd &x, const VectorXd &lower,
                       const VectorXd upper, double init_step, double zero_pert,
                       double alpha, double gamma, double rho, double sigma,
                       int max_iter, double tol_std, bool adaptive,
                       Args &&...args) {
  auto x0 = Clamp(x, lower, upper);
  auto n = x0.size();
  if (adaptive) {
    gamma = 1.0 + 2.0 / n;
    rho = 0.75 - 1.0 / (2 * n);
    sigma = 1.0 - 1.0 / n;
  }
  RowMajorMatrixXd simplex = x0.transpose().replicate(n + 1, 1);
  // perturb simplex using init_step
  for (Eigen::Index i = 0; i < n; ++i) {
    double val = simplex(i, i);
    if (val == 0) {
      val = zero_pert;
    } else {
      val *= 1.0 + init_step;
    }
    simplex(i, i) = std::clamp(val, lower(i), upper(i));
  }
  // array of the value of f
  auto f_simplex = VectorXd(simplex.rows());
  for (Eigen::Index i = 0; i < simplex.rows(); ++i) {
    f_simplex(i) = F(simplex.row(i), std::forward<Args>(args)...);
  }
  int i;
  Eigen::Index best_idx = 0;
  for (i = 0; i < max_iter; ++i) {
    // Step1: order of f_simplex
    Eigen::VectorX<Eigen::Index> order_f = ArgSort(f_simplex);
    best_idx = order_f(0);
    auto worst_idx = order_f(n);
    auto second_worst_idx = order_f(n - 1);

    // check whether method should stop
    if (StandardDeviation(f_simplex) < tol_std) {
      break;
    }

    // calculate centroid as the col means removing the row with the max fval
    VectorXd x_o = (simplex.colwise().sum() - simplex.row(worst_idx)) / n;

    // Step2: Reflection, Compute reflected point
    VectorXd x_r = x_o + alpha * (x_o - simplex.row(worst_idx).transpose());
    x_r = Clamp(x_r, lower, upper);
    double f_r = F(x_r, std::forward<Args>(args)...);
    if (f_simplex(best_idx) <= f_r && f_r < f_simplex(second_worst_idx)) {
      // accept reflection point
      simplex(worst_idx, Eigen::all) = x_r;
      f_simplex(worst_idx) = f_r;
      continue;
    }

    // Step3: Expansion, reflected point is the best point so far
    if (f_r < f_simplex(best_idx)) {
      VectorXd x_e = x_o + gamma * (x_r - x_o);
      x_e = Clamp(x_e, lower, upper);
      double f_e = F(x_e, std::forward<Args>(args)...);
      if (f_e < f_r) {
        // accept expansion point
        simplex(worst_idx, Eigen::all) = x_e;
        f_simplex(worst_idx) = f_e;
      } else {
        // accept reflection point
        simplex(worst_idx, Eigen::all) = x_r;
        f_simplex(worst_idx) = f_r;
      }
      continue;
    }

    // Step4: Contraction
    if (f_simplex(second_worst_idx) <= f_r && f_r < f_simplex(worst_idx)) {
      VectorXd x_oc = x_o + rho * (x_r - x_o);
      x_oc = Clamp(x_oc, lower, upper);
      double f_oc = F(x_oc, std::forward<Args>(args)...);
      if (f_oc <= f_r) {
        // accept contraction point
        simplex(worst_idx, Eigen::all) = x_oc;
        f_simplex(worst_idx) = f_oc;
        continue;
      }
    } else {
      // Step5: Inside contraction
      VectorXd x_ic = x_o - rho * (x_r - x_o);
      x_ic = Clamp(x_ic, lower, upper);
      double f_ic = F(x_ic, std::forward<Args>(args)...);
      if (f_ic < f_simplex(worst_idx)) {
        // accept inside contraction point
        simplex(worst_idx, Eigen::all) = x_ic;
        f_simplex(worst_idx) = f_ic;
        continue;
      }
    }

    // Step6: Shrink (skip best_idx to avoid wasted function evaluation)
    for (Eigen::Index j = 0; j < simplex.rows(); ++j) {
      if (j == best_idx)
        continue;
      simplex.row(j) = simplex.row(best_idx) +
                       sigma * (simplex.row(j) - simplex.row(best_idx));
      simplex.row(j) = Clamp(simplex.row(j), lower, upper);
      f_simplex(j) = F(simplex.row(j), std::forward<Args>(args)...);
    }
  }
  return {simplex.row(best_idx), f_simplex(best_idx), i + 1, simplex};
}

// Unconstrained Nelder-Mead starting from a caller-provided initial simplex
// (shape (n+1) x n) with SciPy-compatible xatol/fatol stopping criteria and
// zero per-iteration heap allocations in the inner loop.
template <typename Func, typename... Args>
OptimResult NelderMeadSimplex(Func F, RowMajorMatrixXd simplex, int max_iter,
                              double xatol, double fatol, double alpha,
                              double gamma, double rho, double sigma,
                              Args &&...args) {
  const Eigen::Index n = simplex.cols();
  const Eigen::Index n_verts = simplex.rows();
  VectorXd f_simplex(n_verts);
  VectorXd x_eval(n);
  for (Eigen::Index v = 0; v < n_verts; ++v) {
    x_eval = simplex.row(v).transpose();
    f_simplex(v) = F(x_eval, std::forward<Args>(args)...);
  }

  Eigen::VectorX<Eigen::Index> order_f(n_verts);
  VectorXd x_o(n);
  VectorXd x_r(n);
  VectorXd x_e(n);
  VectorXd x_c(n);

  int iter = 0;
  Eigen::Index best_idx = 0;
  for (iter = 0; iter < max_iter; ++iter) {
    std::iota(order_f.begin(), order_f.end(), 0);
    std::sort(order_f.begin(), order_f.end(),
              [&f_simplex](Eigen::Index i1, Eigen::Index i2) {
                return f_simplex(i1) < f_simplex(i2);
              });
    best_idx = order_f(0);
    const Eigen::Index worst_idx = order_f(n);
    const Eigen::Index second_worst_idx = order_f(n - 1);

    // Stopping check matching SciPy's _minimize_neldermead (xatol & fatol)
    double max_x_diff = 0.0;
    double max_f_diff = 0.0;
    const double f_best = f_simplex(best_idx);
    for (Eigen::Index v = 0; v < n_verts; ++v) {
      if (v == best_idx) continue;
      double fd = std::abs(f_simplex(v) - f_best);
      if (fd > max_f_diff) max_f_diff = fd;
      double xd = (simplex.row(v) - simplex.row(best_idx)).cwiseAbs().maxCoeff();
      if (xd > max_x_diff) max_x_diff = xd;
    }
    if (max_x_diff <= xatol && max_f_diff <= fatol) {
      break;
    }

    // Centroid excluding worst vertex
    x_o.setZero();
    for (Eigen::Index v = 0; v < n_verts; ++v) {
      if (v == worst_idx) continue;
      x_o.noalias() += simplex.row(v).transpose();
    }
    x_o /= static_cast<double>(n);

    // Reflection
    x_r.noalias() = x_o + alpha * (x_o - simplex.row(worst_idx).transpose());
    const double f_r = F(x_r, std::forward<Args>(args)...);
    if (f_r < f_simplex(second_worst_idx) && f_r >= f_best) {
      simplex.row(worst_idx) = x_r.transpose();
      f_simplex(worst_idx) = f_r;
      continue;
    }

    // Expansion
    if (f_r < f_best) {
      x_e.noalias() = x_o + gamma * (x_r - x_o);
      const double f_e = F(x_e, std::forward<Args>(args)...);
      if (f_e < f_r) {
        simplex.row(worst_idx) = x_e.transpose();
        f_simplex(worst_idx) = f_e;
      } else {
        simplex.row(worst_idx) = x_r.transpose();
        f_simplex(worst_idx) = f_r;
      }
      continue;
    }

    // Contraction
    if (f_r < f_simplex(worst_idx)) {
      // Outside contraction
      x_c.noalias() = x_o + rho * (x_r - x_o);
      const double f_oc = F(x_c, std::forward<Args>(args)...);
      if (f_oc <= f_r) {
        simplex.row(worst_idx) = x_c.transpose();
        f_simplex(worst_idx) = f_oc;
        continue;
      }
    } else {
      // Inside contraction
      x_c.noalias() = x_o - rho * (x_o - simplex.row(worst_idx).transpose());
      const double f_ic = F(x_c, std::forward<Args>(args)...);
      if (f_ic < f_simplex(worst_idx)) {
        simplex.row(worst_idx) = x_c.transpose();
        f_simplex(worst_idx) = f_ic;
        continue;
      }
    }

    // Shrink toward best vertex
    for (Eigen::Index v = 0; v < n_verts; ++v) {
      if (v == best_idx) continue;
      simplex.row(v) =
          simplex.row(best_idx) + sigma * (simplex.row(v) - simplex.row(best_idx));
      x_eval = simplex.row(v).transpose();
      f_simplex(v) = F(x_eval, std::forward<Args>(args)...);
    }
  }

  // Final best vertex lookup
  best_idx = 0;
  for (Eigen::Index v = 1; v < n_verts; ++v) {
    if (f_simplex(v) < f_simplex(best_idx)) best_idx = v;
  }
  return {simplex.row(best_idx).transpose(), f_simplex(best_idx), iter, simplex};
}
} // namespace nm

#define _USE_MATH_DEFINES
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>

namespace garch {
namespace py = pybind11;
using Eigen::VectorXd;

VectorXd compute_sigma2(const Eigen::Ref<const VectorXd> &x0,
                        const Eigen::Ref<const VectorXd> &x, int p, int q) {
  if (p < 0 || q < 0) {
    throw std::invalid_argument("compute_sigma2: p and q must be non-negative");
  }
  if (x0.size() < 1 + p + q) {
    throw std::invalid_argument(
        "compute_sigma2: x0 must have at least 1 + p + q elements");
  }
  if (x.size() == 0) {
    throw std::invalid_argument("compute_sigma2: x must be non-empty");
  }
  double w = x0[0];
  VectorXd alpha = x0.segment(1, p);
  VectorXd beta = x0.segment(p + 1, q);
  VectorXd alpha_rev = alpha.reverse();
  VectorXd beta_rev = beta.reverse();

  Eigen::Index n = x.size();
  double backcast = x.array().square().mean();
  VectorXd sigma2(n);
  // Use the sample second moment to initialize the unobserved variance history.
  int start = std::max(p, q);
  for (int i = 0; i < start && i < n; ++i) {
    sigma2[i] = backcast;
  }
  for (Eigen::Index k = start; k < n; ++k) {
    double psum = 0.0;
    for (int j = 0; j < p; ++j) {
      double val = x[k - p + j];
      psum += alpha_rev[j] * val * val;
    }
    double result = w + psum;
    if (q != 0) {
      double qsum = 0.0;
      for (int j = 0; j < q; ++j) {
        qsum += beta_rev[j] * sigma2[k - q + j];
      }
      result += qsum;
    }
    sigma2[k] = result;
  }
  return sigma2;
}

double loglik(const Eigen::Ref<const VectorXd> &x0,
              const Eigen::Ref<const VectorXd> &x, int p, int q) {
  VectorXd sigma2 = compute_sigma2(x0, x, p, q);
  int start = std::max(p, q);
  if (x.size() <= start) {
    return std::numeric_limits<double>::infinity();
  }

  const double log_2pi = std::log(2.0 * M_PI);
  double nll = 0.0;
  for (Eigen::Index k = start; k < x.size(); ++k) {
    double s2 = sigma2[k];
    if (!std::isfinite(s2) || s2 <= 0.0) {
      return std::numeric_limits<double>::infinity();
    }
    // The documented model has mean zero, so x is already the innovation.
    double z = x[k] / std::sqrt(s2);
    nll += 0.5 * (log_2pi + std::log(s2) + z * z);
  }
  return std::isfinite(nll) ? nll : std::numeric_limits<double>::infinity();
}

double constraint_value(const VectorXd &x0) {
  // Stationarity slack before the optimizer's numerical margin.
  return 1.0 - x0.tail(x0.size() - 1).sum();
}

void init(py::module_ &m) {
  py::module_ garch_mod = m.def_submodule("garch");
  garch_mod.def("compute_sigma2", &compute_sigma2,
                py::call_guard<py::gil_scoped_release>());
  garch_mod.def("loglik", &loglik,
                py::call_guard<py::gil_scoped_release>());
  garch_mod.def("constraint_value", &constraint_value,
                py::call_guard<py::gil_scoped_release>());
}

} // namespace garch

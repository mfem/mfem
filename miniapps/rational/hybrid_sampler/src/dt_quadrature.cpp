#include "dt_quadrature.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hybrid
{

DTQuadrature ComputeDTQuadrature(double beta, double lower_bound, double upper_bound,
                                double tolerance, int max_shifts)
{
   if (!std::isfinite(beta) || beta <= 0 || beta > 1 ||
       !std::isfinite(lower_bound) || lower_bound <= 0 ||
       !std::isfinite(upper_bound) || upper_bound < lower_bound ||
       !std::isfinite(tolerance) || tolerance <= 0 || tolerance >= 1 || max_shifts <= 0)
   {
      throw std::invalid_argument(
         "DTQuadrature: require 0 < beta <= 1, 0 < lower_bound <= upper_bound, "
         "0 < tolerance < 1, finite inputs, and max_shifts > 0.");
   }
   DTQuadrature quadrature;
   quadrature.relative_error_bound_available = true;
   if (beta == 1.0)
   {
      quadrature.terms.push_back({});
      return quadrature;
   }
   const double pi = std::acos(-1.0);
   const double step = pi*pi / std::log1p(6.0 / (std::cos(pi/4)*tolerance));
   const double factor = std::sin(pi*beta)*step/pi;
   const double left_factor = factor / (-std::expm1(-(1-beta)*step));
   const double right_factor = factor / (-std::expm1(-beta*step));
   const double log_ratio = std::log(std::max(1.0, upper_bound/lower_bound));
   if (!std::isfinite(step) || step <= 0 || !std::isfinite(factor) || factor <= 0 ||
       !std::isfinite(left_factor) || left_factor <= 0 ||
       !std::isfinite(right_factor) || right_factor <= 0 || !std::isfinite(log_ratio))
   {
      throw std::runtime_error("DTQuadrature: quadrature parameters exceed floating-point range.");
   }
   const double left_count = std::max(0.0, std::ceil(
      std::log(3*left_factor/tolerance)/((1-beta)*step)));
   const double right_count = std::max(0.0, std::ceil(
      (std::log(3*right_factor/tolerance)+beta*log_ratio)/(beta*step)));
   if (!std::isfinite(left_count+right_count) || left_count+right_count+1 > max_shifts)
   {
      throw std::runtime_error(
         "DTQuadrature: rational approximation exceeds max_shifts; adjust tolerance or work limit.");
   }
   quadrature.terms.reserve(static_cast<std::size_t>(left_count+right_count+1));
   const int first = -static_cast<int>(left_count);
   const int last = static_cast<int>(right_count);
   for (int index = first; index <= last; ++index)
   {
      const double log_shift = std::log(lower_bound)+index*step;
      DTQuadratureTerm term;
      term.shift = std::exp(log_shift);
      term.weight = factor*std::exp((1-beta)*log_shift);
      if (!std::isfinite(term.shift) || term.shift <= 0 ||
          !std::isfinite(term.weight) || term.weight <= 0)
      {
         throw std::runtime_error("DTQuadrature: rational shifts exceed floating-point range.");
      }
      quadrature.terms.push_back(term);
   }
   quadrature.relative_error_bound =
      2/(std::cos(pi/4)*std::expm1(pi*pi/step)) +
      left_factor*std::exp(-(1-beta)*(left_count+1)*step) +
      right_factor*std::exp(beta*log_ratio-beta*(right_count+1)*step);
   return quadrature;
}

}

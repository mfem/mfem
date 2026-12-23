#ifndef HYBRID_AAA_FUNCTION_HPP
#define HYBRID_AAA_FUNCTION_HPP

/** @file aaa_function.hpp
 * @brief General real-function AAA fitting, independent of inverse-power AAA.
 */

#include <functional>
#include <limits>
#include <vector>

namespace hybrid
{

/** @brief Sampling, mixed error tolerances, and work limits for general AAA. */
struct AAAFunctionOptions
{
   /** @brief Finite nonnegative absolute tolerance; useful at function zeros. */
   double absolute_tolerance = 1.e-12;

   /** @brief Finite nonnegative relative tolerance; at least one tolerance is positive. */
   double relative_tolerance = 1.e-8;

   /** @brief Positive cap on barycentric support points, not on shifted solves. */
   int max_support_points = 64;

   /** @brief Initial Chebyshev-Lobatto grid size, at least 2*max_support_points+1. */
   int sample_count = 513;

   /** @brief Uniform midpoint checks on the first independent grid, at least two. */
   int validation_samples = 1024;

   /** @brief Additional validation-grid doublings, in [0, 8]. */
   int validation_refinements = 2;
};

/** @brief One physical support node, its sampled function value, and its weight. */
struct AAAFunctionSupportPoint
{
   /** @brief Finite abscissa in the original interval, not a normalized coordinate. */
   double node = 0.0;

   /** @brief Finite callback value at node. */
   double value = 0.0;

   /** @brief Finite nonzero barycentric weight; either sign is allowed. */
   double weight = 1.0;
};

/**
 * @brief Owning real barycentric rational approximation and sampled diagnostics.
 *
 * For support entries (node, value, weight), the rational function is
 * sum(weight*value/(x-node)) / sum(weight/(x-node)), with interpolation at
 * support nodes. With m entries its type is at most (m-1, m-1). It can represent
 * constants, polynomials, and rational functions with non-real or repeated
 * poles; no positive-residue or negative-real-pole constraint is imposed.
 *
 * The callback is neither retained nor invoked by Evaluate. Copies and moves
 * own their data. Default construction creates an empty, unusable result.
 * Modifying support invalidates all diagnostics; coefficients must remain
 * finite, with distinct nodes and nonzero weights.
 *
 * Diagnostics concern only the checked double-valued abscissae and the returned
 * double-valued evaluation. They are not uniform bounds, guarantees of pole
 * absence, or estimates of errors in downstream matrix solves.
 */
struct AAAFunctionApproximation
{
   /** @brief Owned coefficients, in greedy selection order. */
   std::vector<AAAFunctionSupportPoint> support;

   /** @brief Original finite lower endpoint. */
   double lower_bound = 0.0;

   /** @brief Original finite upper endpoint; a singleton is permitted. */
   double upper_bound = 0.0;

   /**
    * @brief Maximum checked abs(Evaluate(x)-function(x)).
    *
    * May be infinity if the absolute difference exceeds double range under a
    * very loose tolerance. NaN for an uninitialized result.
    */
   double sampled_absolute_error = std::numeric_limits<double>::quiet_NaN();

   /**
    * @brief Maximum checked error / (absolute_tolerance + relative_tolerance*abs(f)).
    *
    * At most one on success. A zero denominator requires exactly zero error,
    * with 0/0 interpreted as zero. NaN for an uninitialized result.
    */
   double sampled_scaled_error = std::numeric_limits<double>::quiet_NaN();

   /** @brief Number of distinct checked points, including the fitting grid. */
   int validation_points = 0;

   /**
    * @brief Evaluate the owned rational function at a finite real argument.
    *
    * Returns the stored callback value at a support node. Elsewhere it uses
    * scaled differences and long-double accumulation before rounding to double.
    * Extrapolation is allowed, but carries no accuracy assurance. Even inside
    * the fitted interval, unsampled poles or large errors may remain.
    *
    * @param argument Finite real abscissa in physical units.
    * @return The rational function value rounded to double.
    *
    * @throws std::invalid_argument If the argument is not finite.
    * @throws std::logic_error If support is empty, a coefficient is nonfinite,
    * or a weight is zero.
    * @throws std::runtime_error At an unresolved denominator zero or when the
    * result cannot be represented as a finite double.
    */
   double Evaluate(double argument) const;
};

/**
 * @brief Fit a user-supplied real function on a finite closed real interval.
 *
 * Negative endpoints and intervals crossing zero are supported. The callback
 * must provide deterministic finite double values at every sampled point. It
 * is called once per distinct point; callback exceptions propagate unchanged.
 * All settings are validated even on singleton intervals and for constants.
 *
 * Uses mixed-error greedy selection and a row-weighted Loewner SVD. Independent
 * midpoint grids check the returned barycentric evaluation. Failed validation
 * contributes a worst point to the fitting set, within max_support_points.
 * A successful result meets abs(r-f) <= absolute_tolerance +
 * relative_tolerance*abs(f) at all checked points only. Arbitrary functions can
 * defeat these finite grids; success is not a uniform convergence certificate.
 *
 * This API does not change ComputeAAAQuadrature or
 * ComputeAAARationalApproximation and does not export shifted fractions.
 * Requires LP64 LAPACKE/LAPACK; link hybrid::aaa_rational.
 *
 * @param function Real-valued callback, evaluated only during construction.
 * @param lower_bound Finite lower endpoint, possibly negative or zero.
 * @param upper_bound Finite upper endpoint, no smaller than lower_bound.
 * @param options Mixed tolerances and finite sampling/support budgets.
 * @return Owned barycentric coefficients with sampled error diagnostics.
 *
 * @throws std::invalid_argument For an empty callback, invalid interval/options,
 * or a point/matrix budget exceeding supported integer/storage sizes.
 * @throws std::runtime_error For nonfinite callback values, numerical failure,
 * or failure to meet sampled tolerances within the support-point limit.
 * @throws std::bad_alloc If an otherwise valid budget cannot be allocated.
 */
AAAFunctionApproximation ComputeAAAFunctionApproximation(
   const std::function<double(double)> &function, double lower_bound, double upper_bound,
   const AAAFunctionOptions &options = {});

}

#endif

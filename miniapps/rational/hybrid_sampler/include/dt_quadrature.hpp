#ifndef HYBRID_DT_QUADRATURE_HPP
#define HYBRID_DT_QUADRATURE_HPP

/** @file dt_quadrature.hpp
 * @brief Shared shifted-fraction results and the standalone DT generator.
 */

#include <limits>
#include <vector>

/** @brief Hybrid sampling and supporting numerical utilities. */
namespace hybrid
{

/** @brief One term weight / (value + shift) in a rational approximation. */
struct DTQuadratureTerm
{
   /** @brief Nonnegative pole offset; DT uses zero only for beta = 1. */
   double shift = 0.0;

   /** @brief Positive coefficient multiplying the shifted inverse. */
   double weight = 1.0;
};

/**
 * @brief Owned inverse-power coefficients with explicit error provenance.
 *
 * Obtain a rule from ComputeDTQuadrature or ComputeAAAQuadrature; default
 * construction alone does not generate coefficients. A bound is usable only
 * when relative_error_bound_available is true, for the unmodified generated
 * rule on the interval supplied to the generator.
 *
 * Evaluate sum(term.weight / (value + term.shift)) to approximate value^(-beta).
 * The result owns its data and may be copied or moved independently of the
 * generator. It does not store beta or the interval; the caller must retain
 * them and reuse the rule only for that exponent within its original interval.
 * Changing the coefficients invalidates the bound and sampled diagnostics.
 */
struct DTQuadrature
{
   /** @brief Coefficients in increasing shift order, owned by this result. */
   std::vector<DTQuadratureTerm> terms;

   /**
    * @brief Uniform relative quadrature error bound, not a measured error.
    *
    * Bounds abs(approximation / value^(-beta) - 1) on the input interval in
    * exact arithmetic. Excludes roundoff, shifted-solve, spatial discretization,
    * sampling, and objective errors. Zero for beta = 1; NaN for uncertified AAA.
    */
   double relative_error_bound = 0.0;

   /**
    * @brief Whether relative_error_bound is a usable analytic certificate.
    *
    * True for all generated DT rules and the exact AAA beta = 1 rule. False
    * for other AAA results and for an empty default-constructed result; the
    * default numeric zero in relative_error_bound is not itself a certificate.
    */
   bool relative_error_bound_available = false;

   /**
    * @brief AAA's maximum checked pointwise-relative error, not a uniform bound.
    *
    * NaN for DT and empty default results, since no sampled error was measured.
    * For a generated AAA rule, measures the returned coefficients on finite
    * validation sets and is no greater than the requested tolerance. Does not
    * include downstream shifted-solve or evaluation errors. Zero for exact AAA.
    */
   double sampled_relative_error = std::numeric_limits<double>::quiet_NaN();
};

/**
 * @brief Generate Dunford-Taylor (DT) coefficients approximating value^(-beta).
 *
 * Evaluate the rule as sum(term.weight / (value + term.shift)). The same rule
 * can be reused for every value in the inclusive interval [lower_bound,
 * upper_bound]. The caller supplies valid bounds; this function only generates
 * coefficients and does not evaluate scalars or solve shifted systems.
 *
 * @param[in] beta Inverse-power exponent, finite and in (0, 1].
 * @param[in] lower_bound Finite, strictly positive lower endpoint.
 * @param[in] upper_bound Finite upper endpoint, at least lower_bound.
 * @param[in] tolerance Requested uniform relative quadrature error, finite and
 * in (0, 1); defaults to 1.e-6. This is not an absolute or solver tolerance.
 * @param[in] max_shifts Maximum number of returned terms, strictly positive;
 * defaults to 512. The rule is never silently truncated to fit this limit.
 *
 * @return An owning coefficient vector and an analytic relative_error_bound
 * no larger than tolerance, apart from floating-point effects. For beta < 1,
 * shifts and weights are positive. For beta = 1, returns exactly one term with
 * shift = 0, weight = 1, and relative_error_bound = 0. All inputs are validated
 * even in the beta = 1 case.
 *
 * @throws std::invalid_argument If an input violates the stated domain.
 * @throws std::runtime_error If the required term count exceeds max_shifts or
 * quadrature parameters or coefficients exceed floating-point range.
 * Allocation exceptions may also propagate.
 *
 * @note For value^exponent with 0 < exponent < 1, set beta = 1 - exponent and
 * evaluate sum(term.weight * (value / (value + term.shift))). This preserves
 * the relative quadrature error bound on the same interval.
 * @note No MFEM, MPI initialization, mesh, solver, or random state is needed.
 */
DTQuadrature ComputeDTQuadrature(double beta, double lower_bound, double upper_bound,
                                double tolerance = 1.e-6, int max_shifts = 512);

}

#endif

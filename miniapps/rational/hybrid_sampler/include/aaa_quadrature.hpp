#ifndef HYBRID_AAA_QUADRATURE_HPP
#define HYBRID_AAA_QUADRATURE_HPP

/** @file aaa_quadrature.hpp
 * @brief DT-compatible interface for standalone AAA inverse-power coefficients.
 */

#include "dt_quadrature.hpp"

namespace hybrid
{

/** @brief Exact alias of DTQuadratureTerm, with denominator value + shift. */
using AAAQuadratureTerm = DTQuadratureTerm;

/**
 * @brief Owning AAA coefficient result with the same type as DTQuadrature.
 *
 * This is an alias, not a derived class or a separate container. Existing
 * DT coefficient storage and evaluation loops therefore accept AAA results
 * without conversion. Call ComputeAAAQuadrature to generate a rule; default
 * construction only creates an empty result.
 *
 * The result owns its coefficients and may be copied, moved, and reused for
 * the same exponent on subsets of the original interval. It does not retain
 * the exponent or interval, so the caller must track their validity.
 *
 * For beta < 1, relative_error_bound_available is false, relative_error_bound
 * is NaN, and sampled_relative_error is a finite-grid estimate, not a uniform
 * certificate. Only the exact beta = 1 rule has an available zero bound.
 * Changing the coefficients invalidates the recorded diagnostics.
 *
 * @see DTQuadrature, ComputeAAAQuadrature, AAARationalApproximation
 */
using AAAQuadrature = DTQuadrature;

/**
 * @brief Generate AAA shifted fractions approximating value^(-beta).
 *
 * Evaluate the returned rule as sum(term.weight / (value + term.shift)) for
 * values in the inclusive interval [lower_bound, upper_bound]. The signature,
 * argument defaults, coefficient type, and return type match ComputeDTQuadrature;
 * the error-certification contract does not. No scalar evaluation or shifted
 * system solve is performed for the caller.
 *
 * Internally, AAA fits a positive power of a scaled argument and divides that
 * fit by the argument. Conversion retains the zero-shift term and introduces
 * no omitted constant term. Fits with nonreal/nonnegative finite poles or
 * nonpositive residues are rejected rather than clipped or silently repaired.
 *
 * @param[in] beta Inverse-power exponent, finite and in (0, 1].
 * @param[in] lower_bound Finite, strictly positive lower endpoint.
 * @param[in] upper_bound Finite upper endpoint, at least lower_bound.
 * @param[in] tolerance Requested sampled pointwise-relative accuracy, finite
 * and in (0, 1); defaults to 1.e-6. Not an absolute or shifted-solve tolerance.
 * @param[in] max_shifts Positive cap on the final term count, including the
 * zero-shift term; defaults to 512. The rule is never truncated to fit the cap.
 *
 * @return An owning rule with finite positive weights and finite nonnegative
 * shifts in increasing order, starting at zero. The sampled_relative_error is
 * no greater than tolerance at the checked points. For beta = 1, returns one
 * term with shift = 0, weight = 1, and an available zero relative_error_bound.
 * A singleton interval uses one zero-shift term and checks its rounded weight
 * at that value, without claiming a certified bound. All inputs are validated
 * even for exact and singleton cases.
 *
 * @throws std::invalid_argument If an argument violates the stated domain.
 * @throws std::runtime_error If the automatic sampling budget exceeds the
 * supported integer range, the shift cap is insufficient, floating-point
 * range/conditioning or LAPACK fails, or no admissible validated fit is found.
 * Allocation exceptions may also propagate. No partial result or DT fallback
 * is returned on failure.
 *
 * @warning A finite-grid estimate is not a uniform bound between points.
 * Check relative_error_bound_available before using relative_error_bound.
 * The estimates exclude errors from downstream shifted solves, discretization,
 * sampling, and objectives; downstream floating-point evaluation may differ.
 *
 * @note For a nontrivial fit, the fitting-grid budget is automatically at least
 * max(513, 2*max_shifts+1). Exact and singleton cases avoid that large allocation.
 * Use ComputeAAARationalApproximation for explicit grid controls and detailed
 * barycentric/partial-fraction conversion diagnostics.
 * @note Requires matching LP64 LAPACK/LAPACKE libraries, but no MFEM, MPI
 * initialization, mesh, or random state. Link hybrid::aaa_quadrature.
 *
 * @code{.cpp}
 * const hybrid::DTQuadrature rule =
 *    hybrid::ComputeAAAQuadrature(0.75, 0.1, 100.0);
 * const double value = 2.0;
 * double approximation = 0.0;
 * for (const auto &term : rule.terms)
 * {
 *    approximation += term.weight/(value+term.shift);
 * }
 * @endcode
 */
AAAQuadrature ComputeAAAQuadrature(double beta, double lower_bound, double upper_bound,
                                  double tolerance = 1.e-6, int max_shifts = 512);

}

#endif

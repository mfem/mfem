#ifndef HYBRID_AAA_RATIONAL_HPP
#define HYBRID_AAA_RATIONAL_HPP

/** @file aaa_rational.hpp
 * @brief Advanced AAA fitting controls and detailed coefficient diagnostics.
 */

#include "aaa_quadrature.hpp"

namespace hybrid
{

/** @brief Shared owning-vector element for weight / (value + shift). */
using AAARationalTerm = DTQuadratureTerm;

/**
 * @brief Sampling and work limits for ComputeAAARationalApproximation.
 *
 * These advanced defaults differ from the DT-compatible ComputeAAAQuadrature:
 * the shift cap is 64 rather than 512, and the caller must enlarge sample_count
 * when needed. All settings are checked even for beta = 1 and singleton
 * intervals. The maximum validation-point budget, including training points
 * and possible adaptive additions, must fit in an int; allocation can still
 * fail for impractically large valid budgets.
 */
struct AAAOptions
{
   /**
    * @brief Requested sampled pointwise-relative error; finite and in (0, 1).
    *
    * A successful fit checks both inverse-power representations against this
    * tolerance. The internal training target and the allowed conversion
    * discrepancy are tolerance/2. This is not a certified uniform bound.
    */
   double tolerance = 1.e-6;

   /** @brief Positive cap on returned shifted fractions, including zero shift. */
   int max_shifts = 64;

   /**
    * @brief Initial logarithmic fitting-grid budget, at least 2*max_shifts+1.
    *
    * Repeated floating-point nodes are removed. Failed independent validation
    * may add worst-case points to the fitting set. The rational fit is in the
    * argument itself, not in its logarithm.
    */
   int sample_count = 513;

   /**
    * @brief Number of logarithmic midpoint checks on the first validation grid.
    *
    * Must be at least two. Training points and both endpoints are checked in
    * addition to these independent validation points.
    */
   int validation_samples = 1024;

   /**
    * @brief Number of validation-grid doublings after the first grid, in [0, 8].
    *
    * Defaults check grids of 1024, 2048, and 4096 midpoints. Maxima accumulate
    * over every checked grid; refinement does not turn an estimate into a bound.
    */
   int validation_refinements = 2;

   /**
    * @brief Refine detected validation-error peaks in log space before acceptance.
    *
    * Disabled by default, preserving fixed-grid validation. Enabled searches
    * use bounded golden-section maximization and may add multiple failing
    * locations to the fitting set. These checks are still not a uniform bound.
    */
   bool adaptive_refinement = false;

   /**
    * @brief Positive cap on local peak searches and training additions per candidate.
    *
    * The largest peaks on the finest validation grid are searched first.
    * Checked even when adaptive_refinement is false.
    */
   int adaptive_max_peaks = 8;

   /**
    * @brief Golden-section steps per peak, in [1, 64]; two initial checks are extra.
    *
    * Search may stop early at floating-point resolution. Checked even when
    * adaptive_refinement is false.
    */
   int adaptive_search_iterations = 24;
};

/**
 * @brief Owned AAA shifted fractions with fitting and conversion diagnostics.
 *
 * Obtain a usable rule from ComputeAAARationalApproximation. Default
 * construction creates an empty result; its zero-valued estimates are not
 * evidence of accuracy. Evaluate a generated rule as
 * sum(term.weight / (value + term.shift)).
 *
 * The coefficient vector owns its data and may be copied or moved. A generated
 * rule can be reused for its original exponent on subsets of its input interval;
 * those inputs are not stored in the result. Changing coefficients invalidates
 * the diagnostics. No bound is supplied for values outside the input interval.
 *
 * The sampled diagnostics use long-double intermediates and the returned
 * double coefficients. They do not certify accuracy between checked points or
 * include errors from downstream shifted solves. Platforms where long double
 * equals double have no extra evaluation precision.
 *
 * @see AAAQuadrature for the smaller DT-compatible result type.
 */
struct AAARationalApproximation
{
   /**
    * @brief Finite positive weights and distinct nonnegative shifts, in order.
    *
    * Generated rules start with a zero shift. The final count is at most
    * AAAOptions::max_shifts; no constant contribution is silently omitted.
    */
   std::vector<AAARationalTerm> terms;

   /**
    * @brief Maximum checked abs(approximation / value^(-beta) - 1).
    *
    * Measures the returned shifted fractions and is no greater than the
    * requested tolerance on success. Zero for beta = 1; for a singleton,
    * measures the rounded one-term rule at its sole input value.
    */
   double sampled_relative_error = 0.0;

   /**
    * @brief Maximum checked relative error of the divided barycentric fit.
    *
    * The reference is value^(-beta) after division and physical rescaling,
    * not the positive power used internally for fitting. Zero when no fit is
    * performed (beta = 1 or a singleton interval).
    */
   double sampled_barycentric_relative_error = 0.0;

   /**
    * @brief Maximum checked abs(partial_fraction - barycentric) / value^(-beta).
    *
    * Measures conversion disagreement relative to the exact inverse power;
    * it is not the ratio between the two approximations. At most tolerance/2
    * on success, and zero when no barycentric fit is performed.
    */
   double sampled_representation_error = 0.0;

   /** @brief True only for the generated exact beta = 1 inverse rule. */
   bool relative_error_bound_available = false;

   /** @brief Zero for the exact inverse; NaN whenever no bound is available. */
   double relative_error_bound = std::numeric_limits<double>::quiet_NaN();

   /**
    * @brief Support-node count of the accepted positive-power barycentric fit.
    *
    * Equals terms.size() for nontrivial fits. Zero for exact and singleton
    * paths, which generate one term without constructing a barycentric fit.
    */
   int support_points = 0;

   /**
    * @brief Number of scalar checks for the accepted result, not unique points.
    *
    * Includes training points, endpoints, every validation grid, and local peak
    * searches. Does not count earlier rejected candidates. Zero for beta = 1;
    * one for a singleton.
    */
   int validation_points = 0;

   /** @brief Subset of validation_points used by local peak searches; zero when disabled. */
   int adaptive_validation_points = 0;

   /**
    * @brief Distinct training points added after rejected candidates, in either mode.
    *
    * Does not count the initial deduplicated grid. Zero for exact/singleton rules.
    */
   int added_training_points = 0;

   /**
    * @brief True if direct pole residues needed a validated least-squares reconstruction.
    *
    * The fallback retains the poles and reconstructs positive weights from
    * barycentric training values using a column-scaled relative-error SVD.
    * Diagnostics describe the final reconstructed rule, not the rejected
    * direct conversion. Available in both fixed-grid and adaptive modes.
    */
   bool residues_refitted = false;
};

/**
 * @brief Generate a validated AAA inverse-power rule with explicit grid controls.
 *
 * Fits a positive power of a scaled argument using relative-error greedy
 * support selection and a row-weighted Loewner SVD, divides by the argument,
 * and converts to shifted fractions. Real negative finite poles and positive
 * residues are required; the resulting zero-shift term is retained. Rejected
 * candidates may be followed by higher-order fits within the work limits.
 * Optional adaptive validation searches detected error peaks between grid
 * points and feeds failing locations back into training.
 * If an accurate barycentric fit loses too much accuracy in direct residue
 * conversion, a fixed-pole least-squares reconstruction is tried and checked
 * against the same tolerances. Nonpositive weights or deficient rank are rejected.
 *
 * @param[in] beta Inverse-power exponent, finite and in (0, 1].
 * @param[in] lower_bound Finite, strictly positive lower endpoint.
 * @param[in] upper_bound Finite upper endpoint, at least lower_bound.
 * @param[in] options Fitting, accuracy, and validation budgets. See AAAOptions
 * for all constraints; defaults use tolerance = 1.e-6 and max_shifts = 64.
 *
 * @return Owned coefficients and detailed diagnostics for the inclusive input
 * interval. For beta = 1, returns exactly shift = 0, weight = 1, with an
 * available zero bound. A singleton returns one zero-shift term with a checked
 * rounded weight and no bound. All other successful results have checked
 * inverse-power errors at most options.tolerance and conversion disagreement
 * at most options.tolerance/2. These sampled maxima are not uniform certificates.
 *
 * @throws std::invalid_argument If the domain or any AAAOptions constraint is
 * violated, including an inconsistent fitting-grid/shift budget.
 * @throws std::runtime_error If numerical range/conditioning or LAPACK fails,
 * the rounded singleton coefficient cannot meet tolerance, or no admissible
 * validated fit is found within the sampling/shift limits. Allocation
 * exceptions may propagate. No partial rule or DT fallback is returned.
 *
 * @note Requires matching LP64 LAPACK/LAPACKE, but no MFEM or MPI initialization.
 * @note Use ComputeAAAQuadrature for DT-compatible arguments and automatic
 * fitting-grid sizing. The advanced API deliberately keeps sample_count explicit.
 */
AAARationalApproximation ComputeAAARationalApproximation(
   double beta, double lower_bound, double upper_bound,
   const AAAOptions &options = {});

}

#endif

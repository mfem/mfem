#ifndef HYBRID_AAA_PARTIAL_FRACTIONS_HPP
#define HYBRID_AAA_PARTIAL_FRACTIONS_HPP

/** @file aaa_partial_fractions.hpp
 * @brief Separate, validated pole/residue export for general-function AAA.
 */

#include "aaa_function.hpp"
#include <complex>

namespace hybrid
{

/** @brief Conversion tolerances and numerical resolution limits, not fitting options. */
struct AAAPartialFractionOptions
{
   /** @brief Nonnegative finite absolute conversion-error allowance. */
   double absolute_tolerance = 1.e-11;

   /** @brief Nonnegative finite relative allowance; at least one allowance must be positive. */
   double relative_tolerance = 1.e-8;

   /**
    * @brief Relative threshold for vanishing denominator moments, in [0, 1).
    *
    * Identifies numerically infinite poles and the polynomial part. Nonzero
    * settings permit numerical degree reduction, subject to conversion checks.
    * Set zero to recognize only exactly vanishing moments. This can make
    * rounded polynomial fits fail conversion because of enormous finite poles.
    */
   double degree_tolerance = 1.e-12;

   /**
    * @brief Resolution threshold in (0, 1) for simple poles, in normalized coordinates.
    *
    * Rejects close pole pairs; derivative-based uncertainty estimates also
    * reject poles whose coefficient-perturbation neighbourhoods overlap.
    * Repeated or ill-conditioned poles require a different representation;
    * lowering this threshold does not make such exports reliable.
    */
   double pole_tolerance = 1.e-7;

   /** @brief Initial uniform-midpoint and Chebyshev validation-grid size, at least two. */
   int validation_samples = 1024;

   /** @brief Additional validation-grid doublings, in [0, 8]. */
   int validation_refinements = 2;
};

/** @brief One simple fraction residue / (argument - pole), in physical units. */
struct AAAPoleResidue
{
   /** @brief Finite pole, real or one member of an exact conjugate pair. */
   std::complex<double> pole = 0.0;

   /** @brief Finite residue; signed real and complex residues are permitted. */
   std::complex<double> residue = 0.0;
};

/**
 * @brief Owned polynomial plus simple fractions exported from barycentric AAA.
 *
 * Evaluates sum_k polynomial[k]*((x-origin)/scale)^k +
 * sum_j terms[j].residue/(x-terms[j].pole). The polynomial contribution must
 * not be discarded, even when it is just a constant. A DT-like shifted solve
 * uses shift = -pole and weight = residue. This does not guarantee real or
 * nonnegative shifts, positive weights, or SPD shifted systems.
 *
 * The source fit is not retained or modified. Copies/moves own their data.
 * Coefficients are public; changing them invalidates the sampled diagnostics.
 * Default construction is empty and cannot be evaluated.
 */
struct AAAPartialFractionApproximation
{
   /** @brief Simple poles/residues sorted lexicographically by pole (real, imaginary). */
   std::vector<AAAPoleResidue> terms;

   /** @brief Polynomial coefficients in ascending powers of the normalized argument. */
   std::vector<double> polynomial;

   /** @brief Finite origin for the polynomial's normalized argument. */
   double origin = 0.0;

   /** @brief Positive finite scale for the polynomial's normalized argument. */
   double scale = 1.0;

   /** @brief Original lower endpoint, used in conversion validation. */
   double lower_bound = 0.0;

   /** @brief Original upper endpoint, used in conversion validation. */
   double upper_bound = 0.0;

   /** @brief Number of leading denominator moments classified as zero. */
   int denominator_degree_reduction = 0;

   /** @brief Maximum sampled absolute difference; infinity if beyond double range. */
   double sampled_absolute_error = std::numeric_limits<double>::quiet_NaN();

   /** @brief Maximum sampled conversion error divided by its mixed allowance; at most one. */
   double sampled_scaled_error = std::numeric_limits<double>::quiet_NaN();

   /** @brief Number of distinct comparison points, including endpoints and support nodes. */
   int validation_points = 0;

   /**
    * @brief Evaluate the polynomial and all fractions, with long-double intermediates.
    * @param argument Finite real argument; extrapolation is permitted but not certified.
    * @return The real result rounded to double.
    * @throws std::invalid_argument For a nonfinite argument.
    * @throws std::logic_error For an empty result or invalid coefficients/scaling.
    * @throws std::runtime_error At a pole, for a nonreal result, or on range failure.
    */
   double Evaluate(double argument) const;
};

/**
 * @brief Export a general AAA fit as a polynomial and simple poles/residues.
 *
 * Uses a scaled generalized eigenproblem, barycentric pole refinement and
 * residues, and denominator moments for the polynomial part. Complex poles
 * and residues are exported in conjugate pairs. Repeated/numerically unresolved
 * poles are rejected, not split into unstable fractions or silently removed.
 * Numerical degree reduction is controlled by degree_tolerance and reported.
 *
 * The returned double coefficients must reproduce approximation.Evaluate on
 * the support points, endpoints, and independent refined uniform/Chebyshev
 * grids within the requested mixed tolerance. This measures conversion error
 * only, not error against the original callback. It is not a uniform error
 * bound or a guarantee that all repeated poles/unsampled singularities were
 * detected. No callback is needed and neither AAA fitter is changed.
 *
 * @param approximation Nonempty fit with finite, distinct support nodes inside its bounds.
 * @param options Conversion tolerances, resolution thresholds, and validation budgets.
 * @return Owned polynomial coefficients and simple poles/residues in physical units.
 * @throws std::invalid_argument For invalid input coefficients, bounds, options, or budgets.
 * @throws std::runtime_error For unresolved poles, coefficient range failures, LAPACK errors,
 * or conversion discrepancies exceeding the requested tolerance.
 * @throws std::bad_alloc For an unallocatable otherwise-valid budget.
 */
AAAPartialFractionApproximation ExportAAAPartialFractions(
   const AAAFunctionApproximation &approximation, const AAAPartialFractionOptions &options = {});

}

#endif

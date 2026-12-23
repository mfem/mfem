#include "aaa_rational.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{

void Check(bool condition, const char *message)
{
   if (!condition) { throw std::runtime_error(message); }
}

template <typename Exception, typename Operation>
void Throws(const Operation &operation)
{
   try { operation(); }
   catch (const Exception &) { return; }
   throw std::runtime_error("Expected an AAA exception");
}

void Powers()
{
   const std::array<double, 2> intervals[] = {
      {0.01, 0.1}, {0.1, 100.0}, {1.0, 1.e4}, {2.0, 7.0}, {1.e-4, 1.e4}
   };
   for (const auto &interval : intervals)
   {
      for (double beta : {0.1, 0.25, 0.5, 0.75, 0.9})
      {
         for (double tolerance : {1.e-4, 1.e-6, 1.e-8})
         {
            hybrid::AAAOptions options;
            options.tolerance = tolerance;
            const auto rule = hybrid::ComputeAAARationalApproximation(beta, interval[0], interval[1], options);
            Check(!rule.quadrature.terms.empty() && rule.quadrature.terms.size() <= static_cast<std::size_t>(options.max_shifts),
                  "AAA shift limit violated");
            Check(!rule.quadrature.relative_error_bound_available && std::isnan(rule.quadrature.relative_error_bound),
                  "AAA incorrectly claims a certified error bound");
            Check(std::isfinite(rule.quadrature.sampled_relative_error) && rule.quadrature.sampled_relative_error <= tolerance &&
                  rule.sampled_barycentric_relative_error <= tolerance &&
                  rule.sampled_representation_error <= tolerance*0.5 && rule.validation_points > 7000,
                  "AAA validation diagnostics failed");
            Check(rule.support_points == static_cast<int>(rule.quadrature.terms.size()) && rule.quadrature.terms[0].shift == 0.0,
                  "AAA did not retain the zero-pole term from division by the argument");
            double previous = -1.0;
            for (const auto &term : rule.quadrature.terms)
            {
               Check(std::isfinite(term.shift) && term.shift >= 0 && term.shift > previous &&
                     std::isfinite(term.weight) && term.weight > 0, "AAA terms are not admissible");
               previous = term.shift;
            }
            for (int sample = 0; sample <= 2000; ++sample)
            {
               const double fraction = sample/2000.0;
               const double value = sample == 0 ? interval[0] : sample == 2000 ? interval[1] :
                  std::exp((1-fraction)*std::log(interval[0])+fraction*std::log(interval[1]));
               double inverse = 0.0, positive = 0.0;
               for (const auto &term : rule.quadrature.terms)
               {
                  inverse += term.weight/(value+term.shift);
                  positive += term.weight*(value/(value+term.shift));
               }
               Check(std::abs(inverse/std::pow(value, -beta)-1) <= tolerance,
                     "AAA inverse power exceeds tolerance on independent test points");
               Check(std::abs(positive/std::pow(value, 1-beta)-1) <= tolerance,
                     "AAA positive power exceeds tolerance on independent test points");
            }
         }
      }
   }
}

void SpecialCases()
{
   hybrid::AAAOptions options;
   options.max_shifts = 1;
   const auto exact = hybrid::ComputeAAARationalApproximation(1.0, 0.1, 100.0, options);
   Check(exact.quadrature.terms.size() == 1 && exact.quadrature.terms[0].shift == 0.0 && exact.quadrature.terms[0].weight == 1.0 &&
         exact.quadrature.relative_error_bound_available && exact.quadrature.relative_error_bound == 0.0, "Exact inverse failed");
   for (double value : {1.e-200, 1.0, 3.0, 1.e200})
   {
      const auto singleton = hybrid::ComputeAAARationalApproximation(0.75, value, value, options);
      Check(singleton.quadrature.terms.size() == 1 && singleton.quadrature.terms[0].shift == 0.0 &&
            singleton.quadrature.sampled_relative_error <= options.tolerance && singleton.validation_points == 1,
            "Singleton interval failed");
   }
   const auto narrow = hybrid::ComputeAAARationalApproximation(0.75, 1.0, std::nextafter(1.0, 2.0), options);
   Check(narrow.quadrature.terms.size() == 1, "Nearly singleton interval failed");
   const auto near_one = hybrid::ComputeAAARationalApproximation(std::nextafter(1.0, 0.0), 0.1, 100.0, options);
   Check(near_one.quadrature.terms.size() == 1 && !near_one.quadrature.relative_error_bound_available,
         "Exponent near one was silently rounded to the exact inverse");
   Throws<std::runtime_error>([&] { hybrid::ComputeAAARationalApproximation(0.5, 0.1, 100.0, options); });
   options = {};
   const auto first = hybrid::ComputeAAARationalApproximation(0.5, 0.1, 100.0, options);
   options.max_shifts = static_cast<int>(first.quadrature.terms.size());
   const auto repeated = hybrid::ComputeAAARationalApproximation(0.5, 0.1, 100.0, options);
   Check(first.quadrature.terms.size() == repeated.quadrature.terms.size() &&
         first.quadrature.sampled_relative_error == repeated.quadrature.sampled_relative_error, "Repeated AAA setup changed");
   for (std::size_t index = 0; index < first.quadrature.terms.size(); ++index)
   {
      Check(first.quadrature.terms[index].shift == repeated.quadrature.terms[index].shift &&
            first.quadrature.terms[index].weight == repeated.quadrature.terms[index].weight, "AAA coefficients are not repeatable");
   }
   --options.max_shifts;
   Throws<std::runtime_error>([&] { hybrid::ComputeAAARationalApproximation(0.5, 0.1, 100.0, options); });
}

void ScaledIntervals()
{
   for (double scale : {1.e-300, 1.e-100, 1.0, 1.e100, 1.e300})
   {
      for (double beta : {0.01, 0.25, 0.5, 0.75, 0.99})
      {
         const auto rule = hybrid::ComputeAAARationalApproximation(beta, scale, 1000*scale);
         for (int sample = 0; sample <= 300; ++sample)
         {
            const long double value = scale*std::pow(1000.0L, sample/300.0L);
            long double approximation = 0.0L;
            for (const auto &term : rule.quadrature.terms)
            {
               Check(std::isfinite(term.shift) && term.shift >= 0 &&
                     std::isfinite(term.weight) && term.weight > 0, "Scaled AAA coefficients exceed range");
               approximation += term.weight/(value+term.shift);
            }
            Check(std::abs(approximation/std::pow(value, -static_cast<long double>(beta))-1) <= 1.e-6L,
                  "AAA scaling changed relative accuracy");
         }
      }
   }
   for (int refinements : {0, 1, 3})
   {
      hybrid::AAAOptions options;
      options.validation_refinements = refinements;
      options.validation_samples = 37;
      const auto rule = hybrid::ComputeAAARationalApproximation(0.5, 1.0, 100.0, options);
      const int expected = options.sample_count+2+((1 << (refinements+1))-1)*options.validation_samples;
      Check(rule.validation_points >= expected && rule.quadrature.sampled_relative_error <= options.tolerance,
            "Validation refinement settings were ignored");
   }
}

long double DenseRelativeError(const hybrid::AAARationalApproximation &rule, double beta,
                              double lower, double upper)
{
   long double worst = 0.0L;
   for (int sample = 0; sample <= 10000; ++sample)
   {
      const long double fraction = sample/10000.0L;
      const long double value = std::exp((1.0L-fraction)*std::log(static_cast<long double>(lower))+
                                        fraction*std::log(static_cast<long double>(upper)));
      long double approximation = 0.0L;
      for (const auto &term : rule.quadrature.terms) { approximation += term.weight/(value+term.shift); }
      worst = std::max(worst, std::abs(approximation/std::pow(value, -static_cast<long double>(beta))-1.0L));
   }
   return worst;
}

void AdaptiveRefinement()
{
   hybrid::AAAOptions options;
   options.validation_samples = 32;
   options.validation_refinements = 0;
   const auto fixed = hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.e4, options);
   Check(fixed.adaptive_validation_points == 0, "Fixed-grid mode unexpectedly searched local peaks");
   options.adaptive_refinement = true;
   for (double scale : {1.e-300, 1.0, 1.e300})
   {
      for (double beta : {0.1, 0.5, 0.9})
      {
         const auto rule = hybrid::ComputeAAARationalApproximation(beta, scale, 1.e4*scale, options);
         Check(rule.adaptive_validation_points > 0 && rule.adaptive_validation_points <=
               options.adaptive_max_peaks*(options.adaptive_search_iterations+2), "Adaptive search budget violated");
         Check(rule.validation_points == options.sample_count+rule.added_training_points+2+
               options.validation_samples+rule.adaptive_validation_points, "Adaptive validation count is inconsistent");
         Check(rule.quadrature.sampled_relative_error <= options.tolerance &&
               rule.sampled_barycentric_relative_error <= options.tolerance &&
               rule.sampled_representation_error <= options.tolerance*0.5 &&
               !rule.quadrature.relative_error_bound_available && std::isnan(rule.quadrature.relative_error_bound),
               "Adaptive diagnostics or error provenance is incorrect");
         double previous = -1.0;
         for (const auto &term : rule.quadrature.terms)
         {
            Check(std::isfinite(term.shift) && term.shift > previous &&
                  std::isfinite(term.weight) && term.weight > 0.0, "Adaptive coefficients are not admissible");
            previous = term.shift;
         }
         Check(rule.quadrature.terms.front().shift == 0.0 && rule.quadrature.terms.size() <= static_cast<std::size_t>(options.max_shifts),
               "Adaptive rule lost its zero pole or exceeded max_shifts");
         Check(DenseRelativeError(rule, beta, scale, 1.e4*scale) <= options.tolerance,
               "Adaptive rule failed independent dense validation");
      }
   }
   const auto adaptive = hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.e4, options);
   Check(adaptive.quadrature.terms.size() == fixed.quadrature.terms.size() &&
         adaptive.quadrature.sampled_relative_error > fixed.quadrature.sampled_relative_error,
         "Local searches did not improve the sparse-grid peak estimate");
   for (std::size_t index = 0; index < fixed.quadrature.terms.size(); ++index)
   {
      Check(adaptive.quadrature.terms[index].shift == fixed.quadrature.terms[index].shift &&
            adaptive.quadrature.terms[index].weight == fixed.quadrature.terms[index].weight,
            "Validation-only refinement changed an already acceptable fit");
   }
   Check(adaptive.quadrature.sampled_relative_error+1.e-12 >= DenseRelativeError(adaptive, 0.5, 1.0, 1.e4),
         "Refined peak estimate missed the dense reference maximum");
   for (int refinements : {1, 2})
   {
      options.validation_refinements = refinements;
      const auto refined = hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.e4, options);
      const int grid_checks = ((1 << (refinements+1))-1)*options.validation_samples;
      Check(refined.adaptive_validation_points > 0 && refined.validation_points ==
            options.sample_count+refined.added_training_points+2+grid_checks+refined.adaptive_validation_points,
            "Adaptive validation did not retain checks from every grid refinement");
   }
   for (int iterations : {1, 64})
   {
      options.adaptive_max_peaks = 1;
      options.adaptive_search_iterations = iterations;
      const auto limited = hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.e4, options);
      Check(limited.adaptive_validation_points > 0 && limited.adaptive_validation_points <= iterations+2,
            "Single-peak iteration limit was ignored");
   }

   options = {};
   options.adaptive_refinement = true;
   options.max_shifts = 16;
   options.sample_count = 33;
   options.validation_samples = 32;
   options.validation_refinements = 0;
   options.tolerance = 1.e-5;
   const auto enriched = hybrid::ComputeAAARationalApproximation(0.1, 1.0, 1.e8, options);
   Check(enriched.added_training_points >= 2 && enriched.quadrature.terms.size() <= 16 &&
         DenseRelativeError(enriched, 0.1, 1.0, 1.e8) <= options.tolerance,
         "Adaptive refinement did not feed multiple failing peaks back into training");
   const auto repeated = hybrid::ComputeAAARationalApproximation(0.1, 1.0, 1.e8, options);
   Check(enriched.quadrature.sampled_relative_error == repeated.quadrature.sampled_relative_error &&
         enriched.validation_points == repeated.validation_points &&
         enriched.added_training_points == repeated.added_training_points &&
         enriched.quadrature.terms.size() == repeated.quadrature.terms.size(), "Adaptive refinement is not repeatable");
   for (std::size_t index = 0; index < enriched.quadrature.terms.size(); ++index)
   {
      Check(enriched.quadrature.terms[index].shift == repeated.quadrature.terms[index].shift &&
            enriched.quadrature.terms[index].weight == repeated.quadrature.terms[index].weight, "Adaptive coefficients are not repeatable");
   }
   options.max_shifts = 15;
   options.validation_samples = 2;
   Throws<std::runtime_error>([&] { hybrid::ComputeAAARationalApproximation(0.1, 1.0, 1.e8, options); });

   options = {};
   options.adaptive_refinement = true;
   options.max_shifts = 1;
   const auto exact = hybrid::ComputeAAARationalApproximation(1.0, 0.1, 100.0, options);
   Check(exact.quadrature.relative_error_bound_available && exact.adaptive_validation_points == 0 &&
         exact.added_training_points == 0, "Adaptive mode changed the exact inverse path");
   const auto singleton = hybrid::ComputeAAARationalApproximation(0.75, 3.0, 3.0, options);
   Check(singleton.validation_points == 1 && singleton.adaptive_validation_points == 0 &&
         singleton.added_training_points == 0, "Adaptive mode changed singleton validation");
   for (double lower : {1.e-300, 1.0, 1.e300})
   {
      const auto narrow = hybrid::ComputeAAARationalApproximation(
         0.75, lower, std::nextafter(lower, std::numeric_limits<double>::infinity()), options);
      Check(narrow.quadrature.terms.size() == 1 && narrow.quadrature.sampled_relative_error <= options.tolerance,
            "Adaptive peak search failed on adjacent floating-point endpoints");
   }
}

void TightToleranceResidues()
{
   for (int samples : {129, 513})
   {
      hybrid::AAAOptions options;
      options.tolerance = 1.e-10;
      options.sample_count = samples;
      std::vector<hybrid::AAARationalTerm> fixed_terms;
      for (bool adaptive : {false, true})
      {
         options.adaptive_refinement = adaptive;
         const auto rule = hybrid::ComputeAAARationalApproximation(0.1, 1.0, 1.e8, options);
         Check(rule.residues_refitted && rule.quadrature.terms.size() <= static_cast<std::size_t>(options.max_shifts),
               "Tight wide-interval fit did not reconstruct residues within the shift cap");
         Check(rule.quadrature.sampled_relative_error <= options.tolerance &&
               rule.sampled_barycentric_relative_error <= options.tolerance &&
               rule.sampled_representation_error <= options.tolerance*0.5 &&
               !rule.quadrature.relative_error_bound_available && std::isnan(rule.quadrature.relative_error_bound),
               "Residue reconstruction bypassed accuracy or provenance checks");
         Check(DenseRelativeError(rule, 0.1, 1.0, 1.e8) <= options.tolerance,
               "Reconstructed residues failed dense verification at 1e-10");
         double previous = -1.0;
         for (const auto &term : rule.quadrature.terms)
         {
            Check(std::isfinite(term.shift) && term.shift > previous &&
                  std::isfinite(term.weight) && term.weight > 0.0,
                  "Residue reconstruction returned inadmissible coefficients");
            previous = term.shift;
         }
         Check(rule.quadrature.terms.front().shift == 0.0, "Residue reconstruction lost the zero pole");
         if (!adaptive) { fixed_terms = rule.quadrature.terms; }
         else
         {
            Check(rule.quadrature.terms.size() == fixed_terms.size(), "Validation mode changed the reconstructed term count");
            for (std::size_t index = 0; index < fixed_terms.size(); ++index)
            {
               Check(rule.quadrature.terms[index].shift == fixed_terms[index].shift &&
                     rule.quadrature.terms[index].weight == fixed_terms[index].weight,
                     "Validation-only refinement changed reconstructed residues");
            }
         }
      }
      options.max_shifts = 20;
      Throws<std::runtime_error>([&] { hybrid::ComputeAAARationalApproximation(0.1, 1.0, 1.e8, options); });
   }
   const auto ordinary = hybrid::ComputeAAARationalApproximation(0.5, 0.1, 1.e4);
   Check(!ordinary.residues_refitted, "An accurate direct conversion was unnecessarily reconstructed");
   Check(!hybrid::ComputeAAARationalApproximation(1.0, 1.0, 1.e8).residues_refitted &&
         !hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.0).residues_refitted,
         "Residue reconstruction changed an exact/singleton path");
}

void InvalidInputs()
{
   const double infinity = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   for (double beta : {0.0, -0.5, 1.1, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(beta, 1.0, 100.0); });
   }
   for (double lower : {0.0, -1.0, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, lower, 100.0); });
   }
   for (double upper : {0.0, 0.5, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, upper); });
   }
   for (double tolerance : {0.0, -1.0, 1.0, infinity, nan})
   {
      hybrid::AAAOptions options;
      options.tolerance = tolerance;
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, 100.0, options); });
   }
   for (int field = 0; field < 8; ++field)
   {
      hybrid::AAAOptions options;
      if (field == 0) { options.max_shifts = 0; }
      if (field == 1) { options.max_shifts = options.sample_count; }
      if (field == 2) { options.sample_count = 2; }
      if (field == 3) { options.validation_samples = 1; }
      if (field == 4) { options.validation_refinements = -1; }
      if (field == 5) { options.validation_refinements = 9; }
      if (field == 6) { options.validation_samples = std::numeric_limits<int>::max(); }
      if (field == 7) { options.sample_count = std::numeric_limits<int>::max(); }
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, 100.0, options); });
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(1.0, 1.0, 100.0, options); });
   }
   for (bool adaptive : {false, true})
   {
      for (int field = 0; field < 4; ++field)
      {
         hybrid::AAAOptions options;
         options.adaptive_refinement = adaptive;
         if (field == 0) { options.adaptive_max_peaks = 0; }
         if (field == 1) { options.adaptive_max_peaks = -1; }
         if (field == 2) { options.adaptive_search_iterations = 0; }
         if (field == 3) { options.adaptive_search_iterations = 65; }
         Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, 100.0, options); });
         Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(1.0, 1.0, 100.0, options); });
         Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, 1.0, options); });
      }
   }
   for (int field = 0; field < 2; ++field)
   {
      hybrid::AAAOptions options;
      options.adaptive_refinement = true;
      if (field == 0) { options.adaptive_max_peaks = std::numeric_limits<int>::max(); }
      if (field == 1) { options.adaptive_max_peaks = std::numeric_limits<int>::max()/64; }
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(0.5, 1.0, 100.0, options); });
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAARationalApproximation(1.0, 1.0, 100.0, options); });
   }
   Throws<std::runtime_error>([] {
      hybrid::ComputeAAARationalApproximation(0.5, std::numeric_limits<double>::denorm_min(),
                                                  std::numeric_limits<double>::max());
   });
}

}

int main()
{
   try
   {
      Powers();
      SpecialCases();
      ScaledIntervals();
      AdaptiveRefinement();
      TightToleranceResidues();
      InvalidInputs();
      std::cout << "AAA rational tests passed (powers, admissibility, adaptive validation, residue reconstruction, limits)\n";
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

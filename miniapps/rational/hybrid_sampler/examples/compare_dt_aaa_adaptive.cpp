#include "aaa_rational.hpp"
#include "dt_quadrature.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace
{

using Clock = std::chrono::steady_clock;
constexpr int dt_max_shifts = 2048;
constexpr int dense_intervals = 20000;

struct ComparisonCase
{
   const char *profile = "standard";
   double beta = 0.5;
   double lower = 0.1;
   double upper = 1.e4;
   hybrid::AAAOptions options;
};

long double DenseError(const std::vector<hybrid::DTQuadratureTerm> &terms,
                      const ComparisonCase &test)
{
   const long double log_lower = std::log(static_cast<long double>(test.lower));
   const long double log_upper = std::log(static_cast<long double>(test.upper));
   long double maximum = 0.0L;
   for (int sample = 0; sample <= dense_intervals; ++sample)
   {
      const long double fraction = static_cast<long double>(sample)/dense_intervals;
      const long double value = sample == 0 ? test.lower : sample == dense_intervals ? test.upper :
         std::exp((1.0L-fraction)*log_lower+fraction*log_upper);
      long double approximation = 0.0L;
      for (const auto &term : terms) { approximation += term.weight/(value+term.shift); }
      const long double reference = std::pow(value, -static_cast<long double>(test.beta));
      const long double error = std::abs(approximation/reference-1.0L);
      if (!std::isfinite(error)) { return std::numeric_limits<long double>::infinity(); }
      maximum = std::max(maximum, error);
   }
   return maximum;
}

void PrintPrefix(const ComparisonCase &test, const char *method, const char *status, bool certified)
{
   std::cout << test.profile << ',' << test.beta << ',' << test.lower << ',' << test.upper << ','
             << test.options.tolerance << ',' << method << ',' << status << ','
             << (certified ? dt_max_shifts : test.options.max_shifts) << ','
             << (certified ? 0 : test.options.sample_count) << ','
             << (certified ? 0 : test.options.validation_samples) << ','
             << (certified ? 0 : test.options.validation_refinements) << ',';
}

template <typename Generate>
bool CompareMethod(const ComparisonCase &test, const char *method, bool certified, const Generate &generate)
{
   hybrid::DTQuadrature rule;
   std::array<int, 4> counts{};
   const auto started = Clock::now();
   try { rule = generate(counts); }
   catch (const std::runtime_error &error)
   {
      const double setup_ms = std::chrono::duration<double, std::milli>(Clock::now()-started).count();
      PrintPrefix(test, method, "setup_failed", certified);
      std::cout << "0,0,nan,nan,nan," << setup_ms << ",0,0,0,0\n";
      std::cerr << test.profile << ": " << method << ", beta=" << test.beta
                << ", tolerance=" << test.options.tolerance << ": " << error.what() << '\n';
      return false;
   }
   const double setup_ms = std::chrono::duration<double, std::milli>(Clock::now()-started).count();
   const long double measured = DenseError(rule.terms, test);
   bool passed = !rule.terms.empty() && std::isfinite(measured) &&
                 rule.relative_error_bound_available == certified;
   if (certified)
   {
      passed = passed && rule.terms.size() <= static_cast<std::size_t>(dt_max_shifts) &&
         std::isfinite(rule.relative_error_bound) && rule.relative_error_bound >= 0.0 &&
         rule.relative_error_bound <= test.options.tolerance && std::isnan(rule.sampled_relative_error) &&
         measured <= rule.relative_error_bound+5.e-13L;
   }
   else
   {
      passed = passed && rule.terms.size() <= static_cast<std::size_t>(test.options.max_shifts) &&
         std::isnan(rule.relative_error_bound) && std::isfinite(rule.sampled_relative_error) &&
         rule.sampled_relative_error <= test.options.tolerance && measured <= test.options.tolerance;
   }
   PrintPrefix(test, method, passed ? "ok" : "accuracy_failed", certified);
   std::cout << rule.terms.size() << ',' << rule.relative_error_bound_available << ','
             << rule.relative_error_bound << ',' << rule.sampled_relative_error << ','
             << measured << ',' << setup_ms;
   for (int count : counts) { std::cout << ',' << count; }
   std::cout << '\n';
   return passed;
}

bool Compare(const ComparisonCase &test)
{
   bool passed = CompareMethod(test, "DT", true, [&](std::array<int, 4> &)
   {
      return hybrid::ComputeDTQuadrature(test.beta, test.lower, test.upper,
                                          test.options.tolerance, dt_max_shifts);
   });
   for (bool adaptive : {false, true})
   {
      auto options = test.options;
      options.adaptive_refinement = adaptive;
      passed = CompareMethod(test, adaptive ? "AAA_adaptive" : "AAA", false, [&](std::array<int, 4> &counts)
      {
         auto result = hybrid::ComputeAAARationalApproximation(test.beta, test.lower, test.upper, options);
         counts = {result.validation_points, result.adaptive_validation_points,
                   result.added_training_points, result.residues_refitted};
         return std::move(result.quadrature);
      }) && passed;
   }
   return passed;
}

}

int main()
{
   try
   {
      std::cout << std::setprecision(12)
                << "profile,beta,lower,upper,tolerance,method,status,max_shifts,sample_count,"
                   "validation_samples,validation_refinements,terms,bound_available,analytic_bound,"
                   "sampled_error,dense_error,setup_ms,validation_checks,adaptive_checks,added_training_points,"
                   "residues_refitted\n";
      bool passed = true;
      for (double beta : {0.1, 0.5, 0.9})
      {
         for (double tolerance : {1.e-6, 1.e-8, 1.e-10})
         {
            ComparisonCase test;
            test.beta = beta;
            test.options.tolerance = tolerance;
            passed = Compare(test) && passed;
         }
      }
      for (double tolerance : {1.e-6, 1.e-8, 1.e-10})
      {
         ComparisonCase test;
         test.profile = "wide";
         test.beta = 0.1;
         test.lower = 1.0;
         test.upper = 1.e8;
         test.options.tolerance = tolerance;
         test.options.max_shifts = 64;
         test.options.sample_count = 129;
         test.options.validation_samples = 128;
         test.options.validation_refinements = 2;
         passed = Compare(test) && passed;
      }
      return passed ? 0 : 1;
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
}

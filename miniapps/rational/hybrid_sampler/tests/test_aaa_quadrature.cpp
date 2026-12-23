#include "aaa_quadrature.hpp"
#include "aaa_rational.hpp"
#include "dt_quadrature.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{

using Generator = hybrid::DTQuadrature (*)(double, double, double, double, int);
static_assert(std::is_same<decltype(&hybrid::ComputeDTQuadrature), Generator>::value, "DT signature changed");
static_assert(std::is_same<decltype(&hybrid::ComputeAAAQuadrature), Generator>::value, "AAA is not substitutable");
static_assert(std::is_same<hybrid::AAAQuadrature, hybrid::DTQuadrature>::value, "Results differ");
static_assert(std::is_same<hybrid::AAARationalTerm, hybrid::DTQuadratureTerm>::value, "Coefficient types differ");

void Check(bool condition, const char *message)
{
   if (!condition) { throw std::runtime_error(message); }
}

template <typename Exception, typename Operation>
void Throws(const Operation &operation)
{
   try { operation(); }
   catch (const Exception &) { return; }
   throw std::runtime_error("Expected a coefficient-generator exception");
}

void ExistingCaller(Generator generate, bool certified)
{
   for (double beta : {0.1, 0.25, 0.5, 0.75, 0.9, 1.0})
   {
      hybrid::DTQuadrature quadrature;
      quadrature = generate(beta, 0.1, 100.0, 1.e-6, 512);
      std::vector<hybrid::DTQuadratureTerm> coefficients = quadrature.terms;
      Check(!coefficients.empty() && coefficients.size() <= 512, "Coefficient count violates work limit");
      Check(quadrature.relative_error_bound_available == (certified || beta == 1.0),
            "Error bound provenance is incorrect");
      if (quadrature.relative_error_bound_available)
      {
         Check(quadrature.relative_error_bound >= 0 && quadrature.relative_error_bound <= 1.e-6,
               "Certified error bound is invalid");
      }
      else
      {
         Check(std::isnan(quadrature.relative_error_bound) &&
               std::isfinite(quadrature.sampled_relative_error) && quadrature.sampled_relative_error <= 1.e-6,
               "AAA estimate was lost or mislabeled as a certificate");
      }
      for (int sample = 0; sample <= 1000; ++sample)
      {
         const double value = std::exp(std::log(0.1)+sample/1000.0*(std::log(100.0)-std::log(0.1)));
         double approximation = 0.0;
         for (const auto &term : coefficients) { approximation += term.weight/(value+term.shift); }
         Check(std::abs(approximation/std::pow(value, -beta)-1) <= 1.e-6,
               "Substituted generator failed scalar accuracy");
      }
   }
}

void DefaultsAndLimits()
{
   const hybrid::DTQuadrature defaults = hybrid::ComputeAAAQuadrature(0.5, 0.1, 100.0);
   const auto explicit_defaults = hybrid::ComputeAAAQuadrature(0.5, 0.1, 100.0, 1.e-6, 512);
   Check(defaults.terms.size() == explicit_defaults.terms.size(), "AAA defaults do not match DT");
   for (std::size_t index = 0; index < defaults.terms.size(); ++index)
   {
      Check(defaults.terms[index].shift == explicit_defaults.terms[index].shift &&
            defaults.terms[index].weight == explicit_defaults.terms[index].weight, "AAA defaults changed coefficients");
   }
   const auto fourth_argument = hybrid::ComputeAAAQuadrature(0.5, 0.1, 100.0, 1.e-8);
   Check(fourth_argument.sampled_relative_error <= 1.e-8, "Positional tolerance was ignored");
   for (int max_shifts : {512, 1024})
   {
      hybrid::AAAOptions options;
      options.max_shifts = max_shifts;
      options.sample_count = 2*max_shifts+1;
      const auto advanced = hybrid::ComputeAAARationalApproximation(
                               0.75, 0.1, 100.0, options).quadrature;
      const auto quadrature = hybrid::ComputeAAAQuadrature(0.75, 0.1, 100.0, options.tolerance, max_shifts);
      Check(quadrature.terms.size() == advanced.terms.size() &&
            quadrature.sampled_relative_error == advanced.sampled_relative_error, "Sampling budget was not adapted");
      Check(!quadrature.relative_error_bound_available && !advanced.relative_error_bound_available &&
            std::isnan(quadrature.relative_error_bound) && std::isnan(advanced.relative_error_bound),
            "Published quadrature and detailed fit disagree on the absence of a bound");
      for (std::size_t index = 0; index < advanced.terms.size(); ++index)
      {
         Check(quadrature.terms[index].shift == advanced.terms[index].shift &&
               quadrature.terms[index].weight == advanced.terms[index].weight, "Wrapper changed coefficients");
      }
   }
   for (int max_shifts : {1, 512, std::numeric_limits<int>::max()})
   {
      const auto exact = hybrid::ComputeAAAQuadrature(1.0, 0.1, 100.0, 1.e-6, max_shifts);
      Check(exact.terms.size() == 1 && exact.terms[0].shift == 0 && exact.terms[0].weight == 1 &&
            exact.relative_error_bound_available && exact.relative_error_bound == 0, "Exact inverse is incompatible");
      const auto singleton = hybrid::ComputeAAAQuadrature(0.75, 2.0, 2.0, 1.e-6, max_shifts);
      Check(singleton.terms.size() == 1 && singleton.sampled_relative_error <= 1.e-6,
            "Singleton interval unnecessarily exhausts sampling budget");
   }
   Throws<std::runtime_error>([] { hybrid::ComputeAAAQuadrature(0.5, 0.1, 100.0, 1.e-6, 1); });
   Throws<std::runtime_error>([] {
      hybrid::ComputeAAAQuadrature(0.5, 0.1, 100.0, 1.e-6, std::numeric_limits<int>::max());
   });
}

void InvalidInputs(Generator generate)
{
   const double infinity = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   for (double beta : {0.0, -0.5, 1.1, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { generate(beta, 1.0, 100.0, 1.e-6, 512); });
   }
   for (double beta : {0.5, 1.0})
   {
      for (double lower : {0.0, -1.0, infinity, nan})
      {
         Throws<std::invalid_argument>([&] { generate(beta, lower, 100.0, 1.e-6, 512); });
      }
      for (double upper : {0.0, 0.5, infinity, nan})
      {
         Throws<std::invalid_argument>([&] { generate(beta, 1.0, upper, 1.e-6, 512); });
      }
      for (double tolerance : {0.0, -1.0, 1.0, infinity, nan})
      {
         Throws<std::invalid_argument>([&] { generate(beta, 1.0, 100.0, tolerance, 512); });
      }
      for (int max_shifts : {0, -1})
      {
         Throws<std::invalid_argument>([&] { generate(beta, 1.0, 100.0, 1.e-6, max_shifts); });
      }
   }
   Throws<std::invalid_argument>([&] { generate(nan, 1.0, 100.0, 1.e-6, std::numeric_limits<int>::max()); });
}

}

int main()
{
   try
   {
      ExistingCaller(hybrid::ComputeDTQuadrature, true);
      ExistingCaller(hybrid::ComputeAAAQuadrature, false);
      DefaultsAndLimits();
      InvalidInputs(hybrid::ComputeDTQuadrature);
      InvalidInputs(hybrid::ComputeAAAQuadrature);
      std::cout << "AAA/DT substitution tests passed (signatures, types, defaults, limits, diagnostics)\n";
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

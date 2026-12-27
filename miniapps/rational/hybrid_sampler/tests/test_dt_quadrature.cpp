#include "dt_quadrature.hpp"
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

void CheckClose(double actual, double expected)
{
   Check(std::abs(actual-expected) <= 5.e-14*std::abs(expected),
         "DT coefficient differs from the original sampler formula");
}

template <typename Exception, typename Operation>
void Throws(const Operation &operation)
{
   try { operation(); }
   catch (const Exception &) { return; }
   throw std::runtime_error("Expected a DT quadrature exception");
}

void OriginalCoefficients()
{
   struct Reference
   {
      double beta;
      std::size_t count, zero_index;
      double error;
      std::array<hybrid::DTQuadratureTerm, 3> terms;
   };
   const Reference references[] = {
      {0.25, 136, 31, 7.3926110833059454e-7,
       {{{4.690711024882708e-9, 7.8922084973800769e-8},
         {1.0, 0.13924177182208991},
         {8.742806859834774e27, 1.2589477448505121e20}}}},
      {0.5, 104, 48, 7.4904378996576798e-7,
       {{{1.2701453950030172e-13, 7.0179659664777878e-8},
         {1.0, 0.19691760215965942},
         {598183738020824.88, 4816170.3525928399}}}},
      {0.75, 136, 97, 7.5177712669712503e-7,
       {{{8.6903477612360364e-27, 4.2513692789583997e-8},
         {1.0, 0.13924177182208991},
         {16197551206.681728, 49.674314356206295}}}}
   };
   for (const auto &reference : references)
   {
      const auto quadrature = hybrid::ComputeDTQuadrature(reference.beta, 1.0, 100.0);
      Check(quadrature.terms.size() == reference.count, "Original shift count changed");
      CheckClose(quadrature.relative_error_bound, reference.error);
      const std::array<std::size_t, 3> indices = {0, reference.zero_index, reference.count-1};
      for (std::size_t index = 0; index < indices.size(); ++index)
      {
         CheckClose(quadrature.terms[indices[index]].shift, reference.terms[index].shift);
         CheckClose(quadrature.terms[indices[index]].weight, reference.terms[index].weight);
      }
      const auto repeated = hybrid::ComputeDTQuadrature(reference.beta, 1.0, 100.0);
      Check(quadrature.relative_error_bound == repeated.relative_error_bound,
            "Repeated DT setup changed its error bound");
      for (std::size_t index = 0; index < quadrature.terms.size(); ++index)
      {
         Check(quadrature.terms[index].shift == repeated.terms[index].shift &&
               quadrature.terms[index].weight == repeated.terms[index].weight,
               "Repeated DT setup changed its coefficients");
      }
   }
}

void ScalarPowers()
{
   const std::array<double, 2> intervals[] = {
      {0.01, 0.1}, {1.0, 1.0}, {1.0, 1.e4}, {0.1, 100.0}, {2.0, 7.0}, {1.e-4, 1.e4}
   };
   for (const auto &interval : intervals)
   {
      for (double beta : {0.1, 0.25, 0.5, 0.75, 0.9})
      {
         for (double tolerance : {1.e-4, 1.e-6, 1.e-8})
         {
            const auto quadrature = hybrid::ComputeDTQuadrature(
               beta, interval[0], interval[1], tolerance, 4096);
            Check(!quadrature.terms.empty() && std::isfinite(quadrature.relative_error_bound) &&
                  quadrature.relative_error_bound >= 0 && quadrature.relative_error_bound <= tolerance,
                  "Invalid relative error bound");
            double previous_shift = 0.0;
            for (const auto &term : quadrature.terms)
            {
               Check(std::isfinite(term.shift) && term.shift > previous_shift &&
                     std::isfinite(term.weight) && term.weight > 0,
                     "Expected increasing positive shifts and positive weights");
               previous_shift = term.shift;
            }
            for (int sample = 0; sample <= 64; ++sample)
            {
               const double fraction = sample/64.0;
               const double value = sample == 0 ? interval[0] : sample == 64 ? interval[1] :
                  std::exp((1-fraction)*std::log(interval[0])+fraction*std::log(interval[1]));
               double inverse = 0.0, positive = 0.0;
               for (const auto &term : quadrature.terms)
               {
                  inverse += term.weight/(value+term.shift);
                  positive += term.weight*(value/(value+term.shift));
               }
               Check(std::abs(inverse/std::pow(value, -beta)-1) <=
                     quadrature.relative_error_bound+5.e-13, "Inverse power exceeds its relative bound");
               Check(std::abs(positive/std::pow(value, 1-beta)-1) <=
                     quadrature.relative_error_bound+5.e-13, "Positive power exceeds its relative bound");
            }
         }
      }
   }
   const auto inverse = hybrid::ComputeDTQuadrature(1.0, 0.1, 100.0, 1.e-6, 1);
   Check(inverse.terms.size() == 1 && inverse.terms[0].shift == 0 &&
         inverse.terms[0].weight == 1 && inverse.relative_error_bound == 0,
         "beta=1 must be exactly one unshifted inverse");
}

void InvalidInputs()
{
   const double infinity = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   for (double beta : {0.0, -0.5, 1.1, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeDTQuadrature(beta, 1.0, 100.0); });
   }
   for (double lower : {0.0, -1.0, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeDTQuadrature(0.5, lower, 100.0); });
   }
   for (double upper : {0.0, 0.5, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeDTQuadrature(0.5, 1.0, upper); });
   }
   for (double tolerance : {0.0, -1.0, 1.0, 2.0, infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeDTQuadrature(0.5, 1.0, 100.0, tolerance); });
   }
   for (int max_shifts : {0, -1})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeDTQuadrature(0.5, 1.0, 100.0, 1.e-6, max_shifts); });
   }
   Throws<std::invalid_argument>([] { hybrid::ComputeDTQuadrature(1.0, 0.0, 1.0); });
   Throws<std::runtime_error>([] { hybrid::ComputeDTQuadrature(0.75, 1.0, 100.0, 1.e-6, 135); });
   Check(hybrid::ComputeDTQuadrature(0.75, 1.0, 100.0, 1.e-6, 136).terms.size() == 136,
         "Exact max_shifts boundary must be accepted");
   for (double beta : {1.e-12, std::nextafter(1.0, 0.0)})
   {
      Throws<std::runtime_error>([&] { hybrid::ComputeDTQuadrature(beta, 1.0, 100.0); });
   }
   Throws<std::runtime_error>([] {
      hybrid::ComputeDTQuadrature(0.5, 1.0, 100.0, std::numeric_limits<double>::denorm_min());
   });
   Throws<std::runtime_error>([] {
      hybrid::ComputeDTQuadrature(0.5, std::numeric_limits<double>::min(),
                                 std::numeric_limits<double>::max());
   });
   for (double bound : {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()})
   {
      Throws<std::runtime_error>([&] { hybrid::ComputeDTQuadrature(0.5, bound, bound); });
   }
}

}

int main()
{
   try
   {
      OriginalCoefficients();
      ScalarPowers();
      InvalidInputs();
      std::cout << "DT quadrature tests passed (original coefficients, scalar powers, bounds, validation)\n";
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

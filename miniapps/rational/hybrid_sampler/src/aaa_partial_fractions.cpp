#include "aaa_partial_fractions.hpp"
#include <lapacke.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hybrid
{
namespace
{

using Complex = std::complex<long double>;
static_assert(sizeof(lapack_int) == 4, "AAA export requires LP64 LAPACKE/LAPACK.");

bool Finite(Complex value)
{
   return std::isfinite(value.real()) && std::isfinite(value.imag());
}

template <typename Value>
struct CompensatedSum
{
   Value sum{};
   Value correction{};

   void Add(Value value)
   {
      const Value adjusted = value-correction;
      const Value next = sum+adjusted;
      correction = (next-sum)-adjusted;
      sum = next;
   }
};

using ComplexSum = CompensatedSum<Complex>;

double Coefficient(long double value)
{
   if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<double>::max())
   {
      throw std::runtime_error("AAA export: coefficient exceeds double range.");
   }
   const double result = static_cast<double>(value);
   if (result == 0.0 && value != 0.0L)
   {
      throw std::runtime_error("AAA export: nonzero coefficient underflows double range.");
   }
   return result;
}

std::complex<double> Coefficient(Complex value)
{
   return {Coefficient(value.real()), Coefficient(value.imag())};
}

void ValidateInputs(const AAAFunctionApproximation &fit, const AAAPartialFractionOptions &options)
{
   if (fit.support.empty() || !std::isfinite(fit.lower_bound) || !std::isfinite(fit.upper_bound) ||
       fit.lower_bound > fit.upper_bound ||
       !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0.0 ||
       !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0.0 ||
       (options.absolute_tolerance == 0.0 && options.relative_tolerance == 0.0) ||
       !std::isfinite(options.degree_tolerance) || options.degree_tolerance < 0.0 || options.degree_tolerance >= 1.0 ||
       !std::isfinite(options.pole_tolerance) || options.pole_tolerance <= 0.0 || options.pole_tolerance >= 1.0 ||
       options.validation_samples < 2 || options.validation_refinements < 0 || options.validation_refinements > 8)
   {
      throw std::invalid_argument("AAA export: invalid fit, interval, tolerances, or validation options.");
   }
   const std::uint64_t order = fit.support.size()+1ULL;
   const std::uint64_t budget = fit.support.size()+2ULL+options.validation_refinements+1+
      2ULL*((1ULL << (options.validation_refinements+1))-1)*options.validation_samples;
   if (order > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
       budget > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
       order > std::vector<double>().max_size()/order)
   {
      throw std::invalid_argument("AAA export: matrix or validation budget exceeds supported sizes.");
   }
   std::vector<double> nodes;
   for (const auto &entry : fit.support)
   {
      if (!std::isfinite(entry.node) || entry.node < fit.lower_bound || entry.node > fit.upper_bound ||
          !std::isfinite(entry.value) || !std::isfinite(entry.weight) || entry.weight == 0.0)
      {
         throw std::invalid_argument("AAA export: invalid support coefficient or node outside bounds.");
      }
      nodes.push_back(entry.node);
   }
   std::sort(nodes.begin(), nodes.end());
   if (std::adjacent_find(nodes.begin(), nodes.end()) != nodes.end())
   {
      throw std::invalid_argument("AAA export: support nodes must be distinct.");
   }
}

struct NormalizedFit
{
   std::vector<long double> nodes, values, weights;
   long double value_scale = 1.0L;
};

NormalizedFit Normalize(const AAAFunctionApproximation &fit, AAAPartialFractionApproximation &result)
{
   result.origin = static_cast<double>(0.5L*fit.lower_bound+0.5L*fit.upper_bound);
   const long double radius = std::max(std::abs(static_cast<long double>(fit.lower_bound)-result.origin),
                                       std::abs(static_cast<long double>(fit.upper_bound)-result.origin));
   result.scale = radius == 0.0L ? 1.0 : Coefficient(radius);
   NormalizedFit normalized;
   long double weight_scale = 0.0L, value_scale = 0.0L;
   for (const auto &entry : fit.support)
   {
      weight_scale = std::max(weight_scale, std::abs(static_cast<long double>(entry.weight)));
      value_scale = std::max(value_scale, std::abs(static_cast<long double>(entry.value)));
   }
   normalized.value_scale = value_scale == 0.0L ? 1.0L : value_scale;
   for (const auto &entry : fit.support)
   {
      normalized.nodes.push_back((static_cast<long double>(entry.node)-result.origin)/result.scale);
      normalized.values.push_back(entry.value/normalized.value_scale);
      normalized.weights.push_back(entry.weight/weight_scale);
   }
   return normalized;
}

int PolynomialPart(const NormalizedFit &fit, const AAAPartialFractionOptions &options,
                   AAAPartialFractionApproximation &result)
{
   const std::size_t count = fit.nodes.size();
   std::vector<long double> denominator(2*count), numerator(2*count), powers(count, 1.0L);
   int reduction = -1;
   for (std::size_t degree = 0; degree < denominator.size(); ++degree)
   {
      CompensatedSum<long double> denominator_sum, numerator_sum;
      long double norm = 0.0L;
      for (std::size_t index = 0; index < count; ++index)
      {
         const long double contribution = fit.weights[index]*powers[index];
         denominator_sum.Add(contribution);
         numerator_sum.Add(contribution*fit.values[index]);
         norm += std::abs(contribution);
         powers[index] *= fit.nodes[index];
      }
      denominator[degree] = denominator_sum.sum;
      numerator[degree] = numerator_sum.sum;
      if (reduction < 0 && degree < count &&
          std::abs(denominator[degree]) > options.degree_tolerance*norm)
      {
         reduction = static_cast<int>(degree);
      }
   }
   if (reduction < 0) { throw std::runtime_error("AAA export: denominator degree is numerically unresolved."); }
   std::vector<long double> quotient(reduction+1);
   for (int index = 0; index <= reduction; ++index)
   {
      CompensatedSum<long double> coefficient;
      coefficient.Add(numerator[index]);
      for (int previous = 0; previous < index; ++previous)
      {
         coefficient.Add(-quotient[reduction-previous]*denominator[reduction+index-previous]);
      }
      quotient[reduction-index] = coefficient.sum/denominator[reduction];
   }
   for (long double coefficient : quotient)
   {
      result.polynomial.push_back(Coefficient(coefficient*fit.value_scale));
   }
   while (result.polynomial.size() > 1 && result.polynomial.back() == 0.0) { result.polynomial.pop_back(); }
   result.denominator_degree_reduction = reduction;
   return static_cast<int>(count)-1-reduction;
}

std::vector<Complex> PoleCandidates(const NormalizedFit &fit, int finite_count)
{
   if (finite_count == 0) { return {}; }
   const int order = static_cast<int>(fit.nodes.size())+1;
   std::vector<double> pencil(static_cast<std::size_t>(order)*order, 0.0), metric(pencil.size(), 0.0);
   for (int index = 1; index < order; ++index)
   {
      pencil[static_cast<std::size_t>(index)*order] = static_cast<double>(fit.weights[index-1]);
      pencil[index] = 1.0;
      pencil[index+static_cast<std::size_t>(index)*order] = static_cast<double>(fit.nodes[index-1]);
      metric[index+static_cast<std::size_t>(index)*order] = 1.0;
   }
   std::vector<double> real(order), imaginary(order), denominator(order);
   double unused_left = 0.0, unused_right = 0.0;
   const auto status = LAPACKE_dggev(LAPACK_COL_MAJOR, 'N', 'N', order,
      pencil.data(), order, metric.data(), order, real.data(), imaginary.data(), denominator.data(),
      &unused_left, 1, &unused_right, 1);
   if (status != 0) { throw std::runtime_error("AAA export: LAPACK generalized eigensolve failed."); }
   std::vector<Complex> poles;
   for (int index = 0; index < order; ++index)
   {
      if (!std::isfinite(real[index]) || !std::isfinite(imaginary[index]) || !std::isfinite(denominator[index]) ||
          (real[index] == 0.0 && imaginary[index] == 0.0 && denominator[index] == 0.0))
      {
         throw std::runtime_error("AAA export: singular or nonfinite generalized eigenvalue.");
      }
      if (denominator[index] != 0.0)
      {
         const Complex pole = Complex(real[index], imaginary[index])/static_cast<long double>(denominator[index]);
         if (!Finite(pole)) { throw std::runtime_error("AAA export: pole exceeds intermediate range."); }
         poles.push_back(pole);
      }
   }
   std::sort(poles.begin(), poles.end(), [](Complex left, Complex right)
   {
      if (std::abs(left) != std::abs(right)) { return std::abs(left) < std::abs(right); }
      if (left.real() != right.real()) { return left.real() < right.real(); }
      return left.imag() < right.imag();
   });
   if (poles.size() < static_cast<std::size_t>(finite_count))
   {
      throw std::runtime_error("AAA export: inconsistent finite-pole count.");
   }
   poles.resize(finite_count);
   return poles;
}

struct BarycentricSums
{
   Complex numerator, denominator, derivative;
   long double denominator_norm = 0.0L, derivative_norm = 0.0L;
};

BarycentricSums AtPole(const NormalizedFit &fit, Complex pole)
{
   ComplexSum numerator, denominator, derivative;
   BarycentricSums sums;
   for (std::size_t index = 0; index < fit.nodes.size(); ++index)
   {
      const Complex difference = pole-fit.nodes[index];
      if (difference == Complex{}) { throw std::runtime_error("AAA export: unresolved pole at a support node."); }
      const Complex quotient = fit.weights[index]/difference;
      const Complex slope = -quotient/difference;
      numerator.Add(quotient*fit.values[index]);
      denominator.Add(quotient);
      derivative.Add(slope);
      sums.denominator_norm += std::abs(quotient);
      sums.derivative_norm += std::abs(slope);
   }
   sums.numerator = numerator.sum;
   sums.denominator = denominator.sum;
   sums.derivative = derivative.sum;
   if (!Finite(sums.numerator) || !Finite(sums.denominator) || !Finite(sums.derivative) ||
       !std::isfinite(sums.denominator_norm) || !std::isfinite(sums.derivative_norm))
   {
      throw std::runtime_error("AAA export: pole/residue calculation exceeds intermediate range.");
   }
   return sums;
}

void CheckSimple(const BarycentricSums &sums)
{
   if (sums.derivative == Complex{})
   {
      throw std::runtime_error("AAA export: repeated or numerically unresolved pole; simple fractions are insufficient.");
   }
}

void ExportPoles(const NormalizedFit &fit, const AAAPartialFractionOptions &options,
                 std::vector<Complex> poles, AAAPartialFractionApproximation &result)
{
   std::vector<bool> used(poles.size(), false);
   std::vector<Complex> refined;
   std::vector<long double> uncertainty;
   for (std::size_t index = 0; index < poles.size(); ++index)
   {
      if (used[index]) { continue; }
      Complex pole = poles[index];
      const bool conjugate_pair = pole.imag() != 0.0L;
      used[index] = true;
      if (conjugate_pair)
      {
         std::size_t partner = 0;
         while (partner < poles.size() && (used[partner] ||
                std::abs(poles[partner]-std::conj(pole)) > options.pole_tolerance*(1.0L+std::abs(pole))))
         {
            ++partner;
         }
         if (partner == poles.size()) { throw std::runtime_error("AAA export: unmatched conjugate pole."); }
         used[partner] = true;
         if (pole.imag() < 0.0L) { pole = std::conj(pole); }
      }
      for (int iteration = 0; iteration < 20; ++iteration)
      {
         const auto sums = AtPole(fit, pole);
         CheckSimple(sums);
         const Complex correction = sums.denominator/sums.derivative;
         pole -= correction;
         if (!Finite(pole)) { throw std::runtime_error("AAA export: pole refinement exceeds range."); }
         if (std::abs(correction) <= 32.0L*std::numeric_limits<long double>::epsilon()*(1.0L+std::abs(pole))) { break; }
      }
      const auto sums = AtPole(fit, pole);
      CheckSimple(sums);
      if (std::abs(sums.denominator) > 256.0L*std::numeric_limits<double>::epsilon()*sums.denominator_norm)
      {
         throw std::runtime_error("AAA export: pole refinement did not converge.");
      }
      if (conjugate_pair && pole.imag() <= options.pole_tolerance*(1.0L+std::abs(pole)))
      {
         throw std::runtime_error("AAA export: conjugate poles are repeated or numerically unresolved.");
      }
      const Complex residue = sums.numerator/sums.derivative;
      const AAAPoleResidue term = {
         Coefficient(static_cast<long double>(result.origin)+static_cast<long double>(result.scale)*pole),
         Coefficient((residue*fit.value_scale)*static_cast<long double>(result.scale))};
      result.terms.push_back(term);
      refined.push_back(pole);
      const long double radius = 64.0L*std::numeric_limits<double>::epsilon()*
         sums.denominator_norm/std::abs(sums.derivative);
      uncertainty.push_back(radius);
      if (conjugate_pair)
      {
         result.terms.push_back({std::conj(term.pole), std::conj(term.residue)});
         refined.push_back(std::conj(pole));
         uncertainty.push_back(radius);
      }
   }
   for (std::size_t first = 0; first < refined.size(); ++first)
   {
      for (std::size_t second = 0; second < first; ++second)
      {
         if (std::abs(refined[first]-refined[second]) <=
             options.pole_tolerance*(1.0L+std::max(std::abs(refined[first]), std::abs(refined[second]))) ||
             std::abs(refined[first]-refined[second]) <= uncertainty[first]+uncertainty[second] ||
             result.terms[first].pole == result.terms[second].pole)
         {
            throw std::runtime_error("AAA export: repeated, rounded-coincident, or numerically unresolved poles.");
         }
      }
   }
   std::sort(result.terms.begin(), result.terms.end(), [](const AAAPoleResidue &left, const AAAPoleResidue &right)
   {
      return left.pole.real() < right.pole.real() ||
             (left.pole.real() == right.pole.real() && left.pole.imag() < right.pole.imag());
   });
}

void ValidateConversion(const AAAFunctionApproximation &fit, const AAAPartialFractionOptions &options,
                        AAAPartialFractionApproximation &result)
{
   std::vector<double> points = {fit.lower_bound, fit.upper_bound};
   for (const auto &support : fit.support) { points.push_back(support.node); }
   if (fit.lower_bound != fit.upper_bound)
   {
      const long double pi = std::acos(-1.0L);
      auto add_point = [&](long double fraction)
      {
         const long double value = (1.0L-fraction)*fit.lower_bound+fraction*fit.upper_bound;
         points.push_back(std::max(fit.lower_bound, std::min(fit.upper_bound, static_cast<double>(value))));
      };
      int count = options.validation_samples;
      for (int refinement = 0; refinement <= options.validation_refinements; ++refinement)
      {
         for (int index = 0; index < count; ++index)
         {
            add_point((index+0.5L)/count);
            add_point((1.0L-std::cos(pi*index/count))/2.0L);
         }
         if (refinement < options.validation_refinements) { count *= 2; }
      }
   }
   std::sort(points.begin(), points.end());
   points.erase(std::unique(points.begin(), points.end()), points.end());
   long double maximum_absolute = 0.0L, maximum_scaled = 0.0L;
   for (double point : points)
   {
      const double reference = fit.Evaluate(point);
      const double value = result.Evaluate(point);
      const long double error = std::abs(static_cast<long double>(value)-reference);
      const long double allowed = options.absolute_tolerance+
         static_cast<long double>(options.relative_tolerance)*std::abs(static_cast<long double>(reference));
      const long double scaled = error == 0.0L ? 0.0L :
         (allowed > 0.0L ? error/allowed : std::numeric_limits<long double>::infinity());
      if (scaled > 1.0L || !std::isfinite(scaled))
      {
         throw std::runtime_error("AAA export: partial fractions exceed conversion tolerance at x="+
            std::to_string(point)+" (scaled error "+std::to_string(scaled)+").");
      }
      maximum_absolute = std::max(maximum_absolute, error);
      maximum_scaled = std::max(maximum_scaled, scaled);
   }
   result.sampled_absolute_error = maximum_absolute > std::numeric_limits<double>::max() ?
      std::numeric_limits<double>::infinity() : static_cast<double>(maximum_absolute);
   result.sampled_scaled_error = static_cast<double>(maximum_scaled);
   result.validation_points = static_cast<int>(points.size());
}

}

double AAAPartialFractionApproximation::Evaluate(double argument) const
{
   if (!std::isfinite(argument)) { throw std::invalid_argument("AAA export: evaluation argument must be finite."); }
   if ((polynomial.empty() && terms.empty()) || !std::isfinite(origin) || !std::isfinite(scale) || scale <= 0.0)
   {
      throw std::logic_error("AAA export: empty result or invalid polynomial scaling.");
   }
   const long double normalized = polynomial.size() > 1 ?
      (static_cast<long double>(argument)-origin)/scale : 0.0L;
   long double polynomial_value = 0.0L;
   for (auto coefficient = polynomial.rbegin(); coefficient != polynomial.rend(); ++coefficient)
   {
      if (!std::isfinite(*coefficient)) { throw std::logic_error("AAA export: nonfinite polynomial coefficient."); }
      polynomial_value = polynomial_value*normalized+*coefficient;
   }
   ComplexSum value;
   value.Add(polynomial_value);
   long double norm = std::abs(polynomial_value);
   for (const auto &term : terms)
   {
      if (!Finite(Complex(term.pole)) || !Finite(Complex(term.residue)))
      {
         throw std::logic_error("AAA export: nonfinite pole or residue.");
      }
      if (term.residue == std::complex<double>{}) { continue; }
      const Complex difference = static_cast<long double>(argument)-Complex(term.pole);
      if (difference == Complex{}) { throw std::runtime_error("AAA export: evaluation at a pole."); }
      const Complex contribution = Complex(term.residue)/difference;
      value.Add(contribution);
      norm += std::abs(contribution);
   }
   if (!Finite(value.sum) || !std::isfinite(norm) ||
       std::abs(value.sum.real()) > std::numeric_limits<double>::max() ||
       std::abs(value.sum.imag()) > 128.0L*std::numeric_limits<double>::epsilon()*norm)
   {
      throw std::runtime_error("AAA export: nonreal evaluation or result exceeds floating-point range.");
   }
   return static_cast<double>(value.sum.real());
}

AAAPartialFractionApproximation ExportAAAPartialFractions(
   const AAAFunctionApproximation &approximation, const AAAPartialFractionOptions &options)
{
   ValidateInputs(approximation, options);
   AAAPartialFractionApproximation result;
   result.lower_bound = approximation.lower_bound;
   result.upper_bound = approximation.upper_bound;
   const auto normalized = Normalize(approximation, result);
   const double first_value = approximation.support.front().value;
   const bool constant = std::all_of(approximation.support.begin(), approximation.support.end(),
      [first_value](const AAAFunctionSupportPoint &support) { return support.value == first_value; });
   if (constant) { result.polynomial = {first_value}; }
   else
   {
      const int finite_count = PolynomialPart(normalized, options, result);
      ExportPoles(normalized, options, PoleCandidates(normalized, finite_count), result);
   }
   ValidateConversion(approximation, options, result);
   return result;
}

}

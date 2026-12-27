#include "aaa_partial_fractions.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

void Check(bool condition, const std::string &message)
{
   if (!condition) { throw std::runtime_error(message); }
}

template <typename Exception, typename Callable>
void Throws(Callable callable, const std::string &message_fragment = {})
{
   try { callable(); }
   catch (const Exception &error)
   {
      Check(message_fragment.empty() || std::string(error.what()).find(message_fragment) != std::string::npos,
            "Unexpected exception diagnostic: "+std::string(error.what()));
      return;
   }
   throw std::runtime_error("Expected exception was not thrown");
}

void CheckConversion(const hybrid::AAAFunctionApproximation &fit,
                     const hybrid::AAAPartialFractionApproximation &fractions,
                     const hybrid::AAAPartialFractionOptions &options = {})
{
   Check(!fractions.polynomial.empty() && fractions.validation_points >= static_cast<int>(fit.support.size()) &&
         std::isfinite(fractions.sampled_scaled_error) && fractions.sampled_scaled_error <= 1.0 &&
         fractions.sampled_absolute_error >= 0.0, "Invalid partial-fraction diagnostics");
   Check(fractions.lower_bound == fit.lower_bound && fractions.upper_bound == fit.upper_bound,
         "Export changed the interval metadata");
   for (const auto &term : fractions.terms)
   {
      Check(std::isfinite(term.pole.real()) && std::isfinite(term.pole.imag()) &&
            std::isfinite(term.residue.real()) && std::isfinite(term.residue.imag()), "Nonfinite coefficient");
      if (term.pole.imag() == 0.0)
      {
         Check(term.residue.imag() == 0.0, "A real pole has a complex residue");
      }
      else
      {
         Check(std::any_of(fractions.terms.begin(), fractions.terms.end(), [&](const auto &partner)
         {
            return partner.pole == std::conj(term.pole) && partner.residue == std::conj(term.residue);
         }), "Complex terms are not exact conjugates");
      }
   }
   for (int index = 0; index <= 3001; ++index)
   {
      const long double fraction = index/3001.0L;
      const double point = static_cast<double>((1.0L-fraction)*fit.lower_bound+fraction*fit.upper_bound);
      const double reference = fit.Evaluate(point);
      const long double error = std::abs(static_cast<long double>(fractions.Evaluate(point))-reference);
      const long double allowed = options.absolute_tolerance+
         static_cast<long double>(options.relative_tolerance)*std::abs(static_cast<long double>(reference));
      Check(error <= allowed, "Dense conversion check failed at "+std::to_string(point));
   }
}

hybrid::AAAFunctionApproximation FromRational(
   const std::vector<double> &nodes, const std::function<double(double)> &numerator,
   const std::function<double(double)> &denominator)
{
   hybrid::AAAFunctionApproximation fit;
   fit.lower_bound = nodes.front();
   fit.upper_bound = nodes.back();
   for (std::size_t index = 0; index < nodes.size(); ++index)
   {
      long double product = 1.0L;
      for (std::size_t other = 0; other < nodes.size(); ++other)
      {
         if (other != index) { product *= static_cast<long double>(nodes[index])-nodes[other]; }
      }
      const double divisor = denominator(nodes[index]);
      fit.support.push_back({nodes[index], numerator(nodes[index])/divisor, static_cast<double>(divisor/product)});
   }
   return fit;
}

void ConstantsAndPolynomials()
{
   for (double constant : {0.0, -3.5, std::numeric_limits<double>::max(), std::numeric_limits<double>::denorm_min()})
   {
      const auto fit = hybrid::ComputeAAAFunctionApproximation([constant](double) { return constant; }, -2.0, 3.0);
      const auto fractions = hybrid::ExportAAAPartialFractions(fit);
      Check(fractions.terms.empty() && fractions.polynomial == std::vector<double>{constant} &&
            fractions.sampled_absolute_error == 0.0, "Constant export failed");
      CheckConversion(fit, fractions);
   }
   for (double node : {-3.0, 0.0, 1.e300})
   {
      const auto fit = hybrid::ComputeAAAFunctionApproximation([](double) { return -2.0; }, node, node);
      const auto fractions = hybrid::ExportAAAPartialFractions(fit);
      Check(fractions.terms.empty() && fractions.validation_points == 1 && fractions.Evaluate(node) == -2.0,
            "Singleton export failed");
   }
   const auto subnormal = hybrid::ComputeAAAFunctionApproximation([](double) { return 1.0; },
      0.0, std::numeric_limits<double>::denorm_min());
   const auto exported_subnormal = hybrid::ExportAAAPartialFractions(subnormal);
   CheckConversion(subnormal, exported_subnormal);
   Check(exported_subnormal.Evaluate(std::numeric_limits<double>::max()) == 1.0,
         "Constant evaluation unnecessarily overflowed its normalized argument");
   const std::vector<std::function<double(double)>> functions = {
      [](double value) { return value; },
      [](double value) { return value*value; },
      [](double value) { return value*value*value-2.0*value+1.0; }
   };
   for (std::size_t index = 0; index < functions.size(); ++index)
   {
      const auto fit = hybrid::ComputeAAAFunctionApproximation(functions[index], -2.0, 3.0);
      const auto fractions = hybrid::ExportAAAPartialFractions(fit);
      Check(fractions.terms.empty() && fractions.polynomial.size() == index+2 &&
            fractions.denominator_degree_reduction == static_cast<int>(index)+1, "Polynomial part was not retained");
      CheckConversion(fit, fractions);
   }
   auto exact = FromRational({-1.0, 1.0}, [](double value) { return value; }, [](double) { return 1.0; });
   hybrid::AAAPartialFractionOptions options;
   options.degree_tolerance = 0.0;
   const auto fractions = hybrid::ExportAAAPartialFractions(exact, options);
   Check(fractions.polynomial == std::vector<double>({0.0, 1.0}), "Exact polynomial moments were lost");
}

void RealPolesAndDTConvention()
{
   const auto function = [](double value) { return 3.0+2.0/(value+3.0)-4.0/(value+5.0); };
   const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -1.0, 1.0);
   const auto fractions = hybrid::ExportAAAPartialFractions(fit);
   CheckConversion(fit, fractions);
   Check(fractions.terms.size() == 2 && fractions.polynomial.size() == 1 &&
         std::abs(fractions.polynomial[0]-3.0) < 1.e-10, "Constant or real-pole count changed");
   Check(std::abs(fractions.terms[0].pole.real()+5.0) < 1.e-9 &&
         std::abs(fractions.terms[0].residue.real()+4.0) < 1.e-9 &&
         std::abs(fractions.terms[1].pole.real()+3.0) < 1.e-9 &&
         std::abs(fractions.terms[1].residue.real()-2.0) < 1.e-9, "Incorrect poles or signed residues");
   long double shifted = fractions.polynomial[0];
   for (const auto &term : fractions.terms)
   {
      const double shift = -term.pole.real();
      const double weight = term.residue.real();
      shifted += weight/(0.25L+shift);
   }
   Check(std::abs(shifted-function(0.25)) < 1.e-10, "DT shift sign convention is wrong");
   const auto positive_pole = hybrid::ComputeAAAFunctionApproximation(
      [](double value) { return 1.0/(value-3.0); }, -1.0, 1.0);
   const auto positive = hybrid::ExportAAAPartialFractions(positive_pole);
   Check(positive.terms.size() == 1 && positive.terms.front().pole.real() > 0.0,
         "Positive poles were clipped or rejected");
   CheckConversion(positive_pole, positive);
   const auto inverse = hybrid::ComputeAAAFunctionApproximation([](double value) { return 1.0/value; }, 1.0, 2.0);
   const auto exported_inverse = hybrid::ExportAAAPartialFractions(inverse);
   CheckConversion(inverse, exported_inverse);
   Check(exported_inverse.terms.size() == 1 && std::abs(exported_inverse.terms[0].pole) < 1.e-12 &&
         std::abs(exported_inverse.terms[0].residue-1.0) < 1.e-12, "Zero pole was lost");
   const auto power = hybrid::ComputeAAAFunctionApproximation(
      [](double value) { return std::pow(value, -0.5); }, 0.1, 100.0);
   const auto exported_power = hybrid::ExportAAAPartialFractions(power);
   CheckConversion(power, exported_power);
   for (const auto &term : exported_power.terms)
   {
      Check(term.pole.imag() == 0.0 && term.pole.real() < 0.0 && term.residue.real() > 0.0,
            "Inverse-square-root example lost its real positive-shift structure");
   }
}

void ComplexPolesAndMixedPolynomial()
{
   const auto fit = hybrid::ComputeAAAFunctionApproximation(
      [](double value) { return 1.0/(1.0+value*value); }, -2.0, 2.0);
   const auto fractions = hybrid::ExportAAAPartialFractions(fit);
   Check(fractions.terms.size() == 2, "Conjugate poles were lost");
   Check(std::abs(fractions.terms[0].pole-std::complex<double>(0.0, -1.0)) < 1.e-12 &&
         std::abs(fractions.terms[0].residue-std::complex<double>(0.0, 0.5)) < 1.e-12,
         "Incorrect complex pole/residue");
   CheckConversion(fit, fractions);
   for (const auto &test : std::vector<std::pair<const char *, std::function<double(double)>>>{
           {"linear plus complex poles", [](double value) { return 2.0*value+0.4+1.0/(1.0+value*value); }},
           {"quadratic plus mixed poles", [](double value) { return value*value+2.0/(value+3.0)+(value+0.3)/(1.0+value*value); }},
           {"sine", [](double value) { return std::sin(value); }},
           {"exponential", [](double value) { return std::exp(value); }}})
   {
      try
      {
         const auto source = hybrid::ComputeAAAFunctionApproximation(test.second, -2.0, 2.0);
         CheckConversion(source, hybrid::ExportAAAPartialFractions(source));
      }
      catch (const std::exception &error) { throw std::runtime_error(std::string(test.first)+": "+error.what()); }
   }
}

void ScalingAndOwnership()
{
   for (double scale : {1.e-300, 1.e-150, 1.0, 1.e150, 1.e300})
   {
      const auto fit = hybrid::ComputeAAAFunctionApproximation([scale](double value)
      {
         const double normalized = value/scale;
         return 2.0+1.0/(normalized+3.0);
      }, -scale, scale);
      const auto fractions = hybrid::ExportAAAPartialFractions(fit);
      CheckConversion(fit, fractions);
      Check(fractions.terms.size() == 1 && std::abs(fractions.terms[0].pole.real()/scale+3.0) < 1.e-11 &&
            std::abs(fractions.terms[0].residue.real()/scale-1.0) < 1.e-11, "Physical pole/residue scaling is wrong");
   }
   for (double magnitude : {1.e-300, 1.e-150, 1.e150, 1.e300})
   {
      hybrid::AAAFunctionOptions fitting;
      fitting.absolute_tolerance *= magnitude;
      hybrid::AAAPartialFractionOptions conversion;
      conversion.absolute_tolerance *= magnitude;
      const auto fit = hybrid::ComputeAAAFunctionApproximation([magnitude](double value)
      {
         return magnitude/(1.0+value*value);
      }, -2.0, 2.0, fitting);
      CheckConversion(fit, hybrid::ExportAAAPartialFractions(fit, conversion), conversion);
   }
   auto fit = hybrid::ComputeAAAFunctionApproximation([](double value) { return 1.0/(value+2.0); }, -1.0, 1.0);
   const auto saved = fit;
   auto fractions = hybrid::ExportAAAPartialFractions(fit);
   const auto repeated = hybrid::ExportAAAPartialFractions(fit);
   Check(fit.support.size() == saved.support.size(), "Exporter changed source fit");
   for (std::size_t index = 0; index < fit.support.size(); ++index)
   {
      Check(fit.support[index].node == saved.support[index].node &&
            fit.support[index].value == saved.support[index].value &&
            fit.support[index].weight == saved.support[index].weight, "Exporter modified barycentric coefficients");
   }
   Check(repeated.polynomial == fractions.polynomial && repeated.sampled_scaled_error == fractions.sampled_scaled_error &&
         repeated.terms.size() == fractions.terms.size(), "Export is not repeatable");
   for (std::size_t index = 0; index < repeated.terms.size(); ++index)
   {
      Check(repeated.terms[index].pole == fractions.terms[index].pole &&
            repeated.terms[index].residue == fractions.terms[index].residue, "Pole/residue export is not repeatable");
   }
   fit.support.clear();
   auto copied = fractions;
   auto moved = std::move(fractions);
   Check(copied.Evaluate(0.25) == moved.Evaluate(0.25), "Export does not own its coefficients");
}

void RejectionsAndValidation()
{
   for (int multiplicity : {2, 3, 4})
   {
      std::vector<double> nodes;
      for (int index = 0; index <= multiplicity; ++index) { nodes.push_back(-1.0+2.0*index/multiplicity); }
      const auto fit = FromRational(nodes, [](double) { return 1.0; }, [multiplicity](double value)
      {
         return std::pow(value+2.0, multiplicity);
      });
      Throws<std::runtime_error>([&] { hybrid::ExportAAAPartialFractions(fit); }, "repeated");
   }
   for (double scale : {1.e-300, 1.e300})
   {
      hybrid::AAAFunctionOptions fitting;
      fitting.absolute_tolerance *= scale;
      const auto unrepresentable = hybrid::ComputeAAAFunctionApproximation([scale](double value)
      {
         return scale/(value/scale+3.0);
      }, -scale, scale, fitting);
      Throws<std::runtime_error>([&] { hybrid::ExportAAAPartialFractions(unrepresentable); }, "double range");
   }
   auto fit = hybrid::ComputeAAAFunctionApproximation([](double value) { return 1.0/(value+2.0); }, -1.0, 1.0);
   hybrid::AAAPartialFractionOptions too_tight;
   too_tight.absolute_tolerance = 1.e-30;
   too_tight.relative_tolerance = 0.0;
   Throws<std::runtime_error>([&] { hybrid::ExportAAAPartialFractions(fit, too_tight); });
   auto over_reduced = hybrid::AAAPartialFractionOptions{};
   over_reduced.degree_tolerance = 0.9;
   Throws<std::runtime_error>([&] { hybrid::ExportAAAPartialFractions(fit, over_reduced); });
   const double infinity = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   for (int field = 0; field < 14; ++field)
   {
      hybrid::AAAPartialFractionOptions options;
      if (field == 0) { options.absolute_tolerance = -1.0; }
      if (field == 1) { options.relative_tolerance = -1.0; }
      if (field == 2) { options.absolute_tolerance = nan; }
      if (field == 3) { options.relative_tolerance = infinity; }
      if (field == 4) { options.absolute_tolerance = options.relative_tolerance = 0.0; }
      if (field == 5) { options.degree_tolerance = -1.0; }
      if (field == 6) { options.degree_tolerance = 1.0; }
      if (field == 7) { options.pole_tolerance = 0.0; }
      if (field == 8) { options.pole_tolerance = nan; }
      if (field == 9) { options.validation_samples = 1; }
      if (field == 10) { options.validation_refinements = -1; }
      if (field == 11) { options.validation_refinements = 9; }
      if (field == 12) { options.validation_samples = std::numeric_limits<int>::max(); }
      if (field == 13) { options.pole_tolerance = 1.0; }
      Throws<std::invalid_argument>([&] { hybrid::ExportAAAPartialFractions(fit, options); });
   }
   for (int field = 0; field < 8; ++field)
   {
      auto invalid = fit;
      if (field == 0) { invalid.support.clear(); }
      if (field == 1) { invalid.lower_bound = nan; }
      if (field == 2) { invalid.upper_bound = -2.0; }
      if (field == 3) { invalid.support[0].weight = 0.0; }
      if (field == 4) { invalid.support[0].value = infinity; }
      if (field == 5) { invalid.support[0].node = infinity; }
      if (field == 6) { invalid.support.push_back(invalid.support.front()); }
      if (field == 7) { invalid.support[0].node = -2.0; }
      Throws<std::invalid_argument>([&] { hybrid::ExportAAAPartialFractions(invalid); });
   }
   const auto fractions = hybrid::ExportAAAPartialFractions(fit);
   Throws<std::invalid_argument>([&] { fractions.Evaluate(infinity); });
   Throws<std::logic_error>([] { hybrid::AAAPartialFractionApproximation{}.Evaluate(0.0); });
   Throws<std::runtime_error>([&] { fractions.Evaluate(fractions.terms.front().pole.real()); });
   auto invalid = fractions;
   invalid.terms.front().residue = nan;
   Throws<std::logic_error>([&] { invalid.Evaluate(0.0); });
}

}

int main()
{
   try
   {
      for (const auto &test : std::vector<std::pair<const char *, void (*)()>>{
              {"constants and polynomials", ConstantsAndPolynomials},
              {"real poles and DT convention", RealPolesAndDTConvention},
              {"complex poles and mixed polynomial", ComplexPolesAndMixedPolynomial},
              {"scaling and ownership", ScalingAndOwnership},
              {"rejections and validation", RejectionsAndValidation}})
      {
         try { test.second(); }
         catch (const std::exception &error) { throw std::runtime_error(std::string(test.first)+": "+error.what()); }
      }
      std::cout << "AAA partial-fraction tests passed (poles, residues, polynomials, conversion, limits)\n";
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

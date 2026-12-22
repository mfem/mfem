#include "aaa_partial_fractions.hpp"
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>

int main()
{
   try
   {
      const auto fit = hybrid::ComputeAAAFunctionApproximation(
         [](double value) { return std::pow(value, -0.5); }, 0.1, 100.0);
      const auto fractions = hybrid::ExportAAAPartialFractions(fit);
      std::cout << std::setprecision(17)
                << "Polynomial uses (value - " << fractions.origin << ") / " << fractions.scale
                << "\nPolynomial coefficients, ascending powers:\n";
      for (double coefficient : fractions.polynomial) { std::cout << coefficient << '\n'; }
      std::cout << "pole,residue,shift,weight\n";
      for (const auto &term : fractions.terms)
      {
         std::cout << term.pole << ',' << term.residue << ',' << -term.pole << ',' << term.residue << '\n';
      }
      std::cout << "Sampled scaled conversion error: " << fractions.sampled_scaled_error
                << "\nEvaluation at 1: " << fractions.Evaluate(1.0) << '\n';
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

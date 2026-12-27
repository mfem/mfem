#include "aaa_function.hpp"
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>

int main()
{
   try
   {
      hybrid::AAAFunctionOptions options;
      options.absolute_tolerance = 1.e-12;
      options.relative_tolerance = 1.e-8;
      const auto approximation = hybrid::ComputeAAAFunctionApproximation(
         [](double value) { return std::sin(value); }, -3.0, 3.0, options);
      std::cout << std::setprecision(17)
                << "Support points: " << approximation.support.size()
                << "\nSampled scaled error: " << approximation.sampled_scaled_error
                << "\nvalue,reference,approximation\n";
      for (double value : {-3.0, -1.5, 0.0, 0.5, 1.5, 3.0})
      {
         std::cout << value << ',' << std::sin(value) << ',' << approximation.Evaluate(value) << '\n';
      }
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

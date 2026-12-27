#include "dt_quadrature.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main()
{
   try
   {
      const double exponent = 0.75;
      const double lower_bound = 0.1;
      const double upper_bound = 100.0;
      const auto quadrature = hybrid::ComputeDTQuadrature(1-exponent, lower_bound, upper_bound);
      std::cout << std::setprecision(12)
                << "Shifts: " << quadrature.terms.size()
                << "; relative error bound: " << quadrature.relative_error_bound << '\n'
                << "value exponent DT std::pow relative_error\n";
      for (double value : {0.1, 1.0, 2.0, 10.0, 100.0})
      {
         double approximation = 0.0;
         for (const auto &term : quadrature.terms)
         {
            approximation += term.weight*(value/(value+term.shift));
         }
         const double reference = std::pow(value, exponent);
         const double relative_error = std::abs(approximation/reference-1);
         std::cout << value << ' ' << exponent << ' ' << approximation << ' '
                   << reference << ' ' << relative_error << '\n';
         if (relative_error > quadrature.relative_error_bound+1.e-14)
         {
            throw std::runtime_error("Scalar power exceeds the DT relative error bound");
         }
      }
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

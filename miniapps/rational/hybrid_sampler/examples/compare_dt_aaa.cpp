#include "aaa_quadrature.hpp"
#include "dt_quadrature.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace
{

template <typename Terms>
long double Evaluate(const Terms &terms, long double value)
{
   long double result = 0.0L;
   for (const auto &term : terms) { result += term.weight/(value+term.shift); }
   return result;
}

}

int main()
{
   try
   {
      using Clock = std::chrono::steady_clock;
      std::cout << "beta,lower,upper,tolerance,dt_shifts,aaa_shifts,dt_bound,aaa_estimate,"
                   "dt_measured,aaa_measured,dt_setup_ms,aaa_setup_ms\n" << std::setprecision(10);
      for (double beta : {0.1, 0.25, 0.5, 0.75, 0.9})
      {
         for (double upper : {100.0, 1.e4})
         {
            const double lower = 0.1;
            const double tolerance = 1.e-6;
            const int max_shifts = 512;
            const auto dt_started = Clock::now();
            const auto dt = hybrid::ComputeDTQuadrature(beta, lower, upper, tolerance, max_shifts);
            const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now()-dt_started).count();
            const auto aaa_started = Clock::now();
            const auto aaa = hybrid::ComputeAAAQuadrature(beta, lower, upper, tolerance, max_shifts);
            const double aaa_ms = std::chrono::duration<double, std::milli>(Clock::now()-aaa_started).count();
            long double dt_error = 0.0L, aaa_error = 0.0L;
            for (int sample = 0; sample <= 10000; ++sample)
            {
               const long double fraction = sample/10000.0L;
               const long double value = std::exp((1-fraction)*std::log(static_cast<long double>(lower))+
                                                  fraction*std::log(static_cast<long double>(upper)));
               const long double exact = std::pow(value, -static_cast<long double>(beta));
               dt_error = std::max(dt_error, std::abs(Evaluate(dt.terms, value)/exact-1));
               aaa_error = std::max(aaa_error, std::abs(Evaluate(aaa.terms, value)/exact-1));
            }
            if (dt_error > dt.relative_error_bound+5.e-13L || aaa_error > tolerance ||
                aaa.relative_error_bound_available || !std::isnan(aaa.relative_error_bound))
            {
               throw std::runtime_error("DT/AAA comparison failed its accuracy or diagnostic checks.");
            }
            std::cout << beta << ',' << lower << ',' << upper << ',' << tolerance << ','
                      << dt.terms.size() << ',' << aaa.terms.size() << ',' << dt.relative_error_bound << ','
                      << aaa.sampled_relative_error << ',' << dt_error << ',' << aaa_error << ','
                      << dt_ms << ',' << aaa_ms << '\n';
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

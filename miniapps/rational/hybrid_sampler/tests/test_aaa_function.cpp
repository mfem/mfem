#include "aaa_function.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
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
void Throws(Callable callable)
{
   try { callable(); }
   catch (const Exception &) { return; }
   throw std::runtime_error("Expected exception was not thrown");
}

void CheckFit(const std::function<double(double)> &function, double lower, double upper,
              const hybrid::AAAFunctionApproximation &fit, const hybrid::AAAFunctionOptions &options)
{
   Check(!fit.support.empty() && fit.support.size() <= static_cast<std::size_t>(options.max_support_points),
         "General AAA exceeded its support budget");
   Check(fit.lower_bound == lower && fit.upper_bound == upper, "Interval metadata changed");
   Check(fit.validation_points > 0 && std::isfinite(fit.sampled_scaled_error) &&
         fit.sampled_scaled_error <= 1.0 && fit.sampled_absolute_error >= 0.0,
         "Invalid general AAA diagnostics");
   std::set<double> nodes;
   for (const auto &support : fit.support)
   {
      Check(support.node >= lower && support.node <= upper && nodes.insert(support.node).second &&
            std::isfinite(support.weight) && support.weight != 0.0, "Invalid support coefficients");
      Check(support.value == function(support.node) && fit.Evaluate(support.node) == support.value,
            "Support interpolation failed");
   }
   for (int index = 0; index <= 3001; ++index)
   {
      const long double fraction = index/3001.0L;
      const double point = static_cast<double>((1.0L-fraction)*lower+fraction*upper);
      const double reference = function(point);
      const long double error = std::abs(static_cast<long double>(fit.Evaluate(point))-reference);
      const long double tolerance = options.absolute_tolerance+
         static_cast<long double>(options.relative_tolerance)*std::abs(static_cast<long double>(reference));
      Check(error <= tolerance, "General AAA failed the dense independent check at "+std::to_string(point));
   }
}

void ConstantsAndSingletons()
{
   hybrid::AAAFunctionOptions options;
   options.max_support_points = 1;
   for (double value : {0.0, -3.5, 2.0, std::numeric_limits<double>::max(),
                        std::numeric_limits<double>::denorm_min()})
   {
      const auto function = [value](double) { return value; };
      const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -7.0, 2.0, options);
      Check(fit.support.size() == 1 && fit.sampled_absolute_error == 0.0 &&
            fit.sampled_scaled_error == 0.0 && fit.Evaluate(100.0) == value, "Constant fit failed");
      CheckFit(function, -7.0, 2.0, fit, options);
   }
   for (double node : {-5.0, 0.0, 7.0})
   {
      int calls = 0;
      const auto fit = hybrid::ComputeAAAFunctionApproximation([&](double point)
      {
         ++calls;
         Check(point == node, "Singleton callback received a different node");
         return -2.0;
      }, node, node, options);
      Check(calls == 1 && fit.validation_points == 1 && fit.Evaluate(node) == -2.0 &&
            fit.support.size() == 1 && fit.sampled_scaled_error == 0.0, "Singleton fit failed");
   }
}

void GeneralFunctions()
{
   const hybrid::AAAFunctionOptions options;
   const std::vector<std::function<double(double)>> functions = {
      [](double value) { return std::sin(value); },
      [](double value) { return std::exp(value); },
      [](double value) { return value; },
      [](double value) { return value*value*value-2.0*value+1.0; },
      [](double value) { return 1.0/(1.0+value*value); },
      [](double value) { return value/(1.0+value*value)+0.25; },
      [](double value) { return 1.0/((value+3.0)*(value+3.0)); }
   };
   for (std::size_t index = 0; index < functions.size(); ++index)
   {
      const auto &function = functions[index];
      const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -2.0, 2.0, options);
      CheckFit(function, -2.0, 2.0, fit, options);
      if (index >= 4) { Check(fit.support.size() <= 3, "Quadratic rational required excessive support"); }
   }
   const auto negative = [](double value) { return std::cos(value); };
   CheckFit(negative, -6.0, -1.0,
            hybrid::ComputeAAAFunctionApproximation(negative, -6.0, -1.0), options);
   auto absolute_only = options;
   absolute_only.relative_tolerance = 0.0;
   const auto sine = [](double value) { return std::sin(value); };
   CheckFit(sine, -3.0, 3.0,
            hybrid::ComputeAAAFunctionApproximation(sine, -3.0, 3.0, absolute_only), absolute_only);
   auto relative_only = options;
   relative_only.absolute_tolerance = 0.0;
   const auto exponential = [](double value) { return std::exp(value); };
   CheckFit(exponential, -2.0, 2.0,
            hybrid::ComputeAAAFunctionApproximation(exponential, -2.0, 2.0, relative_only), relative_only);
   const auto zero = [](double) { return 0.0; };
   CheckFit(zero, -1.0, 1.0,
            hybrid::ComputeAAAFunctionApproximation(zero, -1.0, 1.0, relative_only), relative_only);
}

void ScalingAndNarrowIntervals()
{
   for (double scale : {1.e-300, 1.0, 1.e300, std::numeric_limits<double>::max()})
   {
      const auto function = [scale](double value) { return value/scale; };
      const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -scale, scale);
      CheckFit(function, -scale, scale, fit, {});
   }
   for (double scale : {1.e-300, 1.e300})
   {
      hybrid::AAAFunctionOptions options;
      options.absolute_tolerance = 1.e-12*scale;
      const auto function = [scale](double value) { return scale*std::sin(value); };
      const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -1.0, 1.0, options);
      CheckFit(function, -1.0, 1.0, fit, options);
   }
   for (double lower : {-1.e300, 0.0, 1.e-300, 1.0, 1.e300})
   {
      const double upper = std::nextafter(lower, std::numeric_limits<double>::infinity());
      std::set<double> called;
      const auto fit = hybrid::ComputeAAAFunctionApproximation([&](double value)
      {
         Check(value == lower || value == upper, "Adjacent interval sampled outside bounds");
         Check(called.insert(value).second, "Duplicate callback evaluation");
         return value == lower ? -1.0 : 2.0;
      }, lower, upper);
      Check(called.size() == 2 && fit.validation_points == 2 && fit.support.size() == 2 &&
            fit.Evaluate(lower) == -1.0 && fit.Evaluate(upper) == 2.0,
            "Rounded/deduplicated interval failed");
   }
}

void ValidationAndOwnership()
{
   hybrid::AAAFunctionOptions options;
   options.max_support_points = 2;
   options.sample_count = 5;
   options.validation_samples = 17;
   options.validation_refinements = 1;
   const double special = 0.5/17.0;
   const auto spike = [special](double value) { return value == special ? 1.0 : 0.0; };
   Throws<std::runtime_error>([&] { hybrid::ComputeAAAFunctionApproximation(spike, 0.0, 1.0, options); });
   const auto nonfinite_validation = [special](double value)
   {
      return value == special ? std::numeric_limits<double>::infinity() : 0.0;
   };
   Throws<std::runtime_error>([&]
   {
      hybrid::ComputeAAAFunctionApproximation(nonfinite_validation, 0.0, 1.0, options);
   });
   for (int refinements : {0, 1, 3})
   {
      options.validation_refinements = refinements;
      const auto fit = hybrid::ComputeAAAFunctionApproximation([](double) { return 0.0; }, 0.0, 1.0, options);
      const int budget = options.sample_count+((1 << (refinements+1))-1)*options.validation_samples;
      Check(fit.validation_points >= budget-1 && fit.validation_points <= budget,
            "Validation refinement budget was ignored");
   }
   options.max_support_points = 3;
   options.sample_count = 7;
   options.validation_refinements = 1;
   options.absolute_tolerance = 1.e-6;
   options.relative_tolerance = 0.0;
   const auto peak = [special](double value)
   {
      const double difference = value-special;
      return 1.0/(1.0+1.e12*difference*difference);
   };
   const auto adapted = hybrid::ComputeAAAFunctionApproximation(peak, 0.0, 1.0, options);
   Check(adapted.support.size() > 1 &&
         std::any_of(adapted.support.begin(), adapted.support.end(), [special](const auto &support)
         {
            return support.node == special;
         }), "Failed validation did not add its worst point to the fit");
   std::set<double> called;
   bool active = true;
   const auto function = [&](double value)
   {
      Check(active && called.insert(value).second, "Callback repeated or retained by result");
      return std::sin(value);
   };
   auto fit = hybrid::ComputeAAAFunctionApproximation(function, -3.0, 3.0);
   Check(fit.validation_points == static_cast<int>(called.size()), "Incorrect unique validation count");
   active = false;
   long double absolute_error = 0.0L, scaled_error = 0.0L;
   const hybrid::AAAFunctionOptions defaults;
   for (double point : called)
   {
      const double reference = std::sin(point);
      const long double error = std::abs(static_cast<long double>(fit.Evaluate(point))-reference);
      absolute_error = std::max(absolute_error, error);
      scaled_error = std::max(scaled_error, error/(defaults.absolute_tolerance+
         static_cast<long double>(defaults.relative_tolerance)*std::abs(reference)));
   }
   Check(fit.sampled_absolute_error == static_cast<double>(absolute_error) &&
         fit.sampled_scaled_error == static_cast<double>(scaled_error),
         "Diagnostics do not measure the returned double evaluation");
   auto copied = fit;
   auto moved = std::move(fit);
   Check(copied.Evaluate(0.25) == moved.Evaluate(0.25), "Copy/move changed evaluation");
   const auto repeated = hybrid::ComputeAAAFunctionApproximation(
      [](double value) { return std::sin(value); }, -3.0, 3.0);
   Check(repeated.support.size() == moved.support.size() &&
         repeated.sampled_scaled_error == moved.sampled_scaled_error, "Repeated setup differs");
   for (std::size_t index = 0; index < repeated.support.size(); ++index)
   {
      Check(repeated.support[index].node == moved.support[index].node &&
            repeated.support[index].value == moved.support[index].value &&
            repeated.support[index].weight == moved.support[index].weight, "Coefficients are not repeatable");
   }
   options = {};
   options.max_support_points = static_cast<int>(repeated.support.size());
   hybrid::ComputeAAAFunctionApproximation([](double value) { return std::sin(value); }, -3.0, 3.0, options);
   options.max_support_points = 1;
   Throws<std::runtime_error>([&]
   {
      hybrid::ComputeAAAFunctionApproximation([](double value) { return value; }, -1.0, 1.0, options);
   });
}

void InvalidInputsAndEvaluation()
{
   const double infinity = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   const auto function = [](double value) { return value; };
   Throws<std::invalid_argument>([] { hybrid::ComputeAAAFunctionApproximation({}, 0.0, 1.0); });
   for (double invalid : {infinity, -infinity, nan})
   {
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAAFunctionApproximation(function, invalid, 1.0); });
      Throws<std::invalid_argument>([&] { hybrid::ComputeAAAFunctionApproximation(function, 0.0, invalid); });
      Throws<std::runtime_error>([&]
      {
         hybrid::ComputeAAAFunctionApproximation([invalid](double) { return invalid; }, 0.0, 1.0);
      });
   }
   Throws<std::invalid_argument>([&] { hybrid::ComputeAAAFunctionApproximation(function, 1.0, -1.0); });
   for (int field = 0; field < 14; ++field)
   {
      hybrid::AAAFunctionOptions options;
      if (field == 0) { options.absolute_tolerance = -1.0; }
      if (field == 1) { options.relative_tolerance = -1.0; }
      if (field == 2) { options.absolute_tolerance = nan; }
      if (field == 3) { options.relative_tolerance = infinity; }
      if (field == 4) { options.absolute_tolerance = options.relative_tolerance = 0.0; }
      if (field == 5) { options.max_support_points = 0; }
      if (field == 6) { options.max_support_points = std::numeric_limits<int>::max(); }
      if (field == 7) { options.sample_count = 2; }
      if (field == 8) { options.validation_samples = 1; }
      if (field == 9) { options.validation_refinements = -1; }
      if (field == 10) { options.validation_refinements = 9; }
      if (field == 11) { options.sample_count = std::numeric_limits<int>::max(); }
      if (field == 12) { options.validation_samples = std::numeric_limits<int>::max(); }
      if (field == 13) { options.max_support_points = -1; }
      for (double upper : {0.0, 1.0})
      {
         int calls = 0;
         Throws<std::invalid_argument>([&]
         {
            hybrid::ComputeAAAFunctionApproximation([&](double) { ++calls; return 0.0; }, 0.0, upper, options);
         });
         Check(calls == 0, "Callback invoked before options were validated");
      }
   }
   struct CallbackFailure {};
   Throws<CallbackFailure>([]
   {
      hybrid::ComputeAAAFunctionApproximation([](double) -> double { throw CallbackFailure{}; }, -1.0, 1.0);
   });
   hybrid::AAAFunctionApproximation empty;
   Throws<std::logic_error>([&] { empty.Evaluate(0.0); });
   const auto fit = hybrid::ComputeAAAFunctionApproximation(function, -1.0, 1.0);
   for (double argument : {infinity, nan})
   {
      Throws<std::invalid_argument>([&] { fit.Evaluate(argument); });
   }
   hybrid::AAAFunctionApproximation pole;
   pole.support = {{-1.0, -1.0, 1.0}, {1.0, 1.0, 1.0}};
   Throws<std::runtime_error>([&] { pole.Evaluate(0.0); });
   auto invalid = fit;
   invalid.support.front().weight = 0.0;
   Throws<std::logic_error>([&] { invalid.Evaluate(0.0); });
   auto overflow = fit;
   overflow.support = {{0.0, 0.0, -1.0}, {1.0, std::numeric_limits<double>::max(), 1.0}};
   Throws<std::runtime_error>([&] { overflow.Evaluate(2.0); });
}

}

int main()
{
   try
   {
      ConstantsAndSingletons();
      GeneralFunctions();
      ScalingAndNarrowIntervals();
      ValidationAndOwnership();
      InvalidInputsAndEvaluation();
      std::cout << "General AAA tests passed (callbacks, rational forms, zeros, scaling, validation, limits)\n";
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}

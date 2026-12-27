#include "aaa_function.hpp"
#include <lapacke.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace hybrid
{
namespace
{

static_assert(sizeof(lapack_int) == 4, "General AAA requires LP64 LAPACKE/LAPACK.");

struct Sample
{
   double node, value;
   bool training = false;
   bool selected = false;
};

struct ErrorMaximum
{
   long double absolute = 0.0L, scaled = 0.0L;
   std::size_t worst = 0;
};

struct CompensatedSum
{
   long double sum = 0.0L, correction = 0.0L;

   void Add(long double value)
   {
      const long double next = sum+value;
      correction += std::abs(sum) >= std::abs(value) ? (sum-next)+value : (value-next)+sum;
      sum = next;
   }

   long double Value() const { return sum+correction; }
};

long double ScaledDifference(double left, double right, long double scale)
{
   if (std::signbit(left) != std::signbit(right))
   {
      return static_cast<long double>(left)/scale-static_cast<long double>(right)/scale;
   }
   return (static_cast<long double>(left)-right)/scale;
}

double BarycentricValue(const std::vector<AAAFunctionSupportPoint> &support, double argument)
{
   long double argument_scale = std::abs(static_cast<long double>(argument));
   long double value_scale = 0.0L, weight_scale = 0.0L;
   for (const auto &entry : support)
   {
      if (argument == entry.node) { return entry.value; }
      argument_scale = std::max(argument_scale, std::abs(static_cast<long double>(entry.node)));
      value_scale = std::max(value_scale, std::abs(static_cast<long double>(entry.value)));
      weight_scale = std::max(weight_scale, std::abs(static_cast<long double>(entry.weight)));
   }
   if (support.size() == 1 || value_scale == 0.0L) { return support.front().value; }
   long double distance = std::numeric_limits<long double>::infinity();
   for (const auto &entry : support)
   {
      distance = std::min(distance, std::abs(ScaledDifference(argument, entry.node, argument_scale)));
   }
   CompensatedSum numerator, denominator;
   for (const auto &entry : support)
   {
      const long double basis = (entry.weight/weight_scale)*
         (distance/ScaledDifference(argument, entry.node, argument_scale));
      numerator.Add(basis*(entry.value/value_scale));
      denominator.Add(basis);
   }
   if (denominator.Value() == 0.0L) { return std::numeric_limits<double>::quiet_NaN(); }
   const long double result = (numerator.Value()/denominator.Value())*value_scale;
   if (!std::isfinite(result) || std::abs(result) > std::numeric_limits<double>::max())
   {
      return std::numeric_limits<double>::quiet_NaN();
   }
   return static_cast<double>(result);
}

void ValidateInputs(const std::function<double(double)> &function,
                    double lower, double upper, const AAAFunctionOptions &options)
{
   if (!function || !std::isfinite(lower) || !std::isfinite(upper) || lower > upper ||
       !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0.0 ||
       !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0.0 ||
       (options.absolute_tolerance == 0.0 && options.relative_tolerance == 0.0) ||
       options.max_support_points <= 0 ||
       options.sample_count < 2LL*options.max_support_points+1 ||
       options.validation_samples < 2 || options.validation_refinements < 0 ||
       options.validation_refinements > 8)
   {
      throw std::invalid_argument("General AAA: require a callback, finite ordered endpoints, "
         "nonnegative finite tolerances (not both zero), a positive support limit, "
         "sample_count >= 2*max_support_points+1, validation_samples >= 2, and refinements in [0, 8].");
   }
   const std::int64_t budget = options.sample_count+
      ((std::int64_t{1} << (options.validation_refinements+1))-1)*options.validation_samples;
   if (budget > std::numeric_limits<int>::max() ||
       static_cast<std::uint64_t>(budget)*options.max_support_points > std::vector<double>().max_size())
   {
      throw std::invalid_argument("General AAA: sampling or matrix budget exceeds supported sizes.");
   }
}

double GridPoint(double lower, double upper, long double fraction)
{
   const long double point = (1.0L-fraction)*lower+fraction*upper;
   return std::max(lower, std::min(upper, static_cast<double>(point)));
}

std::vector<Sample> SampleFunction(const std::function<double(double)> &function,
                                 double lower, double upper, const AAAFunctionOptions &options)
{
   std::vector<Sample> samples;
   if (lower == upper) { samples.push_back({lower, 0.0, true}); }
   else
   {
      const long double pi = std::acos(-1.0L);
      for (int index = 0; index < options.sample_count; ++index)
      {
         const long double fraction = (1.0L-std::cos(pi*index/(options.sample_count-1)))/2.0L;
         samples.push_back({GridPoint(lower, upper, fraction), 0.0, true});
      }
      int count = options.validation_samples;
      for (int refinement = 0; refinement <= options.validation_refinements; ++refinement)
      {
         for (int index = 0; index < count; ++index)
         {
            samples.push_back({GridPoint(lower, upper, (index+0.5L)/count), 0.0});
         }
         if (refinement < options.validation_refinements) { count *= 2; }
      }
   }
   std::sort(samples.begin(), samples.end(), [](const Sample &left, const Sample &right)
   {
      return left.node < right.node || (left.node == right.node && left.training > right.training);
   });
   samples.erase(std::unique(samples.begin(), samples.end(), [](const Sample &left, const Sample &right)
   {
      return left.node == right.node;
   }), samples.end());
   for (auto &sample : samples)
   {
      sample.value = function(sample.node);
      if (!std::isfinite(sample.value))
      {
         throw std::runtime_error("General AAA: callback returned a nonfinite value.");
      }
   }
   return samples;
}

long double AllowedError(double value, const AAAFunctionOptions &options)
{
   return options.absolute_tolerance+
      static_cast<long double>(options.relative_tolerance)*std::abs(static_cast<long double>(value));
}

long double ScaledError(double approximation, double value, const AAAFunctionOptions &options)
{
   if (!std::isfinite(approximation)) { return std::numeric_limits<long double>::infinity(); }
   const long double error = std::abs(static_cast<long double>(approximation)-value);
   if (error == 0.0L) { return 0.0L; }
   const long double tolerance = AllowedError(value, options);
   return tolerance > 0.0L ? error/tolerance : std::numeric_limits<long double>::infinity();
}

ErrorMaximum MeasureError(const AAAFunctionApproximation &fit, const std::vector<Sample> &samples,
                          const AAAFunctionOptions &options, bool training_only)
{
   ErrorMaximum error;
   for (std::size_t index = 0; index < samples.size(); ++index)
   {
      const auto &sample = samples[index];
      if (training_only && !sample.training) { continue; }
      const double value = BarycentricValue(fit.support, sample.node);
      const long double scaled = ScaledError(value, sample.value, options);
      if (scaled > error.scaled) { error.scaled = scaled; error.worst = index; }
      const long double absolute = std::isfinite(value) ?
         std::abs(static_cast<long double>(value)-sample.value) :
         std::numeric_limits<long double>::infinity();
      error.absolute = std::max(error.absolute, absolute);
   }
   return error;
}

bool FitWeights(AAAFunctionApproximation &fit, const std::vector<Sample> &samples,
                const AAAFunctionOptions &options, long double argument_scale, long double value_scale)
{
   const int columns = static_cast<int>(fit.support.size());
   if (columns == 1) { fit.support.front().weight = 1.0; return true; }
   int rows = 0;
   for (const auto &sample : samples) { if (sample.training && !sample.selected) { ++rows; } }
   if (rows == 0)
   {
      for (int column = 0; column < columns; ++column)
      {
         fit.support[column].weight = column%2 == 0 ? 1.0 : -1.0;
      }
      return true;
   }
   const long double tolerance_scale = options.absolute_tolerance+options.relative_tolerance*value_scale;
   auto entry = [&](const Sample &sample, const AAAFunctionSupportPoint &support)
   {
      long double row_tolerance = AllowedError(sample.value, options)/tolerance_scale;
      if (row_tolerance == 0.0L) { row_tolerance = std::numeric_limits<double>::epsilon(); }
      return ((static_cast<long double>(sample.value)-support.value)/value_scale)/
         ScaledDifference(sample.node, support.node, argument_scale)/row_tolerance;
   };
   long double matrix_scale = 0.0L;
   for (const auto &sample : samples)
   {
      if (!sample.training || sample.selected) { continue; }
      for (const auto &support : fit.support)
      {
         const long double value = entry(sample, support);
         if (!std::isfinite(value)) { throw std::runtime_error("General AAA: Loewner entry exceeds range."); }
         matrix_scale = std::max(matrix_scale, std::abs(value));
      }
   }
   if (matrix_scale == 0.0L)
   {
      for (auto &support : fit.support) { support.weight = 1.0; }
      return true;
   }
   std::vector<double> matrix(static_cast<std::size_t>(rows)*columns);
   int row = 0;
   for (const auto &sample : samples)
   {
      if (!sample.training || sample.selected) { continue; }
      for (int column = 0; column < columns; ++column)
      {
         matrix[row+static_cast<std::size_t>(column)*rows] =
            static_cast<double>(entry(sample, fit.support[column])/matrix_scale);
      }
      ++row;
   }
   std::vector<double> singular(std::min(rows, columns)), superb(singular.size());
   std::vector<double> right(static_cast<std::size_t>(columns)*columns);
   double unused = 0.0;
   const auto status = LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'N', 'A', rows, columns,
      matrix.data(), rows, singular.data(), &unused, 1, right.data(), columns, superb.data());
   if (status != 0) { throw std::runtime_error("General AAA: LAPACK SVD failed."); }
   bool usable = true;
   for (int column = 0; column < columns; ++column)
   {
      const double weight = right[columns-1+static_cast<std::size_t>(column)*columns];
      fit.support[column].weight = weight;
      usable = usable && std::isfinite(weight) && weight != 0.0;
   }
   return usable;
}

}

double AAAFunctionApproximation::Evaluate(double argument) const
{
   if (!std::isfinite(argument)) { throw std::invalid_argument("General AAA: argument must be finite."); }
   if (support.empty()) { throw std::logic_error("General AAA: cannot evaluate an empty approximation."); }
   for (const auto &entry : support)
   {
      if (!std::isfinite(entry.node) || !std::isfinite(entry.value) ||
          !std::isfinite(entry.weight) || entry.weight == 0.0)
      {
         throw std::logic_error("General AAA: invalid barycentric coefficients.");
      }
   }
   const double value = BarycentricValue(support, argument);
   if (!std::isfinite(value))
   {
      throw std::runtime_error("General AAA: denominator zero or evaluation exceeds floating-point range.");
   }
   return value;
}

AAAFunctionApproximation ComputeAAAFunctionApproximation(
   const std::function<double(double)> &function, double lower_bound, double upper_bound,
   const AAAFunctionOptions &options)
{
   ValidateInputs(function, lower_bound, upper_bound, options);
   auto samples = SampleFunction(function, lower_bound, upper_bound, options);
   AAAFunctionApproximation fit;
   fit.lower_bound = lower_bound;
   fit.upper_bound = upper_bound;
   long double value_scale = 0.0L;
   for (const auto &sample : samples)
   {
      value_scale = std::max(value_scale, std::abs(static_cast<long double>(sample.value)));
   }
   if (value_scale == 0.0L) { value_scale = 1.0L; }
   const long double argument_scale = std::max(std::abs(static_cast<long double>(lower_bound)),
                                             std::abs(static_cast<long double>(upper_bound)));
   CompensatedSum mean;
   int training_points = 0;
   for (const auto &sample : samples)
   {
      if (sample.training) { mean.Add(sample.value/value_scale); ++training_points; }
   }
   const double initial = static_cast<double>((mean.Value()/training_points)*value_scale);
   long double worst_error = -1.0L;
   std::size_t next = 0;
   for (std::size_t index = 0; index < samples.size(); ++index)
   {
      if (!samples[index].training) { continue; }
      const long double error = ScaledError(initial, samples[index].value, options);
      if (error > worst_error) { worst_error = error; next = index; }
   }
   for (int iteration = 0; iteration < options.max_support_points; ++iteration)
   {
      auto &sample = samples[next];
      sample.training = true;
      sample.selected = true;
      fit.support.push_back({sample.node, sample.value, 1.0});
      const bool usable = FitWeights(fit, samples, options, argument_scale, value_scale);
      if (usable)
      {
         auto error = MeasureError(fit, samples, options, true);
         if (error.scaled <= 0.5L || iteration+1 == options.max_support_points)
         {
            error = MeasureError(fit, samples, options, false);
            if (error.scaled <= 1.0L)
            {
               fit.sampled_absolute_error = error.absolute > std::numeric_limits<double>::max() ?
                  std::numeric_limits<double>::infinity() : static_cast<double>(error.absolute);
               fit.sampled_scaled_error = static_cast<double>(error.scaled);
               fit.validation_points = static_cast<int>(samples.size());
               return fit;
            }
         }
         next = error.worst;
      }
      else
      {
         next = 0;
         while (next < samples.size() && (!samples[next].training || samples[next].selected)) { ++next; }
      }
      if (next == samples.size() || samples[next].selected) { break; }
   }
   throw std::runtime_error("General AAA: sampled tolerances not met within max_support_points.");
}

}

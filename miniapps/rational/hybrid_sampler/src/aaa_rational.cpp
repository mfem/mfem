#include "aaa_rational.hpp"
#include <lapacke.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace hybrid
{
namespace
{

static_assert(sizeof(lapack_int) == 4, "AAA requires LP64 LAPACKE/LAPACK.");

void ValidatePowerInputs(double beta, double lower_bound, double upper_bound,
                         double tolerance, int max_shifts)
{
   if (!std::isfinite(beta) || beta <= 0.0 || beta > 1.0 ||
       !std::isfinite(lower_bound) || lower_bound <= 0.0 ||
       !std::isfinite(upper_bound) || upper_bound < lower_bound ||
       !std::isfinite(tolerance) || tolerance <= 0.0 || tolerance >= 1.0 || max_shifts <= 0)
   {
      throw std::invalid_argument(
         "AAA: require 0 < beta <= 1, 0 < lower_bound <= upper_bound, "
         "0 < tolerance < 1, finite inputs, and max_shifts > 0.");
   }
}

struct Barycentric
{
   std::vector<double> nodes, values, weights;

   long double Evaluate(long double value) const
   {
      long double distance = std::numeric_limits<long double>::infinity();
      for (std::size_t index = 0; index < nodes.size(); ++index)
      {
         if (value == nodes[index]) { return values[index]; }
         distance = std::min(distance, std::abs(value-nodes[index]));
      }
      long double numerator = 0.0L, denominator = 0.0L;
      for (std::size_t index = 0; index < nodes.size(); ++index)
      {
         const long double basis = weights[index]*(distance/(value-nodes[index]));
         numerator += basis*values[index];
         denominator += basis;
      }
      return numerator/denominator;
   }
};

double PositiveDouble(long double value, const char *quantity)
{
   const double result = static_cast<double>(value);
   if (!std::isfinite(result) || result <= 0.0)
   {
      throw std::runtime_error(std::string("AAA: ")+quantity+" is nonpositive or exceeds floating-point range.");
   }
   return result;
}

void FitWeights(Barycentric &fit, const std::vector<double> &points,
                const std::vector<double> &values, const std::vector<bool> &selected)
{
   const int columns = static_cast<int>(fit.nodes.size());
   if (columns == 1) { fit.weights.assign(1, 1.0); return; }
   const int rows = static_cast<int>(points.size())-columns;
   std::vector<double> matrix(static_cast<std::size_t>(rows)*columns);
   long double scale = 0.0L;
   for (std::size_t sample = 0; sample < points.size(); ++sample)
   {
      if (selected[sample]) { continue; }
      for (int column = 0; column < columns; ++column)
      {
         const long double entry =
            (1.0L-static_cast<long double>(fit.values[column])/values[sample]) /
            (static_cast<long double>(points[sample])-fit.nodes[column]);
         scale = std::max(scale, std::abs(entry));
      }
   }
   if (!std::isfinite(scale) || scale <= 0.0L)
   {
      throw std::runtime_error("AAA: degenerate relative Loewner matrix.");
   }
   int row = 0;
   for (std::size_t sample = 0; sample < points.size(); ++sample)
   {
      if (selected[sample]) { continue; }
      for (int column = 0; column < columns; ++column)
      {
         matrix[row+static_cast<std::size_t>(column)*rows] = static_cast<double>(
            ((1.0L-static_cast<long double>(fit.values[column])/values[sample]) /
             (static_cast<long double>(points[sample])-fit.nodes[column]))/scale);
      }
      ++row;
   }
   std::vector<double> singular(columns), right(static_cast<std::size_t>(columns)*columns);
   std::vector<double> superb(columns);
   double unused = 0.0;
   const auto status = LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'N', 'A', rows, columns,
      matrix.data(), rows, singular.data(), &unused, 1, right.data(), columns, superb.data());
   if (status != 0) { throw std::runtime_error("AAA: LAPACK SVD failed."); }
   fit.weights.resize(columns);
   for (int column = 0; column < columns; ++column)
   {
      fit.weights[column] = right[columns-1+static_cast<std::size_t>(column)*columns];
   }
}

std::vector<long double> Poles(const Barycentric &fit)
{
   const int order = static_cast<int>(fit.nodes.size())+1;
   std::vector<double> pencil(static_cast<std::size_t>(order)*order, 0.0);
   std::vector<double> metric(pencil.size(), 0.0);
   for (int index = 1; index < order; ++index)
   {
      pencil[static_cast<std::size_t>(index)*order] = fit.weights[index-1];
      pencil[index] = 1.0;
      pencil[index+static_cast<std::size_t>(index)*order] = fit.nodes[index-1];
      metric[index+static_cast<std::size_t>(index)*order] = 1.0;
   }
   std::vector<double> real(order), imaginary(order), denominator(order);
   double unused_left = 0.0, unused_right = 0.0;
   const auto status = LAPACKE_dggev(LAPACK_COL_MAJOR, 'N', 'N', order,
      pencil.data(), order, metric.data(), order, real.data(), imaginary.data(),
      denominator.data(), &unused_left, 1, &unused_right, 1);
   if (status != 0) { throw std::runtime_error("AAA: LAPACK pole extraction failed."); }
   std::vector<long double> poles;
   for (int index = 0; index < order; ++index)
   {
      if (!std::isfinite(real[index]) || !std::isfinite(imaginary[index]) ||
          !std::isfinite(denominator[index]))
      {
         throw std::runtime_error("AAA: nonfinite generalized eigenvalue.");
      }
      if (denominator[index] == 0.0 && real[index] != 0.0 && imaginary[index] == 0.0) { continue; }
      long double pole = static_cast<long double>(real[index])/denominator[index];
      if (imaginary[index] != 0.0 || !std::isfinite(pole) || pole >= 0.0)
      {
         throw std::runtime_error("AAA: fit has a nonnegative, complex, or unresolved pole.");
      }
      for (int iteration = 0; iteration < 12; ++iteration)
      {
         long double value = 0.0L, derivative = 0.0L;
         for (std::size_t support = 0; support < fit.nodes.size(); ++support)
         {
            const long double difference = pole-fit.nodes[support];
            const long double quotient = fit.weights[support]/difference;
            value += quotient;
            derivative -= quotient/difference;
         }
         const long double correction = value/derivative;
         const long double refined = pole-correction;
         if (!std::isfinite(refined) || refined >= 0.0L)
         {
            throw std::runtime_error("AAA: pole refinement left the negative real axis.");
         }
         pole = refined;
         if (std::abs(correction) <= 32*std::numeric_limits<long double>::epsilon()*std::abs(pole)) { break; }
      }
      poles.push_back(pole);
   }
   if (poles.size()+1 != fit.nodes.size())
   {
      throw std::runtime_error("AAA: fit has an unexpected number of finite poles.");
   }
   return poles;
}

AAARationalApproximation PartialFractions(const Barycentric &fit, double beta, double scale)
{
   AAARationalApproximation result;
   result.support_points = static_cast<int>(fit.nodes.size());
   const long double weight_scale = std::pow(static_cast<long double>(scale), 1.0L-beta);
   result.terms.push_back({0.0, PositiveDouble(weight_scale*fit.Evaluate(0.0L), "zero-pole residue")});
   for (long double pole : Poles(fit))
   {
      long double numerator = 0.0L, derivative = 0.0L;
      for (std::size_t index = 0; index < fit.nodes.size(); ++index)
      {
         const long double difference = pole-fit.nodes[index];
         const long double quotient = fit.weights[index]/difference;
         numerator += quotient*fit.values[index];
         derivative -= quotient/difference;
      }
      const long double residue = numerator/(pole*derivative);
      result.terms.push_back({PositiveDouble(-static_cast<long double>(scale)*pole, "shift"),
                             PositiveDouble(weight_scale*residue, "residue")});
   }
   std::sort(result.terms.begin(), result.terms.end(),
      [](const AAARationalTerm &left, const AAARationalTerm &right) { return left.shift < right.shift; });
   for (std::size_t index = 1; index < result.terms.size(); ++index)
   {
      if (result.terms[index].shift <= result.terms[index-1].shift)
      {
         throw std::runtime_error("AAA: coincident partial-fraction poles.");
      }
   }
   return result;
}

AAARationalApproximation RefitResidues(const AAARationalApproximation &rule, const Barycentric &fit,
                                      double beta, double scale, const std::vector<double> &points)
{
   const int rows = static_cast<int>(points.size());
   const int columns = static_cast<int>(rule.terms.size());
   if (rows < columns) { throw std::runtime_error("AAA: insufficient samples for residue reconstruction."); }
   std::vector<double> matrix(static_cast<std::size_t>(rows)*columns), target(rows), singular(columns);
   std::vector<long double> powers(rows), column_scale(columns);
   for (int row = 0; row < rows; ++row)
   {
      powers[row] = std::pow(static_cast<long double>(points[row]), beta);
      target[row] = PositiveDouble(fit.Evaluate(points[row])/
         std::pow(static_cast<long double>(points[row]), 1.0L-beta), "residue reconstruction target");
   }
   for (int column = 0; column < columns; ++column)
   {
      const long double shift = static_cast<long double>(rule.terms[column].shift)/scale;
      for (int row = 0; row < rows; ++row)
      {
         column_scale[column] = std::max(column_scale[column], powers[row]/(points[row]+shift));
      }
      if (!std::isfinite(column_scale[column]) || column_scale[column] <= 0.0L)
      {
         throw std::runtime_error("AAA: residue reconstruction column exceeds floating-point range.");
      }
      for (int row = 0; row < rows; ++row)
      {
         matrix[row+static_cast<std::size_t>(column)*rows] =
            static_cast<double>((powers[row]/(points[row]+shift))/column_scale[column]);
      }
   }
   lapack_int rank = 0;
   const auto status = LAPACKE_dgelss(LAPACK_COL_MAJOR, rows, columns, 1, matrix.data(), rows,
      target.data(), rows, singular.data(), -1.0, &rank);
   if (status != 0 || rank != columns)
   {
      throw std::runtime_error("AAA: residue reconstruction SVD failed or is rank deficient.");
   }
   AAARationalApproximation refined;
   refined.terms = rule.terms;
   refined.support_points = rule.support_points;
   refined.added_training_points = rule.added_training_points;
   refined.residues_refitted = true;
   const long double weight_scale = std::pow(static_cast<long double>(scale), 1.0L-beta);
   for (int column = 0; column < columns; ++column)
   {
      refined.terms[column].weight = PositiveDouble(
         weight_scale*target[column]/column_scale[column], "reconstructed residue");
   }
   return refined;
}

long double RelativeError(long double approximation, long double reference)
{
   const long double error = std::abs(approximation/reference-1.0L);
   return std::isfinite(error) ? error : std::numeric_limits<long double>::infinity();
}

struct ValidationSample
{
   long double argument, error;
};

template <typename Check>
ValidationSample RefinePeak(const ValidationSample &left, const ValidationSample &center,
                            const ValidationSample &right, int iterations, const Check &check)
{
   long double lower = std::log(left.argument), upper = std::log(right.argument);
   const long double ratio = (std::sqrt(5.0L)-1.0L)/2.0L;
   long double lower_trial = upper-ratio*(upper-lower);
   long double upper_trial = lower+ratio*(upper-lower);
   ValidationSample best = center;
   auto evaluate = [&](long double logarithm)
   {
      const auto sample = check(std::max(left.argument, std::min(right.argument, std::exp(logarithm))));
      if (sample.error > best.error) { best = sample; }
      return sample;
   };
   if (!(lower < lower_trial && lower_trial < upper_trial && upper_trial < upper)) { return best; }
   auto lower_sample = evaluate(lower_trial);
   auto upper_sample = evaluate(upper_trial);
   for (int iteration = 0; iteration < iterations; ++iteration)
   {
      if (lower_sample.error < upper_sample.error)
      {
         lower = lower_trial;
         lower_trial = upper_trial;
         lower_sample = upper_sample;
         upper_trial = lower+ratio*(upper-lower);
         if (!(lower_trial < upper_trial && upper_trial < upper)) { break; }
         upper_sample = evaluate(upper_trial);
      }
      else
      {
         upper = upper_trial;
         upper_trial = lower_trial;
         upper_sample = lower_sample;
         lower_trial = upper-ratio*(upper-lower);
         if (!(lower < lower_trial && lower_trial < upper_trial)) { break; }
         lower_sample = evaluate(lower_trial);
      }
   }
   return best;
}

std::vector<double> Validate(AAARationalApproximation &rule, const Barycentric &fit, double beta,
                             double lower, double upper, double scale, const AAAOptions &options,
                             const std::vector<double> &training_points)
{
   const long double log_lower = std::log(static_cast<long double>(lower));
   const long double log_span = std::log(static_cast<long double>(upper))-log_lower;
   ValidationSample worst = {lower, -1.0L};
   auto check = [&](long double value)
   {
      const long double normalized = value/scale;
      const long double reference = std::pow(value, -static_cast<long double>(beta));
      const long double barycentric = std::pow(static_cast<long double>(scale), 1.0L-beta)*
                                     fit.Evaluate(normalized)/value;
      long double partial = 0.0L;
      for (const auto &term : rule.terms) { partial += term.weight/(value+term.shift); }
      const long double partial_error = RelativeError(partial, reference);
      const long double barycentric_error = RelativeError(barycentric, reference);
      const long double difference = std::abs((partial-barycentric)/reference);
      const long double representation_error = std::isfinite(difference) ? difference :
         std::numeric_limits<long double>::infinity();
      rule.sampled_relative_error = std::max(rule.sampled_relative_error, static_cast<double>(partial_error));
      rule.sampled_barycentric_relative_error = std::max(
         rule.sampled_barycentric_relative_error, static_cast<double>(barycentric_error));
      rule.sampled_representation_error = std::max(rule.sampled_representation_error,
         static_cast<double>(representation_error));
      ++rule.validation_points;
      const long double error = options.adaptive_refinement ?
         std::max({partial_error, barycentric_error, 2.0L*representation_error}) :
         std::max(partial_error, barycentric_error);
      const ValidationSample sample = {value, error};
      if (error > worst.error) { worst = sample; }
      return sample;
   };
   const auto left_endpoint = check(lower);
   const auto right_endpoint = check(upper);
   for (double point : training_points) { check(static_cast<long double>(scale)*point); }
   std::vector<ValidationSample> finest;
   if (options.adaptive_refinement) { finest.push_back(left_endpoint); }
   int count = options.validation_samples;
   for (int refinement = 0; refinement <= options.validation_refinements; ++refinement)
   {
      for (int sample = 0; sample < count; ++sample)
      {
         const auto checked = check(std::exp(log_lower+(sample+0.5L)/count*log_span));
         if (options.adaptive_refinement && refinement == options.validation_refinements)
         {
            finest.push_back(checked);
         }
      }
      if (refinement < options.validation_refinements) { count *= 2; }
   }
   if (!options.adaptive_refinement) { return {static_cast<double>(worst.argument/scale)}; }
   finest.push_back(right_endpoint);
   std::vector<std::size_t> peaks;
   for (std::size_t index = 1; index+1 < finest.size(); ++index)
   {
      if (finest[index].error >= finest[index-1].error && finest[index].error >= finest[index+1].error &&
          (finest[index].error > finest[index-1].error || finest[index].error > finest[index+1].error))
      {
         peaks.push_back(index);
      }
   }
   std::sort(peaks.begin(), peaks.end(), [&](std::size_t left, std::size_t right)
   {
      if (finest[left].error != finest[right].error) { return finest[left].error > finest[right].error; }
      return left < right;
   });
   if (peaks.size() > static_cast<std::size_t>(options.adaptive_max_peaks))
   {
      peaks.resize(options.adaptive_max_peaks);
   }
   std::vector<ValidationSample> candidates;
   const int grid_checks = rule.validation_points;
   for (std::size_t peak : peaks)
   {
      candidates.push_back(RefinePeak(finest[peak-1], finest[peak], finest[peak+1],
                                      options.adaptive_search_iterations, check));
   }
   rule.adaptive_validation_points = rule.validation_points-grid_checks;
   std::sort(candidates.begin(), candidates.end(), [](const ValidationSample &left, const ValidationSample &right)
   {
      if (left.error != right.error) { return left.error > right.error; }
      return left.argument < right.argument;
   });
   std::vector<double> additions;
   auto add_candidate = [&](const ValidationSample &candidate)
   {
      if (candidate.error <= options.tolerance ||
          additions.size() == static_cast<std::size_t>(options.adaptive_max_peaks)) { return; }
      const double point = static_cast<double>(candidate.argument/scale);
      if (std::find(training_points.begin(), training_points.end(), point) == training_points.end() &&
          std::find(additions.begin(), additions.end(), point) == additions.end())
      {
         additions.push_back(point);
      }
   };
   add_candidate(worst);
   for (const auto &candidate : candidates) { add_candidate(candidate); }
   return additions;
}

}

AAARationalApproximation ComputeAAARationalApproximation(
   double beta, double lower_bound, double upper_bound, const AAAOptions &options)
{
   ValidatePowerInputs(beta, lower_bound, upper_bound, options.tolerance, options.max_shifts);
   if (options.sample_count < 3 ||
       options.max_shifts > (options.sample_count-1)/2 || options.validation_samples < 2 ||
       options.validation_refinements < 0 || options.validation_refinements > 8 ||
       options.adaptive_max_peaks <= 0 || options.adaptive_search_iterations < 1 ||
       options.adaptive_search_iterations > 64)
   {
      throw std::invalid_argument("AAA: invalid exponent, interval, tolerance, shift limit, or sampling options.");
   }
   const long long addition_budget = static_cast<long long>(options.max_shifts)*
      (options.adaptive_refinement ? options.adaptive_max_peaks : 1);
   const long long search_budget = options.adaptive_refinement ?
      static_cast<long long>(options.adaptive_max_peaks)*(options.adaptive_search_iterations+2) : 0;
   if (options.sample_count+addition_budget+2+search_budget+
       ((1LL << (options.validation_refinements+1))-1)*options.validation_samples >
       std::numeric_limits<int>::max())
   {
      throw std::invalid_argument("AAA: validation and refinement budget exceeds the supported integer range.");
   }
   if (beta == 1.0)
   {
      AAARationalApproximation result;
      result.terms.push_back({});
      result.relative_error_bound_available = true;
      result.relative_error_bound = 0.0;
      return result;
   }
   if (lower_bound == upper_bound)
   {
      AAARationalApproximation result;
      result.terms.push_back({0.0, PositiveDouble(
         std::pow(static_cast<long double>(lower_bound), 1.0L-beta), "singleton coefficient")});
      result.sampled_relative_error = static_cast<double>(RelativeError(
         static_cast<long double>(result.terms[0].weight)/lower_bound,
         std::pow(static_cast<long double>(lower_bound), -static_cast<long double>(beta))));
      result.validation_points = 1;
      if (result.sampled_relative_error > options.tolerance)
      {
         throw std::runtime_error("AAA: singleton coefficient cannot meet tolerance in double precision.");
      }
      return result;
   }
   const long double log_lower = std::log(static_cast<long double>(lower_bound));
   const long double log_upper = std::log(static_cast<long double>(upper_bound));
   const double scale = PositiveDouble(std::exp(0.5L*(log_lower+log_upper)), "interval scale");
   const double lower = PositiveDouble(static_cast<long double>(lower_bound)/scale, "scaled lower endpoint");
   const double upper = PositiveDouble(static_cast<long double>(upper_bound)/scale, "scaled upper endpoint");
   std::vector<double> points, values;
   for (int sample = 0; sample < options.sample_count; ++sample)
   {
      const double point = sample == 0 ? lower : sample == options.sample_count-1 ? upper :
         static_cast<double>(std::exp(std::log(static_cast<long double>(lower))+
            static_cast<long double>(sample)/(options.sample_count-1)*
            (std::log(static_cast<long double>(upper))-std::log(static_cast<long double>(lower)))));
      if (!points.empty() && point <= points.back()) { continue; }
      points.push_back(point);
      values.push_back(PositiveDouble(std::pow(static_cast<long double>(point), 1.0L-beta), "sample value"));
   }
   std::vector<bool> selected(points.size(), false);
   Barycentric fit;
   int added_training_points = 0;
   std::string last_failure = "relative tolerance not reached";
   while (static_cast<int>(fit.nodes.size()) < options.max_shifts &&
          (fit.nodes.empty() || 2*(fit.nodes.size()+1) < points.size()))
   {
      long double worst_error = -1.0L;
      std::size_t worst_index = 0;
      for (std::size_t sample = 0; sample < points.size(); ++sample)
      {
         if (selected[sample]) { continue; }
         const long double approximation = fit.nodes.empty() ? values.back() : fit.Evaluate(points[sample]);
         const long double error = RelativeError(approximation, values[sample]);
         if (error > worst_error) { worst_error = error; worst_index = sample; }
      }
      fit.nodes.push_back(points[worst_index]);
      fit.values.push_back(values[worst_index]);
      selected[worst_index] = true;
      FitWeights(fit, points, values, selected);
      worst_error = 0.0L;
      for (std::size_t sample = 0; sample < points.size(); ++sample)
      {
         worst_error = std::max(worst_error, RelativeError(fit.Evaluate(points[sample]), values[sample]));
      }
      if (worst_error > options.tolerance*0.5) { continue; }
      try
      {
         auto result = PartialFractions(fit, beta, scale);
         result.added_training_points = added_training_points;
         auto refinement_points = Validate(result, fit, beta, lower_bound, upper_bound, scale, options, points);
         if (result.sampled_barycentric_relative_error <= options.tolerance &&
             result.sampled_representation_error > options.tolerance*0.5)
         {
            auto refined = RefitResidues(result, fit, beta, scale, points);
            refinement_points = Validate(refined, fit, beta, lower_bound, upper_bound, scale, options, points);
            result = std::move(refined);
         }
         if (result.sampled_relative_error <= options.tolerance &&
             result.sampled_barycentric_relative_error <= options.tolerance &&
             result.sampled_representation_error <= options.tolerance*0.5)
         {
            return result;
         }
         last_failure = "partial-fraction conversion or independent validation exceeds tolerance";
         for (double point : refinement_points)
         {
            if (std::find(points.begin(), points.end(), point) != points.end()) { continue; }
            const double value = PositiveDouble(std::pow(static_cast<long double>(point), 1.0L-beta), "refined sample");
            points.push_back(point);
            values.push_back(value);
            selected.push_back(false);
            ++added_training_points;
         }
      }
      catch (const std::runtime_error &failure) { last_failure = failure.what(); }
   }
   throw std::runtime_error("AAA: no admissible approximation within max_shifts/sampling limits: "+last_failure);
}

AAAQuadrature ComputeAAAQuadrature(double beta, double lower_bound, double upper_bound,
                                  double tolerance, int max_shifts)
{
   ValidatePowerInputs(beta, lower_bound, upper_bound, tolerance, max_shifts);
   AAAOptions options;
   options.tolerance = tolerance;
   options.max_shifts = beta == 1.0 || lower_bound == upper_bound ? 1 : max_shifts;
   const long long sample_count = std::max(static_cast<long long>(options.sample_count),
                                          2LL*options.max_shifts+1);
   const long long validation_count =
      ((1LL << (options.validation_refinements+1))-1)*options.validation_samples;
   if (sample_count+options.max_shifts+2+validation_count > std::numeric_limits<int>::max())
   {
      throw std::runtime_error("AAA: automatic sampling budget exceeds the supported integer range.");
   }
   options.sample_count = static_cast<int>(sample_count);
   auto approximation = ComputeAAARationalApproximation(beta, lower_bound, upper_bound, options);
   AAAQuadrature quadrature;
   quadrature.terms = std::move(approximation.terms);
   quadrature.relative_error_bound = approximation.relative_error_bound;
   quadrature.relative_error_bound_available = approximation.relative_error_bound_available;
   quadrature.sampled_relative_error = approximation.sampled_relative_error;
   return quadrature;
}

}

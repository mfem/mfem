#include "poisson_pilot.hpp"
#include "common/point_set.hpp"
#include "common/collocation.hpp"
#include "common/local_rbf.hpp"
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
#include <algorithm>
#include <array>
#include <cmath>

namespace mfem
{
namespace meshfree
{
namespace
{

struct Errors
{
   real_t rms, maximum;
};

struct SupportStats
{
   int grown = 0;
   real_t radius = 0, scaled_weight_norm = 0;
   real_t polynomial_condition = 0, augmented_condition = 0;

   void operator()(const PointBasisWeights &row,
                   const std::vector<LocalRBFAttempt> &attempts)
   {
      if (!row.Accepted()) { return; }
      const auto &last = attempts.back();
      grown += attempts.size() > 1;
      radius = std::max(radius, last.scale);
      scaled_weight_norm = std::max(scaled_weight_norm, last.scaled_weight_norm);
      polynomial_condition = std::max(polynomial_condition, last.polynomial.condition);
      augmented_condition = std::max(augmented_condition, last.augmented.condition);
   }
};

Errors Measure(const Vector &difference)
{
   if (difference.CheckFinite()) { return {infinity(), infinity()}; }
   return {difference.Norml2()/std::sqrt(difference.Size()),
           difference.Normlinf()};
}

bool Solve(const SparseMatrix &matrix, const Vector &rhs, real_t tolerance,
           Vector &solution, std::ostream &out)
{
   DSmoother scaling(DSmoother::L1_JACOBI);
   GMRESSolver solver;
   solver.SetPreconditioner(scaling);
   solver.SetOperator(matrix);
   solver.SetKDim(50);
   solver.SetRelTol(tolerance);
   solver.SetAbsTol(0);
   solver.SetMaxIter(2000);
   solver.SetPrintLevel(-1);
   solver.iterative_mode = false;
   solver.Mult(rhs, solution);
   Vector residual(rhs.Size());
   matrix.Mult(solution, residual);
   residual -= rhs;
   const real_t relative = residual.Norml2()/rhs.Norml2();
   out << " tol=" << tolerance << " iterations=" << solver.GetNumIterations()
       << " true_residual=" << relative;
   return solver.GetConverged() && !solution.CheckFinite() &&
          !residual.CheckFinite() && relative <= 1e-10;
}

real_t SquaredDistance(const real_t *left, const real_t *right, int dimension)
{
   real_t squared = 0;
   for (int axis = 0; axis < dimension; ++axis)
   {
      const real_t delta = left[axis]-right[axis];
      squared += delta*delta;
   }
   return squared;
}

void ReportGeometry(const PointSet &points, std::ostream &out)
{
   const int dim = points.Dimension();
   const auto coords = points.Coordinates();
   real_t separation_squared = infinity(), fill_squared = 0;
   for (int point = 1; point < points.Size(); ++point)
   {
      for (int other = 0; other < point; ++other)
      {
         const real_t squared = SquaredDistance(coords+dim*point,
                                                coords+dim*other, dim);
         separation_squared = std::min(separation_squared, squared);
      }
   }
   for (int sample = 1; sample <= 4096; ++sample)
   {
      std::array<real_t, 3> probe{}, origin{};
      constexpr int bases[] = {2, 3, 5};
      for (int axis = 0; axis < dim; ++axis)
      {
         const int base = bases[axis];
         real_t digit = 2.0/base;
         probe[axis] = -1;
         for (int code = sample; code > 0; code /= base, digit /= base)
         {
            probe[axis] += digit*(code%base);
         }
      }
      if (SquaredDistance(probe.data(), origin.data(), dim) > 1) { continue; }
      real_t nearest = infinity();
      for (int point = 0; point < points.Size(); ++point)
      {
         nearest = std::min(nearest, SquaredDistance(probe.data(),
                                                     coords+dim*point, dim));
      }
      fill_squared = std::max(fill_squared, nearest);
   }
   out << " min_separation=" << std::sqrt(separation_squared)
       << " sampled_fill=" << std::sqrt(fill_squared);
}

bool RunLevel(int dim, int inverse_spacing, std::optional<std::uint64_t> seed,
              Errors &errors, std::ostream &out)
{
   const auto points = GenerateUnitBallCloud(1, dim, inverse_spacing, seed);
   SupportStats stats;
   const PointSpace trial(points, std::make_shared<LocalRBFApproximation>(
                             1.0/inverse_spacing, std::ref(stats)));
   Array<int> interior, free_dofs;
   Vector exact(trial.NumDofs()), field(trial.NumDofs());
   const auto coordinates = points->Coordinates();
   for (int point = 0; point < points->Size(); ++point)
   {
      const int dof = trial.GetCoefficientIndex(point);
      const auto site = coordinates+dim*point;
      exact[dof] = std::exp(site[0]+site[1]/2+(dim == 3 ? site[2]/3 : 0));
      if (points->Attributes()[point] == CloudInterior)
      {
         interior.Append(point);
         free_dofs.Append(dof);
         field[dof] = 0;
      }
      else { field[dof] = exact[dof]; }
   }
   const int size = interior.Size();
   out << dim << "D h=1/" << inverse_spacing;
   if (seed) { out << " seed=" << *seed; }
   else { out << " regular"; }
   out << " interior=" << size << " boundary=" << points->Size()-size;
   auto matrices = AssembleCollocationMatrices(
                      trial, *points, interior,
                      {StencilFunctional::Laplacian()}, out);
   if (matrices.empty()) { return false; }
   SparseMatrix &rows = *matrices.front();
   rows *= -1;
   const real_t coefficient = dim == 2 ? 1.25 : 1.25+1.0/9;
   Vector reference(size), rhs(size), defect(size);
   for (int row = 0; row < size; ++row)
   {
      reference[row] = exact[free_dofs[row]];
      rhs[row] = -coefficient*reference[row];
   }
   rows.Mult(exact, defect);
   defect -= rhs;
   const Errors defect_norms = Measure(defect);
   const auto defects = defect.HostRead();
   real_t adjacent_defect = 0;
   const auto offsets = rows.HostReadI(), columns = rows.HostReadJ();
   Array<int> boundary(trial.NumDofs());
   boundary = 1;
   for (int dof : free_dofs) { boundary[dof] = 0; }
   for (int row = 0; row < size; ++row)
   {
      for (int entry = offsets[row]; entry < offsets[row+1]; ++entry)
      {
         if (boundary[columns[entry]])
         {
            adjacent_defect = std::max(adjacent_defect, std::abs(defects[row]));
            break;
         }
      }
   }
   auto matrix = ReduceDirichletSystem(rows, free_dofs, field, rhs);
   Vector solution(size), tight(size);
   bool passed = Solve(*matrix, rhs, 1e-12, solution, out);
   passed &= Solve(*matrix, rhs, 1e-14, tight, out);
   const auto solved = solution.HostRead();
   for (int row = 0; row < size; ++row)
   {
      field[free_dofs[row]] = solved[row];
   }
   real_t boundary_error = 0;
   for (int dof = 0; dof < field.Size(); ++dof)
   {
      if (boundary[dof])
      {
         const real_t error = std::abs(field[dof]-exact[dof]);
         boundary_error = std::max(boundary_error, error);
      }
   }
   tight -= solution;
   const Errors change = Measure(tight);
   if (inverse_spacing == 4)
   {
      DenseMatrix dense;
      matrix->ToDenseMatrix(dense);
      Array<int> pivots(size);
      LUFactors factors(dense.Data(), pivots.GetData());
      if (!factors.Factor(size)) { out << " dense LU failed\n"; return false; }
      Vector direct(rhs);
      factors.Solve(size, 1, direct.HostReadWrite());
      direct -= solution;
      const Errors agreement = Measure(direct);
      out << " dense_difference=" << agreement.maximum;
      passed &= agreement.maximum < 1e-9;
   }
   solution -= reference;
   errors = Measure(solution);
   out << " rms=" << errors.rms << " max=" << errors.maximum
       << " boundary_error=" << boundary_error
       << " defect_rms=" << defect_norms.rms
       << " defect_max=" << defect_norms.maximum
       << " adjacent_defect_max=" << adjacent_defect
       << " tighter_delta_rms=" << change.rms
       << " tighter_delta_max=" << change.maximum
       << " grown=" << stats.grown << " max_radius=" << stats.radius
       << " max_scaled_weight_l1=" << stats.scaled_weight_norm
       << " max_cond_P=" << stats.polynomial_condition
       << " max_cond_K=" << stats.augmented_condition;
   ReportGeometry(*points, out);
   out << '\n';
   return passed && !field.CheckFinite() && boundary_error == 0 &&
          std::isfinite(defect_norms.maximum) &&
          std::isfinite(errors.maximum) &&
          change.rms < 0.01*errors.rms && change.maximum < 0.01*errors.maximum;
}

constexpr std::array<int, 4> levels{4, 6, 8, 12};

real_t FittedRate(const std::array<Errors, 4> &errors, real_t Errors::*norm)
{
   real_t sum_h = 0, sum_error = 0, sum_hh = 0, sum_he = 0;
   for (int level = 1; level <= 3; ++level)
   {
      const real_t log_h = -std::log(levels[level]);
      const real_t log_error = std::log(errors[level].*norm);
      sum_h += log_h;
      sum_error += log_error;
      sum_hh += log_h*log_h;
      sum_he += log_h*log_error;
   }
   return (3*sum_he-sum_h*sum_error)/(3*sum_hh-sum_h*sum_h);
}

}

int RunPoissonPilot(std::ostream &out)
{
   bool passed = true;
   const std::optional<std::uint64_t> seeds[] = {std::nullopt, 17};
   for (int dim : {2, 3})
   {
      for (const auto seed : seeds)
      {
         std::array<Errors, 4> errors{};
         for (int level = 0; level < int(levels.size()); ++level)
         {
            if (!RunLevel(dim, levels[level], seed, errors[level], out))
            { out << "Poisson pilot level failed.\n"; return 1; }
            if (level > 0)
            {
               passed &= errors[level].rms < errors[level-1].rms &&
                         errors[level].maximum < errors[level-1].maximum;
            }
         }
         const real_t rms = FittedRate(errors, &Errors::rms);
         const real_t maximum = FittedRate(errors, &Errors::maximum);
         out << dim << (seed ? "D seed=17" : "D regular")
             << " fitted RMS rate=" << rms << " max rate=" << maximum << '\n';
         passed &= rms >= 1.5 && maximum >= 1.5;
      }
   }
   out << (passed ? "Met" : "Missed")
       << " Poisson pilot targets (seed 41 not used).\n";
   return passed ? 0 : 1;
}

}
}
#endif

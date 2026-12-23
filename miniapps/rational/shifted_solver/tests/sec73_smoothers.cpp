#include "sec73_smoothers.hpp"
#include "sec73_pcg.hpp"
#include "../src/sec73_level_scaling.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{

using hybrid::detail::Sec73LevelScaling;
using hybrid::Sec73Smoother;

constexpr struct { Sec73Smoother kind; const char *name; int polynomial_degree; } candidates[] =
{
   {Sec73Smoother::L1Jacobi, "l1-Jacobi", 0},
   {Sec73Smoother::DampedJacobi, "damped Jacobi", 0},
   {Sec73Smoother::First, "first-kind Chebyshev(2)", 2},
   {Sec73Smoother::Fourth, "fourth-kind Chebyshev(2)", 2},
   {Sec73Smoother::OptimizedFourth, "optimized fourth-kind Chebyshev(2)", 2},
   {Sec73Smoother::Fourth, "fourth-kind Chebyshev(4)", 4},
   {Sec73Smoother::OptimizedFourth, "optimized fourth-kind Chebyshev(4)", 4}
};

class CountedOperator : public mfem::Operator
{
   const mfem::Operator &op;

public:
   mutable int applications = 0;
   explicit CountedOperator(const mfem::Operator &op_)
      : mfem::Operator(op_.Height(), op_.Width()), op(op_) { }

   void Mult(const mfem::Vector &input, mfem::Vector &output) const override
   {
      ++applications;
      op.Mult(input, output);
   }
};

template <typename Apply>
mfem::DenseMatrix TrueColumns(const mfem::ParFiniteElementSpace &space, Apply apply)
{
   const int size = static_cast<int>(space.GlobalTrueVSize());
   const int first = static_cast<int>(space.GetMyTDofOffset());
   const int local_size = space.GetTrueVSize();
   mfem::Vector basis(local_size), output(local_size);
   mfem::DenseMatrix columns(size);
   columns = 0.0;
   for (int column = 0; column < size; ++column)
   {
      basis = 0.0;
      if (column >= first && column < first + local_size) { basis(column - first) = 1.0; }
      apply(basis, output);
      std::copy_n(output.HostRead(), local_size, columns.GetColumn(column) + first);
   }
   MPI_Allreduce(MPI_IN_PLACE, columns.Data(), columns.TotalSize(), MPI_DOUBLE, MPI_SUM,
                 space.GetComm());
   return columns;
}

void CheckRowBound(const mfem::ParFiniteElementSpace &space, const mfem::DenseMatrix &matrix,
                   const Sec73LevelScaling &scaling)
{
   const int first = static_cast<int>(space.GetMyTDofOffset());
   const auto *diagonal = scaling.diagonal.HostRead();
   const auto *majorants = scaling.row_majorants.HostRead();
   double expected_bound = 0.0;
   int valid = matrix.CheckFinite() == 0;
   for (int row = 0; row < space.GetTrueVSize(); ++row)
   {
      long double row_sum = 0.0L;
      for (int column = 0; column < matrix.Width(); ++column)
      {
         row_sum += std::abs(matrix(first + row, column));
      }
      valid &= diagonal[row] > 0.0 &&
               std::abs(diagonal[row] - matrix(first + row, first + row)) <= 1e-12 * diagonal[row] &&
               majorants[row] >= row_sum && scaling.upper_bound >= row_sum / diagonal[row];
      expected_bound = std::max(expected_bound, majorants[row] / diagonal[row]);
   }
   MPI_Allreduce(MPI_IN_PLACE, &expected_bound, 1, MPI_DOUBLE, MPI_MAX, space.GetComm());
   valid &= std::isfinite(scaling.upper_bound) && scaling.upper_bound >= expected_bound &&
            scaling.upper_bound <= (1.0 + 8.0 * std::numeric_limits<double>::epsilon()) * expected_bound;
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, space.GetComm());
   if (!valid) { throw std::runtime_error("Incorrect PA diagonal, row majorant or level spectral bound."); }
}

void CheckEnergy(const char *name, mfem::Solver &smoother, CountedOperator &op,
                 int applications_per_pass, const mfem::ParFiniteElementSpace &space,
                 const mfem::DenseMatrix &energy)
{
   mfem::Vector residual(op.Height()), correction(op.Height());
   smoother.iterative_mode = false;
   int valid = 1;
   const auto error = TrueColumns(space, [&](const mfem::Vector &basis, mfem::Vector &output)
   {
      const int before = op.applications;
      op.Mult(basis, residual);
      smoother.Mult(residual, correction);
      subtract(basis, correction, output);
      valid &= op.applications - before == applications_per_pass;
   });
   if (space.GetMyRank() == 0)
   {
      mfem::DenseMatrix weighted(energy.Height()), drop(energy);
      mfem::Mult(energy, error, weighted);
      drop *= 1.0 - 1e-12;
      mfem::AddMult_a_AtB(-1.0, error, weighted, drop);
      drop.Symmetrize();
      valid &= !drop.CheckFinite() && mfem::CholeskyFactors(drop.Data()).Factor(drop.Height());
   }
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, space.GetComm());
   if (!valid) { throw std::runtime_error(std::string(name) + ": failed energy or PA work check."); }
   if (space.GetMyRank() == 0)
   {
      std::cout << "  " << name << ": all-mode energy reduction; " << applications_per_pass
                << " PA application(s) including residual\n";
   }
}

void ReferenceAMGCycle(const hypre_ParAMGData *data, int level, int sweeps, int terminal_sweeps,
                       const mfem::Operator &galerkin, const mfem::Vector &rhs,
                       mfem::Vector &solution)
{
   mfem::HypreParMatrix matrix(hypre_ParAMGDataAArray(data)[level], false);
   mfem::Vector ones(rhs.Size()), row_sums(rhs.Size()), residual(rhs.Size());
   ones = 1.0;
   matrix.AbsMult(ones, row_sums);
   auto relax = [&](int passes)
   {
      for (int pass = 0; pass < passes; ++pass)
      {
         galerkin.Mult(solution, residual);
         subtract(rhs, residual, residual);
         residual /= row_sums;
         solution += residual;
      }
   };
   solution = 0.0;
   if (level == hypre_ParAMGDataNumLevels(data) - 1) { relax(terminal_sweeps); return; }
   relax(sweeps);
   galerkin.Mult(solution, residual);
   subtract(rhs, residual, residual);
   mfem::HypreParMatrix prolongation(hypre_ParAMGDataPArray(data)[level], false);
   mfem::Vector coarse_rhs(prolongation.Width()), coarse_solution(prolongation.Width());
   prolongation.MultTranspose(residual, coarse_rhs);
   mfem::RAPOperator coarse_operator(prolongation, galerkin, prolongation);
   ReferenceAMGCycle(data, level + 1, sweeps, terminal_sweeps, coarse_operator, coarse_rhs, coarse_solution);
   prolongation.Mult(coarse_solution, residual);
   solution += residual;
   relax(sweeps);
}

double CheckCycleAction(const mfem::ParFiniteElementSpace &space, hybrid::Sec73PMultigrid &cycle,
                        int sweeps, const CountedOperator &fine, int expected_applications)
{
   auto action = TrueColumns(space, [&](const mfem::Vector &basis, mfem::Vector &output)
   {
      output = 17.0;
      cycle.Mult(basis, output);
   });
   const double norm = action.FNorm();
   mfem::DenseMatrix skew(action, 't');
   skew -= action;
   const double asymmetry = skew.FNorm() / norm;
   if (action.CheckFinite() || !std::isfinite(norm) || !(asymmetry <= 1e-12))
   {
      throw std::runtime_error("V-cycle column matrix is not symmetric.");
   }

   mfem::Vector all_rhs(action.Width()), expected(action.Height());
   for (int row = 0; row < all_rhs.Size(); ++row) { all_rhs(row) = 0.25 + std::cos(1.7 * row); }
   action.Mult(all_rhs, expected);
   const int first = static_cast<int>(space.GetMyTDofOffset());
   mfem::Vector rhs(all_rhs.GetData() + first, space.GetTrueVSize());
   mfem::Vector local_expected(expected.GetData() + first, rhs.Size()), output(rhs.Size());
   output = -13.0;
   const int before = fine.applications;
   cycle.Mult(rhs, output);
   int work_ok = fine.applications - before == expected_applications;
   MPI_Allreduce(MPI_IN_PLACE, &work_ok, 1, MPI_INT, MPI_MIN, space.GetComm());
   if (!work_ok) { throw std::runtime_error("Incorrect fine PA work per V-cycle."); }
   output -= local_expected;
   const double error_squared = mfem::InnerProduct(space.GetComm(), output, output);
   if (!(std::sqrt(error_squared) <= 1e-12 * expected.Norml2()))
   {
      throw std::runtime_error("V-cycle failed superposition or retained its initial guess.");
   }

   const auto &amg = cycle.CoarseSolver();
   int iterations = 0;
   amg.GetNumIterations(iterations);
   int valid = iterations == 1 && !amg.iterative_mode;
   if (cycle.NumLevels() == 1)
   {
      const auto *data = reinterpret_cast<const hypre_ParAMGData *>(static_cast<HYPRE_Solver>(amg));
      mfem::HypreParMatrix base(hypre_ParAMGDataAArray(data)[0], false);
      auto discrepancy = [&](int terminal_sweeps)
      {
         auto reference = TrueColumns(space, [&](const mfem::Vector &basis, mfem::Vector &result)
         {
            ReferenceAMGCycle(data, 0, sweeps, terminal_sweeps, base, basis, result);
         });
         reference -= action;
         return reference.CheckFinite() ? std::numeric_limits<double>::infinity() : reference.FNorm() / norm;
      };
      const double relative_error = discrepancy(4), one_sweep_difference = discrepancy(1);
      if (space.GetMyRank() == 0)
      {
         const int levels = hypre_ParAMGDataNumLevels(data);
         std::cout << "Q1 BoomerAMG: levels=" << levels << ", terminal rows="
                   << hypre_ParCSRMatrixGlobalNumRows(hypre_ParAMGDataAArray(data)[levels - 1])
                   << ", down/up sweeps=" << sweeps << ", terminal=4 x type 18"
                   << ", iterative reference error=" << relative_error
                   << ", one-sweep control difference=" << one_sweep_difference << '\n';
      }
      valid &= relative_error <= 1e-12 && std::isfinite(one_sweep_difference) && one_sweep_difference > 1e-10;
   }
   if (space.GetMyRank() == 0)
   {
      action.Symmetrize();
      valid &= mfem::CholeskyFactors(action.Data()).Factor(action.Height());
   }
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, space.GetComm());
   if (!valid) { throw std::runtime_error("V-cycle is not positive definite or failed the BoomerAMG check."); }
   return asymmetry;
}

class ManufacturedField
{
   MPI_Comm comm;
   const mfem::Operator &mass;
   mfem::Vector exact, rhs;
   double mass_squared, rhs_squared;

public:
   ManufacturedField(mfem::ParFiniteElementSpace &space, const mfem::Operator &stiffness,
                     const mfem::Operator &mass_)
      : comm(space.GetComm()), mass(mass_), rhs(space.GetTrueVSize())
   {
      mfem::FunctionCoefficient profile([](const mfem::Vector &point)
      {
         return 1.0 + point(0) * point(2) + std::exp(point(1) - point(0) + 0.5 * point(2));
      });
      mfem::ParGridFunction field(&space);
      field.ProjectCoefficient(profile);
      field.GetTrueDofs(exact);
      mfem::Array<int> face_dofs;
      space.GetFaceDofs(space.GetParMesh()->GetSharedFace(0), face_dofs);
      mfem::Vector trace;
      field.GetSubVector(face_dofs, trace);
      int valid = trace.Size() > 1 && !trace.CheckFinite() && trace.Min() > 0.0 && trace.Max() > trace.Min();
      MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm);
      if (!valid) { throw std::runtime_error("Manufactured field must vary on the shared face."); }

      mfem::Vector weighted(exact.Size());
      mass.Mult(exact, weighted);
      mass_squared = mfem::InnerProduct(comm, exact, weighted);
      stiffness.Mult(exact, rhs);
      rhs.Add(4.0, weighted);
      rhs_squared = mfem::InnerProduct(comm, rhs, rhs);
      if (!(mass_squared > 0.0 && rhs_squared > 0.0 && std::isfinite(mass_squared) && std::isfinite(rhs_squared)))
      {
         throw std::runtime_error("Invalid manufactured field or reference RHS.");
      }
   }

   void Check(const mfem::Operator &fine, const hybrid::Sec73PMultigrid &cycle,
              double &worst_residual, double &worst_error) const
   {
      hybrid::Sec73PCG solver(comm, fine, cycle);
      mfem::Vector solution(exact.Size()), work(exact.Size());
      solution = -13.0;
      const auto result = solver.Solve(rhs, solution);
      fine.Mult(solution, work);
      work -= rhs;
      const double relative = std::sqrt(mfem::InnerProduct(comm, work, work) / rhs_squared);
      solution -= exact;
      mass.Mult(solution, work);
      const double error = std::sqrt(mfem::InnerProduct(comm, solution, work) / mass_squared);
      if (result.status != hybrid::Sec73PCGStatus::Converged || result.iterations < 1 ||
          result.iterations > 200 || !(relative <= 1e-8 && error <= 1e-6) ||
          !(std::abs(relative - result.relative_residual) <= 64 * std::numeric_limits<double>::epsilon() * relative))
      {
         mfem::err << "PCG status=" << static_cast<int>(result.status) << ", iterations=" << result.iterations
                   << ", reported residual=" << result.relative_residual << ", verified residual=" << relative
                   << ", relative mass error=" << error << '\n';
         throw std::runtime_error("Manufactured field recovery failed.");
      }
      worst_residual = std::max(worst_residual, relative);
      worst_error = std::max(worst_error, error);
   }
};

}

void CheckSec73Smoothers(const mfem::ParBilinearForm &form, const mfem::Operator &op)
{
   const auto &space = *form.ParFESpace();
   const Sec73LevelScaling scaling(form);
   auto energy = TrueColumns(space, [&](const mfem::Vector &input, mfem::Vector &output)
   {
      op.Mult(input, output);
   });
   CheckRowBound(space, energy, scaling);
   energy.Symmetrize();
   if (space.GetMyRank() == 0)
   {
      std::cout << "Q" << space.GetOrder(0) << " verified owner-complete row bound U = "
                << scaling.upper_bound << '\n';
   }

   CountedOperator counted(op);
   const mfem::Array<int> essential;
   for (const auto &candidate : candidates)
   {
      auto smoother = hybrid::detail::MakeSec73Smoother(candidate.kind, candidate.polynomial_degree,
                                                       counted, scaling, essential);
      CheckEnergy(candidate.name, *smoother, counted, std::max(1, candidate.polynomial_degree), space, energy);
   }
}

void CheckSec73Cycles(mfem::ParBilinearForm &form, mfem::Operator &op,
                      const mfem::Operator &stiffness, const mfem::Operator &mass)
{
   auto &space = *form.ParFESpace();
   const int degree = space.FEColl()->GetOrder();
   const ManufacturedField field(space, stiffness, mass);
   hybrid::Sec73Q1Components components(*space.GetParMesh());
   CountedOperator counted(op);
   int cases = 0;
   double worst = 0.0, worst_residual = 0.0, worst_error = 0.0;
   for (int sweeps : {1, 2})
   {
      for (bool intermediate : {false, true})
      {
         for (const auto &candidate : candidates)
         {
            hybrid::Sec73CycleOptions options;
            options.amg_sweeps = sweeps;
            options.intermediate_level = intermediate;
            options.smoother = candidate.kind;
            if (candidate.polynomial_degree) { options.polynomial_degree = candidate.polynomial_degree; }
            for (int passes = 1; passes <= (degree == 1 ? 1 : 2); ++passes)
            {
               options.smoothing_passes = passes;
               hybrid::Sec73PMultigrid cycle(form, counted, options, components);
               if (cycle.NumLevels() != (degree == 1 ? 1 : (degree > 2 && intermediate ? 3 : 2)))
               {
                  throw std::runtime_error("Unexpected number of polynomial levels.");
               }
               const int work = degree == 1 ? 0 : 2 * passes * std::max(1, candidate.polynomial_degree);
               worst = std::max(worst, CheckCycleAction(space, cycle, sweeps, counted, work));
               field.Check(op, cycle, worst_residual, worst_error);
               ++cases;
            }
            if (degree == 1) { break; }
         }
         if (degree == 1) { break; }
      }
   }
   if (degree == 8)
   {
      hybrid::Sec73Q1Components lumped(*space.GetParMesh(), true);
      hybrid::Sec73CycleOptions options;
      options.smoother = Sec73Smoother::OptimizedFourth;
      options.polynomial_degree = 4;
      options.amg_sweeps = 2;
      options.fused_pa = true;
      for (const std::vector<int> &levels : std::vector<std::vector<int>>{{8,6,4,2,1}, {8,5,3,1}, {8,6,3,1}, {8,4,1}})
      {
         options.levels = levels;
         hybrid::Sec73PMultigrid cycle(form, counted, options, lumped);
         if (cycle.NumLevels() != static_cast<int>(levels.size())) { throw std::runtime_error("Missing explicit level."); }
         worst = std::max(worst, CheckCycleAction(space, cycle, 2, counted, 8));
         field.Check(op, cycle, worst_residual, worst_error);
         ++cases;
      }
      options.levels = {8, space.GetMyRank() ? 5 : 6, 3, 1};
      bool rejected = false;
      try { hybrid::Sec73PMultigrid inconsistent(form, counted, options, lumped); }
      catch (const std::invalid_argument &) { rejected = true; }
      if (!rejected) { throw std::runtime_error("Rank-dependent hierarchy was accepted."); }
      for (int base_degree : {2, 3})
      {
         options.levels = {8, 5, base_degree};
         options.amg_order = base_degree;
         hybrid::Sec73CoarseComponents base(*space.GetParMesh(), base_degree, true);
         hybrid::Sec73PMultigrid cycle(form, counted, options, base);
         const auto *data = reinterpret_cast<const hypre_ParAMGData *>(static_cast<HYPRE_Solver>(cycle.CoarseSolver()));
         if (cycle.NumLevels() != 3 || hypre_ParCSRMatrixGlobalNumRows(hypre_ParAMGDataAArray(data)[0]) != base.Space().GlobalTrueVSize())
         {
            throw std::runtime_error("Wrong AMG input grid for the three-level cycle.");
         }
         worst = std::max(worst, CheckCycleAction(space, cycle, 2, counted, 8));
         field.Check(op, cycle, worst_residual, worst_error);
         ++cases;
      }
   }
   if (space.GetMyRank() == 0)
   {
      std::cout << "Q" << degree << ": " << cases << " fixed positive-definite cycles; worst relative skew = "
                << worst << "; recovered field: worst true relative residual = " << worst_residual
                << ", worst relative mass error = " << worst_error << '\n';
   }
}

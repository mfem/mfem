#include "sec73_pcg.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace hybrid
{
namespace
{

double GlobalNorm(MPI_Comm comm, const mfem::Vector &values)
{
   const double squared = mfem::InnerProduct(comm, values, values);
   if (!std::isfinite(squared) || squared >= std::numeric_limits<double>::min())
   {
      return std::sqrt(squared);
   }
   const double local = values.Norml2();
   double scale;
   MPI_Allreduce(&local, &scale, 1, MPI_DOUBLE, MPI_MAX, comm);
   if (scale == 0.0) { return 0.0; }
   const double scaled = local / scale;
   double sum = scaled * scaled;
   MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, comm);
   return scale * std::sqrt(sum);
}

}

Sec73PCG::Sec73PCG(MPI_Comm comm_, const mfem::Operator &fine_, const mfem::Operator &preconditioner_)
   : comm(comm_), fine(fine_), preconditioner(preconditioner_), residual(fine.Height()),
     direction(fine.Height()), action(fine.Height())
{
   int valid = fine.Width() == fine.Height() && preconditioner.Width() == fine.Width() &&
               preconditioner.Height() == fine.Height();
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm);
   if (!valid) { throw std::invalid_argument("Incompatible Section 7.3 PCG operators."); }
}

Sec73PCGResult Sec73PCG::Solve(const mfem::Vector &rhs, mfem::Vector &solution)
{
   int valid = rhs.Size() == fine.Height() && &rhs != &solution;
   MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm);
   if (!valid) { throw std::invalid_argument("Expected a true-DOF RHS and distinct PCG output."); }
   solution.SetSize(rhs.Size());
   solution = 0.0;
   Sec73PCGResult result;
   const double rhs_norm = GlobalNorm(comm, rhs);
   if (!std::isfinite(rhs_norm)) { result.status = Sec73PCGStatus::Nonfinite; return result; }

   auto check_residual = [&]()
   {
      fine.Mult(solution, residual);
      subtract(rhs, residual, residual);
      const double norm = GlobalNorm(comm, residual);
      if (rhs_norm > 0.0) { result.relative_residual = norm / rhs_norm; }
      else { result.relative_residual = norm == 0.0 ? 0.0 : std::numeric_limits<double>::infinity(); }
   };
   auto fail = [&](Sec73PCGStatus status)
   {
      check_residual();
      result.status = std::isfinite(result.relative_residual) ? status : Sec73PCGStatus::Nonfinite;
      return result;
   };
   if (rhs_norm == 0.0)
   {
      check_residual();
      result.status = result.relative_residual == 0.0 ? Sec73PCGStatus::Converged : Sec73PCGStatus::Nonfinite;
      return result;
   }

   residual = rhs;
   double previous_product = 0.0;
   for (;;)
   {
      preconditioner.Mult(residual, action);
      const double product = mfem::InnerProduct(comm, residual, action);
      if (!std::isfinite(product)) { return fail(Sec73PCGStatus::Nonfinite); }
      if (product <= 0.0) { return fail(Sec73PCGStatus::NonpositivePreconditioner); }
      if (previous_product == 0.0) { direction = action; }
      else
      {
         const double beta = product / previous_product;
         if (!std::isfinite(beta)) { return fail(Sec73PCGStatus::Nonfinite); }
         add(action, beta, direction, direction);
      }
      fine.Mult(direction, action);
      const double curvature = mfem::InnerProduct(comm, direction, action);
      if (!std::isfinite(curvature)) { return fail(Sec73PCGStatus::Nonfinite); }
      if (curvature <= 0.0) { return fail(Sec73PCGStatus::NonpositiveCurvature); }
      const double alpha = product / curvature;
      if (!std::isfinite(alpha)) { return fail(Sec73PCGStatus::Nonfinite); }
      solution.Add(alpha, direction);
      residual.Add(-alpha, action);
      ++result.iterations;
      previous_product = product;
      const double recursive = GlobalNorm(comm, residual) / rhs_norm;
      if (!std::isfinite(recursive)) { return fail(Sec73PCGStatus::Nonfinite); }
      if (recursive <= relative_tolerance || result.iterations == max_iterations)
      {
         check_residual();
         if (!std::isfinite(result.relative_residual))
         {
            result.status = Sec73PCGStatus::Nonfinite;
            return result;
         }
         if (result.relative_residual <= relative_tolerance)
         {
            result.status = Sec73PCGStatus::Converged;
            return result;
         }
         if (result.iterations == max_iterations) { return result; }
         ++result.restarts;
         previous_product = 0.0;
      }
   }
}

}

#ifndef HYBRID_SEC73_PCG_HPP
#define HYBRID_SEC73_PCG_HPP

#include "mfem.hpp"

#include <limits>

namespace hybrid
{

enum class Sec73PCGStatus
{
   Converged, IterationLimit, Nonfinite, NonpositiveCurvature, NonpositivePreconditioner
};

struct Sec73PCGResult
{
   Sec73PCGStatus status = Sec73PCGStatus::IterationLimit;
   int iterations = 0;
   int restarts = 0;
   double relative_residual = std::numeric_limits<double>::quiet_NaN();
};

class Sec73PCG
{
public:
   static constexpr int max_iterations = 200;
   static constexpr double relative_tolerance = 1e-8;

   Sec73PCG(MPI_Comm comm, const mfem::Operator &fine, const mfem::Operator &preconditioner);
   Sec73PCGResult Solve(const mfem::Vector &rhs, mfem::Vector &solution);

private:
   MPI_Comm comm;
   const mfem::Operator &fine, &preconditioner;
   mfem::Vector residual, direction, action;
};

}

#endif

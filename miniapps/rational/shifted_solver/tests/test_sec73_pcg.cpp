#include "sec73_pcg.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{

class FaultInjectedIdentity : public mfem::Operator
{
   bool repeat;
   mutable int calls = 0;

public:
   explicit FaultInjectedIdentity(bool repeat_) : mfem::Operator(1), repeat(repeat_) { }
   void Mult(const mfem::Vector &input, mfem::Vector &output) const override
   {
      ++calls;
      output = input;
      if (calls == 1 || (repeat && calls % 2 == 1)) { output *= 0.5; }
   }
};

void Require(MPI_Comm comm, bool local_ok, const char *message)
{
   int ok = local_ok;
   MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
   if (!ok) { throw std::runtime_error(message); }
}

void CheckControls(MPI_Comm comm)
{
   using Status = hybrid::Sec73PCGStatus;
   const mfem::IdentityOperator identity(1);
   hybrid::Sec73PCG solver(comm, identity, identity);
   mfem::Vector rhs(1), solution(1);
   rhs = 0.0;
   solution = 17.0;
   auto result = solver.Solve(rhs, solution);
   Require(comm, result.status == Status::Converged && result.iterations == 0 &&
           result.relative_residual == 0.0 && solution(0) == 0.0, "Zero RHS was not recovered from zero.");

   rhs = mfem::Mpi::Root() ? 0.0 : 2.0;
   result = solver.Solve(rhs, solution);
   Require(comm, result.status == Status::Converged && result.iterations == 1 &&
           result.relative_residual == 0.0 && solution(0) == rhs(0), "RHS on only one rank failed.");
   for (bool persistent : {false, true})
   {
      FaultInjectedIdentity faulty(persistent);
      hybrid::Sec73PCG checked(comm, faulty, identity);
      result = checked.Solve(rhs, solution);
      if (persistent)
      {
         Require(comm, result.status == Status::IterationLimit && result.iterations == 200 &&
                 result.restarts == 199 && result.relative_residual == 1.0,
                 "False recursive stops bypassed the total iteration cap.");
      }
      else
      {
         Require(comm, result.status == Status::Converged && result.iterations == 2 && result.restarts == 1 &&
                 result.relative_residual == 0.0 && solution(0) == rhs(0),
                 "PCG did not restart from the current iterate and explicit residual.");
      }
   }

   for (double scale : {-1.0, 0.0})
   {
      const mfem::ScaledOperator invalid(&identity, scale);
      result = hybrid::Sec73PCG(comm, invalid, identity).Solve(rhs, solution);
      Require(comm, result.status == Status::NonpositiveCurvature && result.iterations == 0 &&
              result.relative_residual == 1.0, "Nonpositive curvature accepted.");
      result = hybrid::Sec73PCG(comm, identity, invalid).Solve(rhs, solution);
      Require(comm, result.status == Status::NonpositivePreconditioner && result.iterations == 0 &&
              result.relative_residual == 1.0, "Nonpositive preconditioned product accepted.");
   }
   const double nan = std::numeric_limits<double>::quiet_NaN();
   const mfem::ScaledOperator nonfinite(&identity, mfem::Mpi::Root() ? 1.0 : nan);
   result = hybrid::Sec73PCG(comm, identity, nonfinite).Solve(rhs, solution);
   Require(comm, result.status == Status::Nonfinite && result.relative_residual == 1.0,
           "Nonfinite preconditioner action on one rank was not rejected.");
   rhs = mfem::Mpi::Root() ? nan : 2.0;
   result = solver.Solve(rhs, solution);
   Require(comm, result.status == Status::Nonfinite && !std::isfinite(result.relative_residual),
           "Nonfinite input on one rank was not rejected.");
   rhs = 1e-200;
   result = solver.Solve(rhs, solution);
   Require(comm, result.status == Status::NonpositivePreconditioner && result.relative_residual == 1.0,
           "Underflow of a dot product was mistaken for an exact-zero RHS.");
}

}

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   if (mfem::Mpi::WorldSize() != 2) { return 1; }
   mfem::Device device("cpu");
   try { CheckControls(MPI_COMM_WORLD); }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::Root()) { std::cerr << error.what() << '\n'; }
      return 1;
   }
   return 0;
}

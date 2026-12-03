#include "mfem.hpp"

using namespace mfem;


class Reconstructor
{
   CGSolver mass_solver;
   HypreBoomerAMG mass_preconditioner;

public:

   /// Disallow copying (or moving) via construction or assignment
   Reconstructor(const Reconstructor&) = delete;
   Reconstructor& operator=(const Reconstructor&) = delete;

   enum Type {UNCONSTRAINED};

   Reconstructor(MPI_Comm communicator) : mass_solver(communicator)
   {
      mass_solver.iterative_mode = false;
      mass_solver.SetRelTol(1e-5);
      mass_solver.SetAbsTol(0.0);
      mass_solver.SetMaxIter(30);
      mass_solver.SetPrintLevel(0);
      mass_preconditioner.SetPrintLevel(0);
      mass_solver.SetPreconditioner(mass_preconditioner);
   }

   void reconstruct(const ParGridFunction &src, ParGridFunction &dst, Type type)
   {
      switch (type)
      {
         case UNCONSTRAINED: unconstrained_reconstruction(src, dst); break;
         default: MFEM_ABORT("This should not be reachable.");
      }
   }

private:

   void unconstrained_reconstruction(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      Vector dst_dofs;
      dst.GetTrueDofs(dst_dofs);

      OperatorPtr M_op;
      ParBilinearForm M(dst.ParFESpace());
      M.AddDomainIntegrator(new MassIntegrator());
      M.Assemble();
      M.FormSystemMatrix({}, M_op);

      OperatorPtr Rhs_op;
      Vector src_dofs;
      Vector rhs(dst_dofs.Size());
      ParMixedBilinearForm Rhs(src.ParFESpace(), dst.ParFESpace());
      Rhs.AddDomainIntegrator(new MassIntegrator());
      Rhs.Assemble();
      Rhs.FormRectangularSystemMatrix({}, {}, Rhs_op);
      src.GetTrueDofs(src_dofs);
      Rhs_op->Mult(src_dofs, rhs);

      mass_solver.SetOperator(*M_op);
      mass_solver.Mult(rhs, dst_dofs);
      MFEM_VERIFY(mass_solver.GetConverged(), "Solver did not converge.");
      dst.SetFromTrueDofs(dst_dofs);
   };

};

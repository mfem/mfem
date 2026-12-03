#include "mfem.hpp"

using namespace mfem;


class Reconstructor
{
   CGSolver cg;
   HypreBoomerAMG boomerAMG;

public:

   /// Disallow copying (or moving) via construction or assignment
   Reconstructor(const Reconstructor&) = delete;
   Reconstructor& operator=(const Reconstructor&) = delete;

   enum Type {UNCONSTRAINED};

   Reconstructor(MPI_Comm communicator) : cg(communicator)
   {
      cg.iterative_mode = false;
      cg.SetRelTol(1e-5);
      cg.SetAbsTol(0.0);
      cg.SetMaxIter(30);
      cg.SetPrintLevel(0);
      boomerAMG.SetPrintLevel(0);
      cg.SetPreconditioner(boomerAMG);
   }

   void Reconstruct(const ParGridFunction &src, ParGridFunction &dst, Type type)
   {
      switch (type)
      {
         case UNCONSTRAINED: UnconstrainedReconstruction(src, dst); break;
         default: MFEM_ABORT("This should not be reachable.");
      }
   }

private:

   void UnconstrainedReconstruction(const ParGridFunction &src,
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

      cg.SetOperator(*M_op);
      cg.Mult(rhs, dst_dofs);
      MFEM_VERIFY(cg.GetConverged(), "Solver did not converge.");
      dst.SetFromTrueDofs(dst_dofs);
   };

};

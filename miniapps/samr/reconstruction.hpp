#include "mfem.hpp"

using namespace mfem;


class Reconstructor
{
   const real_t abs_tol;
   const real_t rel_tol;

   CGSolver cg;
   HypreBoomerAMG boomerAMG;

   MINRESSolver minres;

public:

   /// Disallow copying (or moving) via construction or assignment
   Reconstructor(const Reconstructor&) = delete;
   Reconstructor& operator=(const Reconstructor&) = delete;

   enum Type {UNCONSTRAINED_L2=0, CONSTRAINED_H1=1};

   Reconstructor(MPI_Comm communicator, real_t atol = 0.0, real_t rtol = 1e-5)
      : abs_tol(atol), rel_tol(rtol), cg(communicator), minres(communicator)
   {
      cg.iterative_mode = false;
      cg.SetAbsTol(abs_tol);
      cg.SetRelTol(rel_tol);
      cg.SetMaxIter(30);
      cg.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings().Summary());
      boomerAMG.SetPrintLevel(0);
      cg.SetPreconditioner(boomerAMG);

      minres.iterative_mode = false;
      minres.SetAbsTol(abs_tol);
      minres.SetRelTol(rel_tol);
      minres.SetMaxIter(50000);
      minres.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings().Summary());
   }

   void Reconstruct(const ParGridFunction &src, ParGridFunction &dst, Type type)
   {
      switch (type)
      {
         case UNCONSTRAINED_L2: UnconstrainedL2Reconstruction(src, dst); break;
         case CONSTRAINED_H1: ConstrainedH1Reconstruction(src, dst); break;
         default: MFEM_ABORT("This should not be reachable.");
      }
   }

private:

   void UnconstrainedL2Reconstruction(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();
      Vector dst_dofs(dst_fespace->GetTrueVSize());

      // Define M_ij = (u_i,v_j) with u_i & v_j in destination space.
      OperatorPtr M_op;
      ParBilinearForm M(dst_fespace);
      M.AddDomainIntegrator(new MassIntegrator());
      M.Assemble();
      M.FormSystemMatrix({}, M_op);
      cg.SetOperator(*M_op);

      // Define w = R*src where R_ij = (u_i,v_j) with u_i in destination space
      // & v_j in source space.
      OperatorPtr R_op;
      Vector w(dst_dofs.Size());
      ParMixedBilinearForm R(src_fespace, dst_fespace);
      R.AddDomainIntegrator(new MassIntegrator());
      R.Assemble();
      R.FormRectangularSystemMatrix({}, {}, R_op);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      R_op->Mult(src_dofs, w);

      // Solve for dst in M*dst = w.
      cg.Mult(w, dst_dofs);
      MFEM_VERIFY(cg.GetConverged(), "Solver did not converge.");
      dst.SetFromTrueDofs(dst_dofs);
   }

   class H1ObjectiveGradientOperator :  public Operator
   {
      ParBilinearForm H;
      OperatorPtr H_op;

   public:

      H1ObjectiveGradientOperator(ParFiniteElementSpace &fespace) :
         Operator(fespace.GetTrueVSize()), H(&fespace)
      {
         H.AddDomainIntegrator(new MassIntegrator());
         H.AddDomainIntegrator(new DiffusionIntegrator());
         H.Assemble();
         H.FormSystemMatrix({}, H_op);
      }

      void Mult(const Vector &x, Vector &result) const override
      {
         H_op->Mult(x, result);
      }
   };

   class AveragingOperator : public Operator
   {
      L2_FECollection p0_fecollection;
      ParFiniteElementSpace p0_fespace;
      ParMixedBilinearForm A;
      OperatorPtr A_op;

   public:

      AveragingOperator(ParFiniteElementSpace &fespace) :
         Operator(fespace.GetNE(), fespace.GetTrueVSize()),
         p0_fecollection(0, fespace.GetMesh()->Dimension()),
         p0_fespace(fespace.GetParMesh(), &p0_fecollection),
         A(&fespace, &p0_fespace)
      {
         A.AddDomainIntegrator(new MassIntegrator());
         A.Assemble();
         A.FormRectangularSystemMatrix({}, {}, A_op);
      }

      void Mult(const Vector &x, Vector &result) const override
      {
         A_op->Mult(x, result);
      }

      void MultTranspose(const Vector &x, Vector &result) const override
      {
         A_op->MultTranspose(x, result);
      }
   };

   class H1SaddlePointOperator : public Operator
   {
      H1ObjectiveGradientOperator H;
      AveragingOperator A;

   public:

      H1SaddlePointOperator(ParFiniteElementSpace &fespace) :
         Operator(fespace.GetTrueVSize() + fespace.GetNE()), H(fespace),
         A(fespace)
      {
         // nothing else to do
      }

      void Mult(const Vector &x, Vector &result) const override
      {
         // Create vector views x=[x0;x1] and result=[z0;z1].
         const Vector x0(const_cast<Vector&>(x), 0, H.Height());
         const Vector x1(const_cast<Vector&>(x), H.Height(), A.Height());
         Vector z0(result, 0, H.Height());
         Vector z1(result, H.Height(), A.Height());

         // Compute z(0) = H x(0) + A^T x(1) and z(1) = A x(0).
         H.Mult(x0, z0);
         A.AddMultTranspose(x1, z0);
         A.Mult(x0, z1);
      }
   };

   void ConstrainedH1Reconstruction(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();
      H1SaddlePointOperator S(*dst_fespace);
      minres.SetOperator(S);

      // Create solution and right-hand side vector, with rhs=[w;a].
      Vector x(S.Width());
      Vector rhs(S.Height());
      Vector w(rhs, 0, dst_fespace->GetTrueVSize());
      Vector a(rhs, dst_fespace->GetTrueVSize(), dst_fespace->GetNE());

      // Define w = 0
      w = 0.0;

      // Define a = A*src where A_ij = \int_{E_i} u_j dV with u_j in source
      // space.
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      AveragingOperator A(*src_fespace);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      A.Mult(src_dofs, a);

      // Solve for x in T x = rhs.
      minres.Mult(rhs, x);
      MFEM_VERIFY(minres.GetConverged(), "Solver did not converge.");
      const Vector dst_dofs(x, 0, dst_fespace->GetTrueVSize());
      dst.SetFromTrueDofs(dst_dofs);
   }

};

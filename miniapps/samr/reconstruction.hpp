#include "mfem.hpp"

using namespace mfem;

class Reconstructor
{
   const real_t abs_tol;
   const real_t rel_tol;

public:

   /// Disallow copying (or moving) via construction or assignment
   Reconstructor(const Reconstructor&) = delete;
   Reconstructor& operator=(const Reconstructor&) = delete;

   enum Type {UNCONSTRAINED_L2=0, CONSTRAINED_H1_MONOLITHIC=1,
              CONSTRAINED_H1_SCHUR_COMPLEMENT=2};

   Reconstructor(real_t atol = 0.0, real_t rtol = 1e-5) : abs_tol(atol),
      rel_tol(rtol)
   {
      // nothing else to do
   }

   void Reconstruct(const ParGridFunction &src, ParGridFunction &dst, Type type)
   {
      switch (type)
      {
         case UNCONSTRAINED_L2:
            UnconstrainedL2Reconstruction(src, dst); break;
         case CONSTRAINED_H1_MONOLITHIC:
            ConstrainedH1ReconstructionMonolithic(src, dst); break;
         case CONSTRAINED_H1_SCHUR_COMPLEMENT:
            ConstrainedH1ReconstructionSchurComplement(src, dst); break;
         default: MFEM_ABORT("This should not be reachable.");
      }
   }

private:

   void UnconstrainedL2Reconstruction(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();

      // Define M_ij = (u_i,v_j) with u_i & v_j in destination space.
      OperatorPtr M_op;
      ParBilinearForm M(dst_fespace);
      M.AddDomainIntegrator(new MassIntegrator());
      M.Assemble();
      M.FormSystemMatrix({}, M_op);

      // Define w = R src where R_ij = (u_i,v_j) with u_i in destination space
      // & v_j in source space.
      OperatorPtr R_op;
      ParMixedBilinearForm R(src_fespace, dst_fespace);
      R.AddDomainIntegrator(new MassIntegrator());
      R.Assemble();
      R.FormRectangularSystemMatrix({}, {}, R_op);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      Vector w(R_op->Height());
      R_op->Mult(src_dofs, w);

      // Define preconditioned conjugate gradient solver for M.
      CGSolver pcg(dst_fespace->GetComm());
      pcg.iterative_mode = false;
      pcg.SetAbsTol(abs_tol);
      pcg.SetRelTol(rel_tol);
      pcg.SetMaxIter(30);
      pcg.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
      HypreBoomerAMG boomerAMG;
      boomerAMG.SetPrintLevel(0);
      pcg.SetPreconditioner(boomerAMG);
      pcg.SetOperator(*M_op);

      // Solve for dst in M dst = w.
      Vector dst_dofs(pcg.Width());
      pcg.Mult(w, dst_dofs);
      MFEM_VERIFY(pcg.GetConverged(), "Solver did not converge.");
      dst.SetFromTrueDofs(dst_dofs);
   }

   // Operator for H defined as H_ij = (u_i,u_j) + (grad[u_i],grad[u_j]) with
   // u_k in the specified finite element space.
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

      // This enables use of operator in a solver preconditioned with BoomerAMG.
      const Operator &GetWrappedOperator() const
      {
         return *H_op;
      }
   };

   // Operator for A defined as A_ij = \int_{E_i} u_j dV with u_j in the
   // specified finite element space.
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

   // Operator for applying the constrained H1 reconstruction system
   //    | H  A^T |
   //    | A   0  |
   // where H and A are defined on the specified finite element space.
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

   void ConstrainedH1ReconstructionMonolithic(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();
      H1SaddlePointOperator T(*dst_fespace);

      // Create solution and right-hand side vector, with rhs=[w;a].
      Vector x(T.Width());
      Vector rhs(T.Height());
      Vector w(rhs, 0, dst_fespace->GetTrueVSize());
      Vector a(rhs, dst_fespace->GetTrueVSize(), dst_fespace->GetNE());

      // Define w = 0.
      w = 0.0;

      // Define a = A_src src.
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      AveragingOperator A_src(*src_fespace);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      A_src.Mult(src_dofs, a);

      // Define minimal residual solver for T.
      MINRESSolver minres(dst_fespace->GetComm());
      minres.iterative_mode = false;
      minres.SetAbsTol(abs_tol);
      minres.SetRelTol(rel_tol);
      minres.SetMaxIter(10000);
      minres.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
      minres.SetOperator(T);

      // Solve for x in S x = rhs.
      minres.Mult(rhs, x);
      MFEM_VERIFY(minres.GetConverged(), "Solver did not converge.");
      const Vector dst_dofs(x, 0, dst_fespace->GetTrueVSize());
      dst.SetFromTrueDofs(dst_dofs);
   }

   // Operator for applying the Schur complement of the constrained H1
   // reconstruction system: A inv[H] A^T.
   class SchurComplementOperator : public Operator
   {
      H1ObjectiveGradientOperator H;
      AveragingOperator A;
      CGSolver H_solver;
      HypreBoomerAMG H_preconditioner;
      mutable Vector y, z;

   public:

      SchurComplementOperator(ParFiniteElementSpace &fespace, real_t atol,
         real_t rtol) : Operator(fespace.GetNE()), H(fespace), A(fespace),
         H_solver(fespace.GetComm()), y(A.Width()), z(H.Height())
      {
         H_solver.iterative_mode = false;
         H_solver.SetAbsTol(atol);
         H_solver.SetRelTol(rtol);
         H_solver.SetMaxIter(30);
         H_solver.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
         H_preconditioner.SetPrintLevel(0);
         H_solver.SetPreconditioner(H_preconditioner);
         H_solver.SetOperator(H.GetWrappedOperator());
      }

      void Mult(const Vector &x, Vector &result) const override
      {
         A.MultTranspose(x, y);
         H_solver.Mult(y, z);
         MFEM_VERIFY(H_solver.GetConverged(), "Solver did not converge.");
         A.Mult(z, result);
      }

      const IterativeSolver &GetHSolver() const
      {
         return H_solver;
      }

      const AveragingOperator &GetA() const
      {
         return A;
      }
   };

   void ConstrainedH1ReconstructionSchurComplement(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();
      SchurComplementOperator S(*dst_fespace, abs_tol, rel_tol);

      // Define w = 0.
      Vector w(dst_fespace->GetTrueVSize());
      w = 0.0;

      // Define a = A_src src.
      Vector a(dst_fespace->GetNE());
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      AveragingOperator A_src(*src_fespace);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      A_src.Mult(src_dofs, a);

      // Define a conjugate gradient solver for S.
      CGSolver cg(dst_fespace->GetComm());
      cg.iterative_mode = false;
      cg.SetAbsTol(abs_tol);
      cg.SetRelTol(rel_tol);
      cg.SetMaxIter(100);
      cg.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
      cg.SetOperator(S);

      // Solve for lam in S lam = A_dst inv[H] w - a, which simplifies to
      // S lam = -a.
      a.Neg();
      Vector lam(cg.Width());
      cg.Mult(a, lam);
      MFEM_VERIFY(cg.GetConverged(), "Solver did not converge.");

      // Solve for dst in H dst = w - A_dst^T lam, which simplifies to
      // H dst = -A_dst^T lam.
      Vector z(S.GetA().Width());
      S.GetA().MultTranspose(lam, z);
      z.Neg();
      Vector dst_dofs(S.GetHSolver().Width());
      S.GetHSolver().Mult(z, dst_dofs);
      MFEM_VERIFY(S.GetHSolver().GetConverged(), "Solver did not converge.");
      dst.SetFromTrueDofs(dst_dofs);
   }
};

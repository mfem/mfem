#include "mfem.hpp"

using namespace mfem;


class Reconstructor
{
   CGSolver cg;
   HypreBoomerAMG boomerAMG;

   MINRESSolver minres;

public:

   /// Disallow copying (or moving) via construction or assignment
   Reconstructor(const Reconstructor&) = delete;
   Reconstructor& operator=(const Reconstructor&) = delete;

   enum Type {UNCONSTRAINED, ELEMENT_AVERAGE};

   Reconstructor(MPI_Comm communicator) : cg(communicator)
   {
      const real_t abs_tol = 0.0;
      const real_t rel_tol = 1e-5;

      cg.iterative_mode = false;
      cg.SetAbsTol(abs_tol);
      cg.SetRelTol(rel_tol);
      cg.SetMaxIter(30);
      cg.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
      boomerAMG.SetPrintLevel(0);
      cg.SetPreconditioner(boomerAMG);

      minres.iterative_mode = false;
      minres.SetAbsTol(abs_tol);
      minres.SetRelTol(rel_tol);
      minres.SetMaxIter(300);
      minres.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings());
   }

   void Reconstruct(const ParGridFunction &src, ParGridFunction &dst, Type type)
   {
      switch (type)
      {
         case UNCONSTRAINED: UnconstrainedReconstruction(src, dst); break;
         case ELEMENT_AVERAGE: ElementAverageReconstruction(src, dst); break;
         default: MFEM_ABORT("This should not be reachable.");
      }
   }

private:

   void UnconstrainedReconstruction(const ParGridFunction &src,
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

   class SaddlePointOperator : public Operator
   {
      ParFiniteElementSpace *fespace;
      ParBilinearForm M;
      OperatorPtr M_op;

   public:

      SaddlePointOperator(ParFiniteElementSpace *fespace_) :
         Operator(fespace_->GetTrueVSize() + fespace_->GetNE()),
         fespace(fespace_), M(fespace)
      {
         M.AddDomainIntegrator(new MassIntegrator());
         M.Assemble();
         M.FormSystemMatrix({}, M_op);
      }

      void Mult(const Vector &x, Vector &result) const override
      {
         // create vector views
         const Vector x0(const_cast<Vector&>(x), 0, fespace->GetTrueVSize());
         const Vector x1(const_cast<Vector&>(x), fespace->GetTrueVSize(), fespace->GetNE());
         Vector z0(result, 0, fespace->GetTrueVSize());
         Vector z1(result, fespace->GetTrueVSize(), fespace->GetNE());

         // create integrator for forming A_ij = \int_{E_j} u_i dV
         ConstantCoefficient one(1.0);
         DomainLFIntegrator f(one);

         // compute z(0) = M x(0) + A^T x(1) and z(1) = A x(0)
         M_op->Mult(x0, z0);
         z1 = 0.0;
         Array<int> dof_inds;
         DofTransformation dof_transformation;
         for (int element_ind=0; element_ind < fespace->GetNE(); element_ind++)
         {
            fespace->GetElementVDofs(element_ind, dof_inds, dof_transformation);
            const FiniteElement *el = fespace->GetFE(element_ind);
            ElementTransformation *Tr = fespace->GetElementTransformation(element_ind);
            Vector f_element;
            f.AssembleRHSElementVect(*el, *Tr, f_element);
            dof_transformation.TransformDual(f_element);
            for (int k=0; k < dof_inds.Size(); k++)
            {
               z1[element_ind] += f_element[k] * x0[dof_inds[k]];
            }
            z0.AddElementVector(dof_inds, x1[element_ind], f_element);
         }
      }
   };

   void ElementAverageReconstruction(const ParGridFunction &src,
      ParGridFunction &dst)
   {
      ParFiniteElementSpace* src_fespace = src.ParFESpace();
      ParFiniteElementSpace* dst_fespace = dst.ParFESpace();
      SaddlePointOperator op(dst_fespace);
      minres.SetOperator(op);

      Vector x(op.Width());
      Vector rhs(op.Height());
      Vector w(rhs, 0, dst_fespace->GetTrueVSize());
      Vector a(rhs, dst_fespace->GetTrueVSize(), dst_fespace->GetNE());

      // Define w = R*src where R_ij = (u_i,v_j) with u_i in destination space
      // & v_j in source space.
      OperatorPtr R_op;
      ParMixedBilinearForm R(src_fespace, dst_fespace);
      R.AddDomainIntegrator(new MassIntegrator());
      R.Assemble();
      R.FormRectangularSystemMatrix({}, {}, R_op);
      Vector src_dofs;
      src.GetTrueDofs(src_dofs);
      R_op->Mult(src_dofs, w);

      // Define a where a_i = \int_{E_i} s dV with s being the source field
      a = 0.0;
      ConstantCoefficient one(1.0);
      DomainLFIntegrator f(one);
      Array<int> dof_inds;
      DofTransformation dof_transformation;
      for (int element_ind=0; element_ind < src_fespace->GetNE(); element_ind++)
      {
         src_fespace->GetElementVDofs(element_ind, dof_inds, dof_transformation);
         const FiniteElement *el = src_fespace->GetFE(element_ind);
         ElementTransformation *Tr = src_fespace->GetElementTransformation(element_ind);
         Vector f_element;
         f.AssembleRHSElementVect(*el, *Tr, f_element);
         dof_transformation.TransformDual(f_element);
         for (int k=0; k < dof_inds.Size(); k++)
         {
            a[element_ind] += f_element[k] * src_dofs[dof_inds[k]];
         }
      }

      // solve for x in T x = rhs
      minres.Mult(rhs, x);
      MFEM_VERIFY(minres.GetConverged(), "Solver did not converge.");
      const Vector dst_dofs(x, 0, dst_fespace->GetTrueVSize());
      dst.SetFromTrueDofs(dst_dofs);
   }

};

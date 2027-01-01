// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "mfem.hpp"
#include "unit_tests.hpp"

using namespace mfem;

namespace
{

class SquareStateTransformation : public ParametricStateTransformation
{
public:
   void TransformState(const Vector &t, Vector &x) const override
   {
      x.SetSize(t.Size());
      for (int i = 0; i < t.Size(); i++) { x(i) = t(i) * t(i); }
   }

   void PushForwardTangent(const Vector &t, const Vector &dt,
                           Vector &dx) const override
   {
      dx.SetSize(t.Size());
      for (int i = 0; i < t.Size(); i++) { dx(i) = 2.0 * t(i) * dt(i); }
   }

   void PullBackDual(const Vector &t, const Vector &rx,
                     Vector &rt) const override
   {
      rt.SetSize(t.Size());
      for (int i = 0; i < t.Size(); i++) { rt(i) = 2.0 * t(i) * rx(i); }
   }

   void PullBackHessianAction(const Vector &t, const Vector &rx,
                              const Vector &dt, const Vector &hx_dx,
                              Vector &rt) const override
   {
      rt.SetSize(t.Size());
      for (int i = 0; i < t.Size(); i++)
      {
         rt(i) = 2.0 * t(i) * hx_dx(i) + 2.0 * rx(i) * dt(i);
      }
   }
};

class IdentityNonlinearIntegrator : public NonlinearFormIntegrator
{
public:
   real_t GetElementEnergy(const FiniteElement &, ElementTransformation &,
                           const Vector &x) override
   {
      return 0.5 * (x * x);
   }

   void AssembleElementVector(const FiniteElement &, ElementTransformation &,
                              const Vector &x, Vector &r) override
   {
      r = x;
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &,
                            const Vector &, DenseMatrix &grad) override
   {
      grad.SetSize(el.GetDof());
      grad = 0.0;
      for (int i = 0; i < el.GetDof(); i++) { grad(i, i) = 1.0; }
   }
};

}

TEST_CASE("ParametricNonlinearForm", "[NonlinearForm]")
{
   Mesh mesh = Mesh::MakeCartesian1D(1);
   H1_FECollection fec(1, 1);
   FiniteElementSpace fes(&mesh, &fec);
   SquareStateTransformation transformation;
   ParametricNonlinearForm form(&fes, transformation);
   form.AddDomainIntegrator(new IdentityNonlinearIntegrator);

   Array<int> essential(1);
   essential[0] = 0;
   form.SetEssentialTrueDofs(essential);

   Vector t(2), dt(2), residual(2), action(2);
   t(0) = 1.2; t(1) = 0.7;
   dt(0) = 0.3; dt(1) = -0.4;

   const real_t energy = form.GetEnergy(t);
   form.Mult(t, residual);
   form.GetGradient(t).Mult(dt, action);

   REQUIRE(energy == MFEM_Approx(
              0.5 * (std::pow(t(0), 4) + std::pow(t(1), 4))));
   REQUIRE(residual(0) == MFEM_Approx(0.0));
   REQUIRE(residual(1) == MFEM_Approx(2.0 * std::pow(t(1), 3)));
   REQUIRE(action(0) == MFEM_Approx(dt(0)));
   REQUIRE(action(1) == MFEM_Approx(6.0 * t(1) * t(1) * dt(1)));
}

TEST_CASE("ParametricNonlinearForm with nonconforming restriction",
          "[NonlinearForm]")
{
   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   mesh.EnsureNCMesh(true);
   mesh.GeneralRefinement(Array<int>({0}));

   H1_FECollection fec(1, 2);
   FiniteElementSpace fes(&mesh, &fec);
   REQUIRE(fes.GetProlongationMatrix() != nullptr);

   SquareStateTransformation transformation;
   ParametricNonlinearForm form(&fes, transformation);
   form.AddDomainIntegrator(new IdentityNonlinearIntegrator);

   Vector t(fes.GetTrueVSize()), dt(t.Size());
   for (int i = 0; i < t.Size(); i++)
   {
      t(i) = 0.7 + 0.05 * i;
      dt(i) = 0.2 - 0.03 * i;
   }

   const real_t delta = 1e-6;
   Vector t_plus(t), t_minus(t);
   t_plus.Add(delta, dt);
   t_minus.Add(-delta, dt);

   Vector residual(t.Size()), residual_plus(t.Size()), residual_minus(t.Size());
   form.Mult(t, residual);
   form.Mult(t_plus, residual_plus);
   form.Mult(t_minus, residual_minus);

   const real_t energy_derivative =
      (form.GetEnergy(t_plus) - form.GetEnergy(t_minus)) / (2.0 * delta);
   REQUIRE(energy_derivative == MFEM_Approx(residual * dt, 1e-8, 1e-8));

   Vector action(t.Size()), action_fd(residual_plus);
   form.GetGradient(t).Mult(dt, action);
   action_fd -= residual_minus;
   action_fd /= 2.0 * delta;
   action -= action_fd;
   REQUIRE(action.Norml2() == MFEM_Approx(0.0, 1e-8));
}

TEST_CASE("NonlinearForm Boundary Integrator", "[NonlinearForm]")
{
   // See problem description in ex27.

   Mesh mesh("./data/holes.mesh", 1, 1);
   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);

   Array<int> nbc_bdr(mesh.bdr_attributes.Max());
   Array<int> rbc_bdr(mesh.bdr_attributes.Max());
   Array<int> dbc_bdr(mesh.bdr_attributes.Max());
   nbc_bdr = 0; nbc_bdr[0] = 1;
   rbc_bdr = 0; rbc_bdr[1] = 1;
   dbc_bdr = 0; dbc_bdr[2] = 1;

   Array<int> ess_tdof_list(0);
   fespace.GetEssentialTrueDofs(dbc_bdr, ess_tdof_list);

   // See defaults in ex27.
   ConstantCoefficient matCoef(1.0);
   ConstantCoefficient dbcCoef(0.0);
   ConstantCoefficient nbcCoef(1.0);
   ConstantCoefficient rbcACoef(1.0);
   ConstantCoefficient rbcBCoef(1.0);
   ProductCoefficient m_nbcCoef(matCoef, nbcCoef);
   ProductCoefficient m_rbcACoef(matCoef, rbcACoef);
   ProductCoefficient m_rbcBCoef(matCoef, rbcBCoef);

   GridFunction u1(&fespace), u2(&fespace);
   u1 = 0.0;
   u2 = 0.0;
   u1.ProjectBdrCoefficient(dbcCoef, dbc_bdr);
   u2.ProjectBdrCoefficient(dbcCoef, dbc_bdr);

   LinearForm b(&fespace);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(m_nbcCoef), nbc_bdr);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(m_rbcBCoef), rbc_bdr);
   b.Assemble();

   // Solve as a linear problem.
   {
      BilinearForm a(&fespace);
      a.AddDomainIntegrator(new DiffusionIntegrator(matCoef));
      a.AddBoundaryIntegrator(new MassIntegrator(m_rbcACoef), rbc_bdr);
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      a.FormLinearSystem(ess_tdof_list, u1, b, A, X, B);
      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 1, 500, 1e-12, 0.0);
      a.RecoverFEMSolution(X, b, u1);
   }

   // Solve as a nonlinear problem.
   {
      NonlinearForm a_nf(&fespace);
      a_nf.AddDomainIntegrator(new DiffusionIntegrator(matCoef));
      a_nf.AddBoundaryIntegrator(new MassIntegrator(m_rbcACoef), rbc_bdr);
      a_nf.SetEssentialTrueDofs(ess_tdof_list);

      IterativeSolver::PrintLevel print;
      print.Iterations();
      CGSolver cg;
      cg.SetPrintLevel(print);
      cg.SetMaxIter(100);
      cg.SetRelTol(1e-12); cg.SetAbsTol(0.0);

      NewtonSolver newton;
      newton.iterative_mode = false;
      newton.SetSolver(cg);
      newton.SetOperator(a_nf);
      newton.SetPrintLevel(print);
      newton.SetRelTol(1e-14); newton.SetAbsTol(0.0);
      newton.SetMaxIter(1);

      newton.Mult(b, u2);
   }

   u2 -= u1;
   REQUIRE(u2.Norml2() == MFEM_Approx(0.0, 1e-5));
}

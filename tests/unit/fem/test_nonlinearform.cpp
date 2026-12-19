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

class DummyFaceGradientIntegrator : public NonlinearFormIntegrator
{
public:
   void AssembleFaceGrad(const FiniteElement &, const FiniteElement &,
                         FaceElementTransformations &, const Vector &elfun,
                         DenseMatrix &elmat) override
   {
      const int n = elfun.Size();
      elmat.SetSize(n);
      for (int j = 0; j < n; j++)
      {
         for (int i = 0; i < n; i++)
         {
            elmat(i,j) = 0.01 * ((i + 2*j + 1) % 7 - 3);
         }
      }
   }
};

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

TEST_CASE("NonlinearForm gradient assembly cache", "[NonlinearForm]")
{
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);
   Vector x(fespace.GetTrueVSize());
   x = 1.0;

   Array<int> bdr_marker(mesh.bdr_attributes.Max());
   bdr_marker = 1;

   auto make_form = [&]()
   {
      NonlinearForm *form = new NonlinearForm(&fespace);
      form->AddDomainIntegrator(new DiffusionIntegrator);
      form->AddBoundaryIntegrator(new MassIntegrator, bdr_marker);
      return form;
   };

   NonlinearForm *reference = make_form();
   SparseMatrix &reference_grad =
      dynamic_cast<SparseMatrix&>(reference->GetGradient(x));
   SparseMatrix expected(reference_grad);

   NonlinearForm *cached = make_form();
   cached->EnableGradientAssemblyCache();
   REQUIRE(cached->GradientAssemblyCacheIsEnabled());

   SparseMatrix &first =
      dynamic_cast<SparseMatrix&>(cached->GetGradient(x));
   REQUIRE(first.Height() == expected.Height());
   REQUIRE(first.Width() == expected.Width());
   REQUIRE(first.NumNonZeroElems() == expected.NumNonZeroElems());
   for (int i = 0; i < first.Height() + 1; i++)
   {
      REQUIRE(first.GetI()[i] == expected.GetI()[i]);
   }
   for (int i = 0; i < first.NumNonZeroElems(); i++)
   {
      REQUIRE(first.GetJ()[i] == expected.GetJ()[i]);
      REQUIRE(first.GetData()[i] == MFEM_Approx(expected.GetData()[i]));
   }

   SparseMatrix &second =
      dynamic_cast<SparseMatrix&>(cached->GetGradient(x));
   REQUIRE(second.Height() == expected.Height());
   REQUIRE(second.Width() == expected.Width());
   REQUIRE(second.NumNonZeroElems() == expected.NumNonZeroElems());
   for (int i = 0; i < second.Height() + 1; i++)
   {
      REQUIRE(second.GetI()[i] == expected.GetI()[i]);
   }
   for (int i = 0; i < second.NumNonZeroElems(); i++)
   {
      REQUIRE(second.GetJ()[i] == expected.GetJ()[i]);
      REQUIRE(second.GetData()[i] == MFEM_Approx(expected.GetData()[i]));
   }

   cached->EnableGradientAssemblyCache(false);
   REQUIRE(!cached->GradientAssemblyCacheIsEnabled());
   SparseMatrix &disabled =
      dynamic_cast<SparseMatrix&>(cached->GetGradient(x));
   for (int i = 0; i < disabled.NumNonZeroElems(); i++)
   {
      REQUIRE(disabled.GetJ()[i] == expected.GetJ()[i]);
      REQUIRE(disabled.GetData()[i] == MFEM_Approx(expected.GetData()[i]));
   }

   delete reference;
   delete cached;
}

TEST_CASE("NonlinearForm face gradient assembly cache", "[NonlinearForm]")
{
   Mesh mesh = Mesh::MakeCartesian2D(3, 2, Element::QUADRILATERAL);
   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);
   Vector x(fespace.GetTrueVSize());
   x = 1.0;

   Array<int> bdr_marker(mesh.bdr_attributes.Max());
   bdr_marker = 1;

   auto make_form = [&]()
   {
      NonlinearForm *form = new NonlinearForm(&fespace);
      form->AddInteriorFaceIntegrator(new DummyFaceGradientIntegrator);
      form->AddBdrFaceIntegrator(new DummyFaceGradientIntegrator, bdr_marker);
      return form;
   };

   NonlinearForm *reference = make_form();
   SparseMatrix &reference_grad =
      dynamic_cast<SparseMatrix&>(reference->GetGradient(x));
   SparseMatrix expected(reference_grad);

   NonlinearForm *cached = make_form();
   cached->EnableGradientAssemblyCache();
   for (int call = 0; call < 2; call++)
   {
      SparseMatrix &grad = dynamic_cast<SparseMatrix&>(cached->GetGradient(x));
      REQUIRE(grad.Height() == expected.Height());
      REQUIRE(grad.Width() == expected.Width());
      REQUIRE(grad.NumNonZeroElems() == expected.NumNonZeroElems());
      for (int i = 0; i < grad.Height() + 1; i++)
      {
         REQUIRE(grad.GetI()[i] == expected.GetI()[i]);
      }
      for (int i = 0; i < grad.NumNonZeroElems(); i++)
      {
         REQUIRE(grad.GetJ()[i] == expected.GetJ()[i]);
         REQUIRE(grad.GetData()[i] == MFEM_Approx(expected.GetData()[i]));
      }
   }

   delete reference;
   delete cached;
}

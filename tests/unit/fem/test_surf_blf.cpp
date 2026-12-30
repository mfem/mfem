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
#include "catch.hpp"

using namespace mfem;

namespace surf_blf
{

Mesh * GetCylMesh(int type);

void trans_skew_cyl(const Vector &x, Vector &r);

void sigmaFunc(const Vector &x, DenseMatrix &s);

double uExact(const Vector &x)
{
   return (0.25 * (2.0 + x[0]) - x[2]) * (x[2] + 0.25 * (2.0 + x[0]));
}

TEST_CASE("Embedded Surface Diffusion",
          "[DiffusionIntegrator]")
{
   for (int type = (int) Element::TRIANGLE;
        type <= (int) Element::QUADRILATERAL;
        type++)
   {
      int order = 3;

      Mesh *mesh = GetCylMesh(type);
      int dim = mesh->Dimension();

      mesh->SetCurvature(3);
      mesh->Transform(trans_skew_cyl);

      H1_FECollection fec(order, dim);
      FiniteElementSpace fespace(mesh, &fec);

      Array<int> ess_tdof_list;
      if (mesh->bdr_attributes.Size())
      {
         Array<int> ess_bdr(mesh->bdr_attributes.Max());
         ess_bdr = 1;
         fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
      }

      LinearForm b(&fespace);
      ConstantCoefficient one(1.0);
      b.AddDomainIntegrator(new DomainLFIntegrator(one));
      b.Assemble();

      GridFunction x(&fespace);
      x = 0.0;

      BilinearForm a(&fespace);
      MatrixFunctionCoefficient sigma(3, sigmaFunc);
      a.AddDomainIntegrator(new DiffusionIntegrator(sigma));
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 0, 200, 1e-12, 0.0);

      a.RecoverFEMSolution(X, b, x);

      FunctionCoefficient uCoef(uExact);
      double err = x.ComputeL2Error(uCoef);

      REQUIRE(err < 1.5e-3);

      delete mesh;
   }
}

TEST_CASE("Embedded Planar Gradient",
          "[GradientIntegrator]")
{
   // Curved elements of a planar curve or surface, embedded in R^sdim by the
   // linear map A. For u(x) = a.x + 0.3, the tangential gradient is P a, where
   // P is the orthogonal projection onto range(A). Both u and P a belong to the
   // discrete spaces, so the L2 projection of (grad u, v) onto [H1]^sdim must
   // reproduce P a.
   const int order = 2;
   const int dim = GENERATE(1, 2);
   const int sdim = GENERATE_COPY(range(dim + 1, 4));

   DenseMatrix A(sdim, dim);
   const real_t A_vals[3][2] = {{1.0, 0.3}, {0.2, 1.1}, {-0.5, 0.7}};
   for (int i = 0; i < sdim; i++)
   {
      for (int j = 0; j < dim; j++) { A(i, j) = A_vals[i][j]; }
   }

   Vector a(sdim);
   for (int i = 0; i < sdim; i++) { a(i) = 1.0 + 0.5 * i * i - 0.7 * i; }

   // Pa = A (A^t A)^{-1} A^t a
   Vector Pa(sdim), Ata(dim), c(dim);
   DenseMatrix AtA(dim);
   MultAtB(A, A, AtA);
   AtA.Invert();
   A.MultTranspose(a, Ata);
   AtA.Mult(Ata, c);
   A.Mult(c, Pa);

   const int ntypes = (dim == 1) ? 1 : 2;
   for (int t = 0; t < ntypes; t++)
   {
      const Element::Type type = (dim == 1) ? Element::SEGMENT :
                                 (t == 0) ? Element::TRIANGLE :
                                 Element::QUADRILATERAL;
      INFO("dim = " << dim << ", sdim = " << sdim << ", type = " << type);

      Mesh mesh = (dim == 1) ? Mesh::MakeCartesian1D(4) :
                  Mesh::MakeCartesian2D(3, 3, type, true);
      mesh.SetCurvature(order, false, sdim, Ordering::byNODES);
      mesh.Transform([&](const Vector &x, Vector &y)
      {
         // In-plane perturbation that vanishes on the boundary, then embed
         Vector xi(dim);
         for (int d = 0; d < dim; d++) { xi(d) = x(d); }
         real_t bump = sin(M_PI * x(0));
         if (dim == 2) { bump *= sin(M_PI * x(1)); }
         xi(0) += 0.05 * bump;
         if (dim == 2) { xi(1) -= 0.04 * bump; }
         y.SetSize(sdim);
         A.Mult(xi, y);
      });
      REQUIRE(mesh.SpaceDimension() == sdim);

      const IntegrationRule &ir = IntRules.Get(mesh.GetElementGeometry(0), 10);

      H1_FECollection fec(order, dim);
      FiniteElementSpace fes(&mesh, &fec);
      FiniteElementSpace vfes(&mesh, &fec, sdim);

      FunctionCoefficient u_coef([&](const Vector &x) { return a * x + 0.3; });
      GridFunction u(&fes);
      u.ProjectCoefficient(u_coef);

      MixedBilinearForm G(&fes, &vfes);
      BilinearFormIntegrator *gi = new GradientIntegrator();
      gi->SetIntRule(&ir);
      G.AddDomainIntegrator(gi);
      G.Assemble();
      G.Finalize();

      BilinearForm M(&vfes);
      BilinearFormIntegrator *mi = new VectorMassIntegrator();
      mi->SetIntRule(&ir);
      M.AddDomainIntegrator(mi);
      M.Assemble();
      M.Finalize();

      Vector b(vfes.GetVSize());
      G.Mult(u, b);

      GridFunction g(&vfes);
      g = 0.0;
      GSSmoother S(M.SpMat());
      PCG(M.SpMat(), S, b, g, 0, 1000, 1e-26, 0.0);

      VectorConstantCoefficient Pa_coef(Pa);
      REQUIRE(g.ComputeL2Error(Pa_coef) < 1e-10);
   }
}

TEST_CASE("Embedded Surface Gradient",
          "[GradientIntegrator]")
{
   // On a curved surface, (q grad u, v) for v in [H1]^3 must agree with its
   // components (q e_i . grad u, v_i), assembled independently with
   // MixedDirectionalDerivativeIntegrator.
   const int order = 2;
   const real_t tol = 1e-12;

   for (int type = (int) Element::TRIANGLE;
        type <= (int) Element::QUADRILATERAL;
        type++)
   {
      Mesh *mesh = GetCylMesh(type);
      mesh->SetCurvature(3);
      mesh->Transform(trans_skew_cyl);

      const int dim = mesh->Dimension();
      const int sdim = mesh->SpaceDimension();
      const IntegrationRule &ir = IntRules.Get(mesh->GetElementGeometry(0), 10);

      H1_FECollection fec(order, dim);
      FiniteElementSpace fes(mesh, &fec);
      FiniteElementSpace vfes(mesh, &fec, sdim);
      const int n = fes.GetVSize();

      FunctionCoefficient q([](const Vector &x)
      {
         return 1.0 + x(0) * x(0) + 0.5 * x(1) * x(2);
      });

      MixedBilinearForm G(&fes, &vfes);
      BilinearFormIntegrator *gi = new GradientIntegrator(q);
      gi->SetIntRule(&ir);
      G.AddDomainIntegrator(gi);
      G.Assemble();
      G.Finalize();

      Vector x(n), Gx(vfes.GetVSize()), Bx(n);
      x.Randomize(1);
      G.Mult(x, Gx);
      const real_t scale = Gx.Normlinf();
      REQUIRE(scale > 0.0);

      for (int i = 0; i < sdim; i++)
      {
         Vector e(sdim);
         e = 0.0;
         e(i) = 1.0;
         VectorConstantCoefficient e_coef(e);
         ScalarVectorProductCoefficient qe(q, e_coef);

         MixedBilinearForm B(&fes, &fes);
         BilinearFormIntegrator *di =
            new MixedDirectionalDerivativeIntegrator(qe);
         di->SetIntRule(&ir);
         B.AddDomainIntegrator(di);
         B.Assemble();
         B.Finalize();

         B.Mult(x, Bx);
         Vector Gx_i(Gx, i * n, n);
         Bx -= Gx_i;
         REQUIRE(Bx.Normlinf() < tol * scale);
      }

      // The tangential gradient of a constant vanishes
      Vector one(n);
      one = 1.0;
      G.Mult(one, Gx);
      REQUIRE(Gx.Normlinf() < tol * scale);

      delete mesh;
   }
}
  
TEST_CASE("Embedded surface diffusion element vector",
          "[DiffusionIntegrator]")
{
   // Use a square with W = 4 since W = 1 would hide a scaling error.
   Mesh mesh(2, 4, 1, 0, 3);
   mesh.AddVertex(0.0, 0.0, 0.0);
   mesh.AddVertex(2.0, 0.0, 0.0);
   mesh.AddVertex(2.0, 2.0, 0.0);
   mesh.AddVertex(0.0, 2.0, 0.0);
   mesh.AddQuad(0, 1, 2, 3);
   mesh.FinalizeQuadMesh(1, 0, true);

   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);
   FunctionCoefficient x([](const Vector &p) { return p(0); });
   GridFunction u(&fes);
   u.ProjectCoefficient(x);

   Array<int> dofs;
   fes.GetElementDofs(0, dofs);
   Vector ue, y_mat(dofs.Size()), y_vec;
   u.GetSubVector(dofs, ue);

   const FiniteElement &fe = *fes.GetFE(0);
   ElementTransformation &Tr = *fes.GetElementTransformation(0);
   ConstantCoefficient one(1.0);
   DiffusionIntegrator integ(one);
   DenseMatrix A;
   integ.AssembleElementMatrix(fe, Tr, A);
   A.Mult(ue, y_mat);
   integ.AssembleElementVector(fe, Tr, ue, y_vec);

   const real_t energy = ue * y_mat;
   CAPTURE(energy, ue * y_vec);
   y_vec -= y_mat;
   const real_t tol = 100 * std::numeric_limits<real_t>::epsilon();
   REQUIRE(energy == Approx(4.0).epsilon(tol));
   REQUIRE(y_vec.Normlinf() < tol);
}

Mesh * GetCylMesh(int type)
{
   Mesh * mesh = NULL;

   if (type == (int) Element::TRIANGLE)
   {
      mesh = new Mesh(2, 12, 16, 8, 3);

      mesh->AddVertex(-1.0, -1.0, 0.0);
      mesh->AddVertex( 1.0, -1.0, 0.0);
      mesh->AddVertex( 1.0,  1.0, 0.0);
      mesh->AddVertex(-1.0,  1.0, 0.0);
      mesh->AddVertex(-1.0, -1.0, 1.0);
      mesh->AddVertex( 1.0, -1.0, 1.0);
      mesh->AddVertex( 1.0,  1.0, 1.0);
      mesh->AddVertex(-1.0,  1.0, 1.0);
      mesh->AddVertex( 0.0, -1.0, 0.5);
      mesh->AddVertex( 1.0,  0.0, 0.5);
      mesh->AddVertex( 0.0,  1.0, 0.5);
      mesh->AddVertex(-1.0,  0.0, 0.5);

      mesh->AddTriangle(0, 1, 8);
      mesh->AddTriangle(1, 5, 8);
      mesh->AddTriangle(5, 4, 8);
      mesh->AddTriangle(4, 0, 8);
      mesh->AddTriangle(1, 2, 9);
      mesh->AddTriangle(2, 6, 9);
      mesh->AddTriangle(6, 5, 9);
      mesh->AddTriangle(5, 1, 9);
      mesh->AddTriangle(2, 3, 10);
      mesh->AddTriangle(3, 7, 10);
      mesh->AddTriangle(7, 6, 10);
      mesh->AddTriangle(6, 2, 10);
      mesh->AddTriangle(3, 0, 11);
      mesh->AddTriangle(0, 4, 11);
      mesh->AddTriangle(4, 7, 11);
      mesh->AddTriangle(7, 3, 11);

      mesh->AddBdrSegment(0, 1, 1);
      mesh->AddBdrSegment(1, 2, 1);
      mesh->AddBdrSegment(2, 3, 1);
      mesh->AddBdrSegment(3, 0, 1);
      mesh->AddBdrSegment(5, 4, 2);
      mesh->AddBdrSegment(6, 5, 2);
      mesh->AddBdrSegment(7, 6, 2);
      mesh->AddBdrSegment(4, 7, 2);
   }
   else if (type == (int) Element::QUADRILATERAL)
   {
      mesh = new Mesh(2, 8, 4, 8, 3);

      mesh->AddVertex(-1.0, -1.0, 0.0);
      mesh->AddVertex( 1.0, -1.0, 0.0);
      mesh->AddVertex( 1.0,  1.0, 0.0);
      mesh->AddVertex(-1.0,  1.0, 0.0);
      mesh->AddVertex(-1.0, -1.0, 1.0);
      mesh->AddVertex( 1.0, -1.0, 1.0);
      mesh->AddVertex( 1.0,  1.0, 1.0);
      mesh->AddVertex(-1.0,  1.0, 1.0);

      mesh->AddQuad(0, 1, 5, 4);
      mesh->AddQuad(1, 2, 6, 5);
      mesh->AddQuad(2, 3, 7, 6);
      mesh->AddQuad(3, 0, 4, 7);

      mesh->AddBdrSegment(0, 1, 1);
      mesh->AddBdrSegment(1, 2, 1);
      mesh->AddBdrSegment(2, 3, 1);
      mesh->AddBdrSegment(3, 0, 1);
      mesh->AddBdrSegment(5, 4, 2);
      mesh->AddBdrSegment(6, 5, 2);
      mesh->AddBdrSegment(7, 6, 2);
      mesh->AddBdrSegment(4, 7, 2);
   }
   else
   {
      MFEM_ABORT("Unrecognized mesh type " << type << "!");
   }
   mesh->FinalizeTopology();

   return mesh;
}

void trans_skew_cyl(const Vector &x, Vector &r)
{
   r.SetSize(3);

   double tol = 1e-6;
   double theta = 0.0;
   if (fabs(x[1] + 1.0) < tol)
   {
      theta = 0.25 * M_PI * (x[0] - 2.0);
   }
   else if (fabs(x[0] - 1.0) < tol)
   {
      theta = 0.25 * M_PI * x[1];
   }
   else if (fabs(x[1] - 1.0) < tol)
   {
      theta = 0.25 * M_PI * (2.0 - x[0]);
   }
   else if (fabs(x[0] + 1.0) < tol)
   {
      theta = 0.25 * M_PI * (4.0 - x[1]);
   }
   else
   {
      mfem::out << "side not recognized "
                << x[0] << " " << x[1] << " " << x[2] << std::endl;
   }

   r[0] = cos(theta);
   r[1] = sin(theta);
   r[2] = 0.25 * (2.0 * x[2] - 1.0) * (r[0] + 2.0);
}

void sigmaFunc(const Vector &x, DenseMatrix &s)
{
   s.SetSize(3);
   double a = 17.0 - 2.0 * x[0] * (1.0 + x[0]);
   s(0,0) = 0.5 + x[0] * x[0] * (8.0 / a - 0.5);
   s(0,1) = x[0] * x[1] * (8.0 / a - 0.5);
   s(0,2) = 0.0;
   s(1,0) = s(0,1);
   s(1,1) = 0.5 * x[0] * x[0] + 8.0 * x[1] * x[1] / a;
   s(1,2) = 0.0;
   s(2,0) = 0.0;
   s(2,1) = 0.0;
   s(2,2) = a / 32.0;
}

} // namespace surf_blf

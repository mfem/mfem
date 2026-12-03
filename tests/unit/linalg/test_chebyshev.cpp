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
#include <limits>

using namespace mfem;

TEST_CASE("GeneralChebyshevSmoother", "[Chebyshev]")
{
   const ChebyshevKind kinds[] =
   {
      ChebyshevKind::First, ChebyshevKind::Second,
      ChebyshevKind::Third, ChebyshevKind::Fourth
   };
   // Coefficients of T_3, U_3, V_3, and W_3 in ascending powers of z.
   const real_t polynomials[][4] =
   {
      { 0, -3,  0, 4},
      { 0, -4,  0, 8},
      { 1, -4, -4, 8},
      {-1, -4,  4, 8}
   };
   const auto evaluate = [](const real_t *c, real_t z)
   {
      return c[0] + z * (c[1] + z * (c[2] + z * c[3]));
   };

   const real_t upper = 4;
   const real_t tolerance = 64 * std::numeric_limits<real_t>::epsilon();
   DenseMatrix A(3);
   A = 0.0;
   A(0, 0) = 1.5;
   A(1, 1) = 2.5;
   A(2, 2) = 3.5;
   Vector ones(3), y(3);
   ones = 1.0;
   Array<int> ess_tdofs;
   OperatorJacobiSmoother B(ones, ess_tdofs);
   for (const real_t lower : {real_t(0), real_t(1)})
   {
      for (int kind = 0; kind < 4; ++kind)
      {
         CAPTURE(lower, kind);
         const auto coeffs = ComputeChebyshevCoefficients(3, lower, upper,
                                                          kinds[kind]);
         REQUIRE(coeffs.Size() == 3);
         GeneralChebyshevSmoother smoother(A, B, coeffs);
         smoother.Mult(ones, y);

         const real_t z0 = (upper + lower) / (upper - lower);
         const real_t normalization = evaluate(polynomials[kind], z0);
         for (int i = 0; i < y.Size(); ++i)
         {
            const real_t lambda = A(i, i);
            const real_t z = z0 - 2 * lambda / (upper - lower);
            const real_t expected = evaluate(polynomials[kind], z) / normalization;
            REQUIRE(1 - lambda * y[i] == MFEM_Approx(expected, tolerance));
         }
      }
   }
}

TEST_CASE("OperatorChebyshevSmoother", "[Chebyshev symmetry]")
{
   for (int order = 2; order < 5; ++order)
   {
      const int cheb_order = 2;

      Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
      FiniteElementCollection *fec = new H1_FECollection(order, 3);
      FiniteElementSpace fespace(&mesh, fec);
      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;
      Array<int> ess_tdof_list;
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      BilinearForm aform(&fespace);
      aform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      aform.AddDomainIntegrator(new DiffusionIntegrator);
      aform.Assemble();
      OperatorPtr opr;
      opr.SetType(Operator::ANY_TYPE);
      aform.FormSystemMatrix(ess_tdof_list, opr);
      Vector diag(fespace.GetTrueVSize());
      aform.AssembleDiagonal(diag);

      Solver* smoother = new OperatorChebyshevSmoother(*opr, diag, ess_tdof_list,
                                                       cheb_order);

      int n = smoother->Width();
      Vector left(n);
      Vector right(n);
      int seed = (int) time(0);
      left.Randomize(seed);
      right.Randomize(seed + 2);

      // test that x^T S y = y^T S x
      Vector smooth(n);
      smooth = 0.0;
      smoother->Mult(right, smooth);
      double forward_val = left * smooth;
      smoother->Mult(left, smooth);
      double transpose_val = right * smooth;

      double error = fabs(forward_val - transpose_val) / fabs(forward_val);
      CAPTURE(order, error);
      REQUIRE(error < 1.e-13);

      delete smoother;
      delete fec;
   }
}

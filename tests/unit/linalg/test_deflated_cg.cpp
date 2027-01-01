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

namespace deflated_cg
{

/// 1D Laplacian -(k u')' with a variable coefficient k, Dirichlet ends.
SparseMatrix Laplacian1D(int n)
{
   SparseMatrix A(n);
   for (int i = 0; i <= n; i++)
   {
      // coefficient on the edge between nodes i-1 and i
      const real_t k = 1.0 + 0.9*std::sin(7.0*i/n);
      if (i > 0) { A.Add(i-1, i-1, k); }
      if (i < n) { A.Add(i, i, k); }
      if (i > 0 && i < n) { A.Add(i-1, i, -k); A.Add(i, i-1, -k); }
   }
   A.Finalize();
   return A;
}

real_t RelResidual(const Operator &A, const Vector &b, const Vector &x)
{
   Vector r(b.Size());
   A.Mult(x, r);
   r -= b;
   return r.Norml2()/b.Norml2();
}

TEST_CASE("DeflatedCGSolver without deflation equals CG", "[DeflatedCG]")
{
   SparseMatrix A = Laplacian1D(100);
   DSmoother jacobi(A);
   const bool use_prec = GENERATE(false, true);
   CAPTURE(use_prec);

   Vector b(A.Height()), x_cg(A.Height()), x_dcg(A.Height());
   b.Randomize(1);

   CGSolver cg;
   DeflatedCGSolver dcg;
   dcg.SetDeflationSize(0);
   for (IterativeSolver *s : { (IterativeSolver*)&cg, (IterativeSolver*)&dcg })
   {
      s->SetOperator(A);
      if (use_prec) { s->SetPreconditioner(jacobi); }
      s->SetRelTol(1e-10);
      s->SetMaxIter(1000);
   }
   x_cg = 0.0;
   x_dcg = 0.0;
   cg.Mult(b, x_cg);
   dcg.Mult(b, x_dcg);
   REQUIRE(dcg.GetConverged());
   // The same iteration up to roundoff
   REQUIRE(std::abs(dcg.GetNumIterations() - cg.GetNumIterations()) <= 1);
   x_dcg -= x_cg;
   REQUIRE(x_dcg.Normlinf() < 1e-8*x_cg.Normlinf());
   REQUIRE(dcg.GetDeflationSpaceSize() == 0);
}

TEST_CASE("DeflatedCGSolver with an exact deflation space", "[DeflatedCG]")
{
   // Diagonal matrix: 5 small eigenvalues, the rest in [1, 2]
   const int n = 200, k = 5;
   SparseMatrix A(n);
   for (int i = 0; i < n; i++)
   {
      A.Set(i, i, (i < k) ? 1e-4*(i+1) : 1.0 + real_t(i)/n);
   }
   A.Finalize();
   DenseMatrix W(n, k);
   W = 0.0;
   for (int j = 0; j < k; j++) { W(j, j) = 1.0 + j; } // scaled eigenvectors

   Vector b(n), x(n);
   b.Randomize(2);
   CGSolver cg;
   cg.SetOperator(A);
   cg.SetRelTol(1e-10);
   cg.SetMaxIter(1000);
   x = 0.0;
   cg.Mult(b, x);

   DeflatedCGSolver dcg;
   dcg.SetOperator(A);
   dcg.SetRelTol(1e-10);
   dcg.SetMaxIter(1000);
   dcg.SetRecycleSize(0); // keep W fixed
   dcg.SetDeflationSpace(W);
   x = 0.0;
   dcg.Mult(b, x);
   CAPTURE(cg.GetNumIterations(), dcg.GetNumIterations());
   REQUIRE(dcg.GetConverged());
   REQUIRE(RelResidual(A, b, x) < 1e-9);
   // The deflated spectrum is in [1, 2]: kappa = 2
   REQUIRE(dcg.GetNumIterations() <= 20);
   REQUIRE(cg.GetNumIterations() > dcg.GetNumIterations() + 10);
   REQUIRE(dcg.GetDeflationSpaceSize() == k);
}

TEST_CASE("DeflatedCGSolver recycling", "[DeflatedCG]")
{
   SparseMatrix A = Laplacian1D(400);
   DSmoother jacobi(A);
   const bool use_prec = GENERATE(false, true);
   CAPTURE(use_prec);

   DeflatedCGSolver dcg;
   dcg.SetOperator(A);
   if (use_prec) { dcg.SetPreconditioner(jacobi); }
   dcg.SetRelTol(1e-10);
   dcg.SetMaxIter(2000);
   dcg.SetDeflationSize(8);
   dcg.SetRecycleSize(16);

   const int num_solves = 8;
   Array<int> iters(num_solves);
   Vector b(A.Height()), x(A.Height());
   for (int s = 0; s < num_solves; s++)
   {
      b.Randomize(10 + s);
      b -= 0.5;
      x = 0.0;
      dcg.Mult(b, x);
      REQUIRE(dcg.GetConverged());
      REQUIRE(RelResidual(A, b, x) < 1e-8);
      REQUIRE(dcg.GetDeflationSpaceSize() <= 8);
      iters[s] = dcg.GetNumIterations();
   }
   CAPTURE(iters[0], iters[1], iters[num_solves-1]);
   REQUIRE(dcg.GetDeflationSpaceSize() == 8);
   // Recycling must pay off over the sequence. (The small eigenvalues of the
   // 1D Laplacian grow like j^2, without a gap, so 8 vectors give a moderate
   // gain: about 30% here.)
   REQUIRE(iters[num_solves-1] < 0.8*iters[0]);

   // A changed operator: A W is recomputed, the solves stay correct
   SparseMatrix A2(A);
   A2 *= 2.0;
   dcg.SetOperator(A2);
   if (use_prec) { dcg.SetPreconditioner(jacobi); }
   b.Randomize(100);
   x = 0.0;
   dcg.Mult(b, x);
   REQUIRE(dcg.GetConverged());
   REQUIRE(RelResidual(A2, b, x) < 1e-8);
}

TEST_CASE("DeflatedCGSolver recycling of the largest eigenvalues",
          "[DeflatedCG]")
{
   // Diagonal matrix with eigenvalues in [1, 2] and 10 large outliers, as for
   // FETI-type preconditioners (lambda_min >= 1, a few large eigenvalues)
   const int n = 300, num_out = 10;
   SparseMatrix A(n);
   for (int i = 0; i < n; i++)
   {
      A.Set(i, i, (i % 30 == 0) ? 1e3*(1 + i/30) : 1.0 + real_t(i)/n);
   }
   A.Finalize();

   DeflatedCGSolver dcg;
   dcg.SetOperator(A);
   dcg.SetRelTol(1e-10);
   dcg.SetMaxIter(1000);
   dcg.SetDeflationSize(num_out);
   dcg.SetRecycleSize(20);
   dcg.SetDeflationTarget(DeflatedCGSolver::DeflationTarget::LARGEST);

   const int num_solves = 6;
   Array<int> iters(num_solves);
   Vector b(n), x(n);
   for (int s = 0; s < num_solves; s++)
   {
      b.Randomize(20 + s);
      b -= 0.5;
      x = 0.0;
      dcg.Mult(b, x);
      REQUIRE(dcg.GetConverged());
      REQUIRE(RelResidual(A, b, x) < 1e-8);
      iters[s] = dcg.GetNumIterations();
   }
   CAPTURE(iters[0], iters[num_solves-1]);
   REQUIRE(iters[num_solves-1] < 0.7*iters[0]);

   // The deflation space captures the outliers: Rayleigh quotients >= 1e3
   const DenseMatrix &W = dcg.GetDeflationSpace();
   Vector w, Aw(n);
   for (int j = 0; j < W.Width(); j++)
   {
      Vector wj(const_cast<real_t*>(W.GetData()) + j*n, n);
      A.Mult(wj, Aw);
      REQUIRE((wj*Aw)/(wj*wj) > 0.9e3);
   }
}

} // namespace deflated_cg

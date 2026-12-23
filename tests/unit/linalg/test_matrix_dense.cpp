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
#include "linalg/dtensor.hpp"

using namespace mfem;

TEST_CASE("DenseMatrix init-list construction", "[DenseMatrix]")
{
   real_t ContigData[6] = {6.0, 5.0, 4.0, 3.0, 2.0, 1.0};
   DenseMatrix Contiguous(ContigData, 2, 3);

   DenseMatrix Nested(
   {
      {6.0, 4.0, 2.0},
      {5.0, 3.0, 1.0}
   });

   for (int i = 0; i < Contiguous.Height(); i++)
   {
      for (int j = 0; j < Contiguous.Width(); j++)
      {
         REQUIRE(Nested(i,j) == Contiguous(i,j));
      }
   }
}

TEST_CASE("DenseMatrix LinearSolve methods",
          "[DenseMatrix]")
{
   SECTION("singular_system")
   {
      constexpr int N = 3;

      DenseMatrix A(N);
      A.SetRow(0, 0.0);
      A.SetRow(1, 0.0);
      A.SetRow(2, 0.0);

      real_t X[3];

      REQUIRE_FALSE(LinearSolve(A,X));
   }

   SECTION("1x1_system")
   {
      constexpr int N = 1;
      DenseMatrix A(N);
      A(0,0) = 2;

      real_t X[1] = { 12 };

      REQUIRE(LinearSolve(A,X));
      REQUIRE(X[0] == MFEM_Approx(6));
   }

   SECTION("2x2_system")
   {
      constexpr int N = 2;

      DenseMatrix A(N);
      A(0,0) = 2.0; A(0,1) = 1.0;
      A(1,0) = 3.0; A(1,1) = 4.0;

      real_t X[2] = { 1, 14 };

      REQUIRE(LinearSolve(A,X));
      REQUIRE(X[0] == MFEM_Approx(-2));
      REQUIRE(X[1] == MFEM_Approx(5));
   }

   SECTION("3x3_system")
   {
      constexpr int N = 3;

      DenseMatrix A(N);
      A(0,0) = 4; A(0,1) =  5; A(0,2) = -2;
      A(1,0) = 7; A(1,1) = -1; A(1,2) =  2;
      A(2,0) = 3; A(2,1) =  1; A(2,2) =  4;

      real_t X[3] = { -14, 42, 28 };

      REQUIRE(LinearSolve(A,X));
      REQUIRE(X[0] == MFEM_Approx(4));
      REQUIRE(X[1] == MFEM_Approx(-4));
      REQUIRE(X[2] == MFEM_Approx(5));
   }

}

TEST_CASE("DenseMatrix A*B^T methods",
          "[DenseMatrix]")
{
   real_t tol = 1e-12;

   real_t AtData[6] = {6.0, 5.0,
                       4.0, 3.0,
                       2.0, 1.0
                      };
   real_t BtData[12] = {1.0, 3.0, 5.0, 7.0,
                        2.0, 4.0, 6.0, 8.0,
                        1.0, 2.0, 3.0, 5.0
                       };

   DenseMatrix A(AtData, 2, 3);
   DenseMatrix B(BtData, 4, 3);
   DenseMatrix C(2,4);

   SECTION("MultABt")
   {
      real_t BData[12] = {1.0, 2.0, 1.0,
                          3.0, 4.0, 2.0,
                          5.0, 6.0, 3.0,
                          7.0, 8.0, 5.0
                         };
      DenseMatrix Bt(BData, 3, 4);

      real_t CtData[8] = {16.0, 12.0,
                          38.0, 29.0,
                          60.0, 46.0,
                          84.0, 64.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      MultABt(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      Mult(A, Bt, Cexact);
      MultABt(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("MultADBt")
   {
      real_t DData[3] = {11.0, 7.0, 5.0};
      Vector D(DData, 3);

      real_t CtData[8] = {132.0, 102.0,
                          330.0, 259.0,
                          528.0, 416.0,
                          736.0, 578.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      MultADBt(A, D, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("AddMultABt")
   {
      real_t CtData[8] = {17.0, 17.0,
                          40.0, 35.0,
                          63.0, 53.0,
                          88.0, 72.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      C(0, 0) = 1.0; C(0, 1) = 2.0; C(0, 2) = 3.0; C(0, 3) = 4.0;
      C(1, 0) = 5.0; C(1, 1) = 6.0; C(1, 2) = 7.0; C(1, 3) = 8.0;

      AddMultABt(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      MultABt(A, B, C);
      C *= -1.0;
      AddMultABt(A, B, C);
      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("AddMultADBt")
   {
      real_t DData[3] = {11.0, 7.0, 5.0};
      Vector D(DData, 3);

      real_t CtData[8] = {133.0, 107.0,
                          332.0, 265.0,
                          531.0, 423.0,
                          740.0, 586.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      C(0, 0) = 1.0; C(0, 1) = 2.0; C(0, 2) = 3.0; C(0, 3) = 4.0;
      C(1, 0) = 5.0; C(1, 1) = 6.0; C(1, 2) = 7.0; C(1, 3) = 8.0;

      AddMultADBt(A, D, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      MultADBt(A, D, B, C);
      C *= -1.0;
      AddMultADBt(A, D, B, C);
      REQUIRE(C.MaxMaxNorm() < tol);

      DData[0] = 1.0; DData[1] = 1.0; DData[2] = 1.0;
      MultABt(A, B, C);
      C *= -1.0;
      AddMultADBt(A, D, B, C);
      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("AddMult_a_ABt")
   {
      real_t a = 3.0;

      real_t CtData[8] = { 49.0,  41.0,
                           116.0,  93.0,
                           183.0, 145.0,
                           256.0, 200.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      C(0, 0) = 1.0; C(0, 1) = 2.0; C(0, 2) = 3.0; C(0, 3) = 4.0;
      C(1, 0) = 5.0; C(1, 1) = 6.0; C(1, 2) = 7.0; C(1, 3) = 8.0;

      AddMult_a_ABt(a, A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      MultABt(A, B, C);
      AddMult_a_ABt(-1.0, A, B, C);

      REQUIRE(C.MaxMaxNorm() < tol);
   }
}

TEST_CASE("DenseMatrix A^T*B methods",
          "[DenseMatrix]")
{
   real_t tol = 1e-12;

   real_t AtData[6] = {6.0, 4.0, 2.0,
                       5.0, 3.0, 1.0
                      };
   real_t BtData[12] = {1.0, 2.0, 1.0,
                        3.0, 4.0, 2.0,
                        5.0, 6.0, 3.0,
                        7.0, 8.0, 5.0
                       };

   DenseMatrix A(AtData, 3, 2);
   DenseMatrix B(BtData, 3, 4);
   DenseMatrix C(2,4);

   SECTION("MultAtB")
   {
      real_t AData[6] = {6.0, 5.0,
                         4.0, 3.0,
                         2.0, 1.0
                        };
      DenseMatrix At(AData, 2, 3);

      real_t CtData[8] = {16.0, 12.0,
                          38.0, 29.0,
                          60.0, 46.0,
                          84.0, 64.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      MultAtB(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      Mult(At, B, Cexact);
      MultAtB(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("AddMultAtB")
   {
      real_t CtData[8] = {17.0, 17.0,
                          40.0, 35.0,
                          63.0, 53.0,
                          88.0, 72.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      C(0, 0) = 1.0; C(0, 1) = 2.0; C(0, 2) = 3.0; C(0, 3) = 4.0;
      C(1, 0) = 5.0; C(1, 1) = 6.0; C(1, 2) = 7.0; C(1, 3) = 8.0;

      AddMultAtB(A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      MultAtB(A, B, C);
      C *= -1.0;
      AddMultAtB(A, B, C);
      REQUIRE(C.MaxMaxNorm() < tol);
   }
   SECTION("AddMult_a_AtB")
   {
      real_t a = 3.0;

      real_t CtData[8] = { 49.0,  41.0,
                           116.0,  93.0,
                           183.0, 145.0,
                           256.0, 200.0
                         };
      DenseMatrix Cexact(CtData, 2, 4);

      C(0, 0) = 1.0; C(0, 1) = 2.0; C(0, 2) = 3.0; C(0, 3) = 4.0;
      C(1, 0) = 5.0; C(1, 1) = 6.0; C(1, 2) = 7.0; C(1, 3) = 8.0;

      AddMult_a_AtB(a, A, B, C);
      C.Add(-1.0, Cexact);

      REQUIRE(C.MaxMaxNorm() < tol);

      MultAtB(A, B, C);
      AddMult_a_AtB(-1.0, A, B, C);

      REQUIRE(C.MaxMaxNorm() < tol);
   }
}

TEST_CASE("AddMult_a_AAt", "[DenseMatrix]")
{
   // The widths 1..3 take the specialized branches, 4 and 5 the generic
   // fallback; the heights cover the element sizes the integrators use.
   const int widths[] = { 1, 2, 3, 4, 5 };
   const int heights[] = { 1, 3, 8, 27 };
   const real_t a = 0.37;

   for (const int w : widths)
   {
      for (const int h : heights)
      {
         DenseMatrix A(h, w), AAt(h, h), AAt_ref(h, h);
         for (int k = 0; k < w; k++)
         {
            for (int i = 0; i < h; i++)
            {
               A(i, k) = 0.5*(i + 1) - 0.25*k + 0.1*((i*k) % 5);
            }
         }
         // Non-zero initial value so the accumulation is exercised too.
         AAt = 1.0;
         AAt_ref = 1.0;

         AddMult_a_AAt(a, A, AAt);

         for (int i = 0; i < h; i++)
         {
            for (int j = 0; j < h; j++)
            {
               real_t d = 0.;
               for (int k = 0; k < w; k++) { d += A(i, k)*A(j, k); }
               AAt_ref(i, j) += a*d;
            }
         }

         AAt.Add(-1.0, AAt_ref);
         REQUIRE(AAt.MaxMaxNorm() < 1e-12);
      }
   }
}

TEST_CASE("LUFactors RightSolve", "[DenseMatrix]")
{
   real_t tol = 1e-12;

   // Zero on diagonal forces non-trivial pivot
   real_t AData[9] = { 0.0, 0.0, 3.0, 2.0, 2.0, 2.0, 2.0, 0.0, 4.0 };
   real_t BData[6] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
   int ipiv[3];

   DenseMatrix A(AData, 3, 3);
   DenseMatrix B(BData, 2, 3);

   DenseMatrixInverse Af1(A);
   DenseMatrix Ainv;
   Af1.GetInverseMatrix(Ainv);

   LUFactors Af2(AData, ipiv);
   Af2.Factor(3);

   DenseMatrix C(2,3);
   Mult(B, Ainv, C);
   Af2.RightSolve(3, 2, B.GetData());
   C -= B;

   REQUIRE(C.MaxMaxNorm() < tol);
}

TEST_CASE("Batched Linear Algebra",
          "[DenseMatrix][GPU]")
{
   auto backend = GENERATE(BatchedLinAlg::NATIVE,
                           BatchedLinAlg::GPU_BLAS,
                           BatchedLinAlg::MAGMA);
   // Skip unavailable backends
   if (!BatchedLinAlg::IsAvailable(backend)) { return; }
   CAPTURE(backend);

   const int n = 3;
   const int n_mat = 4;
   const int n_rhs = 2;

   DenseTensor A_batch(n, n, n_mat);
   DenseTensor A_inv_batch(n, n, n_mat);
   Vector x_batch(n * n_rhs * n_mat), y_batch(n * n_rhs * n_mat);
   std::vector<DenseMatrix> As;
   std::vector<DenseMatrix> xs, ys;
   As.reserve(n_mat);

   int seed = 1;
   for (int i = 0; i < n_mat; ++i)
   {
      As.emplace_back(n, n);
      xs.emplace_back(n, n_rhs);
      for (int j = 0; j < n_rhs; ++j)
      {
         Vector col;
         xs.back().GetColumnReference(j, col);
         col.Randomize(seed++);
         for (int k = 0; k < n; ++k)
         {
            x_batch[k + j*n + i*n*n_rhs] = xs.back()(k, j);
         }
      }
      for (int j = 0; j < n; ++j)
      {
         Vector col;
         As.back().GetColumnReference(j, col);
         col.Randomize(seed++);
         As.back()(j, j) += n + 1; // Ensure invertible
      }
      ys.emplace_back(n, n_rhs);
      ys.back() = 0.0;
      AddMult_a(1.5, As.back(), xs.back(), ys.back());
      A_batch(i) = As.back();
      A_inv_batch(i) = As.back();
   }

   // Test batched matrix-vector products
   y_batch = 0.0;
   BatchedLinAlg::Get(backend).AddMult(A_batch, x_batch, y_batch, 1.5, 1.0);
   y_batch.HostReadWrite();
   for (int i = 0; i < n_mat; ++i)
   {
      for (int j = 0; j < n_rhs; ++j)
      {
         for (int k = 0; k < n; ++k)
         {
            REQUIRE(y_batch[k + j*n + i*n*n_rhs] == MFEM_Approx(ys[i](k, j)));
         }
      }
   }

   // Test batched transposed matrix-vector products
   for (int i = 0; i < n_mat; ++i)
   {
      ys[i] = 0.0;
      // AddMult_a_AtB(1.5, As[i], xs[i], ys[i]);
      AddMult_a_AtB(1.5, As[i], xs[i], ys[i]);
   }
   const BatchedLinAlg::Op op = BatchedLinAlg::Op::T;
   y_batch = 0.0;
   BatchedLinAlg::Get(backend).AddMult(A_batch, x_batch, y_batch, 1.5, 1.0, op);
   y_batch.HostReadWrite();
   for (int i = 0; i < n_mat; ++i)
   {
      for (int j = 0; j < n_rhs; ++j)
      {
         for (int k = 0; k < n; ++k)
         {
            REQUIRE(y_batch[k + j*n + i*n*n_rhs] == MFEM_Approx(ys[i](k, j)));
         }
      }
   }

   // Test batched LU factorization and solve
   Array<int> P;
   BatchedLinAlg::Get(backend).LUFactor(A_batch, P);
   BatchedLinAlg::Get(backend).LUSolve(A_batch, P, x_batch);
   for (int i = 0; i < n_mat; ++i)
   {
      DenseMatrixInverse Ai_inv(As[i]);
      Ai_inv.Mult(xs[i]);
   }
   x_batch.HostReadWrite();
   for (int i = 0; i < n_mat; ++i)
   {
      for (int j = 0; j < n_rhs; ++j)
      {
         for (int k = 0; k < n; ++k)
         {
            REQUIRE(x_batch[k + j*n + i*n*n_rhs] == MFEM_Approx(xs[i](k, j), 1e-10));
         }
      }
   }

   // Test batched matrix inverse
   BatchedLinAlg::Get(backend).Invert(A_inv_batch);
   A_inv_batch.HostReadWrite();
   Vector output_col(n);
   Vector col;
   for (int i = 0; i < n_mat; ++i)
   {
      DenseMatrix Ai_inv(A_inv_batch(i));
      for (int j = 0; j < n; ++j)
      {
         output_col = 0.0;
         As[i].GetColumnReference(j, col);
         Ai_inv.Mult(col, output_col);
         for (int k = 0; k < n; ++k)
         {
            if (j == k)
            {
               REQUIRE(output_col(k) == MFEM_Approx(1.0));
            }
            else
            {
               REQUIRE(output_col(k) == MFEM_Approx(0.0));
            }
         }
      }
   }
}

#ifdef MFEM_USE_EXCEPTIONS
namespace
{

DenseTensor MakeSingularBatchedMatrices()
{
   const int n = 3;
   const int n_mat = 3;

   DenseTensor A_batch(n, n, n_mat);
   for (int i = 0; i < n_mat; ++i)
   {
      DenseMatrix &A = A_batch(i);
      A = 0.0;
      for (int j = 0; j < n; ++j)
      {
         A(j, j) = 2.0 + i + j;
      }
   }

   DenseMatrix &singular = A_batch(1);
   singular = 0.0;
   singular(0, 0) = 1.0;
   singular(2, 2) = 1.0;

   return A_batch;
}

}

TEST_CASE("Batched LU factorization failure handling",
          "[DenseMatrix][GPU]")
{
   auto backend = GENERATE(BatchedLinAlg::NATIVE,
                           BatchedLinAlg::GPU_BLAS,
                           BatchedLinAlg::MAGMA);
   if (!BatchedLinAlg::IsAvailable(backend)) { return; }
   CAPTURE(backend);

   SECTION("LUFactor")
   {
      DenseTensor A_batch = MakeSingularBatchedMatrices();
      Array<int> P;
      REQUIRE_THROWS_WITH(BatchedLinAlg::Get(backend).LUFactor(A_batch, P),
                          Catch::Matchers::Contains(
                             "Batch LU factorization failed"));
   }

   SECTION("Invert")
   {
      DenseTensor A_batch = MakeSingularBatchedMatrices();
      REQUIRE_THROWS_WITH(BatchedLinAlg::Get(backend).Invert(A_batch),
                          Catch::Matchers::Contains(
                             "Batch LU factorization failed"));
   }
}
#endif

TEST_CASE("DenseTensor copy", "[DenseMatrix][DenseTensor]")
{
   DenseTensor t1(2,3,4);
   for (int i=0; i<t1.TotalSize(); ++i)
   {
      t1.Data()[i] = i;
   }
   DenseTensor t2(t1);
   DenseTensor t3;
   t3 = t1;
   REQUIRE(t2.SizeI() == t1.SizeI());
   REQUIRE(t2.SizeJ() == t1.SizeJ());
   REQUIRE(t2.SizeK() == t1.SizeK());

   REQUIRE(t3.SizeI() == t1.SizeI());
   REQUIRE(t3.SizeJ() == t1.SizeJ());
   REQUIRE(t3.SizeK() == t1.SizeK());

   REQUIRE(t2.Data() != t1.Data());
   REQUIRE(t3.Data() != t1.Data());

   for (int i=0; i<t1.TotalSize(); ++i)
   {
      REQUIRE(t2.Data()[i] == t1.Data()[i]);
      REQUIRE(t3.Data()[i] == t1.Data()[i]);
   }
}

TEST_CASE("DenseMatrixStack", "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> ni{2, 3};
   Array<int> nj{2, 3};
   DenseMatrixStack matrices(ni, nj, 2);

   REQUIRE(matrices.SizeK() == 2);
   REQUIRE(matrices.SizeI(0) == 2);
   REQUIRE(matrices.SizeJ(1) == 3);
   REQUIRE(matrices.TotalSize() == 13);

   for (int i = 0; i < matrices.TotalSize(); i++)
   {
      matrices.Data()[i] = i + 1;
   }
   REQUIRE(matrices(1, 1, 0) == 4.0);
   REQUIRE(matrices(2, 2, 1) == 13.0);
   REQUIRE(matrices.HostRead()[12] == 13.0);

   DenseMatrixStack copy;
   copy = matrices;
   REQUIRE(copy.Data() != matrices.Data());
   REQUIRE(copy.SizeI(0) == 2);
   REQUIRE(copy.SizeJ(1) == 3);
   REQUIRE(copy(2, 2, 1) == 13.0);
   matrices(0, 0, 0) = -1.0;
   REQUIRE(copy(0, 0, 0) == 1.0);

   matrices = 2.0;
   for (int i = 0; i < matrices.TotalSize(); i++)
   {
      REQUIRE(matrices.Data()[i] == 2.0);
   }

   Array<int> one{1};
   DenseMatrixStack other(one, one, 1);
   other(0, 0, 0) = 9.0;
   matrices.Swap(other);
   REQUIRE(matrices.SizeK() == 1);
   REQUIRE(matrices.SizeI(0) == 1);
   REQUIRE(matrices(0, 0, 0) == 9.0);
   REQUIRE(other.SizeK() == 2);
   REQUIRE(other.TotalSize() == 13);
   REQUIRE(other(2, 2, 1) == 2.0);
}

TEST_CASE("DenseMatrixStack Swap", "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> external_ni{1, 2};
   Array<int> external_nj{2, 1};
   real_t external_data[] = {1.0, 2.0, 3.0, 4.0};
   DenseMatrixStack external(external_data, external_ni, external_nj, 2);

   Array<int> owning_ni{2, 1, 3};
   Array<int> owning_nj{1, 3, 1};
   DenseMatrixStack owning(owning_ni, owning_nj, 3);
   for (int i = 0; i < owning.TotalSize(); i++)
   {
      owning.Data()[i] = 10.0 + i;
   }

   real_t *external_ptr = external.Data();
   real_t *owning_ptr = owning.Data();
   external.Swap(owning);

   REQUIRE(external.Data() == owning_ptr);
   REQUIRE(external.SizeK() == 3);
   REQUIRE(external.SizeI(0) == 2);
   REQUIRE(external.SizeJ(1) == 3);
   REQUIRE(external.SizeI(2) == 3);
   REQUIRE(external.TotalSize() == 8);
   REQUIRE(external(0, 0, 0) == 10.0);
   REQUIRE(external(0, 2, 1) == 14.0);
   REQUIRE(external(2, 0, 2) == 17.0);

   REQUIRE(owning.Data() == external_ptr);
   REQUIRE(owning.SizeK() == 2);
   REQUIRE(owning.SizeI(0) == 1);
   REQUIRE(owning.SizeJ(0) == 2);
   REQUIRE(owning.SizeI(1) == 2);
   REQUIRE(owning.SizeJ(1) == 1);
   REQUIRE(owning.TotalSize() == 4);
   REQUIRE(owning(0, 1, 0) == 2.0);
   REQUIRE(owning(1, 0, 1) == 4.0);

   owning(1, 0, 1) = -1.0;
   REQUIRE(external_data[3] == -1.0);
}

TEST_CASE("DenseMatrixStack copy assignment to external data",
          "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> source_ni{2, 1};
   Array<int> source_nj{1, 2};
   DenseMatrixStack source(source_ni, source_nj, 2);
   for (int i = 0; i < source.TotalSize(); i++)
   {
      source.Data()[i] = 10.0 + i;
   }

   Array<int> target_ni{1, 2};
   Array<int> target_nj{2, 1};
   real_t target_data[] = {-1.0, -1.0, -1.0, -1.0};
   DenseMatrixStack target(target_data, target_ni, target_nj, 2);
   real_t *target_ptr = target.Data();

   target = source;

   REQUIRE(target.Data() == target_ptr);
   REQUIRE(target.SizeK() == 2);
   REQUIRE(target.SizeI(0) == 2);
   REQUIRE(target.SizeJ(0) == 1);
   REQUIRE(target.SizeI(1) == 1);
   REQUIRE(target.SizeJ(1) == 2);
   REQUIRE(target.TotalSize() == 4);
   REQUIRE(target(0, 0, 0) == 10.0);
   REQUIRE(target(1, 0, 0) == 11.0);
   REQUIRE(target(0, 0, 1) == 12.0);
   REQUIRE(target(0, 1, 1) == 13.0);
   REQUIRE(target_data[3] == 13.0);
}

TEST_CASE("DenseMatrixStack Clear", "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> ni{2, 1};
   Array<int> nj{3, 2};
   DenseMatrixStack matrices(ni, nj, 2);
   REQUIRE(matrices.MemoryUsage() > 0);

   matrices.Clear();

   REQUIRE(matrices.SizeK() == 0);
   REQUIRE(matrices.TotalSize() == 0);
   REQUIRE(matrices.Data() == nullptr);
   REQUIRE(matrices.MemoryUsage() == 0);
}

TEST_CASE("DenseMatrixStack move operations", "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> ni{2, 1};
   Array<int> nj{1, 2};
   DenseMatrixStack source(ni, nj, 2);
   for (int i = 0; i < source.TotalSize(); i++)
   {
      source.Data()[i] = 10.0 + i;
   }

   DenseMatrixStack constructed(std::move(source));
   REQUIRE(source.SizeK() == 0);
   REQUIRE(source.TotalSize() == 0);
   REQUIRE(constructed.SizeK() == 2);
   REQUIRE(constructed(1, 0, 0) == 11.0);
   REQUIRE(constructed(0, 1, 1) == 13.0);

   DenseMatrixStack assigned;
   assigned = std::move(constructed);
   REQUIRE(constructed.SizeK() == 0);
   REQUIRE(constructed.TotalSize() == 0);
   REQUIRE(assigned.SizeK() == 2);
   REQUIRE(assigned(1, 0, 0) == 11.0);
   REQUIRE(assigned(0, 1, 1) == 13.0);
}

TEST_CASE("DenseMatrixStack external Memory alias",
          "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> ni{1, 2};
   Array<int> nj{2, 1};
   Array<real_t> storage{1.0, 2.0, 3.0, 4.0};
   DenseMatrixStack matrices;
   matrices.NewMemoryAndSize(storage.GetMemory(), ni, nj, 2, false);

   REQUIRE(matrices.Data() == storage.GetData());
   REQUIRE(matrices(0, 1, 0) == 2.0);
   REQUIRE(matrices(1, 0, 1) == 4.0);

   matrices(1, 0, 1) = -1.0;
   matrices.Clear();
   REQUIRE(storage[3] == -1.0);
}

TEST_CASE("DenseMatrixStack SetSize with external data",
          "[DenseMatrix][DenseMatrixStack]")
{
   real_t external_data[8] = {};
   DenseMatrixStack matrices;
   matrices.UseExternalData(external_data, 2, 2, 2);

   matrices.SetSize(1, 2, 2);
   REQUIRE(matrices.Data() == external_data);
   REQUIRE_FALSE(matrices.GetMemory().OwnsHostPtr());
   REQUIRE(matrices.TotalSize() == 4);

   Array<int> widths{1, 3};
   matrices.SetSize(2, widths, 2);
   REQUIRE(matrices.Data() == external_data);
   REQUIRE_FALSE(matrices.GetMemory().OwnsHostPtr());
   REQUIRE(matrices.GetData(1) == external_data + 2);

   Array<int> heights{1, 2};
   matrices.SetSize(heights, 2, 2);
   REQUIRE(matrices.Data() == external_data);
   REQUIRE_FALSE(matrices.GetMemory().OwnsHostPtr());
   REQUIRE(matrices.GetData(1) == external_data + 2);

   matrices.SetSize(heights, widths, 2);
   REQUIRE(matrices.Data() == external_data);
   REQUIRE_FALSE(matrices.GetMemory().OwnsHostPtr());
   REQUIRE(matrices.GetData(1) == external_data + 1);

   matrices.SetSize(3, 3, 1);
   REQUIRE(matrices.Data() != external_data);
   REQUIRE(matrices.GetMemory().OwnsHostPtr());
   REQUIRE(matrices.TotalSize() == 9);
}

TEST_CASE("DenseMatrixStack AddMult", "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> n{2, 3};
   DenseMatrixStack matrices(n, n, 2);
   matrices = 0.0;
   matrices(0, 0, 0) = 1.0;
   matrices(1, 1, 0) = 2.0;
   matrices(0, 0, 1) = 3.0;
   matrices(1, 1, 1) = 4.0;
   matrices(2, 2, 1) = 5.0;

   Table elem_dof;
   elem_dof.MakeI(2);
   elem_dof.AddColumnsInRow(0, 2);
   elem_dof.AddColumnsInRow(1, 3);
   elem_dof.MakeJ();
   const int dofs0[] = {0, 1};
   const int dofs1[] = {2, 3, 4};
   elem_dof.AddConnections(0, dofs0, 2);
   elem_dof.AddConnections(1, dofs1, 3);
   elem_dof.ShiftUpI();

   Vector x{1.0, 2.0, 3.0, 4.0, 5.0};
   Vector y(5);
   y = 0.0;
   matrices.AddMult(elem_dof, x, y);

   REQUIRE(y(0) == 1.0);
   REQUIRE(y(1) == 4.0);
   REQUIRE(y(2) == 9.0);
   REQUIRE(y(3) == 16.0);
   REQUIRE(y(4) == 25.0);
}

TEST_CASE("DenseMatrixStack rectangular AddMult",
          "[DenseMatrix][DenseMatrixStack]")
{
   Array<int> ni{2, 1};
   Array<int> nj{3, 2};
   DenseMatrixStack matrices(ni, nj, 2);
   matrices(0, 0, 0) = 1.0;
   matrices(1, 0, 0) = 4.0;
   matrices(0, 1, 0) = 2.0;
   matrices(1, 1, 0) = 5.0;
   matrices(0, 2, 0) = 3.0;
   matrices(1, 2, 0) = 6.0;
   matrices(0, 0, 1) = 7.0;
   matrices(0, 1, 1) = 8.0;

   Table domain_dof;
   domain_dof.MakeI(2);
   domain_dof.AddColumnsInRow(0, 3);
   domain_dof.AddColumnsInRow(1, 2);
   domain_dof.MakeJ();
   const int domain0[] = {0, 1, 2};
   const int domain1[] = {3, 4};
   domain_dof.AddConnections(0, domain0, 3);
   domain_dof.AddConnections(1, domain1, 2);
   domain_dof.ShiftUpI();

   Table range_dof;
   range_dof.MakeI(2);
   range_dof.AddColumnsInRow(0, 2);
   range_dof.AddColumnsInRow(1, 1);
   range_dof.MakeJ();
   const int range0[] = {5, 6};
   const int range1[] = {7};
   range_dof.AddConnections(0, range0, 2);
   range_dof.AddConnections(1, range1, 1);
   range_dof.ShiftUpI();

   Vector x{1.0, 2.0, 3.0, 4.0, 5.0};
   Vector y(8);
   y = 0.0;
   matrices.AddMult(domain_dof, x, range_dof, y);

   REQUIRE(y(5) == 14.0);
   REQUIRE(y(6) == 32.0);
   REQUIRE(y(7) == 68.0);
}

TEST_CASE("MatrixInverse", "[DenseMatrix]")
{
   real_t tol = 1e-10;

   // Matrix A (SPD)
   DenseMatrix A(
   {
      {
         1.559453389560368e+00, 5.965183717114262e-01,
         1.903876670171460e+00, 1.384516640661015e+00
      },
      {
         5.965183717114262e-01, 3.656585217096903e-01,
         7.317620734480207e-01, 4.653402963736278e-01
      },
      {
         1.903876670171460e+00, 7.317620734480207e-01,
         2.706704015120572e+00, 1.697243809652791e+00
      },
      {
         1.384516640661015e+00, 4.653402963736278e-01,
         1.697243809652791e+00, 1.320372849564658e+00
      }
   });

   // RHS matrix B
   DenseMatrix B(
   {
      {
         6.175090593002799e-01, 9.989213039418627e-01,
         1.691674567847143e-01, 6.774773197526213e-01
      },
      {
         7.162984888260597e-01, 4.577976465165907e-01,
         8.477214625276694e-01, 3.907031906476549e-01
      },
      {
         5.953027962207859e-01, 1.037064248746427e-02,
         7.764894404084814e-01, 2.585226682834829e-01
      },
      {
         3.675754332095076e-02, 9.507296088377276e-01,
         3.587644396028470e-01, 5.723263850552165e-01
      }
   });

   // RHS vector x
   Vector x({1.920973609694743e-01,
             2.483675821733969e-01,
             2.753206172398688e-01,
             2.497813883310917e-01});

   SECTION("DenseMatrixInverse")
   {
      /** DenseMatrixInverse for an SPD matrix A
          treated as a general matrix */
      DenseMatrixInverse lu(A);
      /** DenseMatrixInverse for an SPD matrix A
          treated as an SPD matrix */
      DenseMatrixInverse chol(A,true);

      DenseMatrix invA1;
      lu.GetInverseMatrix(invA1);
      DenseMatrix invA2;
      chol.GetInverseMatrix(invA2);

      invA2-=invA1;
      /** Verify that the inverse matrices match
          i.e., (L L^t)^-1 = (L U)^-1  */
      REQUIRE(invA2.MaxMaxNorm() == MFEM_Approx(0.,tol));

      DenseMatrix B1(4), B2(4);
      lu.Mult(B,B1);
      chol.Mult(B,B2);
      B1-=B2;
      /** Verify that the linear solves match for a RHS matrix B
          i.e., (L L^t)^-1 * B = (L U)^-1 * B  */
      REQUIRE(B1.MaxMaxNorm() == MFEM_Approx(0.,tol));

      Vector y1(4), y2(4);
      lu.Mult(x,y1);
      chol.Mult(x,y2);
      y1-=y2;
      /** Verify that the linear solves match for a RHS vector x
          i.e., (L L^t)^-1 * x = (L U)^-1 * x  */
      REQUIRE(y1.Norml2() == MFEM_Approx(0.,tol));
   }

   SECTION("CholeskyFactors")
   {
      DenseMatrix A1(A);
      Array<int> ipiv(4);
      LUFactors lu(A1.GetData(), ipiv.GetData());
      lu.Factor(4);
      DenseMatrix B1(B);
      lu.RightSolve(4,4,B1.Data());

      DenseMatrix A2(A);
      CholeskyFactors chol(A2.GetData());
      chol.Factor(4);
      DenseMatrix B2(B);
      chol.RightSolve(4,4,B2.Data());

      B1-=B2;
      /** Verify that the right solves match
          i.e., B (L L^t)^-1 = B (L U)^-1  */
      REQUIRE(B1.MaxMaxNorm() == MFEM_Approx(0.,tol));

      // Exact L such that A = L L^t
      DenseMatrix L_exact(
      {
         {
            1.248780761206853e+00, 0.000000000000000e+00,
            0.000000000000000e+00, 0.000000000000000e+00
         },
         {
            4.776806227659496e-01, 3.707826106273389e-01,
            0.000000000000000e+00, 0.000000000000000e+00
         },
         {
            1.524588405999709e+00, 9.427988552156243e-03,
            6.182599133404151e-01, 0.000000000000000e+00
         },
         {
            1.108694723422055e+00, -1.733136552957947e-01,
            1.386906623495105e-02,  2.468580274379029e-01
         }
      });

      B2 = B;
      chol.LMult(4,4,B2.GetData());
      Mult(L_exact,B,B1);
      B1-=B2;
      /** Check the action of L to a RHS matrix B
          i.e, L B = L_exact B */
      REQUIRE(B1.MaxMaxNorm() == MFEM_Approx(0.,tol));
      Vector y1(4);
      Vector y2(x);

      L_exact.Mult(x,y1);
      chol.LMult(4,1,y2.GetData());
      y1-=y2;
      /** Check the action of L to a RHS vector x
          i.e, L x = L_exact x */
      REQUIRE(y1.Norml2() == MFEM_Approx(0.,tol));

      y2 = x;
      L_exact.MultTranspose(x,y1);
      chol.UMult(4,1,y2.GetData());
      y1-=y2;
      /** Check the action of L to a RHS vector x
          i.e, L x = L_exact x */
      REQUIRE(y1.Norml2() == MFEM_Approx(0.,tol));

      y2 = x;
      L_exact.Invert();
      L_exact.Mult(x,y1);
      chol.LSolve(4,1,y2.GetData());
      y1-=y2;
      /** Verify lower triangular solve with a RHS vector x
          i.e, L^-1 x = L_exact^-1 x */
      REQUIRE(y1.Norml2() == MFEM_Approx(0.,tol));

      y2 = x;

      L_exact.MultTranspose(x,y1);
      chol.USolve(4,1,y2.GetData());
      y1-=y2;
      /** Verify upper triangular solve with a RHS vector x
          i.e, L^-t x = L_exact^-t x */
      REQUIRE(y1.Norml2() == MFEM_Approx(0.,tol));

      B2 = B;
      chol.LSolve(4,4,B2.GetData());
      Mult(L_exact,B,B1);
      B1-=B2;
      /** Verify lower triangular solve with a RHS matrix B
          i.e, L^-1 B = L_exact^-1 B */
      REQUIRE(B1.MaxMaxNorm() == MFEM_Approx(0.,tol));

      B2 = B;
      chol.USolve(4,4,B2.GetData());
      MultAtB(L_exact,B,B1);
      B1-=B2;
      /** Verify upper triangular solve with a RHS matrix B
          i.e, L^-t B = L_exact^-t B */
      REQUIRE(B1.MaxMaxNorm() == MFEM_Approx(0.,tol));
   }

}

TEST_CASE("Exponential", "[DenseMatrix]")
{
   // case 1
   DenseMatrix A(2,2);
   A(0,0) = 5.0;
   A(0,1) = 3.0;
   A(1,0) = 0.0;
   A(1,1) = 5.0;
   A.Exponential();

   DenseMatrix expA(2,2);
   expA(0,0) = std::exp(5.0);
   expA(0,1) = 3.0 * std::exp(5.0);
   expA(1,0) = 0.0;
   expA(1,1) = std::exp(5.0);

   A.Print();
   expA.Print();
   REQUIRE(A(0,0) == MFEM_Approx(expA(0,0)));
   REQUIRE(A(0,1) == MFEM_Approx(expA(0,1)));
   REQUIRE(A(1,0) == MFEM_Approx(expA(1,0)));
   REQUIRE(A(1,1) == MFEM_Approx(expA(1,1)));

   // case 2
   A(0,0) = 3.0;
   A(0,1) = 5.0;
   A(1,0) = 4.0;
   A(1,1) = 2.0;
   A.Exponential();

   expA(0,0) = 4.0 / (9.0 * std::exp(2.0)) + (5.0 * std::exp(7.0)) / 9.0;
   expA(0,1) = (5.0 * std::exp(7.0)) / 9.0 - 5.0 / (9.0 * std::exp(2.0));
   expA(1,0) = (4.0 * std::exp(7.0)) / 9.0 - 4.0 / (9.0 * std::exp(2.0));
   expA(1,1) = 5.0 / (9.0 * std::exp(2.0)) + (4.0 * std::exp(7.0)) / 9.0;

   REQUIRE(A(0,0) == MFEM_Approx(expA(0,0)));
   REQUIRE(A(0,1) == MFEM_Approx(expA(0,1)));
   REQUIRE(A(1,0) == MFEM_Approx(expA(1,0)));
   REQUIRE(A(1,1) == MFEM_Approx(expA(1,1)));

   // case 3
   A(0,0) = 10.0;
   A(0,1) = 2.0;
   A(1,0) = -2.0;
   A(1,1) = 8.0;
   A.Exponential();

   expA(0,0) = std::exp(9.0) * (std::sin(std::sqrt(3.0)) / std::sqrt(3.0)
                                + std::cos(std::sqrt(3.0)));
   expA(0,1) = 2.0 * std::exp(9.0) * std::sin(std::sqrt(3.0)) / std::sqrt(3.0);
   expA(1,0) = - 2.0 * std::exp(9.0) * std::sin(std::sqrt(3.0)) / std::sqrt(3.0);
   expA(1,1) = std::exp(9.0) * (std::cos(std::sqrt(3.0))
                                - std::sin(std::sqrt(3.0)) / std::sqrt(3.0));

   REQUIRE(A(0,0) == MFEM_Approx(expA(0,0)));
   REQUIRE(A(0,1) == MFEM_Approx(expA(0,1)));
   REQUIRE(A(1,0) == MFEM_Approx(expA(1,0)));
   REQUIRE(A(1,1) == MFEM_Approx(expA(1,1)));
}

TEST_CASE("Exponential stable large eigenvalues", "[DenseMatrix]")
{
   const real_t tol = MFEM_PRECISION_SWITCH(1e-12, 1e-5);
   const real_t scale = MFEM_PRECISION_SWITCH(1000.0, 50.0);

   // Large negative trace with eigenvalues 0 and -2*scale: exp(m) underflows
   // while exp(m) * cosh(g) remains finite.
   DenseMatrix A({{-scale, scale},
      {scale, -scale}});
   A.Exponential();
   for (int i = 0; i < 2; i++)
   {
      for (int j = 0; j < 2; j++)
      {
         REQUIRE(A(i,j) == MFEM_Approx(0.5, tol, tol));
      }
   }

   // Upper triangular matrix with eigenvalues -5 and -15.
   DenseMatrix B({{-5.0, 10.0},
      {0.0, -15.0}});
   B.Exponential();
   const real_t e5 = std::exp(-5.0);
   const real_t e15 = std::exp(-15.0);
   REQUIRE(B(0,0) == MFEM_Approx(e5, tol, tol));
   REQUIRE(B(0,1) == MFEM_Approx(e5 - e15, tol, tol));
   REQUIRE(B(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(B(1,1) == MFEM_Approx(e15, tol, tol));

   // Nearly triangular matrix: small eigenvalue entry should not be lost to
   // cancellation.
   const real_t big = MFEM_PRECISION_SWITCH(600.0, 50.0);
   DenseMatrix C({{big, real_t(1.0)},
      {real_t(0.0), real_t(-1.0)}});
   C.Exponential();
   const real_t ebig = std::exp(big);
   REQUIRE(C(0,0) == MFEM_Approx(ebig, tol, tol));
   REQUIRE(C(0,1) == MFEM_Approx((ebig - std::exp(-1.0)) / (big + 1.0),
                                 tol, tol));
   REQUIRE(C(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(C(1,1) == MFEM_Approx(std::exp(-1.0), tol, tol));

   // Overflow side: finite entries must not become NaN.
   const real_t huge = MFEM_PRECISION_SWITCH(1000.0, 100.0);
   DenseMatrix D({{huge, real_t(0.0)},
      {real_t(0.0), real_t(0.0)}});
   D.Exponential();
   REQUIRE(std::isinf(D(0,0)));
   REQUIRE(D(0,0) > 0.0);
   REQUIRE(D(0,1) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(D(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(D(1,1) == MFEM_Approx(1.0, tol, tol));

   // Repeated eigenvalues with overflowing exp(m) and zero off-diagonals.
   DenseMatrix F({{huge, real_t(0.0)},
      {real_t(0.0), huge}});
   F.Exponential();
   REQUIRE(std::isinf(F(0,0)));
   REQUIRE(F(0,1) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(F(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(std::isinf(F(1,1)));

   // Distinct close eigenvalues with overflowing exp(m) and zero off-diagonals.
   DenseMatrix G({{huge, real_t(0.0)},
      {real_t(0.0), huge - real_t(1.0)}});
   G.Exponential();
   REQUIRE(std::isinf(G(0,0)));
   REQUIRE(G(0,1) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(G(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(std::isinf(G(1,1)));

   // Preservation test: exp(big) overflows, but cosh(big) and sinh(big)
   // remain finite.
   const real_t big_cosh = MFEM_PRECISION_SWITCH(710.0, 89.0);
   DenseMatrix E({{real_t(0.0), big_cosh},
      {big_cosh, real_t(0.0)}});
   E.Exponential();
   const real_t ch = std::cosh(big_cosh);
   const real_t sh = std::sinh(big_cosh);
   REQUIRE(std::isfinite(E(0,0)));
   REQUIRE(std::isfinite(E(0,1)));
   REQUIRE(E(0,0) == MFEM_Approx(ch, tol, tol));
   REQUIRE(E(0,1) == MFEM_Approx(sh, tol, tol));
   REQUIRE(E(1,0) == MFEM_Approx(sh, tol, tol));
   REQUIRE(E(1,1) == MFEM_Approx(ch, tol, tol));

#ifdef MFEM_USE_DOUBLE
   // Global entry scaling loses a small entry whose product with a large one
   // is moderate.
   DenseMatrix Q({{1.0, 1e200},
      {0.0, 0.0}});
   Q.Exponential();
   REQUIRE(Q(0,0) == MFEM_Approx(std::exp(1.0), tol, tol));
   REQUIRE(Q(0,1) == MFEM_Approx((std::exp(1.0) - 1.0) * 1e200, tol, tol));
   REQUIRE(Q(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(Q(1,1) == MFEM_Approx(1.0, tol, tol));

   DenseMatrix R({{0.0, 1e200},
      {1e-200, 0.0}});
   R.Exponential();
   const real_t ch1 = std::cosh(1.0);
   const real_t sh1 = std::sinh(1.0);
   REQUIRE(R(0,0) == MFEM_Approx(ch1, tol, tol));
   REQUIRE(R(0,1) == MFEM_Approx(sh1 * 1e200, tol, tol));
   REQUIRE(R(1,0) == MFEM_Approx(sh1 * 1e-200, tol, tol));
   REQUIRE(R(1,1) == MFEM_Approx(ch1, tol, tol));

   // Highly unequal coefficients near nearly repeated eigenvalues:
   // evaluating (1 - delta/g) / 2 directly loses the smaller term.
   DenseMatrix S({{40.0, 1.0},
      {4.5474735e-13, -40.0}});
   S.Exponential();
   REQUIRE(S(0,0) == MFEM_Approx(2.3538526683702131e17, 1e-10, 1e-10));
   REQUIRE(S(0,1) == MFEM_Approx(2942315835462766.1, 1e-10, 1e-10));
   REQUIRE(S(1,0) == MFEM_Approx(1338.0103290397289, 1e-10, 1e-10));
   REQUIRE(S(1,1) == MFEM_Approx(16.72512911299661, 1e-10, 1e-10));

   DenseMatrix T({{200.0, 1.0},
      {1e-60, -200.0}});
   T.Exponential();
   REQUIRE(T(0,0) == MFEM_Approx(7.2259737681257493e86, 1e-10, 1e-10));
   REQUIRE(T(0,1) == MFEM_Approx(1.8064934420314373e84, 1e-10, 1e-10));
   REQUIRE(T(1,0) == MFEM_Approx(1.8064934420314373e24, 1e-10, 1e-10));
   REQUIRE(T(1,1) == MFEM_Approx(4.5162336050785933e21, 1e-10, 1e-10));

   // Separate exponential factors at the overflow boundary.
   DenseMatrix V({{709.9, 0.0},
      {0.0, 709.7}});
   V.Exponential();
   REQUIRE(std::isinf(V(0,0)));
   REQUIRE(V(0,0) > 0.0);
   REQUIRE(V(0,1) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(V(1,0) == MFEM_Approx(0.0, tol, tol));
   REQUIRE(V(1,1) == MFEM_Approx(std::exp(709.7), 1e-10, 1e-10));

   // Discriminant cancellation for a nearly defective matrix.
   DenseMatrix H({{1e10, 1e10},
      {
         std::nextafter(-1e10, -std::numeric_limits<real_t>::infinity()),
         -1e10
      }});
   H.Exponential();
   // The nearly defective eigenvalues make the entries sensitive to a few ulps
   // in the discriminant; compare with a correspondingly wider tolerance.
   const real_t tol_h = 1e-10;
   REQUIRE(H(0,0) == MFEM_Approx(-8904086.7373999339, tol_h, tol_h));
   REQUIRE(H(0,1) == MFEM_Approx(-8904087.7298101364, tol_h, tol_h));
   REQUIRE(H(1,0) == MFEM_Approx(8904087.7298101381, tol_h, tol_h));
   REQUIRE(H(1,1) == MFEM_Approx(8904088.722220339, tol_h, tol_h));

   // Large nilpotent matrix: scaling avoids discriminant overflow.
   DenseMatrix N({{1e155, 1e155},
      {-1e155, -1e155}});
   N.Exponential();
   REQUIRE(std::isfinite(N(0,0)));
   REQUIRE(N(0,0) == MFEM_Approx(1e155));
   REQUIRE(N(0,1) == MFEM_Approx(1e155));
   REQUIRE(N(1,0) == MFEM_Approx(-1e155));
   REQUIRE(N(1,1) == MFEM_Approx(-1e155));

   // A tiny off-diagonal coefficient must be included before exponentiation.
   DenseMatrix O({{709.5, 1e-10},
      {1e10, 709.5}});
   O.Exponential();
   REQUIRE(std::isfinite(O(0,1)));
   REQUIRE(O(0,1) == MFEM_Approx(1.5923815398295777e298));

   // One overflowing term must not dominate a finite sum after cancellation.
   DenseMatrix P({{709.325, 1.0},
      {-0.325125, 710.855}});
   P.Exponential();
   REQUIRE(std::isfinite(P(0,0)));
   REQUIRE(P(0,0) == MFEM_Approx(8.1714797988826981e307));
   REQUIRE(std::isfinite(P(1,0)));
   REQUIRE(P(1,0) == MFEM_Approx(-8.2963125029482458e307));

   // Nearly repeated eigenvalues must not trigger destructive refinement of the
   // small eigenvalue or overwrite the direct formula.
   DenseMatrix AA({{10.0, 1.0},
      {0.0, 10.000000000000002}});
   AA.Exponential();
   REQUIRE(AA(0,0) == MFEM_Approx(22026.465794806717, 1e-12, 1e-12));
   REQUIRE(AA(0,1) == MFEM_Approx(22026.465794806736, 1e-12, 1e-12));
   REQUIRE(AA(1,0) == MFEM_Approx(0.0, 1e-12, 1e-12));
   REQUIRE(AA(1,1) == MFEM_Approx(22026.465794806756, 1e-12, 1e-12));

   DenseMatrix AB({{100.0, 1.0},
      {0.0, 100.000000000001}});
   AB.Exponential();
   REQUIRE(AB(0,0) == MFEM_Approx(2.6881171418161354e43, 1e-12, 1e-12));
   REQUIRE(AB(0,1) == MFEM_Approx(2.6881171418174725e43, 1e-12, 1e-12));
   REQUIRE(AB(1,0) == MFEM_Approx(0.0, 1e-12, 1e-12));
   REQUIRE(AB(1,1) == MFEM_Approx(2.6881171418188095e43, 1e-12, 1e-12));

   // Tiny off-diagonal entries must be preserved in the large-eigenvalue
   // branch.
   DenseMatrix AC({{1.0, 1e-165},
      {1e-165, 1.0}});
   AC.Exponential();
   const real_t e1 = std::exp(1.0);
   REQUIRE(AC(0,0) == MFEM_Approx(e1, 1e-12, 1e-12));
   REQUIRE(AC(0,1) == MFEM_Approx(e1 * 1e-165, 1e-12, 1e-12));
   REQUIRE(AC(1,0) == MFEM_Approx(e1 * 1e-165, 1e-12, 1e-12));
   REQUIRE(AC(1,1) == MFEM_Approx(e1, 1e-12, 1e-12));

   DenseMatrix AD({{0.0, 1e-300},
      {1e-300, 0.0}});
   AD.Exponential();
   REQUIRE(AD(0,0) == MFEM_Approx(1.0, 1e-12, 1e-12));
   REQUIRE(AD(0,1) == MFEM_Approx(1e-300, 0.0, 1e-12));
   REQUIRE(AD(1,0) == MFEM_Approx(1e-300, 0.0, 1e-12));
   REQUIRE(AD(1,1) == MFEM_Approx(1.0, 1e-12, 1e-12));

   // Complex-eigenvalue branch with an overflowing common factor must still
   // produce the finite off-diagonal entries through the scaled formula.
   DenseMatrix AE({{710.0, 1e-200},
      {-1e-200, 710.0}});
   AE.Exponential();
   REQUIRE(std::isinf(AE(0,0)));
   REQUIRE(AE(0,0) > 0.0);
   REQUIRE(std::isfinite(AE(0,1)));
   REQUIRE(AE(0,1) == MFEM_Approx(2.2339947661617109905e108, 1e-12, 1e-12));
   REQUIRE(std::isfinite(AE(1,0)));
   REQUIRE(AE(1,0) == MFEM_Approx(-2.2339947661617109905e108, 1e-12, 1e-12));
   REQUIRE(std::isinf(AE(1,1)));
   REQUIRE(AE(1,1) > 0.0);

   // The fast path must not accept a subnormal common factor.
   DenseMatrix AF({{-740.0, 700.0},
      {700.0, -740.0}});
   AF.Exponential();
   const real_t subexp = 2.1241771276457945e-18;
   for (int i = 0; i < 2; i++)
   {
      for (int j = 0; j < 2; j++)
      {
         REQUIRE(AF(i,j) == MFEM_Approx(subexp, 1e-12, 1e-12));
      }
   }

   DenseMatrix AG({{-744.0, 710.0},
      {710.0, -744.0}});
   AG.Exponential();
   const real_t subexp2 = 8.5695421577100648e-16;
   for (int i = 0; i < 2; i++)
   {
      for (int j = 0; j < 2; j++)
      {
         REQUIRE(AG(i,j) == MFEM_Approx(subexp2, 1e-12, 1e-12));
      }
   }

   // Discriminant split across terms: cancellation in (a - d)^2 / 4 + b * c.
   DenseMatrix AH({{1e10, 1e10},
      {-10000000000.000002, -10000000000.000002}});
   AH.Exponential();
   REQUIRE(AH(0,0) == MFEM_Approx(9999990464.2628992, 1e-12, 1e-12));
   REQUIRE(AH(0,1) == MFEM_Approx(9999990463.2628992, 1e-12, 1e-12));
   REQUIRE(AH(1,0) == MFEM_Approx(-9999990463.2629011, 1e-12, 1e-12));
   REQUIRE(AH(1,1) == MFEM_Approx(-9999990462.2629011, 1e-12, 1e-12));

   DenseMatrix AI({{1e8, 1e8},
      {-1e8, -100000000.00000001}});
   AI.Exponential();
   REQUIRE(AI(0,0) == MFEM_Approx(126752667.78018362, 1e-12, 1e-12));
   REQUIRE(AI(0,1) == MFEM_Approx(126752665.93788720, 1e-12, 1e-12));
   REQUIRE(AI(1,0) == MFEM_Approx(-126752665.93788720, 1e-12, 1e-12));
   REQUIRE(AI(1,1) == MFEM_Approx(-126752664.09559080, 1e-12, 1e-12));
#endif
}

#ifdef MFEM_USE_LAPACK

enum class TestCase { GenEigSPD, GenEigGE, SVD};
std::string TestCaseName(TestCase testcase)
{
   switch (testcase)
   {
      case TestCase::GenEigSPD:
         return "Generalized Eigenvalue problem for an SPD matrix";
      case TestCase::GenEigGE:
         return "Generalized Eigenvalue problem for a general matrix";
      case TestCase::SVD:
         return "Singular Value Decomposition for a general matrix";
   }
   return "";
}

TEST_CASE("Eigensystem Problems",
          "[DenseMatrix]")
{
   auto testcase = GENERATE(TestCase::GenEigSPD, TestCase::GenEigGE,
                            TestCase::SVD);

   CAPTURE(TestCaseName(testcase));

   DenseMatrix M({{0.279841, 0.844288, 0.498302, 0.323955},
      {0.884680, 0.243511, 0.397405, 0.265708},
      {0.649685, 0.700754, 0.586396, 0.023724},
      {0.081588, 0.728236, 0.083123, 0.488041}
   });

   switch (testcase)
   {
      case TestCase::GenEigSPD:
      {
         DenseMatrix A({{0.56806, 0.29211, 0.48315, 0.70024},
            {0.29211, 0.85147, 0.68123, 0.70689},
            {0.48315, 0.68123, 1.07229, 1.02681},
            {0.70024, 0.70689, 1.02681, 1.15468}});

         DenseMatrixGeneralizedEigensystem geig(A,M,true,true);
         geig.Eval();
         Vector & Lambda = geig.EigenvaluesRealPart();
         DenseMatrix & V = geig.RightEigenvectors();
         DenseMatrix & W = geig.LeftEigenvectors();

         // check A * V - M * V * L
         DenseMatrix AV(4); Mult(A,V,AV);
         DenseMatrix MV(4); Mult(M,V,MV);
         MV.RightScaling(Lambda);  AV-=MV;

         REQUIRE(AV.MaxMaxNorm() == MFEM_Approx(0.));

         // check W^t * A - L * W^t * M
         DenseMatrix WtA(4); MultAtB(W,A,WtA);
         DenseMatrix WtM(4); MultAtB(W,M,WtM);
         WtM.LeftScaling(Lambda); WtA-=WtM;

         REQUIRE(WtA.MaxMaxNorm() == MFEM_Approx(0.));
      }
      break;
      case TestCase::GenEigGE:
      {
         DenseMatrix A({{0.486278, 0.041135, 0.480727, 0.616026},
            {0.523599, 0.119827, 0.087808, 0.415241},
            {0.214454, 0.661631, 0.909626, 0.744259},
            {0.107007, 0.630604, 0.077862, 0.221006}});

         DenseMatrixGeneralizedEigensystem geig(A,M,true,true);
         geig.Eval();
         Vector & Lambda_r = geig.EigenvaluesRealPart();
         Vector & Lambda_i = geig.EigenvaluesImagPart();
         DenseMatrix & V = geig.RightEigenvectors();

         DenseMatrix Vr(4), Vi(4);
         Vr.SetCol(0,V.GetColumn(0));
         Vr.SetCol(1,V.GetColumn(0));
         Vr.SetCol(2,V.GetColumn(2));
         Vr.SetCol(3,V.GetColumn(3));

         // Imag part of eigenvectors
         Vector vi(4); V.GetColumn(1,vi);
         Vi.SetCol(0,vi); vi *= -1.;
         Vi.SetCol(1,vi);
         Vi.SetCol(2,0.);
         Vi.SetCol(3,0.);

         // check A * V -  M * V * L
         // or  A * Vr = M*Vr * Lambda_r -  M*Vi * Lambda_i
         // and A * Vi = M*Vr * Lambda_i +  M*Vi * Lambda_r
         DenseMatrix AVr(4); Mult(A,Vr, AVr);
         DenseMatrix AVi(4); Mult(A,Vi, AVi);
         DenseMatrix MVr(4); Mult(M,Vr,MVr);
         DenseMatrix MVi(4); Mult(M,Vi,MVi);

         DenseMatrix MVrlr = MVr; MVrlr.RightScaling(Lambda_r);
         DenseMatrix MVrli = MVr; MVrli.RightScaling(Lambda_i);
         DenseMatrix MVilr = MVi; MVilr.RightScaling(Lambda_r);
         DenseMatrix MVili = MVi; MVili.RightScaling(Lambda_i);

         AVr -= MVrlr; AVr+= MVili;
         AVi -= MVrli; AVi-= MVilr;

         REQUIRE(AVr.MaxMaxNorm() == MFEM_Approx(0.));
         REQUIRE(AVi.MaxMaxNorm() == MFEM_Approx(0.));

         DenseMatrix & W = geig.LeftEigenvectors();
         DenseMatrix Wr(4), Wi(4);
         Wr.SetCol(0,W.GetColumn(0));
         Wr.SetCol(1,W.GetColumn(0));
         Wr.SetCol(2,W.GetColumn(2));
         Wr.SetCol(3,W.GetColumn(3));

         // Imag part of eigenvectors
         Vector wi(4); W.GetColumn(1,wi);
         Wi.SetCol(0,wi); wi *= -1.;
         Wi.SetCol(1,wi);
         Wi.SetCol(2,0.);
         Wi.SetCol(3,0.);

         // check W' * A - L * W' * M
         // or  Wr^t * A = Lambda_r * Wr^t * M + Lambda_i * Wi^t * M
         // and Wi^t * A = Lambda_r * Wi^t * M - Lambda_i * Wr^t * M
         DenseMatrix WrtA(4); MultAtB(Wr,A, WrtA);
         DenseMatrix WitA(4); MultAtB(Wi,A, WitA);
         DenseMatrix WrtM(4); MultAtB(Wr,M,WrtM);
         DenseMatrix WitM(4); MultAtB(Wi,M,WitM);

         DenseMatrix lrWrtM = WrtM; lrWrtM.LeftScaling(Lambda_r);
         DenseMatrix liWrtM = WrtM; liWrtM.LeftScaling(Lambda_i);
         DenseMatrix lrWitM = WitM; lrWitM.LeftScaling(Lambda_r);
         DenseMatrix liWitM = WitM; liWitM.LeftScaling(Lambda_i);

         WrtA -= lrWrtM; WrtA-= liWitM;
         WitA -= lrWitM; WitA+= liWrtM;

         REQUIRE(WrtA.MaxMaxNorm() == MFEM_Approx(0.));
         REQUIRE(WitA.MaxMaxNorm() == MFEM_Approx(0.));
      }
      break;
      case TestCase::SVD:
      {
         DenseMatrixSVD svd(M,'A','A');
         svd.Eval(M);
         Vector &sigma = svd.Singularvalues();
         DenseMatrix &U = svd.LeftSingularvectors();
         DenseMatrix &V = svd.RightSingularvectors();

         DenseMatrix Vt(V); Vt.Transpose();
         DenseMatrix USVt(4); MultADBt(U,sigma,Vt,USVt);

         USVt -= M;

         REQUIRE(USVt.MaxMaxNorm() == MFEM_Approx(0.));
      }
      break;
   }
}

TEST_CASE("NNLS", "[DenseMatrix]")
{
   const int m = 3;
   const int n = 5;
   DenseMatrix G(m,n);
   G = 0.0;

   for (int i=0; i<m; ++i)
      for (int j=0; j<n; ++j)
      {
         G(i,j) = j;
      }

   Vector w(n);
   w = 1.0;

   Vector sol(n);

   NNLSSolver nnls;
   nnls.SetVerbosity(2);
   nnls.SetOperator(G);

   nnls.Mult(w, sol);

   REQUIRE(sol.Norml2() == MFEM_Approx(2.5));
   REQUIRE(sol[4] == MFEM_Approx(2.5));
}

#endif // if MFEM_USE_LAPACK

TEST_CASE("DenseTensor slice copy and move assign equivalency",
          "[DenseMatrix][DenseTensor]")
{
   auto fill_matrix = [](int n)
   {
      DenseMatrix M(n, n);
      M = 0.0;
      for (int i = 0; i < n; i++)
         for (int j = 0; j < n; j++)
         {
            M(i, j) = i+j*n+1;
         }
      return M;
   };

   constexpr int n = 3;
   constexpr int k = 2;

   DenseTensor tensor1(n, n, k), tensor2(n, n, k);
   tensor1 = 0.0; tensor2 = 0.0;

   DenseMatrix temp = fill_matrix(n);
   tensor1(0) = temp; // copy assign
   tensor2(0) = std::move(temp); // move assign

   // Check that the tensor was actually updated
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         CHECK(tensor1(i, j, 0) == tensor2(i, j, 0));
      }
   }
}

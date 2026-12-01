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

#include <memory>
#include <stdexcept>
#include <vector>

using namespace mfem;

namespace
{

/// The 1D Laplacian (tridiagonal 2, -1) of size @a n.
SparseMatrix *Laplacian1D(int n)
{
   auto *A = new SparseMatrix(n, n);
   for (int i = 0; i < n; i++)
   {
      A->Add(i, i, 2.0);
      if (i > 0) { A->Add(i, i - 1, -1.0); }
      if (i + 1 < n) { A->Add(i, i + 1, -1.0); }
   }
   A->Finalize();
   return A;
}

/// Linear interpolation from @a nc coarse nodes to 2 nc + 1 fine nodes.
SparseMatrix *Interpolation1D(int nc)
{
   auto *P = new SparseMatrix(2 * nc + 1, nc);
   for (int i = 0; i < nc; i++)
   {
      P->Add(2 * i, i, 0.5);
      P->Add(2 * i + 1, i, 1.0);
      P->Add(2 * i + 2, i, 0.5);
   }
   P->Finalize();
   return P;
}

/// A serial copy of @a M, which assembles its diagonal for the smoothers.
Operator *Serial(const SparseMatrix &M)
{
   struct Matrix : SparseMatrix
   {
      Matrix(const SparseMatrix &M): SparseMatrix(M) { }
      void AssembleDiagonal(Vector &d) const override { GetDiag(d); }
   };
   return new Matrix(M);
}

#ifdef MFEM_USE_MPI
/// @a M distributed by contiguous blocks of rows and columns.
Operator *Parallel(const SparseMatrix &M)
{
   // HYPRE takes the bounds of this rank with an assumed partition, and the
   // bounds of all the ranks otherwise
   const int r = Mpi::WorldRank(), np = Mpi::WorldSize();
   const bool assumed = HYPRE_AssumedPartitionCheck();
   const int first = assumed ? r : 0, last = assumed ? r + 1 : np;
   auto partition = [=](int n)
   {
      std::vector<HYPRE_BigInt> p;
      for (int k = first; k <= last; k++)
      {
         p.push_back(HYPRE_BigInt(n) * k / np);
      }
      return p;
   };
   const auto rows = partition(M.Height()), cols = partition(M.Width());
   const HYPRE_BigInt *bounds = rows.data() + r - first;
   const int n = int(bounds[1] - bounds[0]);
   const int *I = M.GetI() + bounds[0];
   Array<int> i_loc(n + 1);
   for (int i = 0; i <= n; i++) { i_loc[i] = I[i] - I[0]; }
   Array<HYPRE_BigInt> j_loc(i_loc[n]);
   for (int k = 0; k < i_loc[n]; k++) { j_loc[k] = M.GetJ()[I[0] + k]; }
   return new HypreParMatrix(MPI_COMM_WORLD, n, M.Height(), M.Width(), i_loc,
                             j_loc, M.GetData() + I[0], rows.data(),
                             cols.data());
}
#endif

/** Three levels of the 1D Laplacian, coarsest first: sizes 7, 15 and 31,
    linear interpolations P and Galerkin coarse operators P^T A P, made
    Serial or Parallel by @a make. */
struct Hierarchy
{
   std::vector<std::unique_ptr<Operator>> A, P;
   const bool parallel;

   Hierarchy(Operator *(*make)(const SparseMatrix &), bool parallel):
      parallel(parallel)
   {
      const std::unique_ptr<SparseMatrix> P0(Interpolation1D(7)),
            P1(Interpolation1D(15)), A2(Laplacian1D(31)),
            A1(RAP(*P1, *A2, *P1)), A0(RAP(*P0, *A1, *P0));
      for (auto *M : {A0.get(), A1.get(), A2.get()})
      {
         A.emplace_back(make(*M));
      }
      for (auto *M : {P0.get(), P1.get()}) { P.emplace_back(make(*M)); }
   }

   /// The difference of @a y and @a y_ref in the max norm over all the ranks,
   /// relative to that of @a y_ref unless it is zero.
   real_t Difference(const Vector &y, const Vector &y_ref) const
   {
      Vector d(y);
      d -= y_ref;
      real_t norm[2] = {d.Normlinf(), y_ref.Normlinf()};
#ifdef MFEM_USE_MPI
      if (parallel)
      {
         MPI_Allreduce(MPI_IN_PLACE, norm, 2, MPITypeMap<real_t>::mpi_type,
                       MPI_MAX, MPI_COMM_WORLD);
      }
#endif
      return norm[1] > 0.0 ? norm[0] / norm[1] : norm[0];
   }
};

/// How a smoother treats the initial content of its output y.
enum class Guess
{
   Ignored,   ///< iterative_mode off: y is overwritten
   Used,      ///< iterative_mode on: y is the initial guess
   AlwaysUsed ///< iterative_mode off, but y is read, as by a wrapper of an
   ///< iterative solver
};

/// Damped Jacobi, which throws from Mult while @a fail is set.
struct Jacobi : OperatorJacobiSmoother
{
   const Operator &A;
   const Guess guess;
   bool fail = false;

   Jacobi(const Operator &A, Guess guess):
      OperatorJacobiSmoother(0.6), A(A), guess(guess)
   {
      SetOperator(A);
      iterative_mode = (guess == Guess::Used);
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      if (fail) { throw std::runtime_error("smoother failure"); }
      if (guess != Guess::AlwaysUsed)
      {
         OperatorJacobiSmoother::Mult(x, y);
         return;
      }
      Vector r(x.Size()), z(x.Size()); // y = y + S (x - A y)
      A.Mult(y, r);
      subtract(x, r, r);
      OperatorJacobiSmoother::Mult(r, z);
      y += z;
   }
};

constexpr Guess guesses[] = {Guess::Ignored, Guess::Used, Guess::AlwaysUsed};

/// A Multigrid on the coarsest @a levels of a Hierarchy, which can grow.
class TestMultigrid : public Multigrid
{
public:
   TestMultigrid(const Hierarchy &h, Guess guess, int levels = 3):
      h(h), guess(guess)
   {
      while (NumLevels() < levels) { AddLevel(); }
   }

   /// Add the next finer level of the hierarchy, and return its smoother.
   Jacobi &AddLevel()
   {
      const int l = NumLevels();
      if (l > 0)
      {
         prolongations.Append(h.P[l - 1].get());
         ownedProlongations.Append(false);
      }
      auto *S = new Jacobi(*h.A[l], guess);
      MultigridBase::AddLevel(h.A[l].get(), S, false, true);
      return *S;
   }

private:
   const Hierarchy &h;
   const Guess guess;
};

/** The cycle of @a mg written out step by step, on its own vectors: the
    expected result of mg.Mult(x, y). */
struct Reference
{
   const Hierarchy &h;
   const Multigrid &mg;
   bool wcycle = false;
   int pre = 1, post = 1;
   Vector X[3], Y[3]; // per level, coarsest first

   Vector operator()(const Vector &x)
   {
      const int fine = mg.NumLevels() - 1;
      X[fine] = x;
      Y[fine].SetSize(x.Size());
      Y[fine] = 0.0;
      Cycle(fine);
      return Y[fine];
   }

   void Cycle(int l)
   {
      const Operator &A = *h.A[l];
      const Solver &S = *mg.GetSmootherAtLevel(l);
      Vector r(A.Height()), z(A.Height());
      // each application of a smoother starts from zero
      auto zeroed = [](Vector &v) -> Vector & { v = 0.0; return v; };
      auto residual = [&]() { A.Mult(Y[l], r); subtract(X[l], r, r); };
      auto smooth = [&](bool zero) // y = S x, or y += S (x - A y)
      {
         if (zero) { S.Mult(X[l], zeroed(Y[l])); return; }
         residual();
         S.Mult(r, zeroed(z));
         Y[l] += z;
      };

      if (l == 0) { smooth(true); return; }
      for (int i = 0; i < pre; i++) { smooth(!wcycle && i == 0); }
      residual();
      X[l - 1].SetSize(h.A[l - 1]->Height());
      Y[l - 1].SetSize(h.A[l - 1]->Height());
      h.P[l - 1]->MultTranspose(r, X[l - 1]);
      Y[l - 1] = 0.0;
      for (int k = 0; k < (wcycle ? 2 : 1); k++) { Cycle(l - 1); }
      h.P[l - 1]->Mult(Y[l - 1], z);
      Y[l] += z;
      for (int i = 0; i < post; i++) { smooth(false); }
   }
};

Vector Random(int n, int seed)
{
   Vector x(n);
   x.Randomize(seed);
   return x;
}

/// Checks the multigrid cycle on the levels of @a h against the Reference.
void TestCycle(const Hierarchy &h)
{
   const int n = h.A[2]->Height(); // finest level size, on this rank

   SECTION("Cycle types and smoothing steps")
   {
      for (Guess guess : guesses)
      {
         for (bool wcycle : {false, true})
         {
            for (int pre : {0, 1, 2})
            {
               for (int post : {0, 1})
               {
                  CAPTURE(int(guess), wcycle, pre, post);
                  TestMultigrid mg(h, guess);
                  mg.SetCycleType(wcycle ? Multigrid::CycleType::WCYCLE :
                                  Multigrid::CycleType::VCYCLE, pre, post);
                  // y does not depend on its initial content, nor on the
                  // vectors of a previous application
                  for (int seed : {1, 2})
                  {
                     const Vector x = Random(n, seed);
                     Vector y(n);
                     y = 1e30;
                     mg.Mult(x, y);
                     const Vector y_ref =
                        Reference{h, mg, wcycle, pre, post}(x);
                     CHECK(h.Difference(y, y_ref) < 1e-12);
                  }
               }
            }
         }
      }
   }

   SECTION("In place")
   {
      for (Guess guess : guesses)
      {
         CAPTURE(int(guess));
         TestMultigrid mg(h, guess);
         const Vector x = Random(n, 7);
         Vector y(n), xy(x);
         mg.Mult(x, y);
         mg.Mult(xy, xy); // x and y share their data
         REQUIRE(h.Difference(xy, y) < 1e-12);
         REQUIRE(h.Difference(y, Reference{h, mg}(x)) < 1e-12);
      }
   }

   SECTION("Several columns, overlapping or not")
   {
      TestMultigrid mg(h, Guess::Ignored);
      const Vector x0 = Random(n, 13), x1 = Random(n, 17);
      const Vector y0 = Reference{h, mg}(x0), y1 = Reference{h, mg}(x1);
      Vector a(x0), b(x1), c(n), d(n);
      const Array<const Vector *> X({&a, &b});

      Array<Vector *> Y({&c, &d}); // disjoint outputs
      mg.ArrayMult(X, Y);
      REQUIRE(h.Difference(c, y0) < 1e-12);
      REQUIRE(h.Difference(d, y1) < 1e-12);

      Y[1] = &a; // the second output is the first input
      mg.ArrayMult(X, Y);
      REQUIRE(h.Difference(c, y0) < 1e-12);
      REQUIRE(h.Difference(a, y1) < 1e-12);

      Vector xy(n + 1); // the output is the input shifted by one entry
      Vector x(xy, 0, n), y(xy, 1, n);
      x = x0;
      mg.Mult(x, y);
      REQUIRE(h.Difference(y, y0) < 1e-12);
   }

   SECTION("Output of another size")
   {
      TestMultigrid mg(h, Guess::Ignored);
      const Vector x = Random(n, 19);
      for (int size : {0, n / 2}) // unsized, then short
      {
         Vector y(size);
         mg.Mult(x, y);
         REQUIRE(y.Size() == n);
         REQUIRE(h.Difference(y, Reference{h, mg}(x)) < 1e-12);
      }
   }

   SECTION("Levels added after an application")
   {
      TestMultigrid mg(h, Guess::Ignored, 0);
      for (int l = 0; l < 3; l++)
      {
         mg.AddLevel();
         const Vector x = Random(h.A[l]->Height(), 11 + l);
         Vector y(x.Size());
         mg.Mult(x, y);
         REQUIRE(h.Difference(y, Reference{h, mg}(x)) < 1e-12);
      }
   }

   SECTION("Application after a throwing cycle")
   {
      TestMultigrid mg(h, Guess::Ignored, 0);
      Jacobi &coarse = mg.AddLevel();
      mg.AddLevel();
      mg.AddLevel();
      {
         // vectors that are gone when the multigrid is applied again
         Vector x = Random(n, 3), y(n);
         coarse.fail = true;
         REQUIRE_THROWS_AS(mg.Mult(x, y), std::runtime_error);
         coarse.fail = false;
      }
      const Vector x = Random(n, 5);
      Vector y(n);
      mg.Mult(x, y);
      REQUIRE(h.Difference(y, Reference{h, mg}(x)) < 1e-12);
   }
}

} // namespace

TEST_CASE("Multigrid cycle", "[Multigrid][GPU]")
{
   TestCycle(Hierarchy(Serial, false));
}

#ifdef MFEM_USE_MPI
TEST_CASE("Parallel multigrid cycle", "[Multigrid][Parallel][GPU]")
{
   TestCycle(Hierarchy(Parallel, true));
}
#endif

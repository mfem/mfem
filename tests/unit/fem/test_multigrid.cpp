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

/// How a smoother treats the initial content of its output y.
enum class Guess
{
   Ignored,   ///< iterative_mode off: y is overwritten
   Used,      ///< iterative_mode on: y is the initial guess
   AlwaysUsed ///< iterative_mode off, but y is read, as by a wrapper of an
   ///< iterative solver
};

/// Smoother y = x, or y += x when the initial guess in y is used.
struct AddSmoother : public Solver
{
   const Guess guess;

   AddSmoother(const Operator &A, Guess guess)
      : Solver(A.Height()), guess(guess)
   {
      iterative_mode = (guess == Guess::Used);
   }

   void SetOperator(const Operator &) override { }

   void Apply(const Vector &x, Vector &y) const
   {
      if (guess == Guess::Ignored) { y = x; }
      else { y += x; }
   }

   void Mult(const Vector &x, Vector &y) const override { Apply(x, y); }
   void MultTranspose(const Vector &x, Vector &y) const override
   {
      Apply(x, y);
   }
};

/// Three levels of the 1D Laplacian, coarsest first: sizes 7, 15 and 31.
struct Hierarchy
{
   std::unique_ptr<SparseMatrix> P0, P1, A2, A1, A0;

   Hierarchy()
      : P0(Interpolation1D(7)), P1(Interpolation1D(15)), A2(Laplacian1D(31)),
        A1(RAP(*P1, *A2, *P1)), A0(RAP(*P0, *A1, *P0))
   { }

   Multigrid *Make(Guess guess) const
   {
      Array<Operator*> ops(3);
      ops[0] = A0.get();
      ops[1] = A1.get();
      ops[2] = A2.get();
      Array<Solver*> sms(3);
      sms[0] = new AddSmoother(*A0, guess);
      sms[1] = new AddSmoother(*A1, guess);
      sms[2] = new AddSmoother(*A2, guess);
      Array<Operator*> Ps(2);
      Ps[0] = P0.get();
      Ps[1] = P1.get();
      Array<bool> own_ops(3), own_sms(3), own_P(2);
      own_ops = false;
      own_sms = true;
      own_P = false;
      auto *mg = new Multigrid(ops, sms, Ps, own_ops, own_sms, own_P);
      mg->SetCycleType(Multigrid::CycleType::VCYCLE, 2, 2);
      return mg;
   }
};

Vector Apply(Multigrid &mg)
{
   Vector x(mg.Height()), y(mg.Height());
   x.Randomize(1);
   mg.Mult(x, y);
   return y;
}

real_t Diff(const Vector &y, const Vector &y_ref)
{
   Vector d(y);
   d -= y_ref;
   return d.Normlinf();
}

} // namespace

void CheckCorrectionStartsFromZero()
{
   const Hierarchy h;
   const std::unique_ptr<Multigrid> mg_ref(h.Make(Guess::Ignored));
   const Vector y_ref = Apply(*mg_ref);

   SECTION("Iterative-mode smoother")
   {
      const std::unique_ptr<Multigrid> mg(h.Make(Guess::Used));
      REQUIRE(Diff(Apply(*mg), y_ref) == MFEM_Approx(0.0));
   }

   SECTION("Wrapper that reads y with iterative_mode off")
   {
      const std::unique_ptr<Multigrid> mg(h.Make(Guess::AlwaysUsed));
      REQUIRE(Diff(Apply(*mg), y_ref) == MFEM_Approx(0.0));
   }

   SECTION("Second cycle with a used workspace")
   {
      const std::unique_ptr<Multigrid> mg(h.Make(Guess::Used));
      const Vector y0 = Apply(*mg);
      const Vector y1 = Apply(*mg);
      REQUIRE(Diff(y0, y_ref) == MFEM_Approx(0.0));
      REQUIRE(Diff(y1, y_ref) == MFEM_Approx(0.0));
   }
}

TEST_CASE("Multigrid correction starts from zero", "[Multigrid]")
{
   CheckCorrectionStartsFromZero();
}

#ifdef MFEM_USE_MPI
TEST_CASE("Multigrid correction starts from zero in parallel",
          "[Multigrid][Parallel]")
{
   CheckCorrectionStartsFromZero();
}
#endif

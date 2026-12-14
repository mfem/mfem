// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information, see mfem.org.

#include "mfem.hpp"
#include "unit_tests.hpp"

using namespace mfem;

namespace
{
class GMRESReuseController : public IterativeSolverController
{
public:
   bool update = false;
   int solution_updates = 0;

   bool RequiresUpdatedSolution() const override { return update; }

   void MonitorSolution(int, real_t, const Vector &x, bool) override
   {
      solution_updates++;
      const real_t *values = x.HostRead();
      for (int i = 0; i < x.Size(); i++) { REQUIRE(std::isfinite(values[i])); }
   }
};

class GMRESReusePreconditioner : public Solver
{
public:
   void SetOperator(const Operator &op) override
   {
      height = op.Height();
      width = op.Width();
   }

   void Mult(const Vector &x, Vector &y) const override { y.Set(0.25, x); }
};

class GMRESIndependentPreconditioner : public Solver
{
public:
   explicit GMRESIndependentPreconditioner(int n) : Solver(n) { }
   void SetOperator(const Operator &) override
   {
      FAIL("An independently assembled preconditioner must not be rebound");
   }
   void Mult(const Vector &x, Vector &y) const override { y.Set(0.25, x); }
};

class GMRESOverriddenDotSolver : public GMRESSolver
{
public:
   mutable int dot_count = 0;

protected:
   real_t Dot(const Vector &x, const Vector &y) const override
   {
      dot_count++;
      return 4.0*GMRESSolver::Dot(x, y);
   }
};
}

TEST_CASE("GMRES local workspace handles repeated solves and size changes",
          "[GMRES]")
{
   const bool preconditioned = GENERATE(false, true);
   const bool custom_inner_product = GENERATE(false, true);
   GMRESSolver solver;
   solver.SetRelTol(1e-12);
   solver.SetAbsTol(1e-14);
   solver.SetPrintLevel(-1);
   GMRESReuseController controller;
   solver.SetController(controller);
   GMRESReusePreconditioner preconditioner;
   Array<int> empty_indices;
   ConstrainedInnerProduct inner_product(empty_indices);
   if (custom_inner_product) { solver.SetInnerProduct(&inner_product); }
   if (preconditioned) { solver.SetPreconditioner(preconditioner); }

   const int sizes[] = {12, 12, 8, 16, 16, 12, 24};
   const int kdims[] = {3, 3, 12, 5, 5000, 2, 100};
   Vector solutions[2], previous_copy;
   for (int run = 0; run < 7; run++)
   {
      CAPTURE(run, preconditioned);
      const int n = sizes[run];
      Array<int> indices(n);
      for (int i = 0; i < n; i++) { indices[i] = i; }
      inner_product.SetIndices(indices);
      SparseMatrix A(n);
      for (int i = 0; i < n; i++)
      {
         A.Add(i, i, 4.0 + 0.1*i);
         if (i > 0) { A.Add(i, i-1, -0.7); }
         if (i+1 < n) { A.Add(i, i+1, 0.4); }
      }
      A.Finalize();
      solver.SetOperator(A);
      solver.SetKDim(kdims[run]);
      solver.SetMaxIter(500);
      solver.iterative_mode = run%2;
      controller.update = run%2;
      controller.solution_updates = 0;

      Vector exact(n), b(n), residual(n);
      Vector &x = solutions[run%2];
      x.SetSize(n);
      for (int i = 0; i < n; i++) { exact(i) = 0.2*(i+1) + run; }
      A.Mult(exact, b);
      x = 0.125;
      solver.Mult(b, x);
      REQUIRE(solver.GetConverged());
      REQUIRE(controller.solution_updates > 0);
      if (run < 2) { REQUIRE(solver.GetNumIterations() > kdims[run]); }
      A.Mult(x, residual);
      residual -= b;
      REQUIRE(residual.Norml2() < 1e-9);
      x -= exact;
      REQUIRE(x.Norml2() < 1e-9);
      if (run > 0)
      {
         Vector difference(solutions[(run+1)%2]);
         difference -= previous_copy;
         REQUIRE(difference.Norml2() == 0.0);
      }

      // An unsuccessful solve must not contaminate the next solve's H/basis.
      solver.iterative_mode = false;
      solver.SetMaxIter(1);
      solver.Mult(b, x);
      REQUIRE_FALSE(solver.GetConverged());
      solver.SetMaxIter(500);
      solver.Mult(b, x);
      REQUIRE(solver.GetConverged());
      A.Mult(x, residual);
      residual -= b;
      REQUIRE(residual.Norml2() < 1e-9);

      // Exercise the return before any Arnoldi column is allocated.
      b = 0.0;
      solver.Mult(b, x);
      REQUIRE(solver.GetConverged());
      REQUIRE(solver.GetNumIterations() == 0);
      REQUIRE(x.Norml2() == 0.0);
      previous_copy = x;
   }
}

TEST_CASE("GMRES respects the virtual inner product for all projections",
          "[GMRES]")
{
   const int n = 16;
   SparseMatrix A(n);
   for (int i = 0; i < n; i++) { A.Add(i, i, 1.0+i); }
   A.Finalize();
   GMRESOverriddenDotSolver solver;
   solver.SetOperator(A);
   solver.SetKDim(100);
   solver.SetMaxIter(100);
   solver.SetRelTol(1e-12);
   solver.SetPrintLevel(-1);
   solver.iterative_mode = false;
   Vector exact(n), b(n), x(n), residual(n);
   exact = 1.0;
   A.Mult(exact, b);
   solver.Mult(b, x);
   REQUIRE(solver.GetConverged());
   const int iterations = solver.GetNumIterations();
   REQUIRE(solver.dot_count == 1+iterations*(iterations+3)/2);
   A.Mult(x, residual);
   residual -= b;
   REQUIRE(residual.Norml2() < 1e-9);
}

TEST_CASE("GMRES packed Hessenberg handles long bases and restarts", "[GMRES]")
{
   const int n = 192;
   SparseMatrix A(n);
   for (int i = 0; i < n; i++)
   {
      A.Add(i, i, 1.0);
      if (i > 0) { A.Add(i, i-1, -0.95); }
   }
   A.Finalize();
   GMRESSolver solver;
   solver.SetOperator(A);
   solver.SetRelTol(1e-12);
   solver.SetAbsTol(1e-14);
   solver.SetMaxIter(1000);
   solver.SetPrintLevel(-1);
   solver.iterative_mode = false;
   Vector exact(n), b(n), x(n), residual(n);
   exact = 1.0;
   A.Mult(exact, b);
   for (int kdim : {100, 5000})
   {
      CAPTURE(kdim);
      solver.SetKDim(kdim);
      solver.Mult(b, x);
      REQUIRE(solver.GetConverged());
      REQUIRE(solver.GetNumIterations() > 100);
      A.Mult(x, residual);
      residual -= b;
      REQUIRE(residual.Norml2() < 1e-9);
      x -= exact;
      REQUIRE(x.Norml2() < 1e-8);
   }
}

#ifdef MFEM_USE_MPI
TEST_CASE("GMRES global reductions handle empty local partitions",
          "[Parallel][GMRES]")
{
   const int rank = Mpi::WorldRank();
   const int n = rank == 0 ? 128 : 0;
   SparseMatrix A(n);
   for (int i = 0; i < n; i++)
   {
      A.Add(i, i, 1.0 + i);
      if (i+1 < n) { A.Add(i, i+1, 0.1); }
   }
   A.Finalize();
   GMRESSolver solver(MPI_COMM_WORLD);
   solver.SetOperator(A);
   solver.SetRelTol(1e-11);
   solver.SetAbsTol(1e-13);
   solver.SetMaxIter(1000);
   solver.SetPrintLevel(-1);
   solver.iterative_mode = false;
   Vector exact(n), b(n), x(n), residual(n);
   exact = 1.0;
   A.Mult(exact, b);
   for (int kdim : {100, 5000, 10})
   {
      solver.SetKDim(kdim);
      solver.Mult(b, x);
      REQUIRE(solver.GetConverged());
      A.Mult(x, residual);
      residual -= b;
      REQUIRE(std::sqrt(InnerProduct(MPI_COMM_WORLD, residual, residual)) < 1e-7);
      x -= exact;
      REQUIRE(std::sqrt(InnerProduct(MPI_COMM_WORLD, x, x)) < 1e-8);
   }
}
#endif

TEST_CASE("Iterative solvers can detach independently assembled preconditioners",
          "[GMRES]")
{
   const bool use_gmres = GENERATE(false, true);
   std::unique_ptr<IterativeSolver> solver;
   if (use_gmres) { solver = std::make_unique<GMRESSolver>(); }
   else { solver = std::make_unique<CGSolver>(); }
   solver->SetRelTol(1e-12);
   solver->SetAbsTol(1e-14);
   solver->SetMaxIter(100);
   solver->SetPrintLevel(-1);
   solver->iterative_mode = false;
   for (int n : {8, 12, 6})
   {
      SparseMatrix A(n);
      for (int i = 0; i < n; i++)
      {
         A.Add(i, i, 4.0 + 0.1*i);
         if (i > 0) { A.Add(i, i-1, -0.5); }
         if (i+1 < n) { A.Add(i, i+1, -0.5); }
      }
      A.Finalize();
      GMRESIndependentPreconditioner preconditioner(n);
      solver->SetPreconditioner(nullptr);
      solver->SetOperator(A);
      solver->SetPreconditioner(&preconditioner);
      Vector exact(n), b(n), x(n), residual(n);
      for (int i = 0; i < n; i++) { exact(i) = 0.2*(i+1); }
      A.Mult(exact, b);
      solver->Mult(b, x);
      REQUIRE(solver->GetConverged());
      A.Mult(x, residual);
      residual -= b;
      REQUIRE(residual.Norml2() < 1e-9);
      // Detach before destruction, mirroring Blast's end-of-stage cleanup.
      solver->SetPreconditioner(nullptr);
   }
}

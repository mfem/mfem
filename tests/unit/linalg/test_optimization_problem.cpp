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
#include <algorithm>
#include <cmath>
#include <memory>

using namespace mfem;

/// |f'(X).D - (f(X + h D) - f(X - h D)) / (2h)|; @a X is restored on return.
static real_t DerivativeError(const ResponseFunction &f, MultiVector &X,
                              const MultiVector &D)
{
   const real_t h = 1e-3;
   MultiVector G(f.GetInputSizes());
   f.Derivative()->MultMV(X, G);
   real_t dfd = 0.0;
   for (int b = 0; b < X.NumBlocks(); b++) { dfd += G[b]*D[b]; }
   for (int b = 0; b < X.NumBlocks(); b++) { X[b].Add(h, D[b]); }
   const real_t fp = f.Eval(X);
   for (int b = 0; b < X.NumBlocks(); b++) { X[b].Add(-2.0*h, D[b]); }
   const real_t fm = f.Eval(X);
   for (int b = 0; b < X.NumBlocks(); b++) { X[b].Add(h, D[b]); }
   return std::abs(dfd - (fp - fm)/(2.0*h));
}

/// Mass matrix of linear elements on four segments of [0, 1].
struct MassMatrix
{
   Mesh mesh = Mesh::MakeCartesian1D(4);
   H1_FECollection fec{1, 1};
   FiniteElementSpace fes{&mesh, &fec};
   BilinearForm a{&fes};
   MassMatrix()
   {
      a.AddDomainIntegrator(new MassIntegrator);
      a.Assemble();
      a.Finalize();
   }
};

TEST_CASE("ResponseFunction derivative", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   QuadraticResponse F(M);
   // G(u, v) = 1/2 u.u + 2 sum(v): A = [I 0; 0 0], b = (0, -2).
   IdentityOperator I(n);
   const Array<int> offsets({0, n, n + 3});
   BlockOperator A(offsets);
   A.SetBlock(0, 0, &I);
   Vector bu(n), bv(3);
   bu = 0.0;
   bv = -2.0;
   QuadraticResponse g(A, MultiVector(bu, bv));

   Vector xu(n), xv(3), du(n), dv(3);
   xu.Randomize(1); xv.Randomize(2); du.Randomize(3); dv.Randomize(4);

   SECTION("One field")
   {
      MultiVector X(xu), D(du);
      REQUIRE(F.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(xu, xu)));
      REQUIRE(DerivativeError(F, X, D) == MFEM_Approx(0.0, 1e-10));
   }
   SECTION("Callable")
   {
      auto dF = F.Derivative();
      CallableResponse f(Array<int>({n}), [&M](const MultiVector &X)
      { return 0.5*M.InnerProduct(X[0], X[0]); }, dF.get());
      MultiVector X(xu), D(du);
      REQUIRE(f.Eval(X) == MFEM_Approx(F.Eval(X)));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));
   }
   SECTION("Two fields")
   {
      MultiVector X(xu, xv), D(du, dv);
      REQUIRE(g.Eval(X) == MFEM_Approx(0.5*(xu*xu) + 2.0*xv.Sum()));
      REQUIRE(DerivativeError(g, X, D) == MFEM_Approx(0.0, 1e-10));
   }
}

TEST_CASE("LinearResponse", "[OptimizationProblem]")
{
   Vector cu(5), cv(3), xu(5), xv(3), du(5), dv(3);
   cu.Randomize(1); cv.Randomize(2); xu.Randomize(3); xv.Randomize(4);
   du.Randomize(5); dv.Randomize(6);

   SECTION("One field")
   {
      LinearResponse f(cu);
      MultiVector X(xu), D(du);
      REQUIRE(f.Eval(X) == MFEM_Approx(cu*xu));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));
   }
   SECTION("Two fields")
   {
      const MultiVector C(cu, cv);
      LinearResponse f(C);
      MultiVector X(xu, xv), D(du, dv);
      REQUIRE(f.GetInputSizes() == Array<int>({5, 3}));
      REQUIRE(f.Eval(X) == MFEM_Approx(cu*xu + cv*xv));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));

      MultiVector H;
      f.Derivative()->GetGradientMV(X).MultMV(D, H);
      REQUIRE(H[0].Normlinf() == 0.0);
      REQUIRE(H[1].Normlinf() == 0.0);
   }
}

TEST_CASE("QuadraticResponse", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();

   Vector bu(n), bv(n), xu(n), xv(n), du(n), dv(n);
   bu.Randomize(1); bv.Randomize(2); xu.Randomize(3); xv.Randomize(4);
   du.Randomize(5); dv.Randomize(6);

   SECTION("One field")
   {
      QuadraticResponse f(M, bu);
      MultiVector X(xu), D(du);
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(xu, xu) - bu*xu));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));

      MultiVector H;
      Vector Md(n);
      M.Mult(du, Md);
      f.Derivative()->GetGradientMV(X).MultMV(D, H);
      H[0] -= Md;
      REQUIRE(H[0].Normlinf() == MFEM_Approx(0.0));
   }
   SECTION("Two fields")
   {
      // A = [M M; M 2M], b = (bu, bv)
      SparseMatrix M2(M);
      M2 *= 2.0;
      Array<int> offsets({0, n, 2*n});
      BlockMatrix A(offsets);
      A.SetBlock(0, 0, &M);
      A.SetBlock(0, 1, &M);
      A.SetBlock(1, 0, &M);
      A.SetBlock(1, 1, &M2);

      QuadraticResponse f(A, MultiVector(bu, bv));
      MultiVector X(xu, xv), D(du, dv);
      const real_t xAx = M.InnerProduct(xu, xu) + 2.0*M.InnerProduct(xu, xv)
                         + 2.0*M.InnerProduct(xv, xv);
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*xAx - bu*xu - bv*xv));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));
   }
   SECTION("Shift")
   {
      // f(x) = 1/2 (x - y)^T M (x - y) - b^T (x - y)
      QuadraticResponse f(M, bu);
      auto y = std::make_shared<MultiVector>(xv);
      f.SetShift(std::shared_ptr<const MultiVector>(y));
      MultiVector X(xu), D(du);
      Vector z(n);
      subtract(xu, xv, z);
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(z, z) - bu*z));
      REQUIRE(DerivativeError(f, X, D) == MFEM_Approx(0.0, 1e-10));

      MultiVector H;
      Vector Md(n);
      M.Mult(du, Md);
      f.Derivative()->GetGradientMV(X).MultMV(D, H);
      H[0] -= Md;
      REQUIRE(H[0].Normlinf() == MFEM_Approx(0.0));

      // The shared shift is read at each evaluation.
      xv *= 2.0;
      subtract(xu, xv, z);
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(z, z) - bu*z));

      // A copied shift is a snapshot.
      f.SetShift(xv);
      xv = 0.0;
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(z, z) - bu*z));

      f.SetShift(nullptr);
      REQUIRE(f.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(xu, xu) - bu*xu));
   }
   SECTION("Matrix-free operator")
   {
      // A matrix-free block gives the same value and gradient.
      SparseMatrix M2(M);
      M2 *= 2.0;
      ScaledOperator A(&M, 2.0);
      QuadraticResponse fs(M2, bu), fa(A, bu);
      MultiVector X(xu);
      REQUIRE(fa.Eval(X) == MFEM_Approx(fs.Eval(X)));
      MultiVector Gs, Ga;
      fs.Derivative()->MultMV(X, Gs);
      fa.Derivative()->MultMV(X, Ga);
      Gs[0] -= Ga[0];
      REQUIRE(Gs[0].Normlinf() == MFEM_Approx(0.0));
   }
   SECTION("BlockOperator")
   {
      // A = [M M; M 2M] with a matrix-free block matches the BlockMatrix.
      SparseMatrix M2(M);
      M2 *= 2.0;
      ScaledOperator M2free(&M, 2.0);
      Array<int> offsets({0, n, 2*n});
      BlockMatrix Am(offsets);
      Am.SetBlock(0, 0, &M);
      Am.SetBlock(0, 1, &M);
      Am.SetBlock(1, 0, &M);
      Am.SetBlock(1, 1, &M2);
      BlockOperator Ao(offsets);
      Ao.SetBlock(0, 0, &M);
      Ao.SetBlock(0, 1, &M);
      Ao.SetBlock(1, 0, &M);
      Ao.SetBlock(1, 1, &M2free);
      const MultiVector b(bu, bv);

      QuadraticResponse fm(Am, b), fo(Ao, b);
      MultiVector X(xu, xv), D(du, dv);
      REQUIRE(fo.GetInputSizes() == Array<int>({n, n}));
      REQUIRE(fo.Eval(X) == MFEM_Approx(fm.Eval(X)));
      REQUIRE(DerivativeError(fo, X, D) == MFEM_Approx(0.0, 1e-10));
   }
}

#ifdef MFEM_USE_MPI
/// Sum of the entries of a single field, reduced over the ranks.
class SumResponse : public ResponseFunction
{
public:
   SumResponse(MPI_Comm comm, int n)
      : ResponseFunction(comm, Array<int>({n})) {}
   real_t Eval(const MultiVector &x) const override
   { return GlobalSum(x[0].Sum()); }
};

TEST_CASE("Responses summed over ranks", "[OptimizationProblem][Parallel]")
{
   const MPI_Comm comm = MPI_COMM_WORLD;
   const int rank = Mpi::WorldRank();
   auto global = [comm](real_t s)
   {
      MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    comm);
      return s;
   };

   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   Vector c(n), x(n);
   c.Randomize(1 + rank); x.Randomize(11 + rank);
   MultiVector X(x);

   SECTION("ResponseFunction with a communicator")
   {
      SumResponse f(comm, n);
      REQUIRE(f.GetComm() == comm);
      REQUIRE(f.Eval(X) == MFEM_Approx(global(x.Sum())));
   }
   SECTION("LinearResponse")
   {
      LinearResponse fl(c), fg(comm, c);
      REQUIRE(fl.Eval(X) == MFEM_Approx(c*x));
      REQUIRE(fg.Eval(X) == MFEM_Approx(global(c*x)));
   }
   SECTION("QuadraticResponse")
   {
      const real_t local = 0.5*M.InnerProduct(x, x) - c*x;
      QuadraticResponse fl(M, c), fg(comm, M, c);
      REQUIRE(fl.Eval(X) == MFEM_Approx(local));
      REQUIRE(fg.Eval(X) == MFEM_Approx(global(local)));
   }
}
#endif

TEST_CASE("OptimizationProblem assembly", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   QuadraticResponse F(M);

   OptimizationProblem prob;
   const int u = prob.RegisterField(n);
   const int v = prob.RegisterField(3);
   Vector lb(n), ub(n);
   lb = -1.0; ub = 1.0;
   prob.SetFieldBounds(u, lb, ub);
   prob.UpdateFieldSize(v, 3, Array<int>({0, 2}));
   prob.RegisterResponse(ResponseSpec::Objective(), Array<int>({u}), &F);
   prob.RegisterResponse(ResponseSpec::Inequality(0.0, 1.0),
                         Array<int>({u}), &F);
   prob.RegisterResponse(ResponseSpec::Equality(0.5), Array<int>({u}), &F);
   prob.RegisterResponse(ResponseSpec::Inequality(-1.0, 2.0),
                         Array<int>({u}), &F);
   prob.Finalize();

   Vector xu(n), xv(3);
   xu = 1.0; xv = 0.0;
   MultiVector X(xu, xv);

   SECTION("Constraint ordering and bounds")
   {
      // equalities first, then inequalities in registration order
      REQUIRE(prob.GetNumEqualityConstraints() == 1);
      REQUIRE(prob.GetNumConstraints() == 3);
      const Vector &lo = prob.GetConstraintLowerBounds();
      const Vector &up = prob.GetConstraintUpperBounds();
      REQUIRE(lo(0) == 0.5);
      REQUIRE(lo(1) == 0.0);
      REQUIRE(lo(2) == -1.0);
      REQUIRE(up(0) == 0.5);
      REQUIRE(up(1) == 1.0);
      REQUIRE(up(2) == 2.0);
   }
   SECTION("Field bounds and essential dofs")
   {
      REQUIRE(prob.HasFieldBounds(u));
      REQUIRE_FALSE(prob.HasFieldBounds(v));
      REQUIRE(prob.GetFieldLowerBounds(u).Min() == -1.0);
      REQUIRE(prob.GetFieldUpperBounds(u).Max() == 1.0);
      REQUIRE(prob.GetEssDofs(u).Size() == 0);
      REQUIRE(prob.GetEssDofs(v).Size() == 2);
   }
   SECTION("Objective")
   {
      // 1/2 * integral of 1 over [0, 1]
      REQUIRE(prob.EvalObjective(X) == MFEM_Approx(0.5));
      MultiVector G;
      prob.EvalObjectiveDerivative(X, G);
      REQUIRE(G.NumBlocks() == 2);
      REQUIRE(G[0].Sum() == MFEM_Approx(1.0));
      REQUIRE(G[1].Norml2() == 0.0);
   }
   SECTION("Constraints")
   {
      Vector c;
      prob.EvalConstraints(X, c);
      REQUIRE(c.Size() == 3);
      REQUIRE(c(0) == MFEM_Approx(0.5));

      DenseMatrix JT;
      prob.EvalInequalityConstraintJacobianTranspose(X, JT);
      REQUIRE(JT.Height() == n + 3);
      REQUIRE(JT.Width() == 2);
      Vector col;
      JT.GetColumn(1, col);
      REQUIRE(col.Sum() == MFEM_Approx(1.0));

      DenseMatrix JE;
      prob.EvalEqualityConstraintJacobianTranspose(X, JE);
      REQUIRE(JE.Width() == 1);
   }
}

TEST_CASE("OptimizationProblem specification change", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   QuadraticResponse F(M);

   OptimizationProblem prob;
   const int u = prob.RegisterField(M.Height());
   const int f0 = prob.RegisterResponse(ResponseSpec::Objective(),
                                        Array<int>({u}), &F);
   const int f1 = prob.RegisterResponse(ResponseSpec::Equality(0.5),
                                        Array<int>({u}), &F);
   prob.Finalize();

   prob.UpdateResponseSpec(f1, ResponseSpec::Inequality(0.0, 1.0));
   REQUIRE_FALSE(prob.IsFinalized());
   prob.Finalize();
   REQUIRE(prob.HasObjective());
   REQUIRE(prob.GetNumEqualityConstraints() == 0);
   REQUIRE(prob.GetNumConstraints() == 1);
   REQUIRE(prob.GetConstraintLowerBounds()(0) == 0.0);
   REQUIRE(prob.GetConstraintUpperBounds()(0) == 1.0);

   // the new equality comes before the inequality registered after it
   prob.UpdateResponseSpec(f0, ResponseSpec::Equality(0.25));
   prob.Finalize();
   REQUIRE_FALSE(prob.HasObjective());
   REQUIRE(prob.GetNumEqualityConstraints() == 1);
   REQUIRE(prob.GetNumConstraints() == 2);
   REQUIRE(prob.GetConstraintLowerBounds()(0) == 0.25);
   REQUIRE(prob.GetConstraintLowerBounds()(1) == 0.0);

   // a disabled response drops out and the others keep their order
   prob.UpdateResponseSpec(f0, ResponseSpec::Disabled());
   prob.Finalize();
   REQUIRE_FALSE(prob.HasObjective());
   REQUIRE(prob.GetNumEqualityConstraints() == 0);
   REQUIRE(prob.GetNumConstraints() == 1);
   REQUIRE(prob.GetConstraintLowerBounds()(0) == 0.0);

   prob.UpdateResponseSpec(f0, ResponseSpec::Objective());
   prob.Finalize();
   REQUIRE(prob.HasObjective());
   REQUIRE(prob.GetNumConstraints() == 1);
}

TEST_CASE("SubOptimizationProblem", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   QuadraticResponse F(M);
   // G(u, v) = 1/2 u.u + 2 sum(v): A = [I 0; 0 0], b = (0, -2).
   IdentityOperator I(n);
   const Array<int> offsets({0, n, n + 3});
   BlockOperator A(offsets);
   A.SetBlock(0, 0, &I);
   Vector bu(n), bv(3);
   bu = 0.0;
   bv = -2.0;
   QuadraticResponse g(A, MultiVector(bu, bv));

   OptimizationProblem prob;
   const int u = prob.RegisterField(n, Array<int>({0, n-1}));
   const int v = prob.RegisterField(3);
   Vector lb(n), ub(n);
   for (int i = 0; i < n; i++) { lb(i) = -i; ub(i) = i; }
   prob.SetFieldBounds(u, lb, ub);
   const int f_obj = prob.RegisterResponse(ResponseSpec::Objective(),
                                           Array<int>({u}), &F);
   const int f_g = prob.RegisterResponse(ResponseSpec::Inequality(0.0, 1.0),
                                         Array<int>({u, v}), &g);
   prob.Finalize();

   Vector xu(n), xv(3);
   for (int i = 0; i < n; i++) { xu(i) = 1.0 + i; }
   xv = 0.5;
   MultiVector X(xu, xv);
   const real_t f_full = prob.EvalObjective(X);
   const real_t g_full = prob.EvalConstraint(0, X);
   MultiVector Gf;
   prob.EvalConstraintDerivative(0, X, Gf);
   REQUIRE(prob.GetConstraintFieldIds(0) == Array<int>({u, v}));

   SECTION("Essential dofs kept, inactive field copied")
   {
      SubOptimizationProblem s =
         prob.MakeSubProblem(Array<int>({u}), Array<int>({f_obj, f_g}), &X,
                             true);
      xv = 100.0; // must not affect s (X was copied)
      Vector xu1(xu);
      MultiVector Xs(xu1);
      REQUIRE(s.EvalObjective(Xs) == MFEM_Approx(f_full));
      REQUIRE(s.EvalConstraint(0, Xs) == MFEM_Approx(g_full));
      MultiVector d;
      s.EvalConstraintDerivative(0, Xs, d);
      REQUIRE(d.NumBlocks() == 1);
      REQUIRE(d[0].Size() == n);
      for (int i = 0; i < n; i++)
      {
         REQUIRE(d[0](i) == MFEM_Approx(Gf[0](i)));
      }
      REQUIRE(s.GetEssDofs(0).Size() == 2);
      REQUIRE(s.GetConstraintFieldIds(0) == Array<int>({0}));
      DenseMatrix JT;
      s.EvalInequalityConstraintJacobianTranspose(Xs, JT);
      REQUIRE(JT.Height() == n);
      REQUIRE(JT.Width() == 1);
      REQUIRE(JT(2, 0) == MFEM_Approx(Gf[0](2)));
   }
   SECTION("Essential dofs frozen, values shared")
   {
      SubOptimizationProblem s =
         prob.MakeSubProblem(Array<int>({u}), Array<int>({f_obj, f_g}), &X,
                             false, {prob.GetEssDofs(u)});
      Vector xr(n-2);
      for (int i = 0; i < n-2; i++) { xr(i) = xu(i+1); }
      MultiVector Xs(xr);
      REQUIRE(s.EvalObjective(Xs) == MFEM_Approx(f_full));
      REQUIRE(s.EvalConstraint(0, Xs) == MFEM_Approx(g_full));
      MultiVector d, dO, dOf;
      s.EvalConstraintDerivative(0, Xs, d);
      s.EvalObjectiveDerivative(Xs, dO);
      prob.EvalObjectiveDerivative(X, dOf);
      REQUIRE(d[0].Size() == n-2);
      for (int i = 0; i < n-2; i++)
      {
         REQUIRE(d[0](i) == MFEM_Approx(Gf[0](i+1)));
         REQUIRE(dO[0](i) == MFEM_Approx(dOf[0](i+1)));
      }
      REQUIRE(s.GetEssDofs(0).Size() == 0);
   }
   SECTION("Subset of dofs frozen in each field")
   {
      // free dofs: v {0, 2}, u {0, 2, 4}; the essential dofs 0 and n-1 = 4 of
      // u stay and are renumbered
      const Array<int> free_v({0, 2}), free_u({0, 2, 4});
      SubOptimizationProblem s =
         prob.MakeSubProblem(Array<int>({v, u}), Array<int>({f_obj, f_g}), &X,
                             false, {Array<int>({1}), Array<int>({3, 1})});
      REQUIRE(s.GetFieldSizes() == Array<int>({2, 3}));
      REQUIRE(s.GetEssDofs(0).Size() == 0);
      REQUIRE(s.GetEssDofs(1) == Array<int>({0, 2}));
      REQUIRE_FALSE(s.HasFieldBounds(0));
      REQUIRE(s.GetFieldUpperBounds(1)(1) == 2.0);
      REQUIRE(s.GetFieldLowerBounds(1)(2) == -4.0);

      // move the free dofs away from X in both problems
      Vector xv_free({1.0, 2.0}), xu_free({3.0, 4.0, 5.0});
      Vector xu1(xu), xv1(xv);
      xv1.SetSubVector(free_v, xv_free);
      xu1.SetSubVector(free_u, xu_free);
      MultiVector Xs(xv_free, xu_free), X1(xu1, xv1);
      REQUIRE(s.EvalObjective(Xs) == MFEM_Approx(prob.EvalObjective(X1)));
      REQUIRE(s.EvalConstraint(0, Xs) ==
              MFEM_Approx(prob.EvalConstraint(0, X1)));
      MultiVector d, d1, dO, dO1;
      s.EvalConstraintDerivative(0, Xs, d);
      prob.EvalConstraintDerivative(0, X1, d1);
      s.EvalObjectiveDerivative(Xs, dO);
      prob.EvalObjectiveDerivative(X1, dO1);
      for (int i = 0; i < free_v.Size(); i++)
      {
         REQUIRE(d[0](i) == MFEM_Approx(d1[1](free_v[i])));
         REQUIRE(dO[0](i) == 0.0);
      }
      for (int i = 0; i < free_u.Size(); i++)
      {
         REQUIRE(d[1](i) == MFEM_Approx(d1[0](free_u[i])));
         REQUIRE(dO[1](i) == MFEM_Approx(dO1[0](free_u[i])));
      }
   }
   SECTION("Fields reordered, constraint only")
   {
      SubOptimizationProblem s = prob.MakeSubProblem(Array<int>({v, u}),
                                                     Array<int>({f_g}));
      MultiVector Xs(xv, xu);
      REQUIRE_FALSE(s.HasObjective());
      REQUIRE(s.EvalConstraint(0, Xs) == MFEM_Approx(g_full));
      MultiVector d;
      s.EvalConstraintDerivative(0, Xs, d);
      REQUIRE(d[0].Size() == 3);
      REQUIRE(d[0](0) == MFEM_Approx(2.0));
      REQUIRE(d[1](3) == MFEM_Approx(Gf[0](3)));
      REQUIRE(s.GetParentFieldId(0) == v);
      REQUIRE(s.GetConstraintFieldIds(0) == Array<int>({1, 0}));
   }
}

TEST_CASE("SLBQP on an OptimizationProblem", "[OptimizationProblem][SLBQP]")
{
   // min |x - xt| subject to w.x = a and 0 <= x <= 1
   const int n = 20;
   Vector xt(n), w(n), x(n), lb(n), ub(n);
   xt.Randomize(1);
   xt *= 2.0;
   w.Randomize(2);
   w += 1.0;
   lb = 0.0; ub = 1.0;
   const real_t a = 0.4*w.Sum();
   LinearResponse c(w);

   OptimizationProblem prob;
   const int u = prob.RegisterField(n);
   prob.SetFieldBounds(u, lb, ub);
   prob.RegisterResponse(ResponseSpec::Equality(a), Array<int>({u}), &c);
   prob.Finalize();

   SLBQPOptimizer slbqp;
   slbqp.SetMaxIter(100);
   slbqp.SetAbsTol(1e-14);
   slbqp.SetRelTol(1e-14);
   slbqp.SetPrintLevel(-1);
   slbqp.SetOptimizationProblem(prob);
   slbqp.Mult(xt, x);
   REQUIRE(slbqp.GetConverged());
   REQUIRE(w*x == MFEM_Approx(a, 1e-8, 1e-8));

   // x = min(1, max(0, xt + l w)) for a multiplier l
   real_t l = 0.0;
   for (int i = 0; i < n; i++)
   {
      if (x(i) > 0.0 && x(i) < 1.0) { l = (x(i) - xt(i))/w(i); }
   }
   for (int i = 0; i < n; i++)
   {
      const real_t y = xt(i) + l*w(i);
      const real_t y_clamped = std::min<real_t>(1.0, std::max<real_t>(0.0, y));
      REQUIRE(x(i) == MFEM_Approx(y_clamped, 1e-8, 1e-8));
   }
}

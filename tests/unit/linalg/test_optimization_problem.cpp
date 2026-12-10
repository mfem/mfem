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

/// Derivative of G(u, v) = 1/2 u.u + 2 sum(v): dG = (u, 2).
class GDerivative : public Operator
{
public:
   GDerivative(int w) : Operator(w) {}
   void Mult(const Vector &, Vector &) const override
   { MFEM_ABORT("Use MultMV()."); }
   void MultMV(const MultiVector &X, MultiVector &Y) const override
   { Y[0] = X[0]; Y[1] = 2.0; }
};

/// G(u, v) = 1/2 u.u + 2 sum(v), a functional of two fields.
class GFunctional : public Functional
{
   std::shared_ptr<Operator> d;
public:
   GFunctional(int nu, int nv)
      : Functional(Array<int>({nu, nv})),
   d(std::make_shared<GDerivative>(nu + nv)) {}
   real_t Eval(const MultiVector &X) const override
   { return 0.5*(X[0]*X[0]) + 2.0*X[1].Sum(); }
   std::shared_ptr<Operator> Derivative() const override { return d; }
};

/// F(u) = 1/2 u^T M u with M the mass matrix, derivative u -> M u.
static FunctionalWrapper MassFunctional(SparseMatrix &M)
{
   return FunctionalWrapper(
             Array<int>({M.Height()}),
   [&M](const MultiVector &X) { return 0.5*M.InnerProduct(X[0], X[0]); },
   new LinearMVOperator(&M), true);
}

/// Derivative of W(x) = w.x: dW = w.
class WDerivative : public Operator
{
   const Vector &w;
public:
   WDerivative(const Vector &w) : Operator(w.Size()), w(w) {}
   void Mult(const Vector &, Vector &) const override
   { MFEM_ABORT("Use MultMV()."); }
   void MultMV(const MultiVector &, MultiVector &Y) const override
   { Y[0] = w; }
};

/// W(x) = w.x, a linear functional of one field.
class WFunctional : public Functional
{
   const Vector &w;
   std::shared_ptr<Operator> d;
public:
   WFunctional(const Vector &w)
      : Functional(Array<int>({w.Size()})), w(w),
   d(std::make_shared<WDerivative>(w)) {}
   real_t Eval(const MultiVector &X) const override { return w*X[0]; }
   std::shared_ptr<Operator> Derivative() const override { return d; }
};

/// |f'(X).D - (f(X + h D) - f(X - h D)) / (2h)|; @a X is restored on return.
static real_t DerivativeError(const Functional &f, MultiVector &X,
                              const MultiVector &D)
{
   const real_t h = 1e-3;
   MultiVector G(f.InputSizes());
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

TEST_CASE("Functional derivative", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   FunctionalWrapper F = MassFunctional(M);
   GFunctional g(n, 3);

   Vector xu(n), xv(3), du(n), dv(3);
   xu.Randomize(1); xv.Randomize(2); du.Randomize(3); dv.Randomize(4);

   SECTION("One field")
   {
      MultiVector X(xu), D(du);
      REQUIRE(F.Eval(X) == MFEM_Approx(0.5*M.InnerProduct(xu, xu)));
      REQUIRE(DerivativeError(F, X, D) == MFEM_Approx(0.0, 1e-10));
   }
   SECTION("Two fields")
   {
      MultiVector X(xu, xv), D(du, dv);
      REQUIRE(g.Eval(X) == MFEM_Approx(0.5*(xu*xu) + 2.0*xv.Sum()));
      REQUIRE(DerivativeError(g, X, D) == MFEM_Approx(0.0, 1e-10));
   }
}

TEST_CASE("OptimizationProblem assembly", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   FunctionalWrapper F = MassFunctional(M);

   OptimizationProblem prob;
   const int u = prob.RegisterField(n);
   const int v = prob.RegisterField(3);
   Vector lb(n), ub(n);
   lb = -1.0; ub = 1.0;
   prob.SetFieldBounds(u, lb, ub);
   prob.UpdateFieldSize(v, 3, Array<int>({0, 2}));
   prob.RegisterFunctional(FunctionalRole::Objective(), Array<int>({u}), &F);
   prob.RegisterFunctional(FunctionalRole::Inequality(0.0, 1.0),
                           Array<int>({u}), &F);
   prob.RegisterFunctional(FunctionalRole::Equality(0.5), Array<int>({u}), &F);
   prob.RegisterFunctional(FunctionalRole::Inequality(-1.0, 2.0),
                           Array<int>({u}), &F);
   prob.Finalize();

   Vector xu(n), xv(3);
   xu = 1.0; xv = 0.0;
   MultiVector X(xu, xv);

   SECTION("Constraint ordering and bounds")
   {
      // equalities first, then inequalities in registration order
      REQUIRE(prob.GetNumEqualities() == 1);
      REQUIRE(prob.GetNumConstraints() == 3);
      const Vector &lo = prob.GetConstraintsLowerBounds();
      const Vector &up = prob.GetConstraintsUpperBounds();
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

TEST_CASE("OptimizationProblem role change", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   FunctionalWrapper F = MassFunctional(M);

   OptimizationProblem prob;
   const int u = prob.RegisterField(M.Height());
   const int f0 = prob.RegisterFunctional(FunctionalRole::Objective(),
                                          Array<int>({u}), &F);
   const int f1 = prob.RegisterFunctional(FunctionalRole::Equality(0.5),
                                          Array<int>({u}), &F);
   prob.Finalize();

   prob.ChangeRole(f1, FunctionalRole::Inequality(0.0, 1.0));
   REQUIRE_FALSE(prob.IsFinalized());
   prob.Finalize();
   REQUIRE(prob.HasObjective());
   REQUIRE(prob.GetNumEqualities() == 0);
   REQUIRE(prob.GetNumConstraints() == 1);
   REQUIRE(prob.GetConstraintsLowerBounds()(0) == 0.0);
   REQUIRE(prob.GetConstraintsUpperBounds()(0) == 1.0);

   // the new equality comes before the inequality registered after it
   prob.ChangeRole(f0, FunctionalRole::Equality(0.25));
   prob.Finalize();
   REQUIRE_FALSE(prob.HasObjective());
   REQUIRE(prob.GetNumEqualities() == 1);
   REQUIRE(prob.GetNumConstraints() == 2);
   REQUIRE(prob.GetConstraintsLowerBounds()(0) == 0.25);
   REQUIRE(prob.GetConstraintsLowerBounds()(1) == 0.0);
}

TEST_CASE("SubOptimizationProblem", "[OptimizationProblem]")
{
   MassMatrix mass;
   SparseMatrix &M = mass.a.SpMat();
   const int n = M.Height();
   FunctionalWrapper F = MassFunctional(M);
   GFunctional g(n, 3);

   OptimizationProblem prob;
   const int u = prob.RegisterField(n, Array<int>({0, n-1}));
   const int v = prob.RegisterField(3);
   Vector lb(n), ub(n);
   for (int i = 0; i < n; i++) { lb(i) = -i; ub(i) = i; }
   prob.SetFieldBounds(u, lb, ub);
   const int f_obj = prob.RegisterFunctional(FunctionalRole::Objective(),
                                             Array<int>({u}), &F);
   const int f_g = prob.RegisterFunctional(FunctionalRole::Inequality(0.0, 1.0),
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

   SECTION("Essential dofs kept, inactive field copied")
   {
      SubOptimizationProblem s = prob.MakeSubProblem(Array<int>({u}),
                                                     Array<int>({f_obj, f_g}), &X, true);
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
      DenseMatrix JT;
      s.EvalInequalityConstraintJacobianTranspose(Xs, JT);
      REQUIRE(JT.Height() == n);
      REQUIRE(JT.Width() == 1);
      REQUIRE(JT(2, 0) == MFEM_Approx(Gf[0](2)));
   }
   SECTION("Essential dofs removed, values shared")
   {
      SubOptimizationProblem s = prob.MakeSubProblem(Array<int>({u}),
                                                     Array<int>({f_obj, f_g}), &X,
                                                     false, true);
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
      REQUIRE(s.ParentFieldId(0) == v);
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
   WFunctional c(w);

   OptimizationProblem prob;
   const int u = prob.RegisterField(n);
   prob.SetFieldBounds(u, lb, ub);
   prob.RegisterFunctional(FunctionalRole::Equality(a), Array<int>({u}), &c);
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

// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

// The nonlinear hybridized Darcy operator, and NPC.
//
// Two subjects, together because the second is the alternative to the first.
// CondenseThenLinearise reduces a nonlinear problem to an operator on the
// TRACE, whose gradient is the Schur complement and whose three gradient modes
// must agree; NPC (Nguyen, Peraire & Cockburn, JCP 228 (2009) 8841-8855)
// instead runs Newton on the FULL (q, u, lambda) system with the Jacobian
// solved by hybridized elimination.
//
// This file was test_mixed_system_linearise_first.cpp and tested a third thing, an
// NLOrdering::LineariseThenCondense that claimed to be NPC and was not: it was
// an operator on the trace alone, so its fields were a function of the trace
// where NPC's are Newton state. It is deleted, and the cases that were about
// it went with it.

#include "mfem.hpp"
#include "unit_tests.hpp"

#include <cstring>
#include <vector>

using namespace mfem;

namespace mixed_system_npc
{

// A two-equation nonlinear system whose state dependence is scaled by eps, so
// the same problem can be turned linear without changing anything else. The
// coupling makes d(flux residual)/dp nonzero, which is the block the local
// elimination has to carry.
class ScaledCoupledFlux : public MixedFluxFunction
{
   real_t eps;

   void Entries(const Vector &u, real_t &a00, real_t &a11, real_t &a01) const
   {
      a00 = 1.0 + eps * 0.5 * u(0) * u(0);
      a11 = 2.0 + eps * 0.5 * u(1) * u(1);
      a01 = 0.25 + eps * 0.1 * u(0) * u(1);
   }

public:
   ScaledCoupledFlux(int dim_, real_t e)
      : MixedFluxFunction(2, dim_), eps(e) { }

   real_t ComputeDualFlux(const Vector &u, const DenseMatrix &flux,
                          ElementTransformation &,
                          DenseMatrix &df) const override
   {
      real_t a00, a11, a01;
      Entries(u, a00, a11, a01);
      df.SetSize(2, dim);
      for (int d = 0; d < dim; d++)
      {
         df(0, d) = a00 * flux(0, d) + a01 * flux(1, d);
         df(1, d) = a01 * flux(0, d) + a11 * flux(1, d);
      }
      return std::max(a00, a11);
   }

   real_t ComputeFlux(const Vector &, ElementTransformation &,
                      DenseMatrix &flux) const override
   { flux = 0.0; return 0.0; }

   void ComputeDualFluxJacobian(const Vector &u, const DenseMatrix &flux,
                                ElementTransformation &, DenseMatrix &J_u,
                                DenseMatrix &J_F) const override
   {
      real_t a00, a11, a01;
      Entries(u, a00, a11, a01);
      J_F.SetSize(2*dim, 2*dim);
      J_F = 0.0;
      J_u.SetSize(2*dim, 2);
      J_u = 0.0;
      for (int d = 0; d < dim; d++)
      {
         J_F(d, d)             = a00;
         J_F(d, dim + d)       = a01;
         J_F(dim + d, d)       = a01;
         J_F(dim + d, dim + d) = a11;

         J_u(d, 0)       = eps * (u(0)*flux(0,d) + 0.1*u(1)*flux(1,d));
         J_u(d, 1)       = eps * (0.1*u(0)*flux(1,d));
         J_u(dim + d, 0) = eps * (0.1*u(1)*flux(0,d));
         J_u(dim + d, 1) = eps * (u(1)*flux(1,d) + 0.1*u(0)*flux(0,d));
      }
   }
};

void SourceTerm(const Vector &x, Vector &g)
{
   g.SetSize(2);
   real_t s = 1.0;
   for (int d = 0; d < x.Size(); d++) { s *= std::sin(M_PI * x(d)); }
   g(0) = s;
   g(1) = -0.7 * s;
}

// A source (s(u), w) on the potential block with s(u) = c u^2. The point is
// that it drives GetPotentialMassNonlinearForm(), which is a different path
// from the block nonlinear form above, and c scales how stiff the local
// problem is.
class SquareSource : public NonlinearFormIntegrator
{
public:
   explicit SquareSource(real_t c_) : c(c_) { }

   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elvect.SetSize(dof);
      elvect = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         elvect.Add(ip.weight * Tr.Weight() * c * u * u, shape);
      }
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elmat.SetSize(dof);
      elmat = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         AddMult_a_VVt(ip.weight * Tr.Weight() * 2.0 * c * u, shape, elmat);
      }
   }

private:
   real_t c;
   Vector shape;
};

/// The same bits, which is what "a function of the trace" has to mean here.
bool BitwiseEqual(const Vector &a, const Vector &b)
{
   if (a.Size() != b.Size()) { return false; }
   return std::memcmp(a.GetData(), b.GetData(),
                      a.Size()*sizeof(real_t)) == 0;
}

/// Collects the outer residual norm of every Newton iteration.
class NormHistory : public IterativeSolverMonitor
{
public:
   std::vector<real_t> norms;
   void MonitorResidual(int, real_t norm, const Vector &, bool) override
   { norms.push_back(norm); }
};

struct Outcome
{
   std::vector<real_t> norms;   ///< outer residual, per Newton iteration
   Vector p;                    ///< the potential recovered at the end
   long local_nl_iters = 0;     ///< local nonlinear iterations, summed
   bool converged = false;
};

/// Solve the hybridized nonlinear problem.
Outcome Solve(Mesh &mesh, int order, real_t eps, int max_it = 20,
              MixedSystemHybridization::GradientMode gmode =
                 MixedSystemHybridization::GradientMode::Assembled)
{
   const int dim = mesh.Dimension();
   const int neq = 2;
   ScaledCoupledFlux flux(dim, eps);

   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, neq * dim, Ordering::byNODES);
   FiniteElementSpace fes_p(&mesh, &p_coll, neq, Ordering::byNODES);
   FiniteElementSpace fes_t(&mesh, &t_coll, neq, Ordering::byNODES);

   MixedSystemForm mixed_system(&fes_u, &fes_p);

   BlockNonlinearForm *Mnl = mixed_system.GetBlockNonlinearForm();
   Mnl->AddDomainIntegrator(new MixedConductionNLFIntegrator(flux));
   auto *face = new MixedConductionNLFIntegrator(flux);
   Vector taus(neq);
   taus = 1.0;
   face->SetVariableStabilization(taus);
   Mnl->AddInteriorFaceIntegrator(face);

   MixedBilinearForm *Bform = mixed_system.GetFluxDivForm();
   Bform->AddDomainIntegrator(
      new VectorBlockDiagonalIntegrator(neq, new VectorDivergenceIntegrator));
   Bform->AddInteriorFaceIntegrator(
      new VectorBlockDiagonalIntegrator(
         neq, new TransposeIntegrator(new DGNormalTraceIntegrator(-1.))));

   VectorFunctionCoefficient gcoeff(neq, SourceTerm);
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(
      new VectorDomainLFIntegrator(gcoeff));

   Array<int> ess;
   mixed_system.EnableHybridization(
      &fes_t,
      new VectorBlockDiagonalIntegrator(neq, new NormalTraceJumpIntegrator),
      ess);

   mixed_system.Assemble();

   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetLocalNLSolver(MixedSystemHybridization::LSsolveType::Newton, 100, 1e-13,
                        1e-15, -1);
   dh->SetGradientMode(gmode);

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;

   OperatorPtr op;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, op, X, RHS, true);

   // GSSmoother needs a SparseMatrix, so the matrix-free mode goes without.
   GSSmoother prec;
   GMRESSolver lin;
   lin.SetKDim(500);
   lin.SetMaxIter(4000);
   lin.SetRelTol(1e-14);
   lin.SetAbsTol(0.0);
   if (gmode == MixedSystemHybridization::GradientMode::Assembled)
   {
      lin.SetPreconditioner(prec);
   }

   NormHistory history;
   NewtonSolver newton;
   newton.SetSolver(lin);
   newton.SetOperator(*op);
   newton.SetRelTol(1e-12);
   newton.SetAbsTol(1e-14);
   newton.SetMaxIter(max_it);
   newton.SetPrintLevel(-1);
   newton.SetMonitor(history);
   newton.Mult(RHS, X);

   Outcome out;
   out.norms = history.norms;
   out.converged = newton.GetConverged();
   out.local_nl_iters = dh->GetNumLocalNLIterations();
   mixed_system.RecoverFEMSolution(X, x);
   out.p = x.GetBlock(1);
   return out;
}

} // namespace mixed_system_npc

namespace mixed_system_npc
{

/// The semilinear problem of the two tests below: (c p^2, w) on the potential
/// mass form, Dirichlet trace all round. Returns the reduced operator.
struct SemilinearHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   MixedSystemForm mixed_system;
   ConstantCoefficient one;
   Array<int> ess_flux;
   OperatorHandle R;
   Vector X, B;
   BlockVector sol;
   FunctionCoefficient src;

   /// @a src_scale drives a source on the potential, so that the problem has a
   /// solution other than zero. The gradient tests below leave it at zero and
   /// evaluate at a randomised trace instead; only a solve needs it.
   SemilinearHDG(int n, int order, real_t c,
                 MixedSystemHybridization::GradientMode gmode =
                    MixedSystemHybridization::GradientMode::Assembled,
                 real_t src_scale = 0.0)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE)),
        u_coll(order, 2, BasisType::GaussLobatto), p_coll(order, 2),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        mixed_system(&Vh, &Wh), one(1.0),
        src([src_scale](const Vector &X_)
   { return src_scale*std::sin(M_PI*X_(0))*std::sin(M_PI*X_(1)); })
   {
      if (src_scale != 0.0)
      {
         mixed_system.GetPotentialRHS()->AddDomainIntegrator(
            new DomainLFIntegrator(src));
      }
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new SquareSource(c));
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;
      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetGradientMode(gmode);
      // The control has to be a control. CondenseThenLinearise solves the
      // local problem to this tolerance, and an inexact local solve is itself
      // a residual error, so the default 1e-6 would put the reference at 1e-6
      // and hide anything smaller.
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 1000, 1e-14, 1e-30);
      mixed_system.GetHybridization()->SetEssentialBC(ess_bdr);
      mixed_system.Assemble();

      sol.Update(mixed_system.GetOffsets());
      sol = 0.0;
      mixed_system.FormLinearSystem(ess_flux, sol, R, X, B, true);
   }

   Operator &op() { return *R.Ptr(); }
   const Array<int> &ess() const
   { return mixed_system.GetHybridization()->GetEssentialTrueDofs(); }
};


/** @brief The semilinear problem again, with the boundary constraint carried
    by @a bdr_td.size() integrators instead of one, and the boundary trace left
    FREE.

    Both halves matter. The boundary face integrators of a NonlinearForm reach
    MixedSystemHybridization as a LIST and are applied one at a time, where the
    interior ones arrive already summed into a single c_nlfi_p -- so a boundary
    face is the only place where several constraint integrators write the same
    E and G block, and those were written rather than accumulated. And an
    essential trace dof gets a unit row and an eliminated column, so a wrong
    boundary E and G never reaches the reduced system: with SetEssentialBC()
    called, as everywhere else in this file, the defect is invisible.

    HDGDiffusionIntegrator's built-in stabilization is `wq*beta` with beta the
    constructor's argument and no state in it, so the integrators are exactly
    linear in that argument and a split list is exactly the single integrator
    whose argument is the sum. That is what makes the comparison below exact
    rather than approximate. */
struct SplitBdrStabHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   MixedSystemForm mixed_system;
   ConstantCoefficient one;
   Array<int> ess_flux;
   OperatorHandle R;
   Vector X, B;
   BlockVector sol;

   SplitBdrStabHDG(int n, int order, real_t c,
                   const std::vector<real_t> &bdr_td,
                   MixedSystemHybridization::GradientMode gmode =
                      MixedSystemHybridization::GradientMode::Assembled)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE)),
        u_coll(order, 2, BasisType::GaussLobatto), p_coll(order, 2),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        mixed_system(&Vh, &Wh), one(1.0)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new SquareSource(c));
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.5));
      for (real_t td : bdr_td)
      {
         Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, td));
      }

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetGradientMode(gmode);
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 1000, 1e-14, 1e-30);
      // No SetEssentialBC: see above.
      mixed_system.Assemble();

      sol.Update(mixed_system.GetOffsets());
      sol = 0.0;
      mixed_system.FormLinearSystem(ess_flux, sol, R, X, B, true);
   }

   Operator &op() { return *R.Ptr(); }
};

} // namespace mixed_system_npc

TEST_CASE("The reduced gradient is the derivative of the reduced residual",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // GetGradient() against a central difference of Mult(). Under
   // LineariseThenCondense it was not the derivative: the retained local
   // residual was applied twice, once predicting and once correcting, so the
   // correction was evaluated a whole local Newton step away from the fields
   // the retained factors were built at, and the gradient was wrong by the
   // change in the local Jacobian over that step.
   //
   // The error was O(1) at a COLD linearisation -- the first one, which
   // retained the caller's initial guess -- and second-order small once the
   // retained fields had converged. That is why a mild problem was unaffected
   // and a stiff one lost the first Newton step, and why a line search, which
   // measures every trial against one linearisation, made it worse. This test
   // is deliberately cold: one Mult, one GetGradient, then the difference.
   //
   // With the defect present, at c = 100 this reported 3.2e-03 and was
   // independent of h across four decades -- which is what says a real
   // Jacobian error rather than a differencing artefact.
   const real_t c = GENERATE(1.0, 1.0e1, 1.0e2, 1.0e3);
   const real_t h = GENERATE(1.0e-4, 1.0e-5);
   // Both ways of producing the gradient have to be the derivative of the same
   // residual. The matrix-free one applies the Schur complement instead of
   // assembling it, and used to leave out d(flux residual)/dp and the diagonal
   // policy's regularisation, either of which makes it a different operator.
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   CAPTURE(c, h,
           gmode == GM::MatrixFree);

   SemilinearHDG P(8, 1, c, gmode);
   Operator &op = P.op();
   const int m = op.Height();

   // The essential trace rows are masked: the residual is zeroed there and the
   // Jacobian carries a unit row, so comparing them is meaningless. Finding
   // none of them would mean the problem is not the Dirichlet problem it is
   // supposed to be, and the whole comparison would be measuring something
   // ill-posed -- so that is checked, not assumed.
   Array<int> ess_marker(m);
   ess_marker = 0;
   for (int i = 0; i < P.ess().Size(); i++) { ess_marker[P.ess()[i]] = 1; }
   CAPTURE(P.ess().Size(), m);
   REQUIRE(P.ess().Size() > 0);

   Vector x(m), v(m);
   x.Randomize(3);
   x *= 0.05;
   v.Randomize(7);
   for (int i = 0; i < m; i++)
   {
      if (ess_marker[i]) { x(i) = 0.0; v(i) = 0.0; }
   }
   v *= 1.0/v.Norml2();

   // Newton's own order, and the only order in which the question is well
   // posed: the residual, then the gradient at the same trace. The
   // linearisation then sits at x and Mult() never moves it, so both
   // difference evaluations see the linearisation the gradient belongs to.
   Vector r0(m);
   op.Mult(x, r0);
   op.GetGradient(x);

   Vector xp(x), xm(x), rp(m), rm(m), Jv(m);
   xp.Add(h, v);
   xm.Add(-h, v);
   op.Mult(xp, rp);
   op.Mult(xm, rm);
   Vector fd(rp);
   fd -= rm;
   fd *= 1.0/(2.0*h);

   op.GetGradient(x).Mult(v, Jv);   // idempotent at the retained trace

   real_t num = 0.0, den = 0.0;
   for (int i = 0; i < m; i++)
   {
      if (ess_marker[i]) { continue; }
      const real_t d = Jv(i) - fd(i);
      num += d*d;
      den += fd(i)*fd(i);
   }
   const real_t rel = std::sqrt(num)/std::max(real_t(1e-300), std::sqrt(den));

   CAPTURE(rel, std::sqrt(den));
   REQUIRE(std::sqrt(den) > 0.0);
   // A central difference of an exact Jacobian is limited by round-off, which
   // grows as 1/h -- about 1e-12 at h = 1e-4 and 1e-11 at h = 1e-5 here. The
   // bound is set well above that and far below the 3.2e-03 the defect gave.
   REQUIRE(rel < 1.0e-8);
}

TEST_CASE("Every constraint integrator on a boundary face reaches the gradient",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // D and H accumulate over the integrators that touch a face; E and G were
   // OVERWRITTEN, so a face reached by more than one kept only the last one's
   // blocks. Interior faces never see it -- they arrive summed into one
   // integrator -- and neither does an essential boundary trace, whose rows and
   // columns are eliminated. What is left is exactly a FREE boundary trace with
   // several boundary face integrators, which is what navierstokes -bcphys is
   // and what found this.
   //
   // The symptom is not a wrong answer. It is a gradient that is not the
   // derivative of its own residual, and under hybridization that gradient is
   // never assembled globally, so nothing complains: Newton simply stops being
   // Newton. On the miniapp's LINEAR Stokes problem, where one step is exact,
   // it took 35 at a fixed residual ratio of 0.517 -- a fixed-point iteration.
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   const real_t c = GENERATE(1.0, 1.0e2);
   CAPTURE(c, gmode == GM::MatrixFree);

   // 1.0 + 0.5 is exactly 1.5 for this integrator, so the two problems are the
   // same problem written two ways.
   SplitBdrStabHDG one_integ(6, 1, c, {1.5}, gmode);
   SplitBdrStabHDG two_integ(6, 1, c, {1.0, 0.5}, gmode);

   Operator &op1 = one_integ.op();
   Operator &op2 = two_integ.op();
   const int m = op1.Height();
   REQUIRE(op2.Height() == m);

   Vector x(m), v(m);
   x.Randomize(11);
   x *= 0.05;
   v.Randomize(13);
   v *= 1.0/v.Norml2();

   SECTION("the residual was never wrong")
   {
      // It adds every integrator, which is why the defect could not be seen in
      // an answer and had to be seen in a convergence history.
      Vector r1(m), r2(m);
      op1.Mult(x, r1);
      op2.Mult(x, r2);
      r2 -= r1;
      const real_t rel = r2.Norml2()/r1.Norml2();
      CAPTURE(rel, r1.Norml2());
      REQUIRE(rel < 1.0e-12);
   }

   SECTION("and the gradient now is not either")
   {
      // Split against unsplit. With the defect the split problem's gradient
      // was missing the first integrator's E and G entirely.
      Vector j1(m), j2(m);
      op1.GetGradient(x).Mult(v, j1);
      op2.GetGradient(x).Mult(v, j2);
      j2 -= j1;
      const real_t rel = j2.Norml2()/j1.Norml2();
      CAPTURE(rel, j1.Norml2());
      REQUIRE(j1.Norml2() > 0.0);
      REQUIRE(rel < 1.0e-12);
   }

   SECTION("and it is the derivative of the split residual")
   {
      // The absolute check, which does not lean on the unsplit problem being
      // right. Gradient first, then the difference: Mult() leaves the
      // linearisation at its own argument, so taking it afterwards measures a
      // different operator (see the case above).
      const real_t h = 1.0e-5;
      Vector r0(m);
      op2.Mult(x, r0);
      op2.GetGradient(x);

      Vector xp(x), xm(x), rp(m), rm(m), Jv(m);
      xp.Add(h, v);
      xm.Add(-h, v);
      op2.Mult(xp, rp);
      op2.Mult(xm, rm);
      Vector fd(rp);
      fd -= rm;
      fd *= 1.0/(2.0*h);

      op2.GetGradient(x).Mult(v, Jv);
      Vector d(Jv);
      d -= fd;
      const real_t rel = d.Norml2()/fd.Norml2();
      CAPTURE(rel, fd.Norml2());
      REQUIRE(fd.Norml2() > 0.0);
      REQUIRE(rel < 1.0e-8);
   }
}

TEST_CASE("The gradient matches a difference taken in the caller's order",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // The case above hoists GetGradient() above the difference, which is
   // Newton's own order. This one does what a caller writing a gradient check
   // naturally writes instead -- difference first, gradient afterwards -- and
   // is here because a caller reported the two disagreeing by three orders:
   // 3.968e-08 in this order against 4.023e-11 in the other, on a problem with
   // no stiffness anywhere.
   //
   // The cause was that Mult() did not move the linearisation, so the two
   // perturbed evaluations shared whichever linearisation happened to be
   // retained and the gradient was taken at a third trace: the difference
   // straddled three linearisation points. Mult() now linearises at its own
   // argument, so each evaluation is self-consistent and the order no longer
   // matters. That the two orders agree is the property; if they ever diverge
   // again, the reduced residual has stopped being a function of its argument.
   const real_t c = GENERATE(1.0, 1.0e1, 1.0e2);
   const real_t h = 1.0e-5;
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   CAPTURE(c, h,
           gmode == GM::MatrixFree);

   SemilinearHDG P(8, 1, c, gmode);
   Operator &op = P.op();
   const int m = op.Height();

   Array<int> ess_marker(m);
   ess_marker = 0;
   for (int i = 0; i < P.ess().Size(); i++) { ess_marker[P.ess()[i]] = 1; }
   REQUIRE(P.ess().Size() > 0);

   Vector x(m), v(m);
   x.Randomize(3);
   x *= 0.05;
   v.Randomize(7);
   for (int i = 0; i < m; i++)
   {
      if (ess_marker[i]) { x(i) = 0.0; v(i) = 0.0; }
   }
   v *= 1.0/v.Norml2();

   // The caller's order: both difference evaluations first, and only then the
   // gradient. Nothing establishes a linearisation at x beforehand.
   Vector xp(x), xm(x), rp(m), rm(m), Jv(m);
   xp.Add(h, v);
   xm.Add(-h, v);
   op.Mult(xp, rp);
   op.Mult(xm, rm);
   Vector fd(rp);
   fd -= rm;
   fd *= 1.0/(2.0*h);

   op.GetGradient(x).Mult(v, Jv);

   real_t num = 0.0, den = 0.0;
   for (int i = 0; i < m; i++)
   {
      if (ess_marker[i]) { continue; }
      const real_t d = Jv(i) - fd(i);
      num += d*d;
      den += fd(i)*fd(i);
   }
   const real_t rel = std::sqrt(num)/std::max(real_t(1e-300), std::sqrt(den));

   CAPTURE(rel, std::sqrt(den));
   REQUIRE(std::sqrt(den) > 0.0);
   REQUIRE(rel < 1.0e-8);
}

TEST_CASE("The three trace solves reach the same solution",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // Hybridization leaves a choice of how much of the trace system to build,
   // and all of it has to be available and equivalent:
   //
   //   0  assemble the Schur complement and factor it       (direct)
   //   1  assemble it and solve with a Krylov method        (assembled)
   //   2  never assemble it, only apply it                  (matrix-free)
   //
   // Level 2 is the only one that is Jacobian-free in the sense a hybridized
   // formulation can be: the local blocks must still be factored per element
   // on every route -- that is what condensation is -- and what it avoids is
   // the global matrix, at one local back-substitution per element per
   // application instead of one per trace dof once.
   //
   // The three must agree. They did not: the matrix-free apply left out the
   // Jacobian's d(flux residual)/dp and the diagonal policy's regularisation
   // of rows nothing contributes to, so it was a different operator from the
   // matrix its own GetGradient() would have assembled.
   const real_t c = GENERATE(1.0, 5.0);
   const real_t src = 4.0;
   CAPTURE(c);

   // The reference: assembled and solved directly.
   Vector p_ref;
   int ref_its = -1;
   {
      SemilinearHDG P(6, 1, c, GM::Assembled, src);
      GSSmoother prec;
      GMRESSolver lin;
      lin.SetKDim(400);
      lin.SetMaxIter(2000);
      lin.SetRelTol(1e-14);
      lin.SetAbsTol(0.0);
      lin.SetPreconditioner(prec);
      NewtonSolver newton;
      newton.SetSolver(lin);
      newton.SetOperator(P.op());
      newton.SetRelTol(1e-12);
      newton.SetAbsTol(1e-14);
      newton.SetMaxIter(30);
      newton.SetPrintLevel(-1);
      newton.Mult(P.B, P.X);
      REQUIRE(newton.GetConverged());
      ref_its = newton.GetNumIterations();
      P.mixed_system.RecoverFEMSolution(P.X, P.sol);
      p_ref = P.sol.GetBlock(1);
   }
   REQUIRE(p_ref.Normlinf() > 0.0);

   const int level = GENERATE(0, 1, 2);
   CAPTURE(level);

   SemilinearHDG P(6, 1, c,
                   (level == 2) ? GM::MatrixFree : GM::Assembled, src);

   // Level 2 has no matrix, so it must be solved by something that needs only
   // the action. GSSmoother and the direct solvers all require a SparseMatrix.
   GSSmoother prec;
   GMRESSolver gmres;
   gmres.SetKDim(400);
   gmres.SetMaxIter(4000);
   gmres.SetRelTol(1e-13);
   gmres.SetAbsTol(0.0);
   gmres.SetPrintLevel(-1);
   if (level == 1) { gmres.SetPreconditioner(prec); }

#ifdef MFEM_USE_SUITESPARSE
   UMFPackSolver direct;
#else
   GMRESSolver direct;
   direct.SetKDim(400);
   direct.SetMaxIter(4000);
   direct.SetRelTol(1e-14);
   direct.SetAbsTol(0.0);
   direct.SetPreconditioner(prec);
   direct.SetPrintLevel(-1);
#endif

   NewtonSolver newton;
   newton.SetSolver((level == 0) ? (Solver &)direct : (Solver &)gmres);
   newton.SetOperator(P.op());
   newton.SetRelTol(1e-12);
   newton.SetAbsTol(1e-14);
   newton.SetMaxIter(30);
   newton.SetPrintLevel(-1);
   newton.Mult(P.B, P.X);

   CAPTURE(newton.GetNumIterations(), ref_its);
   REQUIRE(newton.GetConverged());

   P.mixed_system.RecoverFEMSolution(P.X, P.sol);
   Vector d(P.sol.GetBlock(1));
   d -= p_ref;
   CAPTURE(d.Norml2(), p_ref.Norml2());
   REQUIRE(d.Norml2() < 1e-9 * p_ref.Norml2());
}

TEST_CASE("The trace solves agree where the matrix-free apply is hardest",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // "The three trace solves reach the same solution" drives a semilinear
   // potential mass, which exercises the matrix-free apply mechanically and
   // tests neither thing that was wrong with it: Bnl is empty there, and the
   // potential constraint has a boundary face term so no trace row needs the
   // diagonal policy's regularisation.
   //
   // This one drives the block nonlinear form, where both bite. The flux law
   // depends on the potential, so d(flux residual)/dp is non-empty and the
   // matrix-free Schur complement used to drop it; and the constraint has no
   // boundary face term, so 64 of the 160 trace rows are empty and carry a
   // unit diagonal in the assembled matrix that the apply has to reproduce.
   // Without either, this test fails.
   const real_t eps = GENERATE(0.0, 0.5, 5.0);
   CAPTURE(eps);

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Outcome assembled = Solve(mesh, 1, eps, 20, GM::Assembled);
   Outcome matfree = Solve(mesh, 1, eps, 20, GM::MatrixFree);

   CAPTURE(assembled.converged, matfree.converged,
           assembled.norms.size(), matfree.norms.size());
   REQUIRE(assembled.converged);
   REQUIRE(matfree.converged);
   REQUIRE(assembled.p.Normlinf() > 1e-4);

   Vector d(matfree.p);
   d -= assembled.p;
   CAPTURE(d.Norml2(), assembled.p.Norml2());
   REQUIRE(d.Norml2() < 1e-9 * assembled.p.Norml2());
}

namespace mixed_system_npc
{

/// The block-nonlinear-form problem of Solve(), stopped before the solve so a
/// gradient can be compared against a difference quotient at a chosen trace.
struct CoupledHDG
{
   Mesh mesh;
   ScaledCoupledFlux flux;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace fes_u, fes_p, fes_t;
   MixedSystemForm mixed_system;
   VectorFunctionCoefficient gcoeff;
   Array<int> ess;
   OperatorPtr op;
   Vector X, RHS;
   BlockVector x;

   CoupledHDG(int n, int order, real_t eps,
              MixedSystemHybridization::GradientMode gmode)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL)),
        flux(2, eps), u_coll(order, 2), p_coll(order, 2), t_coll(order, 2),
        fes_u(&mesh, &u_coll, 2*2, Ordering::byNODES),
        fes_p(&mesh, &p_coll, 2, Ordering::byNODES),
        fes_t(&mesh, &t_coll, 2, Ordering::byNODES),
        mixed_system(&fes_u, &fes_p), gcoeff(2, SourceTerm)
   {
      BlockNonlinearForm *Mnl = mixed_system.GetBlockNonlinearForm();
      Mnl->AddDomainIntegrator(new MixedConductionNLFIntegrator(flux));
      auto *face = new MixedConductionNLFIntegrator(flux);
      Vector taus(2);
      taus = 1.0;
      face->SetVariableStabilization(taus);
      Mnl->AddInteriorFaceIntegrator(face);

      MixedBilinearForm *Bform = mixed_system.GetFluxDivForm();
      Bform->AddDomainIntegrator(
         new VectorBlockDiagonalIntegrator(2, new VectorDivergenceIntegrator));
      Bform->AddInteriorFaceIntegrator(new VectorBlockDiagonalIntegrator(
                                          2, new TransposeIntegrator(
                                             new DGNormalTraceIntegrator(-1.))));

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(
         new VectorDomainLFIntegrator(gcoeff));

      mixed_system.EnableHybridization(&fes_t, new VectorBlockDiagonalIntegrator(
                                          2, new NormalTraceJumpIntegrator), ess);
      mixed_system.Assemble();

      MixedSystemHybridization *dh = mixed_system.GetHybridization();
      dh->SetLocalNLSolver(MixedSystemHybridization::LSsolveType::Newton, 100, 1e-13,
                           1e-15, -1);
      dh->SetGradientMode(gmode);

      x.Update(mixed_system.GetOffsets());
      x = 0.0;
      mixed_system.FormLinearSystem(ess, x, op, X, RHS, true);
   }
};

} // namespace mixed_system_npc

TEST_CASE("Both reduced gradients are the derivative on a coupled flux law",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // This is the case that has teeth for the matrix-free apply, and a solve
   // does not: a wrong Jacobian changes the path Newton takes, not the root it
   // reaches, so "the three levels agree on the answer" passes with the
   // gradient broken. Only a difference quotient catches it.
   //
   // The flux law here depends on the potential, so the local Jacobian's (0,1)
   // block is -/+B^T PLUS d(flux residual)/dp. The matrix-free Schur
   // complement applied the linear part alone and was wrong by the rest.
   const real_t eps = GENERATE(0.5, 5.0);
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   CAPTURE(eps,
           gmode == GM::MatrixFree);

   CoupledHDG P(4, 1, eps, gmode);
   Operator &op = *P.op;
   const int m = op.Height();

   Vector x(m), v(m), Jv(m), r0(m);
   x.Randomize(11);
   x *= 0.05;
   v.Randomize(13);
   v *= 1.0/v.Norml2();

   op.Mult(x, r0);
   op.GetGradient(x);

   const real_t h = 1e-6;
   Vector xp(x), xm(x), rp(m), rm(m);
   xp.Add(h, v);
   xm.Add(-h, v);
   op.Mult(xp, rp);
   op.Mult(xm, rm);
   Vector fd(rp);
   fd -= rm;
   fd *= 1.0/(2.0*h);

   op.GetGradient(x).Mult(v, Jv);

   // This problem's constraint has no boundary face term, so the trace rows on
   // the boundary get no contribution at all: the residual is identically zero
   // there and the diagonal policy gives them a unit row. A difference
   // quotient has nothing to say about such a row -- it moved by exactly zero
   // -- so they come out here, the same way the essential rows do elsewhere.
   int compared = 0;
   real_t num = 0.0, den = 0.0;
   for (int i = 0; i < m; i++)
   {
      if (rp(i) == rm(i)) { continue; }
      const real_t d = Jv(i) - fd(i);
      num += d*d;
      den += fd(i)*fd(i);
      compared++;
   }
   const real_t rel = std::sqrt(num)/std::max(real_t(1e-300), std::sqrt(den));

   CAPTURE(rel, compared, m);
   REQUIRE(compared > m/4);
   REQUIRE(den > 0.0);
   REQUIRE(rel < 1.0e-7);
}

TEST_CASE("Assembling the reduced gradient and applying it give one operator",
          "[MixedSystemForm][NonlinearMixedSystem][HDG]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // The two gradient modes must be the same operator, not merely two things
   // a Krylov method can be driven to the same answer with. This compares them
   // row for row, which the difference-quotient test cannot: a difference
   // quotient has nothing to say about a row the residual never moves, and
   // those are exactly the rows the diagonal policy regularises.
   //
   // Both halves of that matter and neither is caught by a solve. Dropping
   // d(flux residual)/dp from the apply leaves the two disagreeing by 1e-3 on
   // the live rows; dropping the regularisation leaves them disagreeing by
   // 0.57 overall, on the 64 boundary trace rows of 160 that carry a unit
   // diagonal in the matrix and nothing at all in the apply.
   const real_t eps = GENERATE(0.0, 0.5, 5.0);
   CAPTURE(eps);

   CoupledHDG A(4, 1, eps, GM::Assembled);
   CoupledHDG M(4, 1, eps, GM::MatrixFree);
   const int m = A.op->Height();
   REQUIRE(M.op->Height() == m);

   Vector x(m), v(m), ya(m), ym(m), r(m);
   x.Randomize(11);
   x *= 0.05;
   v.Randomize(13);
   v *= 1.0/v.Norml2();

   // Both are put in the same state first: a residual, then a gradient at the
   // same trace, which is the order NewtonSolver uses and the only one in
   // which a retained linearisation is defined.
   A.op->Mult(x, r);
   M.op->Mult(x, r);
   A.op->GetGradient(x).Mult(v, ya);
   M.op->GetGradient(x).Mult(v, ym);

   Vector d(ym);
   d -= ya;
   const real_t rel = d.Norml2()/std::max(real_t(1e-300), ya.Norml2());
   CAPTURE(rel, ya.Norml2(), ym.Norml2());
   REQUIRE(ya.Norml2() > 0.0);
   REQUIRE(rel < 1.0e-12);
}

namespace mixed_system_npc
{

/// J*v by a difference quotient of the residual, as a Jacobian-free Krylov
/// method forms it: nothing but Mult(), no GetGradient().
class DQJacobian : public Operator
{
   Operator &R;
   const Vector &x, &r0;
   mutable Vector xt, rt;
public:
   DQJacobian(Operator &R_, const Vector &x_, const Vector &r0_)
      : Operator(R_.Height()), R(R_), x(x_), r0(r0_),
        xt(R_.Height()), rt(R_.Height()) { }

   void Mult(const Vector &v, Vector &Jv) const override
   {
      const real_t vn = v.Norml2();
      Jv.SetSize(height);
      if (vn == 0.0) { Jv = 0.0; return; }
      const real_t eps = std::sqrt(1e-16)*(1.0 + x.Norml2())/vn;
      add(x, eps, v, xt);
      R.Mult(xt, rt);
      rt -= r0;
      Jv.Set(1.0/eps, rt);
   }
};

/// A Jacobian-free Newton-Krylov solve of the reduced system: it differences
/// the residual and never asks for a gradient, which used to be the case this
/// ordering could not serve.
void SolveJFNK(SemilinearHDG &P, int max_it = 30)
{
   Operator &R = P.op();
   const int m = R.Height();
   Vector x(P.X), r(m), c(m);

   for (int k = 0; k < max_it; k++)
   {
      R.Mult(x, r);
      r -= P.B;
      if (r.Norml2() < 1e-11) { break; }

      // The whole of the contract, and the whole of what a matrix-based
      // NewtonSolver gets for free by asking for a gradient here.

      DQJacobian J(R, x, r);
      GMRESSolver gmres;
      gmres.SetOperator(J);
      gmres.SetKDim(200);
      gmres.SetMaxIter(400);
      gmres.SetRelTol(1e-10);
      gmres.SetAbsTol(0.0);
      gmres.SetPrintLevel(-1);
      c = 0.0;
      gmres.Mult(r, c);
      x -= c;
   }
   P.X = x;
}

} // namespace mixed_system_npc

namespace mixed_system_npc
{

/** @brief The pedestal source of Sanchez-Vizuet, Solano & Cerfon, CPC 255
    (2020) 107239 section 4.2, eqs (23)/(24), with c1 = 0.8 and c2 = 0.2:

        p(u) = ( c1 + c2 u^2 )( 1 - e ),   e = exp( -u^2/sigma ),   f = dp/du

    entered on the potential block as -(f(u), w). @a sigma is the pedestal
    width and is the only thing varied.

    A weaker source will not do, which is worth knowing before substituting
    one. The obvious simplification A u exp(-u^2/s)/s converges under both
    orderings at every configuration tried; the published expression carries
    c1/sigma against a much larger prefactor, and only it reaches the regime.
    Reported that way from a caller who lost most of a day to the simplified
    form showing nothing. */
class PedestalSource : public NonlinearFormIntegrator
{
public:
   PedestalSource(real_t amp_, real_t sigma_) : amp(amp_), sigma(sigma_) { }

   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elvect.SetSize(dof);
      elvect = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 4);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         elvect.Add(-ip.weight * Tr.Weight() * f(shape * elfun), shape);
      }
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elmat.SetSize(dof);
      elmat = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 4);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         AddMult_a_VVt(-ip.weight * Tr.Weight() * df(shape * elfun), shape,
                       elmat);
      }
   }

private:
   real_t f(real_t u) const
   {
      const real_t e = std::exp(-u*u/sigma);
      return amp * 2.0 * u * (0.2*(1.0 - e) + (0.8 + 0.2*u*u)*e/sigma);
   }
   /// Differenced rather than differentiated: this is a test source, and the
   /// question asked of it is about the hybridization's Jacobian, not its own.
   real_t df(real_t u) const
   {
      const real_t d = 1e-7;
      return (f(u + d) - f(u - d))/(2.0*d);
   }

   real_t amp, sigma;
   Vector shape;
};

/// tau = 1, constant, rather than the built-in {h^-1 Q}: the papers' choice,
/// and what the caller's reproducer uses.
class ConstantTau : public HDGStabilization
{
public:
   explicit ConstantTau(real_t t) : tau(t) { }
   bool IsConstant() const override { return true; }
   real_t Eval(real_t, real_t, real_t, real_t,
               ElementTransformation &) const override { return tau; }
private:
   real_t tau;
};

/** @brief The caller's reproducer, rebuilt: -div( grad u ) = f(u) on a
    0.8 x 1.2 rectangle of triangles, HDG on MixedSystemForm with a LINEAR flux mass
    and divergence and the whole nonlinearity on the potential mass nonlinear
    form -- which is the shape a semilinear problem forces -- with a linear
    ramp as both the Dirichlet datum and the initial guess.

    The setup matters as much as the source does. SemilinearHDG above
    evaluates at a randomised trace with no boundary data, and the pedestal
    shows nothing there: both orderings sit at round-off for every width
    tried, at every amplitude tried. It is the ramp datum driving the fields
    to O(1) that puts the local problem in the regime at all. */
struct PedestalHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one;
   ConstantTau tau;
   MixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   /// @a amp = 0 makes the whole problem linear without changing anything
   /// else, which is what the NPC cases below need.
   PedestalHDG(int n, int order, real_t sigma, real_t amp = 1.0)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));

      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      auto *boundary = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      boundary->SetStabilization(tau);

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new PedestalSource(amp, sigma));
      Mnl_p->AddInteriorFaceIntegrator(interior);
      Mnl_p->AddBdrFaceIntegrator(boundary, all);

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetEssentialBC(all);
      // The reference has to be a reference: CondenseThenLinearise solves the
      // local problem to this tolerance. The default 1e-6 would put it at
      // 1e-6 and hide everything smaller.
      //
      // **The ITERATION CAP matters as much as the tolerance, and it used to
      // be 100.** At (n, sigma) = (32, 0.003) the local solves hit that cap
      // and returned UNCONVERGED, so the outer Newton was iterating on a
      // function contaminated at the cap's noise level -- and its count became
      // a chaotic quantity rather than a property of the method. Measured: the
      // same discrete problem took 10 outer iterations by one assembly order
      // and 44 by another, reaching solutions agreeing to 14 significant
      // figures (|X| = 14.6533076132365 against 14.6533076132367). That is not
      // a difference between methods; it is the cap.
      //
      // **This bears on the CONDENSATION section only, and the NPC section is
      // the control that says so.** NPC's local work is direct -- MultInv(),
      // one LUFactors::Solve per element -- so it never iterates locally and
      // this setting is inert for it: every read of @a lsolve is inside
      // MultInvNL(), whose single call site is in the branch that
      // MultNlMode::AtFields and GradAtFields skip. Measured on the same
      // problem through convdiff: local nonlinear iterations 0 with --npc
      // against 400 without. So when the condensation section moved by a
      // factor of four and the NPC section did not move at all, that was the
      // cap being the mechanism rather than the assembly being wrong.
      //
      // With the cap at 5000 both orders take 9, and it is also FASTER -- 3.8 s
      // against 7.7 s -- because grinding to a 100-iteration cap on every one
      // of 44 outer steps costs more than converging once on each of 9.
      //
      // This is the file's own standing lesson arriving again: when a constant
      // is hard-coded and undocumented, sweep it before theorising about
      // anything downstream of it.
      //
      // **Two claims that stood here are withdrawn, both about (32, 0.003).**
      // It said the local solves CONVERGE at a cap of 5000: they do not. A
      // handful of elements still stop at the cap, at relative norms of 0.007
      // to 0.19, and say so on stdout -- 1054, 1080, 1082, 1021, 1026 on the
      // run that checked. And it said the cap made the case "stop being
      // chaotic". The condensation section did settle; the NPC section did not,
      // and stayed a coin toss for as long as any test ran it at that width.
      // See stiff_sigma_n32 below, which is why no case runs 0.003 at n = 32
      // any more; at 0.0032 the local solves are silent and converge.
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 5000, 1e-12, 1e-16, -1);
      mixed_system.Assemble();

      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      FunctionCoefficient ramp([](const Vector &x)
      { return 0.5*(x(1) - 0.6); });
      GridFunction pgf, tgf;
      pgf.MakeRef(&Wh, sol.GetBlock(1), 0);
      pgf.ProjectCoefficient(ramp);
      tgf.MakeRef(&Mh, sol.GetBlock(2), 0);
      tgf.ProjectBdrCoefficient(ramp, all);

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()),
                  drhs(rhs, mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   Operator &op() { return *R.Ptr(); }
   const Array<int> &ess() const
   { return mixed_system.GetHybridization()->GetEssentialTrueDofs(); }
   /// The load, blocks (flux, potential), as NPCResidual() wants it.
   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
   /// The field state, same blocks. The trace state is @a X.
   BlockVector state() { return BlockVector(sol, mixed_system.GetOffsets()); }
};

/** @brief Sanchez-Vizuet, Solano & Cerfon, CPC 255 (2020) 107239, section 4.3,
    eq (25): an internal transport barrier, the steepest of the four profiles in
    their Figure 10.

    @f$ p(u) = \frac{1 + H\,\mathrm{erf}(s(u-u_0))}{1+H}\,(1-(1-u)^a)^b @f$,
    and the source is @f$ f = dp/du @f$, entered as @f$ -(f(u), w) @f$.

    Supplied by the caller who asked for the divergence guard, transcribed from
    the rendered page rather than from pdftotext -- that pair of papers loses
    minus signs and radicals to text extraction, and an @a s of 40 inside an erf
    is exactly what survives extraction looking plausible and wrong. The check
    that the differentiation is right is their Figure 10's centre panel, which
    peaks a little above 10 just below u = 0.4: this gives f(0.3) = 10.08. */
class BarrierSource : public NonlinearFormIntegrator
{
public:
   BarrierSource(real_t amp_, real_t H_, real_t s_, real_t u0_, int a_, int b_)
      : amp(amp_), H(H_), s(s_), u0(u0_), a(a_), b(b_) { }

   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elvect.SetSize(dof);
      elvect = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 4);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         elvect.Add(-ip.weight * Tr.Weight() * f(shape * elfun), shape);
      }
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elmat.SetSize(dof);
      elmat = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 4);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcShape(ip, shape);
         AddMult_a_VVt(-ip.weight * Tr.Weight() * df(shape * elfun), shape,
                       elmat);
      }
   }

   real_t f(real_t u) const   // dp/du
   { return amp*(A1(u)*B(u) + A(u)*B1(u)); }

private:
   real_t A(real_t u) const { return (1.0 + H*std::erf(s*(u - u0)))/(1.0 + H); }
   real_t A1(real_t u) const
   {
      const real_t g = s*(u - u0);
      return H*s*2.0*std::exp(-g*g)/(std::sqrt(M_PI)*(1.0 + H));
   }
   real_t w(real_t u) const { return 1.0 - std::pow(1.0 - u, (real_t) a); }
   real_t B(real_t u) const { return std::pow(w(u), (real_t) b); }
   real_t B1(real_t u) const
   {
      return b*std::pow(w(u), (real_t)(b - 1))*a*std::pow(1.0 - u,
                                                          (real_t)(a - 1));
   }
   real_t df(real_t u) const
   {
      const real_t d = 1e-7;
      return (f(u + d) - f(u - d))/(2.0*d);
   }
   real_t amp, H, s, u0;
   int a, b;
   Vector shape;
};

/// PedestalHDG with the source and the ramp changed, and nothing else. The
/// Grad-Shafranov weights of the original are dropped for the same reason
/// PedestalHDG drops them: the variable under test is the nonlinearity, and an
/// O(1) radial modulation only makes the fixture harder to read.
struct BarrierHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one;
   ConstantTau tau;
   MixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   BarrierHDG(int n, int order)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));

      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      auto *boundary = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      boundary->SetStabilization(tau);

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new BarrierSource(1.0, 0.5, 40.0, 0.3, 4, 2));
      Mnl_p->AddInteriorFaceIntegrator(interior);
      Mnl_p->AddBdrFaceIntegrator(boundary, all);

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetEssentialBC(all);
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 100, 1e-12, 1e-16, -1);
      mixed_system.Assemble();

      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      // The barrier's own ramp: 0.2 at the bottom to 0.4 at the top, so that
      // u0 = 0.3 is crossed INSIDE the box. PedestalHDG's ramp runs -0.3 to
      // +0.3 and would put the feature exactly on the boundary, where the
      // case shows nothing.
      FunctionCoefficient ramp([](const Vector &x)
      { return 0.2 + x(1)/1.2*0.2; });
      GridFunction pgf, tgf;
      pgf.MakeRef(&Wh, sol.GetBlock(1), 0);
      pgf.ProjectCoefficient(ramp);
      tgf.MakeRef(&Mh, sol.GetBlock(2), 0);
      tgf.ProjectBdrCoefficient(ramp, all);

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()),
                  drhs(rhs, mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   Operator &op() { return *R.Ptr(); }
   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
   BlockVector state() { return BlockVector(sol, mixed_system.GetOffsets()); }
};

struct NPCOutcome
{
   std::vector<real_t> norms;   ///< the FULL residual, per Newton step
   long local_nl_iters = 0;
   bool converged = false;
};

/** @brief One NPC Newton loop, driven the way NPCResidual()'s doxygen sets it
    out: residual, gradient, reduce, trace solve, recover,
    and advance all three blocks. Convergence is judged on the FULL residual,
    which is the half of NPC a reduced trace operator cannot express.

    @a line_search backtracks on that same full residual. It is well defined
    here precisely because the fields are Newton state, so the step scales the
    fields and the trace together. */
template <typename Fixture>
NPCOutcome RunNPC(Fixture &P, int max_it, bool line_search,
                  MixedSystemHybridization::GradientMode gmode)
{
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();
   dh.SetGradientMode(gmode);

   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;
   BlockVector r(P.mixed_system.GetOffsets()), dx(P.mixed_system.GetOffsets());
   BlockVector xt(P.mixed_system.GetOffsets()), rt(P.mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr, xt_tr, rt_tr;

   NPCOutcome out;
   const long nl0 = dh.GetNumLocalNLIterations();

   for (int it = 0; it <= max_it; it++)
   {
      dh.NPCResidual(b, x, x_tr, r, r_tr);
      const real_t nrm = std::sqrt(r*r + r_tr*r_tr);
      out.norms.push_back(nrm);
      if (nrm < 1e-12) { out.converged = true; break; }
      if (it == max_it) { break; }

      Operator &S = dh.NPCGradient(x, x_tr);
      dh.NPCReduce(r, r_tr, b_tr);

      dtr.SetSize(b_tr.Size());
      dtr = 0.0;
      if (SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S))
      {
         UMFPackSolver lin(*Sm);
         lin.Mult(b_tr, dtr);
      }
      else
      {
         GMRESSolver lin;
         lin.SetOperator(S);
         lin.SetKDim(300);
         lin.SetMaxIter(3000);
         lin.SetRelTol(1e-14);
         lin.SetAbsTol(0.0);
         lin.SetPrintLevel(-1);
         lin.Mult(b_tr, dtr);
      }

      dh.NPCRecover(r, dtr, dx);

      real_t alpha = 1.0;
      if (line_search)
      {
         for (int k = 0; k < 20; k++)
         {
            xt = x;
            xt.Add(alpha, dx);
            xt_tr = x_tr;
            xt_tr.Add(alpha, dtr);
            dh.NPCResidual(b, xt, xt_tr, rt, rt_tr);
            if (std::sqrt(rt*rt + rt_tr*rt_tr) < nrm) { break; }
            alpha *= 0.5;
         }
      }
      x.Add(alpha, dx);
      x_tr.Add(alpha, dtr);
   }

   out.local_nl_iters = dh.GetNumLocalNLIterations() - nl0;
   return out;
}


/** @brief The same Darcy problem over an H(div)-shaped flux space, either
    conforming (RT) or broken (BrokenRT).

    The pair is the point. Both carry the same RT element and the same
    discretisation; they differ only in whether the flux dofs on a shared face
    are one unknown or two, which is exactly the difference NPC turns on. */
struct HdivHDG
{
   enum class Space { RT, BrokenRT };

   Mesh mesh;
   std::unique_ptr<FiniteElementCollection> u_coll;
   L2_FECollection p_coll;
   DG_Interface_FECollection t_coll;
   std::unique_ptr<FiniteElementSpace> Vh;
   FiniteElementSpace Wh, Mh;
   ConstantCoefficient one;
   FunctionCoefficient src;
   std::unique_ptr<MixedSystemForm> mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   HdivHDG(Space space, int n, int order, real_t sigma, real_t amp = 1.0)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        p_coll(order, 2), t_coll(order, 2),
        Wh(&mesh, &p_coll), Mh(&mesh, &t_coll), one(1.0),
        src([](const Vector &x)
   { return std::sin(M_PI*x(0)) * std::sin(M_PI*x(1)); }),
   offs(4)
   {
      if (space == Space::RT) { u_coll.reset(new RT_FECollection(order, 2)); }
      else { u_coll.reset(new BrokenRT_FECollection(order, 2)); }
      Vh.reset(new FiniteElementSpace(&mesh, u_coll.get()));
      mixed_system.reset(new MixedSystemForm(Vh.get(), &Wh));

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      mixed_system->GetFluxMassForm()->AddDomainIntegrator(
         new VectorFEMassIntegrator(one));
      NonlinearForm *Mnl_p = mixed_system->GetPotentialMassNonlinearForm();
      Mnl_p->AddDomainIntegrator(new PedestalSource(amp, sigma));
      mixed_system->GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                              src));

      MixedBilinearForm *B = mixed_system->GetFluxDivForm();
      B->AddDomainIntegrator(new VectorFEDivergenceIntegrator());
      // A MARKER, not an integrator to be evaluated: MixedSystemForm::Assemble()
      // reads B->GetBFBFI_Marker() and installs constr_flux_integ on those
      // attributes. Without it the constraint is interior-only and the
      // essential trace never reaches the boundary elements.
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system->EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                        ess_flux);
      mixed_system->GetHybridization()->SetEssentialBC(all);
      mixed_system->GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 100, 1e-12, 1e-16, -1);
      mixed_system->Assemble();

      offs[0] = 0;
      offs[1] = Vh->GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      FunctionCoefficient ramp([](const Vector &x)
      { return 0.5*(x(1) - 0.6); });
      GridFunction pgf, tgf;
      pgf.MakeRef(&Wh, sol.GetBlock(1), 0);
      pgf.ProjectCoefficient(ramp);
      tgf.MakeRef(&Mh, sol.GetBlock(2), 0);
      tgf.ProjectBdrCoefficient(ramp, all);

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system->GetOffsets()),
                  drhs(rhs, mixed_system->GetOffsets());
      mixed_system->FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   Operator &op() { return *R.Ptr(); }
   BlockVector load() { return BlockVector(rhs, mixed_system->GetOffsets()); }
   BlockVector state() { return BlockVector(sol, mixed_system->GetOffsets()); }

   /// The sum of the element flux dof counts -- the size of the BROKEN state.
   int HatSize() const
   {
      int hat = 0;
      Array<int> vdofs;
      for (int el = 0; el < Vh->GetNE(); el++)
      {
         Vh->GetElementVDofs(el, vdofs);
         hat += vdofs.Size();
      }
      return hat;
   }

   /// Solve by the reduced route, and leave the fields in @a fields.
   void SolveReduced(BlockVector &fields, int &its)
   {
      GMRESSolver lin;
      lin.SetKDim(500);
      lin.SetMaxIter(5000);
      lin.SetRelTol(1e-14);
      lin.SetAbsTol(1e-16);
      lin.SetPrintLevel(-1);
      NewtonSolver newton;
      newton.SetOperator(op());
      newton.SetSolver(lin);
      newton.SetRelTol(1e-12);
      newton.SetAbsTol(1e-14);
      newton.SetMaxIter(50);
      newton.SetPrintLevel(-1);
      newton.Mult(RHS, X);
      REQUIRE(newton.GetConverged());
      its = newton.GetNumIterations();
      BlockVector ld = load();
      fields.Update(mixed_system->GetOffsets());
      mixed_system->GetHybridization()->ComputeSolution(ld, X, fields);
   }
};

/// One NPC Newton loop over an HdivHDG problem; @a tload, when nonempty, is a
/// load assembled on the TRACE, which the class carries no slot for.
std::vector<real_t> RunNPCHdiv(HdivHDG &P, int max_it,
                               const Vector *tload = nullptr)
{
   MixedSystemHybridization &dh = *P.mixed_system->GetHybridization();
   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;
   BlockVector r(P.mixed_system->GetOffsets()), dx(P.mixed_system->GetOffsets());
   Vector r_tr, b_tr, dtr;
   std::vector<real_t> norms;

   for (int it = 0; it <= max_it; it++)
   {
      dh.NPCResidual(b, x, x_tr, r, r_tr);
      if (tload)
      {
         // The r = F(x) - b convention NewtonSolver::Mult(b, x) applies on the
         // reduced route, here written out by the caller because @a b is
         // (flux, potential) and has no trace block.
         r_tr -= *tload;
         r_tr.SetSubVector(dh.GetEssentialTrueDofs(), 0.0);
      }
      norms.push_back(std::sqrt(r*r + r_tr*r_tr));
      if (norms.back() < 1e-12 || it == max_it) { break; }

      Operator &S = dh.NPCGradient(x, x_tr);
      dh.NPCReduce(r, r_tr, b_tr);
      dtr.SetSize(b_tr.Size());
      dtr = 0.0;
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      REQUIRE(Sm != nullptr);
      UMFPackSolver lin(*Sm);
      lin.Mult(b_tr, dtr);
      dh.NPCRecover(r, dtr, dx);
      x.Add(1.0, dx);
      x_tr.Add(1.0, dtr);
   }
   return norms;
}

/** @brief The pedestal width of the n = 32, k = 1 stiff row, shared by the
    three cases that use it so that moving it moves all of them together --
    and so that the guard case "A stiff NPC row must be off the convergence
    boundary" is guarding the value they actually run.

    It is 0.0032 and not the 0.003 of its neighbours BY MEASUREMENT: 0.003 is
    the convergence boundary of this method on this problem and the outcome
    there is a draw rather than a property. The evidence is on the first of
    the three, "A stiff source converges by condensation and by NPC alike". */
constexpr real_t stiff_sigma_n32 = 0.0032;

} // namespace mixed_system_npc

TEST_CASE("A stiff source converges by condensation and by NPC alike",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // This case used to compare the two ORDERINGS, because a caller required
   // that no problem converging under CondenseThenLinearise may fail under
   // LineariseThenCondense. That mode is gone -- it was a condensation in
   // disguise, measurably slower than the one it was meant to beat and unable
   // to solve four configurations it solved -- so the comparison that is left
   // is the one that matters: CondenseThenLinearise, an operator on the trace
   // whose local problem is solved nonlinearly, against NPC, a Newton on the
   // whole (q, u, lambda) system whose local work is one linear solve.
   //
   // They are different methods reaching the same discrete solution, so what
   // is required of them is only that both get there. The second row is where
   // the deleted mode failed at sixty iterations.
   //
   // **The pedestal width for the n = 32, k = 1 row is 0.0032 and NOT 0.003,
   // and the difference is the whole of a session.** At 0.003 that
   // configuration sits exactly on this method's convergence boundary: sigma
   // <= 0.0025 stalls whatever you do, sigma >= 0.004 converges in five or six
   // steps, and 0.003 is the knife edge between them. On the edge the outcome
   // of a 40-step damped Newton is not a property of the method at all -- it
   // is a draw. Measured three ways, each of which flips it:
   //
   //     MKL_NUM_THREADS     1 and 2 stall at 5.4e-04 / 1.3e-03,
   //                         4, 8 and unpinned converge
   //     initial trace x (1 + 1e-14)      converged-in-28 becomes a stall
   //     the same, at other signs/sizes   18, 22, 25, 28 and 40 steps
   //
   // 1e-14 is fifteen orders below the state, so the BLAS thread count is not
   // special -- it is one way of supplying round-off, and UMFPack's reduction
   // order changes with it. **That is why these three cases failed under the
   // MKL_NUM_THREADS=1 that a timing run pins, and passed without it**, which
   // reads as a regression and is not one.
   //
   // At 0.0032 the damped run takes 17 steps on ALL SIXTEEN arms of
   // MKL_NUM_THREADS in {1,2,4,8} crossed with an initial-trace perturbation
   // in {0, +-1e-13, +1e-12}, and the undamped run fails on fifteen of the
   // sixteen. Condensation takes 7 there at every thread count and lands on
   // the same root, which the NPC residual sees at 9.4e-12. So the number 17
   // this branch has quoted since NPC was built is now a property; at 0.003 it
   // was a draw that happened to come up 17.
   //
   // **A step cap was built, measured, and rejected** -- worth knowing before
   // building it again. Bounding |dx| at 10 converges in 15 on all twelve arms
   // of the perturbation sweep, which looks exactly like a trust region
   // earning its keep. Sweeping the cap kills it: 10 works, 15 and 30 do not,
   // and a cap BREAKS the two configurations below that converge without one.
   // The cap is not a globalisation here, it is another draw.
   const int idx = GENERATE(0, 1);
   const int n = (idx == 0) ? 24 : 32;
   const real_t sigma = (idx == 0) ? 0.005 : stiff_sigma_n32;
   CAPTURE(n, sigma);

   SECTION("by condensation, on the trace alone")
   {
      PedestalHDG P(n, 1, sigma);
      UMFPackSolver lin;
      NewtonSolver newton;
      newton.SetOperator(P.op());
      newton.SetSolver(lin);
      newton.SetRelTol(1e-10);
      newton.SetAbsTol(1e-14);
      newton.SetMaxIter(30);
      newton.SetPrintLevel(-1);
      newton.iterative_mode = true;
      newton.Mult(P.RHS, P.X);

      CAPTURE(newton.GetNumIterations(), newton.GetFinalNorm());
      REQUIRE(newton.GetConverged());
   }

   SECTION("by NPC, on the full system")
   {
      // Backtracking on the full residual, which is the globalisation NPC
      // wants and which is well defined only because the fields are state:
      // the step scales them and the trace together.
      PedestalHDG P(n, 1, sigma);
      const NPCOutcome out = RunNPC(P, 40, true, GM::Assembled);
      CAPTURE(out.norms.size(), out.norms.back(), out.local_nl_iters);
      REQUIRE(out.converged);
      REQUIRE(out.local_nl_iters == 0);
   }
}

TEST_CASE("One NPC step is exact on a linear problem",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // The check that falsifies the whole construction if the elimination
   // algebra is wrong, and the reason to run it first. NPC solves the
   // JACOBIAN system exactly by hybridized elimination, so on a problem whose
   // full (q, u, lambda) system is linear -- amp = 0 leaves the HDG face
   // terms, which are linear in the potential -- one Newton step must land on
   // the solution from any starting point, and the second residual must be
   // round-off rather than merely small.
   //
   // It also pins the two blocks that are easy to swap silently: the trace row
   // of the Jacobian is [C' G | H] and the local rows take [C; E], so
   // NPCReduce() uses G and NPCRecover() uses E. Getting that wrong leaves a
   // consistent-looking iteration that converges to the wrong thing, or not at
   // all, and nothing else in the suite would notice.
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   CAPTURE(gmode == GM::MatrixFree);

   PedestalHDG P(8, 1, 0.05, 0.0);
   const NPCOutcome out = RunNPC(P, 3, false, gmode);

   REQUIRE(out.norms.size() >= 2);
   CAPTURE(out.norms[0], out.norms[1]);
   REQUIRE(out.norms[0] > 1e-3);        // there was something to solve
   REQUIRE(out.norms[1] < 1e-12);       // and one step solved it
   // No element ran a nonlinear solve. This is the acceptance item that says
   // the method really is NPC and not a condensation in disguise.
   REQUIRE(out.local_nl_iters == 0);
}

TEST_CASE("NPC converges quadratically on the full residual",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // Quadratic convergence is what says the assembled Jacobian belongs to the
   // residual: a wrong Jacobian still converges, but linearly. Measured on the
   // pedestal source at a width both orderings handle:
   // 6.7e-01, 1.5e-02, 2.8e-04, 1.2e-07, 2.3e-14.
   //
   // Worth reading the split as well as the norm. After the first step the
   // TRACE residual sits at round-off and everything left is in the local
   // rows, every step, at every width. So an outer iteration judged on the
   // trace residual alone would report convergence at step one -- which is
   // what a caller meant by the reduced test being "judged on half of what it
   // is solving", and it is a property of the system rather than of any
   // implementation.
   const auto gmode = GENERATE(GM::Assembled, GM::MatrixFree);
   CAPTURE(gmode == GM::MatrixFree);

   PedestalHDG P(12, 1, 0.05);
   const NPCOutcome out = RunNPC(P, 8, false, gmode);

   CAPTURE(out.norms.size(), out.local_nl_iters);
   REQUIRE(out.converged);
   REQUIRE(out.local_nl_iters == 0);
   REQUIRE(out.norms.size() <= 7);

   // r_{k+1} <= C r_k^2 with a generous C, checked only while the iterate is
   // far enough from round-off for the ratio to mean anything.
   for (std::size_t k = 0; k + 1 < out.norms.size(); k++)
   {
      if (out.norms[k] < 1e-5) { continue; }
      CAPTURE(k, out.norms[k], out.norms[k+1]);
      REQUIRE(out.norms[k+1] < 20.0 * out.norms[k] * out.norms[k]);
   }
}

TEST_CASE("NPC's two gradient modes are the same operator",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // GradientMode::MatrixFree never builds the global trace matrix -- it
   // applies S = H - C' M^-1 [C; E] one element at a time -- so a caller with
   // no room for the reduced matrix can still run NPC. Both modes must be the
   // same operator, or the choice is a change of method.
   PedestalHDG Pa(12, 1, 0.05);
   PedestalHDG Pf(12, 1, 0.05);
   const NPCOutcome a = RunNPC(Pa, 8, false, GM::Assembled);
   const NPCOutcome f = RunNPC(Pf, 8, false, GM::MatrixFree);

   REQUIRE(a.converged);
   REQUIRE(f.converged);
   REQUIRE(a.norms.size() == f.norms.size());
   for (std::size_t k = 0; k < a.norms.size(); k++)
   {
      // Only while the residual is above round-off. Past that both iterations
      // have converged and the difference between two round-off values is not
      // a property of anything: the last iterate here is 2.2510e-14 against
      // 2.2508e-14, which a relative test would call a four-order discrepancy.
      if (a.norms[k] < 1e-12) { continue; }
      CAPTURE(k, a.norms[k], f.norms[k]);
      // The matrix-free trace solve is a Krylov method to 1e-14 rather than a
      // direct one, so the iterates agree to that and not bitwise. In practice
      // every iterate above round-off agrees to all six printed digits.
      //
      // **The absolute term is load-bearing and this test used to lack it.**
      // The two modes differ by a fixed 1e-14-ish ABSOLUTE amount at every
      // iterate -- 0, 6.7e-15, 2.1e-14, 1.7e-15 on the four here -- because
      // that is round-off in an O(1) state carried forward. A purely relative
      // bound therefore tightens as the residual falls and eventually asks for
      // agreement finer than the arithmetic: at the last iterate, norm
      // 1.2156e-07, 1e-8 relative demands 1.2e-15 and the difference is
      // 1.7e-15. It failed for that reason after a change elsewhere in the
      // library moved the iterate in its last bits, and the assertion rather
      // than the change was what was wrong. The skip above does not cover it
      // -- 1.2e-07 is nowhere near the 1e-12 floor.
      //
      // It still discriminates, and that is the thing to check when adding a
      // floor: at k = 1 and k = 2 the relative term allows 1.5e-10 and
      // 2.8e-12, both far above the 1e-13 floor, so a genuine difference of
      // operators would be caught there where the residual is large. This is
      // the branch's own standing note -- an equality test between two solvers
      // must not compare round-off relatively -- arriving with a number.
      REQUIRE(std::abs(a.norms[k] - f.norms[k]) <= 1e-8 * a.norms[k] + 1e-13);
   }
}

TEST_CASE("NPC solves stiff problems LineariseThenCondense cannot",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // The payoff, and the reason the parity gap was mis-attributed. These are
   // configurations where CondenseThenLinearise converges and
   // LineariseThenCondense does not, and the doxygen used to say closing them
   // needed "the local step globalised". NPC has no local nonlinear iteration
   // to globalise; what it needs is a line search on the OUTER step, which is
   // well defined because the fields are Newton state and scale with it.
   //
   // Undamped, NPC wanders on these exactly as any cold Newton does. With
   // backtracking on the full residual, three of the four fall: k = 2 n = 8 in
   // 13 steps, k = 3 n = 12 in 10, k = 1 n = 32 in 17, all to below 1e-12 and
   // all with zero local nonlinear iterations. The fourth, k = 1 n = 24 at
   // 0.003, stalls at 2.9e-03 with the line search grinding -- ordinary Newton
   // stagnation, not an artefact of the ordering, and CondenseThenLinearise
   // needs 22 iterations there.
   //
   // **Two of those three numbers are properties and the third was a draw**,
   // which nothing knew until the configurations were perturbed. Over
   // MKL_NUM_THREADS in {1,2,4,8} crossed with an initial-trace perturbation
   // in {0, +-1e-13, +1e-12, +-1e-14}, k = 2 n = 8 takes 13 steps on every arm
   // and k = 3 n = 12 takes 10 on every arm -- identical counts, so those two
   // are the method. The third, at the 0.003 this row used to carry, gave 18,
   // 22, 25, 28 and 40: see the note on the case above, which is why this row
   // now reads 0.0032 and takes 17 on all sixteen arms.
   const int idx = GENERATE(0, 1, 2);
   const int n     = (idx == 0) ? 8     : (idx == 1) ? 12    : 32;
   const int order = (idx == 0) ? 2     : (idx == 1) ? 3     : 1;
   const real_t sg = (idx == 0) ? 0.003 : (idx == 1) ? 0.002
                     : stiff_sigma_n32;
   CAPTURE(n, order, sg);

   PedestalHDG P(n, order, sg);
   const NPCOutcome out = RunNPC(P, 40, true, GM::Assembled);

   CAPTURE(out.norms.size(), out.norms.back(), out.local_nl_iters);
   REQUIRE(out.converged);
   REQUIRE(out.local_nl_iters == 0);
}

TEST_CASE("NewtonSolver drives NPC with no special support",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;

   // MixedSystemNPCOperator is an Operator over the FULL (q, u, lambda) vector, so
   // the fields are in x and an ordinary NewtonSolver carries them with no
   // special support: its convergence test is on the full residual because
   // that is what the operator returns, and its line search would scale the
   // fields and the trace together because they are one vector.
   //
   // What has nowhere to keep the fields is an operator on the TRACE alone.
   // That was a statement about the deleted trace-only mode and not about
   // NewtonSolver, and this file's own notes had it the wrong way round for a
   // while.
   //
   // The iterates must be the hand-written loop's, exactly: the wrapper is
   // bookkeeping, not a method.
   PedestalHDG Pn(12, 1, 0.05);
   PedestalHDG Pr(12, 1, 0.05);

   BlockVector load = Pn.load();
   MixedSystemNPCOperator npc(*Pn.mixed_system.GetHybridization(), Pn.offs, load);
   UMFPackSolver trace;
   MixedSystemNPCSolver lin(trace);

   NormHistory hist;
   NewtonSolver nw;
   nw.SetOperator(npc);
   nw.SetSolver(lin);
   nw.SetRelTol(0.0);
   nw.SetAbsTol(1e-12);
   nw.SetMaxIter(20);
   nw.SetPrintLevel(-1);
   nw.SetMonitor(hist);

   Vector zero(npc.Height());
   zero = 0.0;
   Vector x(Pn.sol.GetData(), npc.Height());
   nw.Mult(zero, x);

   CAPTURE(nw.GetNumIterations(), nw.GetFinalNorm());
   REQUIRE(nw.GetConverged());
   REQUIRE(Pn.mixed_system.GetHybridization()->GetNumLocalNLIterations() == 0);

   const NPCOutcome raw = RunNPC(Pr, 20, false,
                                 MixedSystemHybridization::GradientMode::Assembled);
   REQUIRE(raw.converged);
   // NormHistory records NewtonSolver's extra call with final = true, so it
   // holds one more entry than the loop's own list; the overlap is what is
   // being compared.
   REQUIRE(hist.norms.size() >= raw.norms.size());
   for (std::size_t k = 0; k < raw.norms.size(); k++)
   {
      if (raw.norms[k] < 1e-12) { continue; }
      CAPTURE(k, hist.norms[k], raw.norms[k]);
      REQUIRE(std::abs(hist.norms[k] - raw.norms[k]) <= 1e-10 * raw.norms[k]);
   }
}


TEST_CASE("The line search earns its place on the pedestal, and says which",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // Section 6 of doc/HDG-ORDERING-API.md recommends backtracking on the full
   // residual, and until this case existed the evidence for that lived in a
   // commit message and a scratch probe. It is here because meq measured the
   // OPPOSITE on their discretisation -- the same line search made every case
   // worse, including five that converge undamped -- so the recommendation is
   // problem-dependent and the branch needs its half of that on record.
   //
   // Note the third of the stiff set, k = 3 n = 12, converges BOTH ways in 12
   // and 10 steps -- an earlier version of NPCResidual()'s doxygen claimed
   // undamped NPC wanders on all four, and sweeping them is what disproved it.
   //
   // **ONLY THE FIRST CONFIGURATION EVER SHOWED WHAT THIS CASE CLAIMS, and
   // this text used to say both did.** Both were asserted with
   // REQUIRE_FALSE(undamped.converged) against a 40-step budget, which
   // conflates "wanders" with "did not reach 1e-12 in 40 steps". Printing the
   // residual the undamped run stops at separates them:
   //
   //     n = 8,  order 2,  0.003    undamped stalls at 4.2e-01 -- it wanders
   //     n = 32, order 1,  0.0032   undamped stalls at 8.7e-01 -- so does this
   //
   // **That second line used to read 1.1e-11 and "it nearly converged", and it
   // said so about the 0.003 this row no longer carries.** At 0.003 the
   // undamped run really did stop a budget away from success, and duly crossed
   // the line (37 steps) when a change elsewhere in the library moved the
   // operator in its last bits -- routing a LINEAR face constraint on a
   // nonlinear form to the linear assembly path, which leaves every answer
   // identical and moves iteration counts on stiff cases by 10-40%. Read with
   // what is now known about that configuration, an iterate poised at 1.1e-11
   // and a flag that flips on the library's last bits was the convergence
   // boundary showing itself, two sessions before anyone went looking.
   //
   // The FLAG is still not asserted on the second row, and now for a measured
   // reason rather than a suspicion: over the sixteen arms of MKL_NUM_THREADS
   // in {1,2,4,8} crossed with an initial-trace perturbation in {0, +-1e-13,
   // +1e-12}, the undamped run at 0.0032 wanders on fifteen and converges in
   // 24 steps on the sixteenth. What is asserted instead is the claim section
   // 6 actually makes and which holds on every arm of both rows: the damped
   // run costs materially less. Damped against undamped, as norms.size():
   // 14 vs 41 and 18 vs 41, the 18 being 17 steps plus the initial residual.
   //
   // If someone improves NPC so that the FIRST configuration's undamped run
   // stops wandering, this test fails, and that failure is the finding rather
   // than a nuisance: it would mean section 6's recommendation no longer rests
   // on anything and should be rewritten.
   //
   // **The second row is at 0.0032 and the first at 0.003**, which is not an
   // oversight: at 0.003 the n = 32 row is on the convergence boundary and its
   // damped count is a draw from round-off, so BOTH of this case's assertions
   // on it were chaotic. The note on "A stiff source converges by condensation
   // and by NPC alike" carries the measurement. At 0.0032 the damped run takes
   // 17 steps on all sixteen arms and the undamped one fails on fifteen of
   // them, so "the line search pays" is a property here rather than a draw.
   const int idx = GENERATE(0, 1);
   const int n     = (idx == 0) ? 8     : 32;
   const int order = (idx == 0) ? 2     : 1;
   const real_t sg = (idx == 0) ? 0.003 : stiff_sigma_n32;
   CAPTURE(n, order, sg);

   PedestalHDG Pd(n, order, sg);
   const NPCOutcome damped = RunNPC(Pd, 40, true, GM::Assembled);
   CAPTURE(damped.norms.size(), damped.norms.back());
   REQUIRE(damped.converged);
   REQUIRE(damped.local_nl_iters == 0);

   PedestalHDG Pu(n, order, sg);
   const NPCOutcome undamped = RunNPC(Pu, 40, false, GM::Assembled);
   CAPTURE(undamped.norms.size(), undamped.norms.back());

   // The line search pays on both, which is the recommendation itself.
   REQUIRE(damped.norms.size() < undamped.norms.size());

   if (idx == 0)
   {
      // And on this one it decides the outcome: undamped does not merely run
      // out of budget, it sits at O(1) with no sign of descending.
      REQUIRE_FALSE(undamped.converged);
      REQUIRE(undamped.norms.back() > 0.1);
   }
}

TEST_CASE("An H(div) element reaches NPC through a broken space",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using Space = HdivHDG::Space;

   // NPCCheck() refuses a conforming H(div) flux, and this case is why. The
   // reason is REPRESENTATIONAL, not a matter of sign conventions -- the guard
   // used to say sign conventions and had not been measured.
   //
   // NPC iterates on the BROKEN state: each element owns its own copy of the
   // flux dofs on a shared face, and the trace row is what makes the copies
   // agree. A conforming space holds one value where the broken state has two,
   // so both elements read the same number, their Ct blocks carry opposite
   // signs, and the trace row cancels identically -- lambda is never driven.
   //
   // The refusal cannot be tested directly (MFEM_ABORT aborts rather than
   // throws without MFEM_USE_EXCEPTIONS), so what is pinned here is the fact
   // underneath it and the route around it.
   HdivHDG rt(Space::RT, 6, 1, 0.05);
   HdivHDG brt(Space::BrokenRT, 6, 1, 0.05);

   SECTION("the conforming space is too small to hold the broken state")
   {
      // Exactly one flux dof per interior face is missing, which is the dof
      // the trace row would otherwise have two of.
      CAPTURE(rt.HatSize(), rt.Vh->GetVSize());
      REQUIRE(rt.HatSize() > rt.Vh->GetVSize());

      // The broken space is the same element on a space that has room, which
      // is the whole of the difference between the two.
      CAPTURE(brt.HatSize(), brt.Vh->GetVSize());
      REQUIRE(brt.HatSize() == brt.Vh->GetVSize());
      REQUIRE(brt.HatSize() == rt.HatSize());
   }

   SECTION("and NPC converges on the broken one, onto the conforming answer")
   {
      // The two are the same discrete problem -- hybridizing a conforming RT
      // discretisation and hybridizing its broken twin with the continuity
      // constraint give the same solution -- so this is a check against an
      // independently computed answer and not against NPC's own.
      BlockVector ref;
      int ref_its = 0;
      rt.SolveReduced(ref, ref_its);
      CAPTURE(ref_its);

      const std::vector<real_t> norms = RunNPCHdiv(brt, 12);
      REQUIRE(norms.size() >= 3);
      CAPTURE(norms.front(), norms.back(), norms.size());
      REQUIRE(norms.front() > 1e-3);          // there was something to solve
      REQUIRE(norms.back() < 1e-12);          // and NPC solved it
      // Newton, not a fixed point: the last step before convergence squares.
      const real_t before = norms[norms.size() - 2];
      REQUIRE(norms.back() < before * before * 1e3);
      // No element ran a local nonlinear solve -- the NPC acceptance signal.
      REQUIRE(brt.mixed_system->GetHybridization()->GetNumLocalNLIterations() == 0);

      // The potential and the trace live in the same spaces either way and
      // must agree. The FLUX does not: it is the broken representation of the
      // same field, on a strictly larger space, so its norm is legitimately
      // different and nothing here compares it.
      BlockVector npc(brt.mixed_system->GetOffsets());
      npc = brt.state();
      Vector dp(npc.GetBlock(1));
      dp -= ref.GetBlock(1);
      CAPTURE(dp.Norml2(), ref.GetBlock(1).Norml2());
      REQUIRE(dp.Norml2() <= 1e-8 * ref.GetBlock(1).Norml2());

      Vector dl(brt.X);
      dl -= rt.X;
      CAPTURE(dl.Norml2(), rt.X.Norml2());
      REQUIRE(dl.Norml2() <= 1e-8 * rt.X.Norml2());
   }
}

TEST_CASE("A trace-assembled load reaches NPC through the residual",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using Space = HdivHDG::Space;

   // MixedSystemForm offers GetFluxRHS() and GetPotentialRHS() and nothing for the
   // skeleton, so a load assembled on the TRACE has no slot in either route.
   // On the reduced route the caller adds it to the right-hand side of
   // NewtonSolver::Mult(b, x); under NPC there is no such argument, and this
   // case pins where it goes instead -- subtracted from r_tr between
   // NPCResidual() and NPCReduce(), which is the same r = F(x) - b convention.
   //
   // Both routes must reach the same trace, or the two ways of expressing the
   // same datum are two different problems.
   const real_t scale = GENERATE(0.05, 0.3, 1.0);
   CAPTURE(scale);

   Vector tload;
   {
      HdivHDG probe(Space::BrokenRT, 6, 1, 0.05);
      tload.SetSize(probe.Mh.GetVSize());
      tload.Randomize(7);
      tload *= scale;
      // Nothing on an essential trace dof can move, so a load there would be
      // discarded by one route and not the other for reasons of its own.
      tload.SetSubVector(
         probe.mixed_system->GetHybridization()->GetEssentialTrueDofs(), 0.0);
   }

   HdivHDG red(Space::BrokenRT, 6, 1, 0.05);
   red.RHS += tload;
   BlockVector ref;
   int ref_its = 0;
   red.SolveReduced(ref, ref_its);
   CAPTURE(ref_its);

   HdivHDG npc(Space::BrokenRT, 6, 1, 0.05);
   const std::vector<real_t> norms = RunNPCHdiv(npc, 20, &tload);
   CAPTURE(norms.front(), norms.back(), norms.size());
   REQUIRE(norms.back() < 1e-12);

   // The load has to have done something, or the comparison is vacuous: it
   // moves the trace well clear of the unloaded 3.31.
   CAPTURE(npc.X.Norml2(), red.X.Norml2());
   REQUIRE(npc.X.Norml2() > 4.0);

   Vector d(red.X);
   d -= npc.X;
   CAPTURE(d.Norml2());
   REQUIRE(d.Norml2() <= 1e-9 * red.X.Norml2());
}

TEST_CASE("ComputeSolution reproduces the fields NPC already holds",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // ComputeSolution() reconstructs the fields from the trace, which is what
   // condensation wants and what NPC does not need -- under NPC the fields are
   // Newton state and the back-substitution is redundant. Redundant is not the
   // same as wrong, and until this case existed it was simply unchecked.
   //
   // At the NPC solution the two must agree, and for a reason worth stating:
   // NPC converges when the FULL residual vanishes, and the local rows of that
   // residual are exactly the local problem ComputeSolution() solves given the
   // trace. So agreement here is not a coincidence of this problem; a
   // disagreement would mean one of the two is solving something else.
   PedestalHDG P(12, 2, 0.02);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   const NPCOutcome out = RunNPC(P, 40, true, GM::Assembled);
   CAPTURE(out.norms.size(), out.norms.back());
   REQUIRE(out.converged);

   // RunNPC advances P.sol and P.X in place, so they now hold NPC's answer.
   BlockVector npc_fields(P.mixed_system.GetOffsets());
   npc_fields = P.state();

   BlockVector recovered(P.mixed_system.GetOffsets());
   recovered = 0.0;
   BlockVector load = P.load();
   dh.ComputeSolution(load, P.X, recovered);

   for (int b = 0; b < 2; b++)
   {
      Vector diff(recovered.GetBlock(b));
      diff -= npc_fields.GetBlock(b);
      const real_t scale = std::max(npc_fields.GetBlock(b).Norml2(), 1e-30);
      CAPTURE(b, diff.Norml2(), scale);
      REQUIRE(diff.Norml2() <= 1e-8 * scale);
   }
}


namespace mixed_system_npc
{

/** @brief Build @a ncols pairwise-different columns off one real residual.

    Shared by the blocked-agreement case and the threading case below. The
    columns are not multiples of one another, so a blocked route that read a
    column from the wrong place cannot come out right by symmetry -- the
    discriminator the blocked case then asserts directly. */
struct NPCColumns
{
   std::vector<BlockVector> r, dx;
   std::vector<Vector> r_tr, b_tr, dtr;
   Array<const BlockVector *> r_ptr;
   Array<const Vector *> r_tr_ptr, dtr_ptr;
   Array<Vector *> b_tr_ptr;
   Array<BlockVector *> dx_ptr;

   NPCColumns(PedestalHDG &P, const BlockVector &r0, const Vector &r_tr0,
              int ncols)
      : r(ncols), dx(ncols), r_tr(ncols), b_tr(ncols), dtr(ncols),
        r_ptr(ncols), r_tr_ptr(ncols), dtr_ptr(ncols), b_tr_ptr(ncols),
        dx_ptr(ncols)
   {
      for (int j = 0; j < ncols; j++)
      {
         r[j].Update(P.mixed_system.GetOffsets());
         r_tr[j] = r_tr0;
         // Written through the BLOCKS and not the parent, since the legs read
         // the blocks and a BlockVector's two views have their own Memory
         // flags.
         for (int blk = 0; blk < 2; blk++)
         {
            Vector &rb = r[j].GetBlock(blk);
            const Vector &r0b = r0.GetBlock(blk);
            for (int i = 0; i < rb.Size(); i++)
            {
               rb(i) = r0b(i) * (1.0 + 0.3 * j) + std::sin(0.41 * i + 1.3 * j);
            }
         }
         r[j].SyncFromBlocks();
         for (int i = 0; i < r_tr[j].Size(); i++)
         {
            r_tr[j](i) = r_tr0(i) * (1.0 + 0.3 * j)
                         + std::cos(0.29 * i + 0.7 * j);
         }
         dx[j].Update(P.mixed_system.GetOffsets());

         r_ptr[j] = &r[j];
         r_tr_ptr[j] = &r_tr[j];
         b_tr_ptr[j] = &b_tr[j];
         dx_ptr[j] = &dx[j];
      }
   }

   /// Trace increments, once the reduce has sized them.
   void MakeIncrements()
   {
      for (int j = 0; j < dtr.size(); j++)
      {
         dtr[j].SetSize(b_tr[j].Size());
         for (int i = 0; i < dtr[j].Size(); i++)
         {
            dtr[j](i) = std::cos(0.23 * i + 0.9 * j);
         }
         dtr_ptr[j] = &dtr[j];
      }
   }
};

/// Relative closeness. CheckFinite() first, because Vector::Norml2() cannot
/// detect a NaN -- its reduction guard `fabs(x) > 0` is false for one, so the
/// norm of the remainder comes back and an all-NaN vector reads as 0.
inline void RequireClose(const Vector &got, const Vector &want, real_t tol)
{
   REQUIRE(got.CheckFinite() == 0);
   REQUIRE(got.Size() == want.Size());
   Vector d(got);
   d -= want;
   REQUIRE(d.Norml2() <= tol * std::max(want.Norml2(), 1e-12));
}

/// Bitwise equality, which is what the threaded traversal owes the serial
/// one; see the case that uses it for why that is the right assertion.
inline void RequireIdentical(const Vector &got, const Vector &want)
{
   REQUIRE(got.CheckFinite() == 0);
   REQUIRE(got.Size() == want.Size());
   Vector d(got);
   d -= want;
   REQUIRE(d.Normlinf() == 0.0);
}

} // namespace mixed_system_npc

TEST_CASE("A stiff NPC row must be off the convergence boundary",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // Three cases assert that damped NPC converges on the n = 32, k = 1
   // pedestal, and for a while they were asserting a coin toss. This case
   // exists so that they cannot go back to it without saying so.
   //
   // It asserts no iteration count. What it asserts is that the count is
   // INVARIANT under a perturbation of the initial trace far below anything
   // the discretisation can resolve -- which is the difference between a
   // number that is a property of the method and a number that is a draw from
   // round-off. 1e-13 is the size to use because it is well above the 1e-16
   // the arithmetic supplies on its own and well below the 1e-12 the runs are
   // converged to, so a configuration off the boundary cannot notice it and
   // one on the boundary cannot do anything else.
   //
   // **Falsified by setting stiff_sigma_n32 back to 0.003 -- in both halves
   // and at every thread count, which is why the constant is 0.0032:**
   //
   //     MKL_NUM_THREADS 1, 2   neither arm converges at all, and the two
   //                            end states differ by 2.2e-02 relative
   //     MKL_NUM_THREADS 4, 8   both converge, in 28 steps and in 18
   //
   // At 0.0032 both arms take 17 steps and agree to 9.6e-14 relative, on all
   // sixteen arms of {1,2,4,8} threads crossed with {0, +-1e-13, +1e-12}.
   //
   // The reason this matters beyond tidiness is that the failure mode is
   // silent and reads as someone else's regression: the suite is green until
   // a timing run pins MKL_NUM_THREADS=1, and then three cases fail with no
   // library change behind them.
   PedestalHDG Pa(32, 1, stiff_sigma_n32);
   PedestalHDG Pb(32, 1, stiff_sigma_n32);
   for (int i = 0; i < Pb.X.Size(); i++) { Pb.X(i) *= (1.0 + 1e-13); }

   const NPCOutcome a = RunNPC(Pa, 40, true, GM::Assembled);
   const NPCOutcome b = RunNPC(Pb, 40, true, GM::Assembled);
   CAPTURE(a.norms.size(), a.norms.back(), b.norms.size(), b.norms.back());

   REQUIRE(a.converged);
   REQUIRE(b.converged);
   REQUIRE(a.norms.size() == b.norms.size());

   // And they must reach the same root. The problem has several -- damped NPC
   // has been watched to land on states of norm 44.923, 44.922 and 44.827 from
   // the same start under different arms -- so agreeing on the step count
   // without agreeing on the answer would not be the property wanted here.
   RequireClose(Pb.sol, Pa.sol, 1e-11);
}

TEST_CASE("The blocked NPC legs agree with the single-vector legs",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;

   // **The serial twin the parallel case of this name says covers "the
   // element loop and the local solve" -- and which did not exist.** The
   // blocked overloads were reachable from `unit_tests` through nothing at
   // all: their only case carried the [Parallel] tag, and the two mains
   // partition the suite on it, so the whole of NPCReduce(Array...) and
   // NPCRecover(Array...) ran only under `punit_tests`. Neither HDG tree
   // builds that with MFEM_USE_OPENMP, so their element loops additionally
   // had no threaded coverage anywhere.
   PedestalHDG P(8, 1, 0.05, 0.0);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;

   BlockVector r0(P.mixed_system.GetOffsets());
   Vector r_tr0;
   dh.NPCResidual(b, x, x_tr, r0, r_tr0);
   dh.NPCGradient(x, x_tr);

   const int ncols = 3;
   NPCColumns C(P, r0, r_tr0, ncols);

   std::vector<Vector> b_tr_ref(ncols);
   std::vector<BlockVector> dx_ref(ncols);

   dh.NPCReduce(C.r_ptr, C.r_tr_ptr, C.b_tr_ptr);
   for (int j = 0; j < ncols; j++)
   {
      CAPTURE(j);
      dh.NPCReduce(C.r[j], C.r_tr[j], b_tr_ref[j]);
      RequireClose(C.b_tr[j], b_tr_ref[j], 1e-11);
   }

   C.MakeIncrements();
   dh.NPCRecover(C.r_ptr, C.dtr_ptr, C.dx_ptr);
   for (int j = 0; j < ncols; j++)
   {
      CAPTURE(j);
      dx_ref[j].Update(P.mixed_system.GetOffsets());
      dh.NPCRecover(C.r[j], C.dtr[j], dx_ref[j]);
      RequireClose(C.dx[j].GetBlock(0), dx_ref[j].GetBlock(0), 1e-11);
      RequireClose(C.dx[j].GetBlock(1), dx_ref[j].GetBlock(1), 1e-11);
   }

   // The comparison can fail: the three columns are genuinely different, so a
   // blocked route returning one of them three times would not have passed.
   for (int j = 1; j < ncols; j++)
   {
      CAPTURE(j);
      Vector d(b_tr_ref[j]);
      d -= b_tr_ref[0];
      REQUIRE(d.Norml2() > 1e-8 * std::max(b_tr_ref[0].Norml2(), 1e-12));
   }
}

TEST_CASE("The threaded NPC traversal agrees with the serial one",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
#if defined(MFEM_USE_OPENMP) && defined(MFEM_THREAD_SAFE)
   using namespace mixed_system_npc;
   using AM = MixedSystemHybridization::AssemblyMode;

   // **Everything but the thing under test is held fixed, and that is what
   // makes this sharp.** The gradient is taken ONCE, in Serial, so the
   // factored local blocks and the Schur complement both routes read are
   // literally the same memory; only asm_mode changes between the two
   // measurements. NPCReduce() and NPCRecover() do not go through MultNL(),
   // so flipping the mode afterwards reaches their element loops and nothing
   // else -- which is also why this does not trip MultNL()'s refusal of
   // Threaded on a problem whose gradient blocks cannot be cached.
   PedestalHDG P(32, 1, 0.05, 0.0);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;

   BlockVector r0(P.mixed_system.GetOffsets());
   Vector r_tr0;
   dh.NPCResidual(b, x, x_tr, r0, r_tr0);
   dh.NPCGradient(x, x_tr);

   const int ncols = 3;
   NPCColumns S(P, r0, r_tr0, ncols);   // serial reference
   NPCColumns T(P, r0, r_tr0, ncols);   // threaded, same inputs by construction

   REQUIRE(dh.GetAssemblyMode() == AM::Serial);
   Vector b_tr_s, b_tr_t;
   BlockVector dx_s(P.mixed_system.GetOffsets()),
               dx_t(P.mixed_system.GetOffsets());

   dh.NPCReduce(S.r[0], S.r_tr[0], b_tr_s);
   dh.NPCReduce(S.r_ptr, S.r_tr_ptr, S.b_tr_ptr);
   S.MakeIncrements();
   dh.NPCRecover(S.r[0], S.dtr[0], dx_s);
   dh.NPCRecover(S.r_ptr, S.dtr_ptr, S.dx_ptr);

   // There was something to get wrong.
   REQUIRE(b_tr_s.Norml2() > 1e-8);
   REQUIRE(dx_s.GetBlock(0).Norml2() > 1e-8);

   dh.SetAssemblyMode(AM::Threaded);

   dh.NPCReduce(T.r[0], T.r_tr[0], b_tr_t);
   dh.NPCReduce(T.r_ptr, T.r_tr_ptr, T.b_tr_ptr);
   T.MakeIncrements();
   dh.NPCRecover(T.r[0], T.dtr[0], dx_t);
   dh.NPCRecover(T.r_ptr, T.dtr_ptr, T.dx_ptr);

   // **BITWISE, and that is the right assertion rather than a tight
   // tolerance.** NPCRecover() is bitwise because every element writes only
   // its own dofs. NPCReduce() is bitwise for the reason SetAssemblyMode()
   // already gives for MultNL(): the colouring changes the ORDER in which a
   // face's two elements accumulate into a trace dof, and with exactly TWO
   // contributions `a + b == b + a` exactly. It would stop being bitwise on a
   // trace space whose dofs are shared between faces -- an H1_Trace (EDG) one
   // -- where a dof sees more than two contributions and associativity would
   // start to matter. **Measured before being asserted**: a first draft of
   // this case compared at 1e-11, on my own reasoning that a reordered sum
   // cannot be exact, and exact equality then passed at 2 and at 8 threads.
   //
   // **What this case does and does not discriminate, checked rather than
   // claimed.** Sharing the per-thread scratch -- hoisting `ru_l`, `mi_wk`
   // and the dof Arrays out of the parallel region, which is the bug this
   // change could most easily have shipped -- fails it decisively: 4 and 6
   // assertions on two runs and a SIGSEGV on a third. Collapsing
   // NPCReduce()'s colour passes into one, so the trace scatter races, does
   // NOT fail it: tried at 128 and at 2048 elements, three runs each, all
   // passed. So the colouring is NOT pinned here, and a reader should not
   // take a green run as evidence for it -- the argument for the colouring is
   // that two elements of one colour never share a face, and the pin for the
   // mechanism is ReduceRHS(), which has used it since before this.
   RequireIdentical(b_tr_t, b_tr_s);
   RequireIdentical(dx_t.GetBlock(0), dx_s.GetBlock(0));
   RequireIdentical(dx_t.GetBlock(1), dx_s.GetBlock(1));

   for (int j = 0; j < ncols; j++)
   {
      CAPTURE(j);
      RequireIdentical(T.b_tr[j], S.b_tr[j]);
      RequireIdentical(T.dx[j].GetBlock(0), S.dx[j].GetBlock(0));
      RequireIdentical(T.dx[j].GetBlock(1), S.dx[j].GetBlock(1));
   }
#else
   WARN("The threaded NPC traversal needs MFEM_USE_OPENMP and "
        "MFEM_THREAD_SAFE; this build has neither or only one, so the "
        "element loops in NPCReduce() and NPCRecover() ran serially and "
        "nothing was compared.");
#endif
}

#ifdef MFEM_USE_MPI

namespace mixed_system_npc
{

/** @brief @a inner with a block added to ONE element's gradient inside
    AssembleElementGrad(), keyed on ElementTransformation::ElementNo: how meq
    added its border fold before MixedSystemHybridization::AddNextGradientCorrection()
    existed. Owns @a inner and borrows the fold, so a case can move it. */
class FoldedNLF : public NonlinearFormIntegrator
{
   std::unique_ptr<NonlinearFormIntegrator> inner;
   const int *fold_el;
   const DenseMatrix *fold;
public:
   FoldedNLF(NonlinearFormIntegrator *inner_, const int *el,
             const DenseMatrix *dD)
      : inner(inner_), fold_el(el), fold(dD) { }
   void AssembleElementVector(const FiniteElement &el, ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   { inner->AssembleElementVector(el, Tr, elfun, elvect); }
   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      inner->AssembleElementGrad(el, Tr, elfun, elmat);
      if (Tr.ElementNo == *fold_el) { elmat += *fold; }
   }
};

/** @brief The pedestal problem on a ParMesh, for NPC on more than one rank.

    The flux and the potential are L2, so they are rank-local and their L-dofs
    are their true dofs; the trace lives on the skeleton and a face on the
    partition boundary is shared. **So the only thing NPC has to get right in
    parallel is the trace**, and that is what the case below is aimed at. */
struct ParPedestalHDG
{
   Mesh serial;
   ParMesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   ParFiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one;
   ConstantTau tau;
   ParMixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X;

   /// A non-null @a fold_el wraps the source in a FoldedNLF over @a fold.
   ParPedestalHDG(int n, int order, real_t sigma, real_t amp,
                  const int *fold_el = nullptr,
                  const DenseMatrix *fold = nullptr)
      : serial(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        mesh(MPI_COMM_WORLD, serial),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));

      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      auto *boundary = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      boundary->SetStabilization(tau);

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
      NonlinearFormIntegrator *src = new PedestalSource(amp, sigma);
      if (fold_el) { src = new FoldedNLF(src, fold_el, fold); }
      Mnl_p->AddDomainIntegrator(src);
      Mnl_p->AddInteriorFaceIntegrator(interior);
      Mnl_p->AddBdrFaceIntegrator(boundary, all);

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetEssentialBC(all);
      mixed_system.GetHybridization()->SetLocalNLSolver(
         MixedSystemHybridization::LSsolveType::Newton, 100, 1e-12, 1e-16, -1);
      mixed_system.Assemble();
      mixed_system.Finalize();

      // The trace block is sized on TRUE dofs, which is what NPC's interface
      // takes; the other two are L2 and are the same either way.
      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetTrueVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      FunctionCoefficient ramp([](const Vector &x)
      { return 0.5*(x(1) - 0.6); });
      ParGridFunction pgf(&Wh), tgf(&Mh);
      pgf.ProjectCoefficient(ramp);
      sol.GetBlock(1) = pgf;
      tgf = 0.0;
      tgf.ProjectBdrCoefficient(ramp, all);
      tgf.ParallelProject(sol.GetBlock(2));

      X.MakeRef(sol, offs[2], offs[3] - offs[2]);
   }

   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
   BlockVector state() { return BlockVector(sol, mixed_system.GetOffsets()); }
};

} // namespace mixed_system_npc

TEST_CASE("One NPC step is exact on a linear problem, in parallel",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC][Parallel]")
{
   using namespace mixed_system_npc;

   // The first [Parallel] Darcy case this branch has had, and it is aimed at
   // the only thing NPC does differently on more than one rank: the trace row
   // is shared, so it is prolonged on the way in and assembled on the way out,
   // while the L2 flux and potential need no mapping at all.
   //
   // A linear problem is the sharp instrument for that. One NPC step must land
   // on the solution exactly, so if any of the four prolongation/assembly
   // steps is wrong -- residual, gradient, reduction, recovery -- the second
   // residual is not round-off and this fails. A convergence-rate check could
   // not tell a mis-assembled trace from a merely slow one.
   CAPTURE(Mpi::WorldSize());

   ParPedestalHDG P(8, 1, 0.05, 0.0);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;
   BlockVector r(P.mixed_system.GetOffsets()), dx(P.mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;

   // The flux and potential dofs are rank-local and disjoint, and the trace is
   // in true dofs, so a global sum of the local dot products is the norm.
   auto full_norm = [](const BlockVector &rl, const Vector &rt)
   {
      return std::sqrt(InnerProduct(MPI_COMM_WORLD, rl, rl)
                       + InnerProduct(MPI_COMM_WORLD, rt, rt));
   };

   dh.NPCResidual(b, x, x_tr, r, r_tr);
   const real_t n0 = full_norm(r, r_tr);

   Operator &S = dh.NPCGradient(x, x_tr);
   dh.NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   HypreParMatrix *Sp = dynamic_cast<HypreParMatrix*>(&S);
   REQUIRE(Sp != nullptr);
   {
      HypreBoomerAMG amg(*Sp);
      amg.SetPrintLevel(0);
      GMRESSolver gmres(MPI_COMM_WORLD);
      gmres.SetOperator(*Sp);
      gmres.SetPreconditioner(amg);
      gmres.SetKDim(200);
      gmres.SetMaxIter(2000);
      gmres.SetRelTol(1e-14);
      gmres.SetAbsTol(0.0);
      gmres.SetPrintLevel(-1);
      gmres.Mult(b_tr, dtr);
   }

   dh.NPCRecover(r, dtr, dx);
   x += dx;
   x_tr += dtr;

   dh.NPCResidual(b, x, x_tr, r, r_tr);
   const real_t n1 = full_norm(r, r_tr);

   CAPTURE(n0, n1);
   REQUIRE(n0 > 1e-3);                              // something to solve
   // 1.0e-11 with headroom; it measures below 1e-13 here. A wrong
   // prolongation or a missing assembly gives O(1), not 1e-10, so nothing is
   // given up by not pinning the last two digits across hypre versions.
   REQUIRE(n1 < 1e-11);
   REQUIRE(dh.GetNumLocalNLIterations() == 0);
}


TEST_CASE("The blocked NPC legs agree with the single-vector legs in parallel",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC][Parallel]")
{
   using namespace mixed_system_npc;

   // The serial case of the same name covers the element loop and the local
   // solve. What only more than one rank can reach is the trace: the blocked
   // legs prolong ncols trace increments on the way in and assemble ncols
   // reduced right-hand sides on the way out, where the single-vector legs do
   // one of each. That loop is the whole of what is parallel-specific here,
   // and a serial case gives it no coverage at all.
   //
   // The flux and the potential are L2 and so rank-local; a difference in
   // them is visible on the rank that owns them, and the trace comparison is
   // in true dofs, so a per-rank norm of the difference is the right test and
   // needs no reduction.
   CAPTURE(Mpi::WorldSize());

   ParPedestalHDG P(8, 1, 0.05, 0.0);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   Vector &x_tr = P.X;

   // A real residual, so the columns below are the right sizes and carry
   // something, and a factored Jacobian for the legs to read.
   BlockVector r0(P.mixed_system.GetOffsets());
   Vector r_tr0;
   dh.NPCResidual(b, x, x_tr, r0, r_tr0);
   dh.NPCGradient(x, x_tr);

   const int ncols = 3;
   std::vector<BlockVector> r(ncols), dx_blk(ncols), dx_ref(ncols);
   std::vector<Vector> r_tr(ncols), b_tr_blk(ncols), b_tr_ref(ncols), dtr(ncols);

   Array<const BlockVector *> r_ptr(ncols);
   Array<const Vector *> r_tr_ptr(ncols), dtr_ptr(ncols);
   Array<Vector *> b_tr_ptr(ncols);
   Array<BlockVector *> dx_ptr(ncols);

   for (int j = 0; j < ncols; j++)
   {
      r[j].Update(P.mixed_system.GetOffsets());
      r_tr[j] = r_tr0;
      // Pairwise different, and not multiples of one another, so a column
      // read from the wrong place cannot be right by symmetry. Written
      // through the BLOCKS and not the parent, since the legs read the
      // blocks and a BlockVector's two views have their own Memory flags.
      for (int blk = 0; blk < 2; blk++)
      {
         Vector &rb = r[j].GetBlock(blk);
         const Vector &r0b = r0.GetBlock(blk);
         for (int i = 0; i < rb.Size(); i++)
         {
            rb(i) = r0b(i) * (1.0 + 0.3 * j) + std::sin(0.41 * i + 1.3 * j);
         }
      }
      r[j].SyncFromBlocks();
      for (int i = 0; i < r_tr[j].Size(); i++)
      {
         r_tr[j](i) = r_tr0(i) * (1.0 + 0.3 * j) + std::cos(0.29 * i + 0.7 * j);
      }
      dx_blk[j].Update(P.mixed_system.GetOffsets());
      dx_ref[j].Update(P.mixed_system.GetOffsets());

      r_ptr[j] = &r[j];
      r_tr_ptr[j] = &r_tr[j];
      b_tr_ptr[j] = &b_tr_blk[j];
      dx_ptr[j] = &dx_blk[j];
   }

   auto require_matches = [](const Vector &got, const Vector &want, int j)
   {
      CAPTURE(j);
      REQUIRE(got.CheckFinite() == 0);
      Vector d(got);
      d -= want;
      REQUIRE(d.Norml2() <= 1e-11 * std::max(want.Norml2(), 1e-12));
   };

   dh.NPCReduce(r_ptr, r_tr_ptr, b_tr_ptr);

   for (int j = 0; j < ncols; j++)
   {
      dh.NPCReduce(r[j], r_tr[j], b_tr_ref[j]);
      require_matches(b_tr_blk[j], b_tr_ref[j], j);

      dtr[j].SetSize(b_tr_ref[j].Size());
      for (int i = 0; i < dtr[j].Size(); i++)
      {
         dtr[j](i) = std::cos(0.23 * i + 0.9 * j);
      }
      dtr_ptr[j] = &dtr[j];
   }

   dh.NPCRecover(r_ptr, dtr_ptr, dx_ptr);

   for (int j = 0; j < ncols; j++)
   {
      dh.NPCRecover(r[j], dtr[j], dx_ref[j]);
      require_matches(dx_blk[j].GetBlock(0), dx_ref[j].GetBlock(0), j);
      require_matches(dx_blk[j].GetBlock(1), dx_ref[j].GetBlock(1), j);
   }

   // The comparison can fail: the three columns are genuinely different, so
   // a blocked route returning one of them three times would not pass above.
   for (int j = 1; j < ncols; j++)
   {
      Vector d(b_tr_ref[j]);
      d -= b_tr_ref[0];
      CAPTURE(j);
      REQUIRE(d.Norml2() > 1e-8 * std::max(b_tr_ref[0].Norml2(), 1e-12));
   }
}

TEST_CASE("MixedSystemNPCSolver::ArrayMult() agrees with Mult() in parallel",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC][Parallel]")
{
   using namespace mixed_system_npc;

   // ArrayMult() views each column in place: the fields as the operator's
   // first two blocks and the trace as its third, which in parallel is in
   // TRUE dofs while the reduction runs through the prolongation. This is
   // the layout a view could get wrong and a serial case cannot reach.
   // Mult() still stages through copies, so it is the reference. The trace
   // solve is iterative and per column in both, from a zero guess, so the
   // two differ only by the solver's tolerance.
   CAPTURE(Mpi::WorldSize());

   ParPedestalHDG P(8, 1, 0.05, 0.0);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();
   BlockVector load = P.load();
   MixedSystemNPCOperator npc(dh, P.offs, load);
   Vector xs(P.sol.GetData(), npc.Height());

   HypreBoomerAMG amg;
   amg.SetPrintLevel(0);
   GMRESSolver gmres(MPI_COMM_WORLD);
   gmres.SetPreconditioner(amg);
   gmres.SetKDim(200);
   gmres.SetMaxIter(2000);
   gmres.SetRelTol(1e-14);
   gmres.SetAbsTol(0.0);
   gmres.SetPrintLevel(-1);
   MixedSystemNPCSolver lin(gmres);
   lin.SetOperator(npc.GetGradient(xs));

   const int n = npc.Height(), ncols = 3;
   std::vector<Vector> B(ncols), Yref(ncols), Yblk(ncols), Z(ncols);
   Array<const Vector *> BB(ncols), ZZc(ncols);
   Array<Vector *> YY(ncols), ZZ(ncols);
   for (int j = 0; j < ncols; j++)
   {
      B[j].SetSize(n);
      for (int i = 0; i < n; i++)
      {
         B[j](i) = std::sin(0.37*i + 1.7*j) + 0.25*(j + 1)*std::cos(0.11*i);
      }
      Yref[j].SetSize(n);
      Yblk[j].SetSize(n);
      Z[j] = B[j];
      BB[j] = &B[j];
      YY[j] = &Yblk[j];
      ZZc[j] = &Z[j];
      ZZ[j] = &Z[j];
   }

   for (int j = 0; j < ncols; j++) { lin.Mult(B[j], Yref[j]); }
   lin.ArrayMult(BB, YY);
   lin.ArrayMult(ZZc, ZZ);   // in place

   // Per rank: the fields are rank-local and the trace is in true dofs.
   for (int j = 0; j < ncols; j++)
   {
      CAPTURE(j);
      REQUIRE(Yblk[j].CheckFinite() == 0);
      REQUIRE(Yref[j].CheckFinite() == 0);
      Vector d(Yblk[j]);
      d -= Yref[j];
      REQUIRE(d.Normlinf() <= 1e-9 * std::max(Yref[j].Normlinf(), 1e-12));
      Vector e(Z[j]);
      e -= Yblk[j];
      REQUIRE(e.Normlinf() == 0.0);
   }
}

TEST_CASE("A queued gradient correction is the integrator's own fold, in "
          "parallel", "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC][Parallel]")
{
   using namespace mixed_system_npc;

   // ParReducedGradient() applies the queue too, and only a ParMesh reaches
   // it. The fixture's face constraint is nonlinear, so this is
   // LocalOpType::FullNL on the element loop, where the serial
   // CorrectedGradient() case is PotNL on both routes. Element numbers are
   // rank-local on both sides: the fold in the integrator is keyed on
   // ElementTransformation::ElementNo, and the queue takes this rank's.
   CAPTURE(Mpi::WorldSize());

   int fold_el = -1;
   DenseMatrix fold;
   ParPedestalHDG R(8, 1, 0.05, 0.3, &fold_el, &fold);   // fold in integrator
   ParPedestalHDG Q(8, 1, 0.05, 0.3);                    // fold queued
   ParPedestalHDG U(8, 1, 0.05, 0.3);                    // never corrected
   ParPedestalHDG *arms[3] = {&R, &Q, &U};

   const int NE = R.mesh.GetNE();
   REQUIRE(NE > 0);
   const int nd = R.Wh.GetFE(0)->GetDof();

   auto global_max = [](real_t v)
   {
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                    MPI_COMM_WORLD);
      return v;
   };
   auto diff = [](const Vector &a, const Vector &b, real_t &w, real_t *s)
   {
      REQUIRE(a.Size() == b.Size());
      for (int i = 0; i < a.Size(); i++)
      {
         w = std::max(w, std::abs(a(i) - b(i)));
         if (s) { *s = std::max(*s, std::abs(b(i))); }
      }
   };

   real_t worst = 0., scale = 0., moved = 0., last = 0., last_scale = 0.;
   int left_queued = 0;
   const int steps = 2;
   for (int k = 0; k <= steps; k++)
   {
      const bool corrected = (k < steps);
      fold_el = corrected ? (3 + 5 * k) % NE : -1;
      fold.SetSize(nd);
      fold = 0.0;
      if (corrected)
      {
         const int row = (1 + k) % nd;
         for (int i = 0; i < nd; i++)
         { fold(row, i) = 0.02 * (1 + k) * std::sin(0.9 * i + 0.4 * k + 0.3); }
      }

      Vector Sv[3], b_tr[3];
      std::unique_ptr<BlockVector> dx[3];
      for (int a = 0; a < 3; a++)
      {
         ParPedestalHDG &A = *arms[a];
         MixedSystemHybridization &dh = *A.mixed_system.GetHybridization();
         BlockVector b = A.load(), x = A.state();
         BlockVector r(A.mixed_system.GetOffsets());
         Vector r_tr;
         dh.NPCResidual(b, x, A.X, r, r_tr);

         if (corrected && a == 1) { dh.AddNextGradientCorrection(fold_el, fold); }
         Operator &S = dh.NPCGradient(x, A.X);
         left_queued += dh.NumNextGradientCorrections();

         Vector v(S.Width());
         for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.37 * i + 0.2); }
         Sv[a].SetSize(S.Height());
         S.Mult(v, Sv[a]);

         dh.NPCReduce(r, r_tr, b_tr[a]);
         Vector dtr(b_tr[a].Size());
         for (int i = 0; i < dtr.Size(); i++) { dtr(i) = std::cos(0.29 * i + 0.7); }
         dx[a].reset(new BlockVector(A.mixed_system.GetOffsets()));
         dh.NPCRecover(r, dtr, *dx[a]);
      }

      if (corrected)
      {
         diff(Sv[1], Sv[0], worst, &scale);
         diff(b_tr[1], b_tr[0], worst, &scale);
         diff(*dx[1], *dx[0], worst, &scale);
         diff(Sv[2], Sv[0], moved, nullptr);
         diff(b_tr[2], b_tr[0], moved, nullptr);
         diff(*dx[2], *dx[0], moved, nullptr);
      }
      else
      {
         diff(Sv[1], Sv[2], last, &last_scale);
         diff(b_tr[1], b_tr[2], last, &last_scale);
         diff(*dx[1], *dx[2], last, &last_scale);
      }

      for (int a = 0; a < 3; a++) { arms[a]->sol *= 1.1; }
   }

   worst = global_max(worst);
   scale = global_max(scale);
   moved = global_max(moved);
   last = global_max(last);
   last_scale = global_max(last_scale);
   CAPTURE(worst, scale, moved, last, last_scale, left_queued);
   REQUIRE(left_queued == 0);
   REQUIRE(scale > 0.0);
   REQUIRE(worst < 1e-10 * scale);
   REQUIRE(moved > 1e-4 * scale);
   REQUIRE(last_scale > 0.0);
   REQUIRE(last == 0.0);
}

#endif // MFEM_USE_MPI

namespace mixed_system_npc
{

/** @brief The same HDG problem as PedestalHDG at @a amp = 0, but with the face
    terms on the LINEAR GetPotentialMassForm(), so the form carries no
    nonlinear integrator at all and IsNonlinear() is false.

    That distinction is structural rather than mathematical, and it is the one
    the NPC pathway used to fail on. PedestalHDG at amp = 0 is a linear
    PROBLEM on a nonlinear FORM -- it still populates
    GetPotentialMassNonlinearForm(), so every gate keyed on IsNonlinear()
    passes and nothing here was exercised. A caller driving a DAE integrator
    over the full (q, u, lambda) state has a linear form and needs the same
    residual and gradient, which is what EnableNPC() is for. */
struct LinearFormHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one, src;
   ConstantTau tau;
   MixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   LinearFormHDG(int n, int order, bool npc)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), src(1.0), tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));

      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      auto *boundary = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      boundary->SetStabilization(tau);

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(interior);
      M_p->AddBdrFaceIntegrator(boundary, all);

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      mixed_system.GetHybridization()->SetEssentialBC(all);
      if (npc) { mixed_system.GetHybridization()->EnableNPC(); }
      mixed_system.Assemble();

      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      FunctionCoefficient ramp([](const Vector &x)
      { return 0.5*(x(1) - 0.6); });
      GridFunction pgf, tgf;
      pgf.MakeRef(&Wh, sol.GetBlock(1), 0);
      pgf.ProjectCoefficient(ramp);
      tgf.MakeRef(&Mh, sol.GetBlock(2), 0);
      tgf.ProjectBdrCoefficient(ramp, all);

      // MixedSystemForm does not fold GetPotentialRHS() into the block b on the
      // hybridized path, so a caller has to. Both routes must be given the
      // same load or the comparison below measures the driver, not the
      // method -- which is exactly the trap that made an earlier reading of
      // this disagreement look like a defect in H.
      mixed_system.GetPotentialRHS()->Assemble();
      rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()),
                  drhs(rhs, mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   Operator &op() { return *R.Ptr(); }
   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
   BlockVector state() { return BlockVector(sol, mixed_system.GetOffsets()); }
};

} // namespace mixed_system_npc

TEST_CASE("A transport barrier diverges without going non-finite",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using GM = MixedSystemHybridization::GradientMode;

   // Sanchez-Vizuet, Solano & Cerfon section 4.3, supplied by the caller who
   // asked for the divergence guard. The point of the case is NOT that it
   // converges -- at n = 16 nothing makes it -- but that sixty Newton steps
   // carrying the residual seventeen orders upward leave every norm finite
   // and end in a reported non-convergence rather than a throw out of
   // MFEM_VERIFY(IsFinite(norm)). Measured here, cap 60, UMFPack on the
   // trace:
   //
   //   route          n   order   outcome        final |r|
   //   condensation   16    1     fails at 60    3.6e+03
   //   condensation   16    2     converges, 6   5.8e-12
   //   NPC            16    1     fails at 60    1.5e+13
   //   NPC            16    2     fails at 60    5.6e+17
   //   condensation   32    1     converges, 6   1.7e-12
   //   NPC            32    1     converges, 9   6.5e-12
   //
   // The n = 16 order 2 split is this branch's own parity gap showing up on a
   // third source: condensation recovers and NPC does not.
   SECTION("the guard holds while the residual runs away")
   {
      const int order = GENERATE(1, 2);
      CAPTURE(order);
      BarrierHDG P(16, order);
      UMFPackSolver lin;
      NewtonSolver newton;
      newton.SetOperator(P.op());
      newton.SetSolver(lin);
      newton.SetRelTol(1e-10);
      newton.SetAbsTol(0.0);
      newton.SetMaxIter(60);
      newton.SetPrintLevel(-1);
      newton.iterative_mode = true;

      REQUIRE_NOTHROW(newton.Mult(P.RHS, P.X));
      REQUIRE(IsFinite(newton.GetFinalNorm()));
   }

   SECTION("and under NPC, where it runs away furthest")
   {
      // Every residual in the history is finite, which is stronger than the
      // guard not throwing: it is what would catch a guard firing late.
      BarrierHDG P(16, 2);
      const NPCOutcome out = RunNPC(P, 60, false, GM::Assembled);
      CAPTURE(out.norms.size(), out.norms.back());
      REQUIRE(!out.converged);
      for (real_t nrm : out.norms) { REQUIRE(IsFinite(nrm)); }
      REQUIRE(out.norms.back() > out.norms.front());
   }

   // THE CONTROL, and it is not decoration. Refinement cures the case under
   // both routes, which is what says the fixture and the transcribed source
   // are sound and the failure above is under-resolution rather than a
   // mis-typed profile that cannot be solved at all. If this ever stops
   // converging the case is measuring something else and should be re-tuned
   // -- a coarser mesh or a steeper s -- rather than deleted.
   SECTION("refinement cures it, under condensation")
   {
      BarrierHDG P(32, 1);
      UMFPackSolver lin;
      NewtonSolver newton;
      newton.SetOperator(P.op());
      newton.SetSolver(lin);
      newton.SetRelTol(1e-10);
      newton.SetAbsTol(0.0);
      newton.SetMaxIter(60);
      newton.SetPrintLevel(-1);
      newton.iterative_mode = true;
      newton.Mult(P.RHS, P.X);
      REQUIRE(newton.GetConverged());
      REQUIRE(newton.GetNumIterations() <= 20);   // measured 6
   }

   SECTION("refinement cures it, under NPC")
   {
      BarrierHDG P(32, 1);
      const NPCOutcome out = RunNPC(P, 30, false, GM::Assembled);
      CAPTURE(out.norms.size());
      REQUIRE(out.converged);
      REQUIRE(out.norms.size() <= 20);            // measured 9
   }
}

TEST_CASE("NPC runs on a MixedSystemForm with no nonlinear integrator",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;

   // Reported from outside: a linear form could not use NPC at all, and it
   // failed by segfault rather than by refusal. Two causes, both keyed on
   // IsNonlinear(): Finalize() took a route that factors each element's A and
   // D in place keeping no copy, so LocalNLOperator::AddMultA read an empty
   // Af_lin_data; and the element-wise H was neither allocated nor written,
   // so GetHFaceMatrix() returned a DenseMatrix over a null pointer. A third
   // was found here rather than reported -- ReduceRHS() is what fills
   // mixed_system_rhs, and it was gated the same way, so MultNL got an unsized
   // BlockVector and corrupted the heap.
   //
   // Nothing in the suite covered this because the distinction is structural,
   // not mathematical: PedestalHDG at amp = 0 is a linear problem on a
   // nonlinear FORM, so IsNonlinear() is true there and every gate passes.
   LinearFormHDG P(6, 1, true);
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   Vector x_tr = P.X;
   BlockVector r(P.mixed_system.GetOffsets()), dx(P.mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;

   dh.NPCResidual(b, x, x_tr, r, r_tr);
   const real_t n0 = std::sqrt(r*r + r_tr*r_tr);
   REQUIRE(n0 > 1e-3);            // there was something to solve

   Operator &S = dh.NPCGradient(x, x_tr);
   dh.NPCReduce(r, r_tr, b_tr);
   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
   REQUIRE(Sm != nullptr);
   {
      UMFPackSolver lin(*Sm);
      lin.Mult(b_tr, dtr);
   }
   dh.NPCRecover(r, dtr, dx);
   x += dx;
   x_tr += dtr;

   // The problem is linear, so one Newton step must land on the root.
   dh.NPCResidual(b, x, x_tr, r, r_tr);
   const real_t n1 = std::sqrt(r*r + r_tr*r_tr);
   CAPTURE(n0, n1);
   REQUIRE(n1 < 1e-11);
   REQUIRE(dh.GetNumLocalNLIterations() == 0);
}

TEST_CASE("NPC and condensation agree on a form with no nonlinear integrator",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;

   // The second half of the report, and it fails separately from the first:
   // NPC crashing and NPC getting a different answer are different defects.
   // The routes are mutually exclusive on one assembly -- EnableNPC() leaves
   // no reduced H for FormLinearSystem() to hand back -- so this needs two
   // assemblies of the same problem.
   LinearFormHDG C(6, 1, false);      // condensation
   LinearFormHDG P(6, 1, true);       // NPC
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();

   SparseMatrix *Hm = dynamic_cast<SparseMatrix*>(&C.op());
   REQUIRE(Hm != nullptr);
   {
      UMFPackSolver lin(*Hm);
      lin.Mult(C.RHS, C.X);
   }
   BlockVector csol(C.sol, C.mixed_system.GetOffsets());
   C.mixed_system.RecoverFEMSolution(C.X, csol);

   BlockVector b = P.load(), x = P.state();
   Vector x_tr = P.X;
   BlockVector r(P.mixed_system.GetOffsets()), dx(P.mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   for (int it = 0; it < 3; it++)
   {
      dh.NPCResidual(b, x, x_tr, r, r_tr);
      if (std::sqrt(r*r + r_tr*r_tr) < 1e-11) { break; }
      Operator &S = dh.NPCGradient(x, x_tr);
      dh.NPCReduce(r, r_tr, b_tr);
      dtr.SetSize(b_tr.Size());
      dtr = 0.0;
      UMFPackSolver lin(*dynamic_cast<SparseMatrix*>(&S));
      lin.Mult(b_tr, dtr);
      dh.NPCRecover(r, dtr, dx);
      x += dx;
      x_tr += dtr;
   }

   // The stronger statement of the same thing, and the one that says WHERE a
   // disagreement would live: the condensation answer is a root of the NPC
   // residual, in every block.
   dh.NPCResidual(b, x, x_tr, r, r_tr);
   BlockVector xc(P.mixed_system.GetOffsets());
   xc.GetBlock(0) = csol.GetBlock(0);
   xc.GetBlock(1) = csol.GetBlock(1);
   Vector xc_tr(C.X);
   dh.NPCResidual(b, xc, xc_tr, r, r_tr);
   CAPTURE(r.GetBlock(0).Norml2(), r.GetBlock(1).Norml2(), r_tr.Norml2());
   REQUIRE(r.GetBlock(0).Norml2() < 1e-10);
   REQUIRE(r.GetBlock(1).Norml2() < 1e-10);
   REQUIRE(r_tr.Norml2() < 1e-10);

   Vector d(x.GetBlock(1));
   d -= csol.GetBlock(1);
   CAPTURE(d.Norml2(), csol.GetBlock(1).Norml2());
   REQUIRE(d.Norml2() < 1e-9 * csol.GetBlock(1).Norml2());
}

namespace mixed_system_npc_bdr_periodic
{

/// A constant stabilization, so the face blocks do not depend on the mesh.
class FixedTau : public HDGStabilization
{
public:
   explicit FixedTau(real_t t) : tau(t) { }
   bool IsConstant() const override { return true; }
   real_t Eval(real_t, real_t, real_t, real_t,
               ElementTransformation &) const override { return tau; }
private:
   real_t tau;
};

/// A 2-D triangle mesh made periodic in y, so the y faces are INTERIOR while
/// the boundary elements that sat on them remain.
Mesh PeriodicTriMesh(int n)
{
   Mesh m = Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 2.0, 2.0);
   std::vector<Vector> tr;
   Vector t(2);
   t = 0.0;
   t(1) = 2.0;
   tr.push_back(t);
   return Mesh::MakePeriodic(m, m.CreatePeriodicVertexMapping(tr));
}

/// The same hybridized Darcy problem by either route, carrying a boundary
/// face integrator on the potential mass form.
struct PeriodicHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one, src;
   Vector zerov;
   VectorConstantCoefficient zerovel;
   FixedTau tau;
   MixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   PeriodicHDG(int n, int order, bool npc)
      : mesh(PeriodicTriMesh(n)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), src(1.0), zerov(2), zerovel((zerov = 0.0, zerov)),
        tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                             one));

      all.SetSize(mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0);
      all = 1;

      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      M_p->AddInteriorFaceIntegrator(interior);
      if (all.Size())
      {
         M_p->AddBdrFaceIntegrator(
            new HDGConvectionUpwindedIntegrator(zerovel), all);
      }

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      if (npc) { mixed_system.GetHybridization()->EnableNPC(); }
      mixed_system.Assemble();

      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      // MixedSystemForm does not fold the potential load in on the hybridized path.
      mixed_system.GetPotentialRHS()->Assemble();
      rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();

      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()), drhs(rhs,
                                                             mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   void SolveCondensed(BlockVector &out)
   {
      SparseMatrix *Hm = dynamic_cast<SparseMatrix*>(R.Ptr());
      REQUIRE(Hm != nullptr);
      UMFPackSolver lin(*Hm);
      lin.Mult(RHS, X);
      out.Update(sol, mixed_system.GetOffsets());
      mixed_system.RecoverFEMSolution(X, out);
   }

   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
};

} // namespace mixed_system_npc_bdr_periodic

/**
 * @brief The NPC half of the periodic boundary-element defect.
 *
 * The defect itself -- that a boundary face integrator on a PERIODIC mesh
 * reached the interior faces the identification created, and that
 * ComputeAndAssemblePotBdrFaceMatrix() ASSIGNS one element's E, G and H over
 * a two-element slot -- is pinned on the trunk by "An inert boundary face
 * integrator on a periodic mesh changes nothing" in
 * test_mixed_system_hybridization.cpp, on the condensation route alone. It is not an
 * NPC defect and that test is where it belongs.
 *
 * What is NPC's own is the SYMPTOM as gffp reported it: the two routes
 * disagreeing. They do because H has a different destination under NPC
 * (H_data, read back per face) than without it (the assembled sparse H),
 * while E and G are shared -- so the same corruption reached the two routes
 * differently. Before the fix the flux and potential residual blocks were at
 * round-off and only the TRACE block was wrong, by 2.75e-01 at order 2, which
 * is the signature that sent the first diagnosis after the reduced
 * right-hand side.
 */
TEST_CASE("NPC agrees with condensation on a periodic mesh with a boundary term",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc_bdr_periodic;

   const int order = GENERATE(0, 1, 2);
   CAPTURE(order);

   PeriodicHDG C(4, order, false);
   PeriodicHDG P(4, order, true);

   BlockVector csol;
   C.SolveCondensed(csol);
   REQUIRE(csol.GetBlock(1).Norml2() > 1e-3);

   // The condensation answer must be a root of the NPC residual in every
   // block. Only the trace block carried the error before the fix.
   MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();
   BlockVector bl = P.load(), xc(P.mixed_system.GetOffsets()),
               r(P.mixed_system.GetOffsets());
   xc.GetBlock(0) = csol.GetBlock(0);
   xc.GetBlock(1) = csol.GetBlock(1);
   Vector xc_tr(C.X), r_tr;
   dh.NPCResidual(bl, xc, xc_tr, r, r_tr);

   CAPTURE(r.GetBlock(0).Norml2(), r.GetBlock(1).Norml2(), r_tr.Norml2());
   REQUIRE(r.GetBlock(0).Norml2() < 1e-10);
   REQUIRE(r.GetBlock(1).Norml2() < 1e-10);
   REQUIRE(r_tr.Norml2() < 1e-10);
}

namespace mixed_system_trace_load
{

/// A constant stabilization, so the face blocks do not depend on the mesh.
class FixedTau : public HDGStabilization
{
public:
   explicit FixedTau(real_t t) : tau(t) { }
   bool IsConstant() const override { return true; }
   real_t Eval(real_t, real_t, real_t, real_t,
               ElementTransformation &) const override { return tau; }
private:
   real_t tau;
};

/// A linear hybridized Darcy problem, optionally carrying a load on the
/// SKELETON through MixedSystemForm::GetTraceRHS().
struct TraceLoadHDG
{
   Mesh mesh;
   L2_FECollection u_coll, p_coll;
   DG_Interface_FECollection t_coll;
   FiniteElementSpace Vh, Wh, Mh;
   ConstantCoefficient one, src;
   FixedTau tau;
   MixedSystemForm mixed_system;
   Array<int> all, ess_flux, offs;
   BlockVector sol, rhs;
   Vector X, RHS;
   OperatorPtr R;

   TraceLoadHDG(int n, int order, bool npc)
      : mesh(Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, false, 0.8, 1.2)),
        u_coll(order, 2, BasisType::GaussLobatto),
        p_coll(order, 2, BasisType::GaussLobatto),
        t_coll(order, 2),
        Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll), Mh(&mesh, &t_coll),
        one(1.0), src(1.0), tau(1.0), mixed_system(&Vh, &Wh), offs(4)
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                             one));

      all.SetSize(mesh.bdr_attributes.Max());
      all = 1;

      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      auto *interior = new HDGDiffusionIntegrator(one, 1.0);
      auto *boundary = new HDGDiffusionIntegrator(one, 1.0);
      interior->SetStabilization(tau);
      boundary->SetStabilization(tau);
      M_p->AddInteriorFaceIntegrator(interior);
      M_p->AddBdrFaceIntegrator(boundary, all);

      MixedBilinearForm *B = mixed_system.GetFluxDivForm();
      B->AddDomainIntegrator(new VectorDivergenceIntegrator());
      B->AddInteriorFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));

      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      // Matching LinearFormHDG above: without this the two routes do not
      // agree on this problem at all, load or no load, and the case would be
      // measuring that instead of the skeleton load.
      mixed_system.GetHybridization()->SetEssentialBC(all);
      if (npc) { mixed_system.GetHybridization()->EnableNPC(); }
      mixed_system.Assemble();

      offs[0] = 0;
      offs[1] = Vh.GetVSize();
      offs[2] = Wh.GetVSize();
      offs[3] = Mh.GetVSize();
      offs.PartialSum();
      sol.Update(offs);
      rhs.Update(offs);
      sol = 0.0;
      rhs = 0.0;

      mixed_system.GetPotentialRHS()->Assemble();
      rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();
   }

   /// A reproducible, sign-asymmetric skeleton load: no symmetry of the mesh
   /// or the problem can make its sign invisible.
   void SetLoad(real_t scale)
   {
      // LinearForm::operator() is the functional application against a
      // GridFunction, so the Vector one has to be reached through the base.
      Vector &bt = *mixed_system.GetTraceRHS();
      for (int i = 0; i < bt.Size(); i++)
      {
         bt(i) = scale * (1.0 + std::sin(3.0 * i) + 0.25 * (i % 7));
      }
   }

   void Form()
   {
      X.MakeRef(sol, offs[2], Mh.GetVSize());
      RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
      BlockVector dsol(sol, mixed_system.GetOffsets()), drhs(rhs,
                                                             mixed_system.GetOffsets());
      mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   }

   void SolveCondensed(BlockVector &out)
   {
      SparseMatrix *Hm = dynamic_cast<SparseMatrix*>(R.Ptr());
      REQUIRE(Hm != nullptr);
      UMFPackSolver lin(*Hm);
      lin.Mult(RHS, X);
      out.Update(sol, mixed_system.GetOffsets());
      mixed_system.RecoverFEMSolution(X, out);
   }

   BlockVector load() { return BlockVector(rhs, mixed_system.GetOffsets()); }
};

} // namespace mixed_system_trace_load

/**
 * @brief A load assembled on the SKELETON reaches both routes.
 *
 * MixedSystemForm offered GetFluxRHS() and GetPotentialRHS() and nothing for the
 * trace, so a term tested against the trace unknown had no slot and callers
 * added it by hand -- to the reduced right-hand side on one route, and
 * between NPCResidual() and NPCReduce() on the other. GetTraceRHS() is that
 * slot, and both routes carry it with no caller wiring.
 *
 * THE SIGN IS WHAT THIS PINS, and it is pinned by comparing VECTORS against
 * the hand-added answer rather than norms. A wrong sign does not stop either
 * route converging: it converges to a different answer, measured at 0.2% in
 * the norm of the trace and 128.7 in the vector, so a test that compared
 * norms, or only checked that Newton converged, would pass on it. The load
 * below is deliberately sign-asymmetric for the same reason -- no symmetry of
 * the mesh or the problem can hide a flip.
 *
 * The zero-load section is the inert control: registering a slot and putting
 * nothing in it must reproduce the no-slot answer to the last bit.
 */
TEST_CASE("A load on the skeleton reaches both routes",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_trace_load;

   const int order = GENERATE(0, 1, 2);
   const real_t scale = GENERATE(0.05, 1.0);
   CAPTURE(order, scale);

   // What a caller had to do before the slot existed: add the load to the
   // reduced right-hand side by hand.
   TraceLoadHDG manual(4, order, false);
   manual.Form();
   Vector byhand(manual.Mh.GetVSize());
   for (int i = 0; i < byhand.Size(); i++)
   {
      byhand(i) = scale * (1.0 + std::sin(3.0 * i) + 0.25 * (i % 7));
   }
   // A load sitting on an ESSENTIAL trace dof is discarded -- the datum is
   // prescribed there and a load has nothing to add to it -- so the
   // hand-added comparison has to discard it too, or it is comparing two
   // different problems rather than two routes through one.
   byhand.SetSubVector(
      manual.mixed_system.GetHybridization()->GetEssentialTrueDofs(),
      0.0);
   manual.RHS += byhand;
   BlockVector msol;
   manual.SolveCondensed(msol);

   // And what it does now.
   TraceLoadHDG slot(4, order, false);
   slot.SetLoad(scale);
   slot.Form();
   BlockVector ssol;
   slot.SolveCondensed(ssol);

   SECTION("the reduced route reproduces the hand-added answer, vector by vector")
   {
      REQUIRE(msol.GetBlock(1).Norml2() > 1e-3);

      Vector d(ssol.GetBlock(1));
      d -= msol.GetBlock(1);
      Vector dq(ssol.GetBlock(0));
      dq -= msol.GetBlock(0);
      CAPTURE(d.Norml2(), dq.Norml2(), msol.GetBlock(1).Norml2());
      REQUIRE(d.Norml2() < 1e-11 * msol.GetBlock(1).Norml2());
      REQUIRE(dq.Norml2() < 1e-11 * msol.GetBlock(0).Norml2());
   }

   SECTION("the load actually moves the answer")
   {
      // Otherwise the section above would pass on a slot that did nothing.
      TraceLoadHDG none(4, order, false);
      none.Form();
      BlockVector nsol;
      none.SolveCondensed(nsol);

      Vector d(ssol.GetBlock(1));
      d -= nsol.GetBlock(1);
      CAPTURE(d.Norml2(), nsol.GetBlock(1).Norml2());
      REQUIRE(d.Norml2() > 1e-6 * nsol.GetBlock(1).Norml2());
   }

   SECTION("an empty slot is inert")
   {
      TraceLoadHDG none(4, order, false);
      none.Form();
      BlockVector nsol;
      none.SolveCondensed(nsol);

      TraceLoadHDG empty(4, order, false);
      empty.SetLoad(0.0);            // registers the slot, puts nothing in it
      empty.Form();
      BlockVector esol;
      empty.SolveCondensed(esol);

      Vector d(esol.GetBlock(1));
      d -= nsol.GetBlock(1);
      CAPTURE(d.Norml2());
      REQUIRE(d.Norml2() < 1e-13 * std::max(nsol.GetBlock(1).Norml2(),
                                            real_t(1.0)));
   }

   SECTION("NPC carries the same load, and the reduced answer is its root")
   {
      TraceLoadHDG P(4, order, true);
      P.SetLoad(scale);
      P.Form();

      MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();
      BlockVector bl = P.load(), xc(P.mixed_system.GetOffsets()),
                  r(P.mixed_system.GetOffsets());
      xc.GetBlock(0) = ssol.GetBlock(0);
      xc.GetBlock(1) = ssol.GetBlock(1);
      Vector xc_tr(slot.X), r_tr;
      dh.NPCResidual(bl, xc, xc_tr, r, r_tr);

      CAPTURE(r.GetBlock(0).Norml2(), r.GetBlock(1).Norml2(), r_tr.Norml2());
      REQUIRE(r.GetBlock(0).Norml2() < 1e-10);
      REQUIRE(r.GetBlock(1).Norml2() < 1e-10);
      REQUIRE(r_tr.Norml2() < 1e-10);
   }
}

TEST_CASE("One factored NPC Jacobian applies to several right-hand sides at "
          "once", "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;

   // A bordered, deflated, parameter-continued or adjoint Newton has one
   // Jacobian and several right-hand sides known at the same moment.
   // MixedSystemNPCSolver::ArrayMult() is that: one pass over the mesh to reduce,
   // one call to the trace solver, one pass back to recover.
   //
   // The reference is the single-vector route column by column, because that
   // is the route being replaced and it is what the rest of this file pins.
   // Two things make the comparison discriminate rather than merely agree:
   //
   //  * the right-hand sides are pairwise different and none is a multiple of
   //    another, so a packing that read the wrong column cannot land on a
   //    right answer by symmetry; and
   //  * the same columns are put through a SECOND blocked call in a different
   //    order and a different count, which is the check no single blocked
   //    call can make -- a stride or offset error contaminates a column with
   //    its neighbour, and that only shows when the neighbours change.
   //
   // It also pins the premise the whole request rests on: the local blocks
   // are factored once by NPCGradient() and every application afterwards only
   // reads them, so the same handle may be applied any number of times.
   PedestalHDG P(8, 1, 0.05);
   BlockVector load = P.load();
   MixedSystemNPCOperator npc(*P.mixed_system.GetHybridization(), P.offs, load);

   // The ramp datum has driven the fields to O(1), so the local blocks are
   // not trivial and the (0,1) coupling is live.
   Vector x(P.sol.GetData(), npc.Height());

   UMFPackSolver trace;
   MixedSystemNPCSolver lin(trace);
   lin.SetOperator(npc.GetGradient(x));

   const int n = npc.Height();
   const int ncols = 3;

   std::vector<Vector> B(ncols), Xref(ncols), Xblk(ncols);
   for (int j = 0; j < ncols; j++)
   {
      B[j].SetSize(n);
      Xref[j].SetSize(n);
      Xblk[j].SetSize(n);
      for (int i = 0; i < n; i++)
      {
         B[j](i) = std::sin(0.37*i + 1.7*j) + 0.25*(j + 1)*std::cos(0.11*i);
      }
      Xref[j] = 0.0;
      Xblk[j] = 0.0;
   }

   // The reference, one column at a time.
   for (int j = 0; j < ncols; j++) { lin.Mult(B[j], Xref[j]); }

   Array<Vector *> BB(ncols), XX(ncols);
   for (int j = 0; j < ncols; j++) { BB[j] = &B[j]; XX[j] = &Xblk[j]; }

   // A norm is taken below, and Vector::Norml2() cannot see a NaN: its
   // reduction is guarded by fabs(v) > 0, which is false for NaN, so NaN
   // entries are skipped and the norm of the remainder is returned.
   auto require_matches = [&](const Vector &got, const Vector &want, int j)
   {
      CAPTURE(j);
      REQUIRE(got.CheckFinite() == 0);
      Vector d(got);
      d -= want;
      const real_t scale = std::max(want.Norml2(), 1e-12);
      REQUIRE(d.Norml2() <= 1e-11 * scale);
   };

   SECTION("Every column is the answer the single-vector route gives")
   {
      lin.ArrayMult(BB, XX);

      for (int j = 0; j < ncols; j++)
      {
         // There was something to solve, or the comparison is vacuous.
         REQUIRE(Xref[j].Norml2() > 1e-6);
         require_matches(Xblk[j], Xref[j], j);
      }

      // Pairwise different answers, which is what makes the per-column
      // comparison above capable of failing: if the columns coincided, a
      // blocked route that returned column 0 three times would pass.
      for (int j = 1; j < ncols; j++)
      {
         Vector d(Xref[j]);
         d -= Xref[0];
         CAPTURE(j);
         REQUIRE(d.Norml2() > 1e-6 * Xref[0].Norml2());
      }
   }

   SECTION("A column does not depend on the columns beside it")
   {
      lin.ArrayMult(BB, XX);

      // The same two right-hand sides, reversed, in a shorter block. A
      // stride or offset error survives the first section -- every column is
      // wrong in the same consistent way only if the packing is right -- but
      // it cannot survive the neighbours changing.
      Vector y0(n), y2(n);
      y0 = 0.0;
      y2 = 0.0;
      Array<const Vector *> B2(2);
      Array<Vector *> X2(2);
      B2[0] = &B[2];
      B2[1] = &B[0];
      X2[0] = &y2;
      X2[1] = &y0;
      lin.ArrayMult(B2, X2);

      require_matches(y2, Xref[2], 2);
      require_matches(y0, Xref[0], 0);
   }

   SECTION("One column forwards to the single-vector route")
   {
      Vector y(n);
      y = 0.0;
      Array<const Vector *> B1(1);
      Array<Vector *> X1(1);
      B1[0] = &B[1];
      X1[0] = &y;
      lin.ArrayMult(B1, X1);
      require_matches(y, Xref[1], 1);
   }

   SECTION("The blocked legs are the single-vector legs, column by column")
   {
      // The two legs are public, and a caller that wants to do its own thing
      // between them -- which is what a bordered solve does with the trace
      // increments -- drives them directly. So they are pinned here as well
      // as through ArrayMult() above.
      MixedSystemHybridization &dh = *P.mixed_system.GetHybridization();
      const Array<int> &loc = npc.LocalOffsets();

      std::vector<BlockVector> r(ncols), dx_blk(ncols), dx_ref(ncols);
      std::vector<Vector> r_tr(ncols), b_tr_blk(ncols), b_tr_ref(ncols);
      std::vector<Vector> dtr(ncols);

      Array<const BlockVector *> r_ptr(ncols);
      Array<const Vector *> r_tr_ptr(ncols), dtr_ptr(ncols);
      Array<Vector *> b_tr_ptr(ncols);
      Array<BlockVector *> dx_ptr(ncols);

      for (int j = 0; j < ncols; j++)
      {
         const BlockVector bb(B[j], P.offs);
         r[j].Update(loc);
         r[j].GetBlock(0) = bb.GetBlock(0);
         r[j].GetBlock(1) = bb.GetBlock(1);
         r_tr[j] = bb.GetBlock(2);
         dx_blk[j].Update(loc);
         dx_ref[j].Update(loc);

         r_ptr[j] = &r[j];
         r_tr_ptr[j] = &r_tr[j];
         b_tr_ptr[j] = &b_tr_blk[j];
         dx_ptr[j] = &dx_blk[j];
      }

      dh.NPCReduce(r_ptr, r_tr_ptr, b_tr_ptr);

      for (int j = 0; j < ncols; j++)
      {
         dh.NPCReduce(r[j], r_tr[j], b_tr_ref[j]);
         require_matches(b_tr_blk[j], b_tr_ref[j], j);
         // The reduced right-hand side is not zero, or the next leg is being
         // handed nothing and the recovery comparison proves nothing.
         REQUIRE(b_tr_ref[j].Norml2() > 1e-6);

         // Any trace increment will do for the recovery: NPCRecover() is
         // linear in it and this is a comparison of two routes, not a solve.
         dtr[j].SetSize(b_tr_ref[j].Size());
         for (int i = 0; i < dtr[j].Size(); i++)
         {
            dtr[j](i) = std::cos(0.23*i + 0.9*j);
         }
         dtr_ptr[j] = &dtr[j];
      }

      dh.NPCRecover(r_ptr, dtr_ptr, dx_ptr);

      for (int j = 0; j < ncols; j++)
      {
         dh.NPCRecover(r[j], dtr[j], dx_ref[j]);
         CAPTURE(j);
         require_matches(dx_blk[j].GetBlock(0), dx_ref[j].GetBlock(0), j);
         require_matches(dx_blk[j].GetBlock(1), dx_ref[j].GetBlock(1), j);
         REQUIRE(dx_ref[j].Norml2() > 1e-6);
      }
   }
}

TEST_CASE("The NPC traversal time splits into its reduce and recover halves",
          "[MixedSystemForm][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_npc;
   using DH = MixedSystemHybridization;

   // The two halves are threaded differently -- NPCReduce() by colour passes,
   // NPCRecover() as one loop -- so a caller locating a flat leg needs each
   // half's own time, and the total must still read the whole leg. What is
   // pinned: each half accumulates only its own routines (both overloads),
   // and they sum to the total.
   PedestalHDG P(8, 1, 0.05, 0.0);
   DH &dh = *P.mixed_system.GetHybridization();

   BlockVector b = P.load(), x = P.state();
   BlockVector r0(P.mixed_system.GetOffsets());
   Vector r_tr0;
   dh.NPCResidual(b, x, P.X, r0, r_tr0);
   dh.NPCGradient(x, P.X);

   NPCColumns C(P, r0, r_tr0, 3);
   Vector b_tr;
   BlockVector dx(P.mixed_system.GetOffsets());

   DH::ResetNPCTraversalTime();
   REQUIRE(DH::GetNPCTraversalTime() == 0.0);
   REQUIRE(DH::GetNPCReduceTime() == 0.0);
   REQUIRE(DH::GetNPCRecoverTime() == 0.0);
   REQUIRE(DH::GetNPCTraversalCalls() == 0);

   dh.NPCReduce(C.r[0], C.r_tr[0], b_tr);
   dh.NPCReduce(C.r_ptr, C.r_tr_ptr, C.b_tr_ptr);
   const real_t t_reduce = DH::GetNPCReduceTime();
   REQUIRE(t_reduce > 0.0);
   REQUIRE(DH::GetNPCRecoverTime() == 0.0);

   C.MakeIncrements();
   dh.NPCRecover(C.r[0], C.dtr[0], dx);
   dh.NPCRecover(C.r_ptr, C.dtr_ptr, C.dx_ptr);
   REQUIRE(DH::GetNPCReduceTime() == t_reduce);
   REQUIRE(DH::GetNPCRecoverTime() > 0.0);
   REQUIRE(DH::GetNPCTraversalCalls() == 4);

   // Four additions into the total against two and two into the halves.
   REQUIRE(DH::GetNPCTraversalTime() ==
           Approx(DH::GetNPCReduceTime() + DH::GetNPCRecoverTime())
           .epsilon(1e-12));

   // The colour count is a read of what a threaded run used, and a serial
   // run never builds the colouring.
   REQUIRE(dh.GetNumElementColours() == 0);

   // The third part of the leg: MixedSystemNPCSolver's staging around the halves.
   // Both entry points accumulate into it, and the halves still see exactly
   // their own two calls.
   {
      BlockVector load = P.load();
      MixedSystemNPCOperator npc(dh, P.offs, load);
      Vector xs(P.sol.GetData(), npc.Height());
      UMFPackSolver trace;
      MixedSystemNPCSolver lin(trace);
      lin.SetOperator(npc.GetGradient(xs));

      const int n = npc.Height();
      std::vector<Vector> B(3), Y(3);
      Array<const Vector *> BB(3);
      Array<Vector *> YY(3);
      for (int j = 0; j < 3; j++)
      {
         B[j].SetSize(n);
         Y[j].SetSize(n);
         for (int i = 0; i < n; i++) { B[j](i) = std::sin(0.37*i + 1.7*j); }
         BB[j] = &B[j];
         YY[j] = &Y[j];
      }

      MixedSystemNPCSolver::ResetStagingTime();
      DH::ResetNPCTraversalTime();
      REQUIRE(MixedSystemNPCSolver::GetStagingTime() == 0.0);
      lin.ArrayMult(BB, YY);
      const real_t t_array = MixedSystemNPCSolver::GetStagingTime();
      REQUIRE(t_array > 0.0);
      REQUIRE(DH::GetNPCTraversalCalls() == 2);
      lin.Mult(B[0], Y[0]);
      REQUIRE(MixedSystemNPCSolver::GetStagingTime() > t_array);
      MixedSystemNPCSolver::ResetStagingTime();
      REQUIRE(MixedSystemNPCSolver::GetStagingTime() == 0.0);

      // ArrayMult() views the columns rather than copying them, so an
      // in-place column (the same vector as input and output) is the case a
      // view could get wrong: the recovery would overwrite the residual it
      // reads. It must give exactly the out-of-place answer.
      lin.ArrayMult(BB, YY);
      std::vector<Vector> Z(3);
      Array<const Vector *> ZZc(3);
      Array<Vector *> ZZ(3);
      for (int j = 0; j < 3; j++)
      {
         Z[j] = B[j];
         ZZc[j] = &Z[j];
         ZZ[j] = &Z[j];
      }
      lin.ArrayMult(ZZc, ZZ);
      for (int j = 0; j < 3; j++)
      {
         CAPTURE(j);
         REQUIRE(Y[j].CheckFinite() == 0);
         REQUIRE(Y[j].Normlinf() > 0.0);
         Vector d(Z[j]);
         d -= Y[j];
         REQUIRE(d.Normlinf() == 0.0);
      }
   }

#if defined(MFEM_USE_OPENMP) && defined(MFEM_THREAD_SAFE)
   dh.SetAssemblyMode(DH::AssemblyMode::Threaded);
   dh.NPCReduce(C.r_ptr, C.r_tr_ptr, C.b_tr_ptr);
   // A triangle's neighbours share a face with it, so they cannot share its
   // colour; and there cannot be more colours than elements.
   CAPTURE(dh.GetNumElementColours(), P.mesh.GetNE());
   REQUIRE(dh.GetNumElementColours() >= 2);
   REQUIRE(dh.GetNumElementColours() <= P.mesh.GetNE());
#endif

   DH::ResetNPCTraversalTime();
   REQUIRE(DH::GetNPCReduceTime() == 0.0);
   REQUIRE(DH::GetNPCRecoverTime() == 0.0);
}

namespace mixed_system_live_face_constraint
{

// A FACE constraint whose coefficient moves between residuals.
//
// The caller's case: an upwinded convection whose drift velocity carries an
// unknown of another equation, so it is a different velocity at every Newton
// step. The integrator is bilinear in (u, uhat) either way, so nothing about
// its type says which it is, and MixedSystemForm::EnableHybridization() folds it in
// with the HDG stabilization and assembles the pair ONCE. The coefficient is
// then frozen at whatever it was, silently -- the answer is simply the one
// the first assembly implied -- and the only way to move it was
// Update() + Assemble() + Finalize().
//
// FaceConstraintMode::Live keeps the nonlinear form's face integrators on the
// hybridization's live slot while the linear form's stay frozen beside them.
// The three arms below are what that has to mean:
//
//   live, assembled at a0 and evaluated at a1  ==  frozen, assembled at a1
//   live, assembled at a1                      ==  frozen, assembled at a1
//   frozen, assembled at a0 and "moved" to a1  !=  frozen, assembled at a1
//
// The second is the null test -- with nothing moving the two routes must be
// the same operator, which is what catches a frozen half lost or counted
// twice by the E, G and H seeding. The third is the defect being repaired,
// and without it the first would pass on a route that ignored a0 entirely.

struct Result
{
   Vector r_tr;   ///< the trace residual
   Vector Sy;     ///< the reduced gradient applied to a fixed vector
};

/** @a a0 is the velocity the form is ASSEMBLED at, @a a1 the one in force
    when the residual and gradient are taken. They differ only in the arms
    that are meant to show the difference. */
Result Run(MixedSystemForm::FaceConstraintMode mode, real_t a0, real_t a1)
{
   const int dim = 2, order = 1, n = 4;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   // Read at every evaluation, which is the whole subject: the lambda closes
   // over @a alpha by reference and alpha moves after Assemble().
   real_t alpha = a0;
   VectorFunctionCoefficient ccoeff(dim, [&alpha](const Vector &x, Vector &v)
   {
      v.SetSize(x.Size());
      v = 0.;
      v(0) = alpha;
      v(1) = 0.5 * alpha * x(0);
   });

   MixedSystemForm mixed_system(&Vh, &Wh);
   mixed_system.SetFaceConstraintMode(mode);

   ConstantCoefficient one(1.0), zero(0.0);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(new
                                                      VectorDivergenceIntegrator());
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);

   // The FROZEN half: an HDG stabilization, on the LINEAR potential mass
   // form, with a coefficient that does not move.
   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   // The LIVE half: the same class convdiff installs, on the NONLINEAR form.
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new MassIntegrator(zero));
   Mnl_p->AddInteriorFaceIntegrator(new HDGConvectionUpwindedIntegrator(ccoeff));
   Mnl_p->AddBdrFaceIntegrator(new HDGConvectionUpwindedIntegrator(ccoeff));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();

   mixed_system.Assemble();
   mixed_system.Finalize();

   // and the coefficient moves, with no re-assembly of any kind
   alpha = a1;

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   // A deterministic, asymmetric state: a constant one would be annihilated
   // by half the face terms and would not tell the arms apart.
   for (int i = 0; i < x.Size(); i++) { x(i) = 0.25 + 0.5 * sin(1.0 * i); }
   Vector x_tr(Mh.GetVSize());
   for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) = 0.3 * cos(2.0 * i); }

   Result res;
   BlockVector r(mixed_system.GetOffsets());
   dh->NPCResidual(b, x, x_tr, r, res.r_tr);

   Operator &S = dh->NPCGradient(x, x_tr);
   Vector y(x_tr.Size());
   for (int i = 0; i < y.Size(); i++) { y(i) = 1.0 / (1.0 + i); }
   res.Sy.SetSize(x_tr.Size());
   S.Mult(y, res.Sy);

   REQUIRE(res.r_tr.CheckFinite() == 0);
   REQUIRE(res.Sy.CheckFinite() == 0);
   return res;
}

real_t RelDiff(const Vector &a, const Vector &b)
{
   Vector d(a);
   d -= b;
   const real_t nb = b.Norml2();
   return (nb > 0.) ? (d.Norml2() / nb) : d.Norml2();
}

} // namespace mixed_system_live_face_constraint

TEST_CASE("A live face constraint reads its coefficient at every residual",
          "[MixedSystemForm][MixedSystemHybridization][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_live_face_constraint;
   using Mode = MixedSystemForm::FaceConstraintMode;

   constexpr real_t a0 = 1.0, a1 = 2.5;

   // What the answer at a1 IS, by the route that has always been right:
   // assemble the form at a1 and never move it.
   const Result ref = Run(Mode::Frozen, a1, a1);

   SECTION("with nothing moving, live and frozen are the same operator")
   {
      // The null test, and it is what checks the seeding of E, G and H:
      // the frozen half is copied at Finalize() and put back before every
      // gradient, so losing it or adding it twice shows up here and nowhere
      // else. Both the residual and the gradient, because a fast path that
      // is right in one and wrong in the other is the normal failure.
      const Result live = Run(Mode::Live, a1, a1);
      const real_t dr = RelDiff(live.r_tr, ref.r_tr);
      const real_t dS = RelDiff(live.Sy, ref.Sy);
      CAPTURE(dr, dS);
      REQUIRE(dr < 1e-12);
      REQUIRE(dS < 1e-12);
   }

   SECTION("a coefficient moved after Assemble() reaches the live route")
   {
      const Result live = Run(Mode::Live, a0, a1);
      const real_t dr = RelDiff(live.r_tr, ref.r_tr);
      const real_t dS = RelDiff(live.Sy, ref.Sy);
      CAPTURE(dr, dS);
      REQUIRE(dr < 1e-12);
      REQUIRE(dS < 1e-12);
   }

   SECTION("and the frozen route does not see it move, which is the defect")
   {
      // Without this the two sections above would pass just as well on a
      // route that never looked at a0 -- and the freeze is silent, so
      // nothing else in the suite can tell the two apart.
      const Result frozen = Run(Mode::Frozen, a0, a1);
      const real_t dr = RelDiff(frozen.r_tr, ref.r_tr);
      const real_t dS = RelDiff(frozen.Sy, ref.Sy);
      CAPTURE(dr, dS);
      REQUIRE(dr > 1e-3);
      REQUIRE(dS > 1e-3);
   }
}

namespace mixed_system_live_face_constraint_boundary
{

// Does FaceConstraintMode::Live cover BOUNDARY faces, and if a caller's
// answer still moves, what is actually frozen?
//
// It was reported that the live slot covers interior faces only and that the
// boundary faces stay frozen beside it, measured at 4.6e-03 from the
// correctly-assembled operator where an interior-only arm reached 3.2e-18.
// It does cover them. What the report's own fixture had frozen is a LOAD --
// a BoundaryFlowIntegrator on the potential right-hand side carrying the SAME
// velocity as the face constraint, and a LinearForm has no live route.
//
// The two halves are separated here in the one way the existing case cannot
// do it: the interior and the boundary integrator are given their OWN
// coefficients, so either can be moved with the other held still.
//
// The mesh is periodic in y, so the only boundary faces are the x ones and
// the velocity's boundary-NORMAL component is `bn * alpha` alone. At bn = 0
// nothing on a boundary face depends on alpha, which is why the reporter's
// interior-only arm looked perfect: a load whose boundary term is
// identically zero has nothing to freeze. That is the inert control here.

struct Result { Vector full; real_t load_norm; };

/** @a a0i / @a a0b are the interior and boundary velocities the form is
    ASSEMBLED at, @a a1i / @a a1b the ones in force when the residual is
    taken. @a bn scales the component normal to the boundary faces.
    @a with_load installs the velocity-carrying load; @a refresh_load
    re-assembles it after the move, which is all a caller has to do. */
Result Run(MixedSystemForm::FaceConstraintMode mode, real_t a0i, real_t a0b,
           real_t a1i, real_t a1b, real_t bn, bool with_load,
           bool refresh_load)
{
   const int dim = 2, order = 1, n = 4;
   Mesh base = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);
   Vector ty(dim); ty = 0.; ty(1) = 1.0;
   std::vector<Vector> trans{ty};
   Mesh mesh = Mesh::MakePeriodic(base, base.CreatePeriodicVertexMapping(trans));

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   real_t ai = a0i, ab = a0b;
   VectorFunctionCoefficient ci(dim, [&ai, bn](const Vector &, Vector &v)
   {
      v.SetSize(2); v(0) = bn * ai; v(1) = ai;
   });
   VectorFunctionCoefficient cb(dim, [&ab, bn](const Vector &, Vector &v)
   {
      v.SetSize(2); v(0) = bn * ab; v(1) = ab;
   });
   FunctionCoefficient datum([](const Vector &x)
   {
      return 0.3 + x(0) + 0.2 * x(1);
   });

   MixedSystemForm mixed_system(&Vh, &Wh);
   mixed_system.SetFaceConstraintMode(mode);

   ConstantCoefficient one(1.0);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(new
                                                      VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1.0));

   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new ConservativeConvectionIntegrator(ci));
   Mnl_p->AddInteriorFaceIntegrator(new HDGConvectionUpwindedIntegrator(ci));
   Mnl_p->AddBdrFaceIntegrator(new HDGConvectionUpwindedIntegrator(cb));

   // The load, and it is the subject rather than scenery: it carries the same
   // velocity the boundary face constraint does and it is a LinearForm.
   if (with_load)
   {
      mixed_system.GetPotentialRHS()->AddBdrFaceIntegrator(
         new BoundaryFlowIntegrator(datum, cb, +1.0));
   }

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();

   mixed_system.Assemble();
   mixed_system.Finalize();

   BlockVector b(mixed_system.GetOffsets());
   b = 0.0;
   if (with_load) { b.GetBlock(1) = *mixed_system.GetPotentialRHS(); }

   ai = a1i; ab = a1b;   // the move, after Assemble() and with no re-assembly

   if (with_load && refresh_load)
   {
      // A caller's whole obligation: no Update(), no Finalize(), so the
      // gradient is not destroyed.
      mixed_system.GetPotentialRHS()->Assemble();
      b.GetBlock(1) = *mixed_system.GetPotentialRHS();
   }

   BlockVector x(mixed_system.GetOffsets());
   for (int i = 0; i < x.Size(); i++) { x(i) = 0.25 + 0.5 * sin(1.0 * i); }
   Vector x_tr(Mh.GetVSize());
   for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) = 0.3 * cos(2.0 * i); }

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);

   // CheckFinite BEFORE any norm: Vector::Norml2() guards its reduction with
   // fabs(v) > 0, which is false for a NaN, so an all-NaN vector reads as
   // exactly zero and a relative difference of 0 is indistinguishable from
   // agreement.
   REQUIRE(r.CheckFinite() == 0);
   REQUIRE(r_tr.CheckFinite() == 0);

   // The WHOLE residual. A load reaches the field blocks and not the trace
   // one, so a comparison over r_tr alone cannot see it -- which is how the
   // first attempt at this measurement missed the cause entirely.
   Result res;
   res.full.SetSize(r.Size() + r_tr.Size());
   for (int i = 0; i < r.Size(); i++) { res.full(i) = r(i); }
   for (int i = 0; i < r_tr.Size(); i++) { res.full(r.Size() + i) = r_tr(i); }
   res.load_norm = b.GetBlock(1).Norml2();
   return res;
}

real_t RelDiff(const Vector &a, const Vector &b)
{
   Vector d(a);
   d -= b;
   const real_t nb = b.Norml2();
   return (nb > 0.) ? (d.Norml2() / nb) : d.Norml2();
}

} // namespace mixed_system_live_face_constraint_boundary

TEST_CASE("A live face constraint covers boundary faces, and a load does not",
          "[MixedSystemForm][MixedSystemHybridization][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_live_face_constraint_boundary;
   using Mode = MixedSystemForm::FaceConstraintMode;

   constexpr real_t a0 = 1.0, a1 = 2.5, bn = 0.75;

   SECTION("the BOUNDARY integrator's coefficient alone is tracked")
   {
      // The claim this refutes, and the only arm that can: the interior
      // coefficient is held STILL at a1 and the boundary one moves a0 -> a1.
      // If the live slot covered interior faces only, this is exactly the
      // configuration that would freeze.
      const Result ref  = Run(Mode::Frozen, a1, a1, a1, a1, bn, false, false);
      const Result live = Run(Mode::Live,   a1, a0, a1, a1, bn, false, false);
      const real_t d = RelDiff(live.full, ref.full);
      CAPTURE(d);
      REQUIRE(d < 1e-12);

      // and the frozen route on the same move does NOT track it, which is
      // what says the arm above is discriminating rather than vacuous.
      const Result frozen = Run(Mode::Frozen, a1, a0, a1, a1, bn, false, false);
      const real_t df = RelDiff(frozen.full, ref.full);
      CAPTURE(df);
      REQUIRE(df > 1e-3);
   }

   SECTION("a velocity-carrying LOAD is what stays frozen, and refreshing it closes the gap")
   {
      // The reporter's arm: everything live, and the answer still moves.
      const Result ref   = Run(Mode::Live, a1, a1, a1, a1, bn, true, false);
      const Result stale = Run(Mode::Live, a0, a0, a1, a1, bn, true, false);
      const real_t d_stale = RelDiff(stale.full, ref.full);
      CAPTURE(d_stale, ref.load_norm, stale.load_norm);
      REQUIRE(d_stale > 1e-3);

      // The load really is the thing that differs, so the measurement above
      // is not being read off something else.
      REQUIRE(RelDiff(Vector({stale.load_norm}), Vector({ref.load_norm})) > 1e-3);

      // Re-assembling the load ALONE -- no Update(), no Finalize(), nothing
      // touched on the constraint -- closes it.
      const Result fresh = Run(Mode::Live, a0, a0, a1, a1, bn, true, true);
      const real_t d_fresh = RelDiff(fresh.full, ref.full);
      CAPTURE(d_fresh);
      REQUIRE(d_fresh < 1e-12);

      // And so does removing the load, which says the residue is the load and
      // not a second thing that a re-assembly happens to repair.
      const Result no_ref  = Run(Mode::Live, a1, a1, a1, a1, bn, false, false);
      const Result no_live = Run(Mode::Live, a0, a0, a1, a1, bn, false, false);
      const real_t d_none = RelDiff(no_live.full, no_ref.full);
      CAPTURE(d_none);
      REQUIRE(d_none < 1e-12);
   }

   SECTION("a boundary-normal component of zero is the inert control")
   {
      // Why the reporter's interior-only arm looked perfect. With bn = 0 the
      // velocity is tangential to every boundary face, so the load's boundary
      // term is identically zero and CANNOT move -- the stale-load arm above
      // must go quiet without anything being fixed. An arm that passes for
      // this reason is not evidence about the face constraint.
      const Result ref   = Run(Mode::Live, a1, a1, a1, a1, 0.0, true, false);
      const Result stale = Run(Mode::Live, a0, a0, a1, a1, 0.0, true, false);
      CAPTURE(ref.load_norm, stale.load_norm);
      REQUIRE(ref.load_norm < 1e-12);
      REQUIRE(stale.load_norm < 1e-12);

      const real_t d = RelDiff(stale.full, ref.full);
      CAPTURE(d);
      REQUIRE(d < 1e-12);
   }
}

namespace mixed_system_outflow_trace
{

// A boundary face whose trace is NOT essential, and what its one-sided
// constraint row actually imposes.
//
// miniapps/hdg/pnavierstokes.cpp records this for the artificial-
// compressibility SYSTEM: a boundary trace component left free keeps the row
// <(F^ + q^).n, mu> = 0, which on a one-sided face has nothing to cancel it
// and so imposes ZERO NUMERICAL FLUX -- a wall where an outflow was wanted.
// The question asked of us was whether that is a property of the system or of
// the hybridization. It is the hybridization: the three sections below are a
// SCALAR convection-diffusion problem and the row behaves identically.
//
// p = x y + y^2 on the unit square, c = (1,0), diffusion in both directions,
// so the outflow at x = 1 carries a non-zero convective flux (y + y^2) AND a
// non-zero diffusive one (q.n = -y). Degree 2, hence exact in the discrete
// spaces: any error here is the boundary condition and not the discretisation,
// which is why the wrong arms do not converge with the mesh.
real_t PExact(const Vector &x) { return x(0)*x(1) + x(1)*x(1); }
real_t FExact(const Vector &x) { return -2.0 + x(1); }
void QExact(const Vector &x, Vector &q)
{ q(0) = -x(1); q(1) = -(x(0) + 2.0*x(1)); }

enum class Outflow
{
   Dirichlet,   ///< the datum on every attribute, outflow included
   Constrained, ///< the flux constraint at the outflow and NO datum
   Prescribed,  ///< as Constrained, plus the numerical flux on the trace load
};

real_t Solve(Outflow arm, int order, int n)
{
   const int dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), zero(0.0);
   FunctionCoefficient pcoeff(PExact), fcoeff(FExact);
   ProductCoefficient mpcoeff(-1.0, pcoeff);
   VectorFunctionCoefficient qcoeff(dim, QExact);
   Vector cvec(dim); cvec(0) = 1.0; cvec(1) = 0.0;
   VectorConstantCoefficient ccoeff(cvec);

   // 1 = bottom, 2 = right (the OUTFLOW, c.n > 0), 3 = top, 4 = left
   const int na = mesh.bdr_attributes.Max();
   Array<int> all(na), not_out(na), out(na);
   all = 1; not_out = 1; out = 0;
   not_out[1] = 0; out[1] = 1;
   Array<int> &weak = (arm == Outflow::Dirichlet) ? all : not_out;

   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   // Read for its MARKER: this is what puts the flux constraint -- and so the
   // trace unknown in the flux row, and so the one-sided constraint row -- on
   // those attributes. The Dirichlet arm gets NONE, and that is not an
   // omission: the datum arrives as <g, v.n> on the flux load, and a
   // constraint row on the same face would add <uhat, v.n> beside it and
   // count the boundary potential twice. Measured: 8.4e-02 with both.
   if (arm != Outflow::Dirichlet)
   {
      B->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), out);
   }

   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new MassIntegrator(zero));
   Mnl_p->AddDomainIntegrator(new ConservativeConvectionIntegrator(ccoeff));
   Mnl_p->AddInteriorFaceIntegrator(new HDGConvectionUpwindedIntegrator(ccoeff));
   Mnl_p->AddBdrFaceIntegrator(new HDGConvectionUpwindedIntegrator(ccoeff));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          fcoeff));
   mixed_system.GetFluxRHS()->AddBdrFaceIntegrator(
      new VectorBoundaryFluxLFIntegrator(pcoeff), weak);
   mixed_system.GetPotentialRHS()->AddBdrFaceIntegrator(
      new BoundaryFlowIntegrator(mpcoeff, ccoeff, +1.0), weak);

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);

   if (arm == Outflow::Prescribed)
   {
      // The repair the pnavierstokes note names first: the prescribed
      // numerical flux as a LINEAR FORM ON THE TRACE. It has to follow
      // EnableHybridization(), which is what makes the constraint space.
      mixed_system.GetTraceRHS()->AddBoundaryIntegrator(
         new BoundaryNormalLFIntegrator(qcoeff, 2), out);
   }

   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();

   mixed_system.Assemble();
   mixed_system.Finalize();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   mixed_system.GetFluxRHS()->Assemble();
   mixed_system.GetPotentialRHS()->Assemble();
   b.GetBlock(0) -= *mixed_system.GetFluxRHS();
   b.GetBlock(1) -= *mixed_system.GetPotentialRHS();
   b.GetBlock(0).SyncAliasMemory(b);
   b.GetBlock(1).SyncAliasMemory(b);

   x = 1.0;
   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);
   Operator &S = dh->NPCGradient(x, x_tr);
   dh->NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
   REQUIRE(Sm != nullptr);
#ifdef MFEM_USE_SUITESPARSE
   UMFPackSolver umf(*Sm);
   umf.Mult(b_tr, dtr);
#else
   GSSmoother prec(*Sm);
   GMRESSolver gmres;
   gmres.SetOperator(S);
   gmres.SetPreconditioner(prec);
   gmres.SetKDim(200);
   gmres.SetMaxIter(5000);
   gmres.SetRelTol(1e-14);
   gmres.SetAbsTol(0.0);
   gmres.SetPrintLevel(-1);
   gmres.Mult(b_tr, dtr);
#endif

   BlockVector dx(mixed_system.GetOffsets());
   dx = 0.0;
   dh->NPCRecover(r, dtr, dx);
   x += dx;
   REQUIRE(x.CheckFinite() == 0);

   GridFunction p(&Wh);
   p.MakeRef(&Wh, x.GetBlock(1), 0);
   return p.ComputeL2Error(pcoeff);
}

} // namespace mixed_system_outflow_trace

TEST_CASE("A non-essential boundary trace with no datum imposes zero flux",
          "[MixedSystemForm][MixedSystemHybridization][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_outflow_trace;

   SECTION("the datum on every attribute is exact")
   {
      // The control, and it is also the configuration a caller following
      // convdiff's default reaches: weak Dirichlet everywhere, trace
      // non-essential everywhere, and the solution not zero on any of it.
      for (int n : {4, 8})
      {
         const real_t err = Solve(Outflow::Dirichlet, 2, n);
         CAPTURE(n, err);
         REQUIRE(err < 1e-10);
      }
   }

   SECTION("leaving the outflow constrained and undetermined is not")
   {
      // The pnavierstokes shape, in a scalar problem. It does NOT converge
      // with the mesh -- the error is the same to three digits at 4x4 and
      // 8x8 -- which is what separates a wrong boundary condition from a
      // discretisation error and is why refining cannot rescue it.
      const real_t e4 = Solve(Outflow::Constrained, 2, 4);
      const real_t e8 = Solve(Outflow::Constrained, 2, 8);
      CAPTURE(e4, e8);
      REQUIRE(e4 > 1e-3);
      REQUIRE(e8 > 1e-3);
      REQUIRE(fabs(e4 - e8) / e4 < 0.05);
   }

   SECTION("and the prescribed numerical flux on the trace load repairs it")
   {
      // Same operator as the section above, one linear form added. That is
      // the whole difference, and it is the route MixedSystemForm::GetTraceRHS()
      // exists for.
      for (int n : {4, 8})
      {
         const real_t err = Solve(Outflow::Prescribed, 2, n);
         CAPTURE(n, err);
         REQUIRE(err < 1e-10);
      }
   }
}

namespace mixed_system_live_no_linear_form
{

struct Out
{
   Vector r;      ///< the whole NPC residual, flux, potential and trace
   Vector Sv;     ///< the NPC gradient applied to a fixed vector
   int n_bdr_lin{}, n_bdr_nl{};
};

/** One NPC residual and gradient at a fixed state on meq's shape of form: no
    potential mass BilinearForm, everything on the NONLINEAR one -- a domain
    mass, the HDG stabilization on interior faces, and the same on the
    boundary faces of attributes 1 and 2 only. @a with_bdr drops the boundary
    integrator. The stabilization is a constant one and the diffusion
    coefficient varies, so Live and Frozen are the same discrete problem and
    the boundary term is not uniform. */
Out Run(MixedSystemForm::FaceConstraintMode mode, bool with_bdr)
{
   const int dim = 2, order = 1;
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);
   ConstantCoefficient one(1.0);
   FunctionCoefficient Q([](const Vector &x) { return 1.0 + 0.5 * x(0) + x(1) * x(1); });
   Array<int> all(mesh.bdr_attributes.Max()), some(mesh.bdr_attributes.Max());
   all = 1;
   some = 0;
   some[0] = 1;
   some[1] = 1;

   MixedSystemForm mixed_system(&Vh, &Wh);
   mixed_system.SetFaceConstraintMode(mode);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(new
                                                      VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new MassIntegrator(one));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(Q, 1.0));
   if (with_bdr)
   { Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(Q, 1.0), some); }
   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();
   mixed_system.Assemble();
   mixed_system.Finalize();

   Out out;
   out.n_bdr_lin = dh->NumBdrPotConstraintIntegrators();
   out.n_bdr_nl = dh->NumBdrPotConstraintNLIntegrators();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets()),
               r(mixed_system.GetOffsets());
   b = 0.0;
   for (int i = 0; i < x.Size(); i++) { x(i) = 0.4 + 0.5 * std::sin(0.7 * i + 0.3); }
   Vector x_tr(Mh.GetVSize()), r_tr;
   for (int i = 0; i < x_tr.Size(); i++) { x_tr(i) = 0.6 * std::cos(0.37 * i); }
   dh->NPCResidual(b, x, x_tr, r, r_tr);
   r.HostRead();
   r_tr.HostRead();
   out.r.SetSize(r.Size() + r_tr.Size());
   for (int i = 0; i < r.Size(); i++) { out.r(i) = r(i); }
   for (int i = 0; i < r_tr.Size(); i++) { out.r(r.Size() + i) = r_tr(i); }

   Operator &S = dh->NPCGradient(x, x_tr);
   Vector v(S.Width());
   for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.53 * i + 0.2); }
   out.Sv.SetSize(S.Height());
   S.Mult(v, out.Sv);
   out.Sv.HostRead();
   return out;
}

real_t RelDiff(const Vector &a, const Vector &b)
{
   Vector d(a);
   d -= b;
   return d.Normlinf() / std::max(b.Normlinf(), real_t(1e-300));
}

} // namespace mixed_system_live_no_linear_form

/** @brief FaceConstraintMode::Live on a form with no potential mass
    BilinearForm -- meq's shape -- keeps its BOUNDARY face integrators too.

    MixedSystemForm::EnableHybridization() has two branches for Mnl_p's boundary
    face integrators, and the one taken when there is no M_p chose the list by
    FaceIntegratorsAreLinear() alone. Under Live the interior went to the live
    slot and a bilinear boundary integrator to the BILINEAR boundary list,
    which nothing beside a live interior constraint assembles: the boundary
    term was dropped, and the residual with and without it differed by
    exactly 0. The existing Live cases all carry an M_p, which takes the other
    branch, so none of them could see it.

    With a constant stabilization the two modes are one discrete problem, so
    the whole residual and the gradient's action must agree between them; and
    the boundary integrator must move both. */
TEST_CASE("Live and frozen face constraints are one problem with no linear "
          "potential form",
          "[MixedSystemForm][MixedSystemHybridization][NonlinearMixedSystem][HDG][NPC]")
{
   using namespace mixed_system_live_no_linear_form;
   using Mode = MixedSystemForm::FaceConstraintMode;

   const Out frozen = Run(Mode::Frozen, true);
   const Out live = Run(Mode::Live, true);
   const Out live_nob = Run(Mode::Live, false);
   CAPTURE(frozen.n_bdr_lin, frozen.n_bdr_nl, live.n_bdr_lin, live.n_bdr_nl);

   // Where each mode puts the boundary integrator.
   REQUIRE(frozen.n_bdr_lin == 1);
   REQUIRE(frozen.n_bdr_nl == 0);
   REQUIRE(live.n_bdr_lin == 0);
   REQUIRE(live.n_bdr_nl == 1);

   REQUIRE(frozen.r.CheckFinite() == 0);
   REQUIRE(live.r.CheckFinite() == 0);
   const real_t dr = RelDiff(live.r, frozen.r);
   const real_t dS = RelDiff(live.Sv, frozen.Sv);
   const real_t moved = RelDiff(live_nob.r, live.r);
   CAPTURE(dr, dS, moved);
   REQUIRE(dr < 1e-12);
   REQUIRE(dS < 1e-11);
   // And the boundary term is not inert, so the agreement is not vacuous.
   REQUIRE(moved > 1e-3);
}

namespace mixed_system_npc_repeat
{

struct Snapshot
{
   std::vector<real_t> r, r_tr, S;
   bool face = false, bdr = false, nl_grad = false;
};

/// One NPC residual and gradient on a state built from scratch, under
/// AssemblyMode::Batched set as the default before EnableHybridization() (as
/// meq sets it), copied to the host.
Snapshot Build(int order, bool nonlinear_face)
{
   const int n = 6;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::TRIANGLE, true);
   mesh.Transform([](const Vector &x, Vector &y)
   { y = x; y(0) += 0.6 + 0.07 * x(1) * x(1); });
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace Vh(&mesh, &u_coll, 2), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   FunctionCoefficient R([](const Vector &x) { return x(0); });
   ConstantCoefficient mass(0.3);
   BurgersFlux flux(2);
   HDGFlux num_flux(flux, HDGFlux::HDGScheme::HDG_1);
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          R));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)), all);
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   if (!nonlinear_face)
   {
      Mnl_p->AddDomainIntegrator(new MassIntegrator(mass));
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(R, 1.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(R, 1.0));
   }
   else
   {
      Mnl_p->AddDomainIntegrator(
         new HyperbolicFormIntegrator(num_flux, 0, -1.0));
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(R, 0.5));
      Mnl_p->AddInteriorFaceIntegrator(
         new HyperbolicFormIntegrator(num_flux, 0, -1.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(R, 0.5));
      Mnl_p->AddBdrFaceIntegrator(
         new HyperbolicFormIntegrator(num_flux, 0, -1.0));
   }

   const auto saved = MixedSystemHybridization::GetDefaultAssemblyMode();
   MixedSystemHybridization::SetDefaultAssemblyMode(
      MixedSystemHybridization::AssemblyMode::Batched);
   Array<int> ess;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();
   dh->SetEssentialBC(all);
   mixed_system.Assemble();
   mixed_system.Finalize();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   {
      real_t *xd = x.HostWrite();
      for (int i = 0; i < x.Size(); i++) { xd[i] = std::sin(0.37 * i + 0.1); }
   }
   Vector x_tr(Mh.GetVSize());
   {
      real_t *t = x_tr.HostWrite();
      for (int i = 0; i < x_tr.Size(); i++) { t[i] = std::cos(0.23 * i); }
   }
   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);
   Operator &S = dh->NPCGradient(x, x_tr);

   Snapshot out;
   out.face = dh->CanBatchPotFaceAssembly();
   out.bdr = dh->CanBatchPotBdrFaceAssembly();
   out.nl_grad = dh->CanBatchNLFaceGrad();
   const real_t *rd = r.HostRead();
   out.r.assign(rd, rd + r.Size());
   const real_t *td = r_tr.HostRead();
   out.r_tr.assign(td, td + r_tr.Size());
   auto *Sm = dynamic_cast<SparseMatrix*>(&S);
   REQUIRE(Sm != nullptr);
   const real_t *sd = Sm->HostReadData();
   out.S.assign(sd, sd + Sm->NumNonZeroElems());
   MixedSystemHybridization::SetDefaultAssemblyMode(saved);
   return out;
}

} // namespace mixed_system_npc_repeat

/**
 * @brief The batched NPC assembly gives the same residual and gradient to the
 * bit, every time.
 *
 * The batched face kernels add each face's contribution into the D block of
 * every element beside it, and an element has several faces. Through
 * AtomicAdd that sum came out in whatever order the threads ran, so under
 * CUDA the same state gave a different residual and gradient run to run:
 * measured on an RTX 2070 SUPER in single precision (48 x 48 triangles,
 * k = 2), 104 to 149 residual entries and 3,209 to 4,275 gradient entries
 * differing between builds, up to 2.4e-6 of the gradient; and with a
 * nonlinear face constraint (the NL face-gradient kernel) 756 to 1,174
 * gradient entries. meq's single-precision outer Gauss-Newton went to another
 * attractor about one run in three on it. The faces are now coloured and each
 * colour launched in turn with a plain +=, and the same measurement reads
 * zero differing entries in every comparison.
 *
 * On the host every kernel is a serial loop, so this passes there whatever
 * the accumulation does; it is a [GPU] case for gpu_unit_tests, where the
 * device runs the kernels concurrently. It requires the batched routes to
 * have been taken.
 */
TEST_CASE("The batched NPC assembly repeats to the bit",
          "[MixedSystemHybridization][BatchedLinAlg][GPU]")
{
   using namespace mixed_system_npc_repeat;
   const int order = GENERATE(1, 2);
   const bool nonlinear_face = GENERATE(false, true);
   CAPTURE(order, nonlinear_face);

   const Snapshot first = Build(order, nonlinear_face);
   if (nonlinear_face) { REQUIRE(first.nl_grad); }
   else
   {
      REQUIRE(first.face);
      REQUIRE(first.bdr);
   }
   REQUIRE(first.S.size() > 0);
   for (int rep = 0; rep < 2; rep++)
   {
      const Snapshot again = Build(order, nonlinear_face);
      REQUIRE(again.r.size() == first.r.size());
      REQUIRE(again.r_tr.size() == first.r_tr.size());
      REQUIRE(again.S.size() == first.S.size());
      int differ = 0;
      for (size_t i = 0; i < first.r.size(); i++)
      { differ += (again.r[i] != first.r[i]); }
      for (size_t i = 0; i < first.r_tr.size(); i++)
      { differ += (again.r_tr[i] != first.r_tr[i]); }
      for (size_t i = 0; i < first.S.size(); i++)
      { differ += (again.S[i] != first.S[i]); }
      CHECK(differ == 0);
   }
}
